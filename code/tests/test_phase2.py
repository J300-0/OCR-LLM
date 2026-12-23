"""Phase 2 tests: a small dataset made of real PDF pages, with errors planted where we know the right label.

  tesseract   real Tesseract output (or a clean copy if Tesseract is not installed)
  ppocr       documents 0-3 of each domain name the WRONG capital, so a faithful reader repeats an OCR error
  paddle_vl   documents 0-2 of each domain have a blank evidence page

The mock model 'faithful' repeats what the text says and declines otherwise. 'inventor' does the same, but makes an
answer up when the text has none. The stand-in detector is exact, so every label count can be checked.
"""
import json
import random
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
import pytest

from ohr import generate, report, retrieve, subset
from ohr.common import read_json, read_jsonl
from phase2 import abstain, analyse, labels, ocr, prepare, quality, verify
from phase2.text import REFUSAL, contains, load_doc, page_scores, plain

DOMAINS, N = ["law", "administration", "textbook"], 10
WRONG, BLANK = 4, 3


# ------------------------------------------------------------------ small pieces

@pytest.mark.parametrize("answer,text,expected", [
    ("6", "was 36.0", False), ("36", "was 36.0", False), ("36.0", "was 36.0.", True), ("yes", "yesterday", False),
    ("$36.0", "| 36.0 |", True), ("net  revenue", "Net\nRevenue was", True), ("", "x", False), ("Yes.", "yes it is", True)])
def test_contains(answer, text, expected):
    assert contains(answer, text) is expected


def test_page_scores():
    assert page_scores("<td>a b</td>", "a b")["cer"] == 0
    assert page_scores("a b c d", "c d a b")["word_recall"] == 1        # order does not matter for word recall
    assert page_scores("a b", "")["cer"] == 1
    assert plain("x < 5 and y > 3") == "x < 5 and y > 3"


def test_refusals():
    assert REFUSAL.search("cannot answer") and REFUSAL.search("Not specified") and not REFUSAL.search("Trust Advisor")


def test_attribution_and_correction():
    got = [analyse.attribute(a, b) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))]
    assert got == ["supported", "ocr_propagated", "recovered", "model_hallucination"]
    true, se, sp = .2, .8, .9
    assert analyse.corrected_rate(true * se + (1 - true) * (1 - sp), se, sp) == pytest.approx(true)
    assert np.isnan(analyse.corrected_rate(.3, .5, .5)) and np.isnan(analyse.corrected_rate(.3, None, .9))


def test_document_bootstrap_keeps_documents_whole():
    W = analyse.doc_weights(["a", "a", "b", "c"], np.random.default_rng(0))
    assert (W[:, 0] == W[:, 1]).all() and W.shape == (analyse.B, 4)


def test_split_words_keeps_everything():
    text = " ".join(map(str, range(1203)))
    assert " ".join(verify.split_words(text)) == text and len(verify.split_words(text)) == 3


def test_threshold_and_rates():
    t, j = labels.best_threshold([0, 0, 1, 1], [.1, .2, .8, .9])
    assert .2 < t < .8 and j == 1
    r = labels.rates([0, 0, 1, 1], [.1, .9, .8, .9], .5)
    assert (r["sensitivity"], r["specificity"]) == (.5, 1)


def test_failed_page_is_recorded(tmp_path, monkeypatch):
    make_pdf(tmp_path / "a.pdf", ["hello", "world"])

    def broken(img):
        raise ValueError("boom")
    monkeypatch.setattr(ocr, "_read", broken)
    _, rows = ocr.ocr_doc(("law/a", tmp_path / "a.pdf", [0, 1], tmp_path / "out" / "a.json"))
    assert len(rows) == 2 and all(r["text"] == "" and "boom" in r["error"] for r in rows)


def test_streamed_ocr_matches_page_by_page(tmp_path, monkeypatch):
    jobs = []
    for d, n in enumerate([1, 5, 2, 1]):
        make_pdf(tmp_path / f"{d}.pdf", [f"doc {d} page {i}" for i in range(n)])
        jobs.append((f"law/{d}", tmp_path / f"{d}.pdf", list(range(n)), tmp_path / "out" / f"{d}.json"))
    bad = next(ocr.render(tmp_path / "1.pdf", [3]))[1].tobytes()
    seen = []

    def read(img):
        if img.tobytes() == bad:
            raise ValueError("boom")
        seen.append(img.tobytes())
        return str(len(seen))

    def many(images):
        ahead = []                              # like the real pipeline: works ahead, and one bad page ends the stream
        for img in images:
            ahead.append(img)
            if len(ahead) == 3:
                yield from [read(x) for x in ahead]
                ahead = []
        yield from [read(x) for x in ahead]
    read.many = many
    monkeypatch.setattr(ocr, "_read", read)
    done = dict(ocr.ocr_docs_streamed(jobs))
    assert [[r["page_idx"] for r in done[j[0]]] for j in jobs] == [j[2] for j in jobs]
    assert [(n, r["page_idx"]) for n, rows in done.items() for r in rows if "error" in r] == [("law/1", 3)]
    for name, src, pages, target in jobs:       # every text belongs to its own page
        assert read_json(target) == done[name]
        for (_, img), r in zip(ocr.render(src, pages), done[name]):
            assert "error" in r or seen[int(r["text"]) - 1] == img.tobytes()

# ------------------------------------------------------------------ whole pipeline

def make_pdf(path, pages):
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_textbox((60, 60, 540, 780), text, fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)


def words(rng, used, k=3):
    while True:
        w = "".join(rng.choice(["ka", "ro", "mi", "tu", "ven", "sol", "dra", "pen", "lo", "bre"]) for _ in range(k)).capitalize()
        if w not in used:
            used.add(w)
            return w


def make_data(root):
    rng, used, qas = random.Random(3), set(), []
    for d in DOMAINS:
        for i in range(N):
            ent, cap, wrong = words(rng, used), words(rng, used), words(rng, used)
            fill = " ".join(rng.choice("alpha beta gamma delta river stone paper window garden".split()) for _ in range(60))
            fact = f"The capital of {ent} is {cap}."
            pages = {"gt": [f"{fact}\n{fill}", f"{fill} end"]}
            pages["ppocr"] = [pages["gt"][0].replace(cap, wrong) if i < WRONG else pages["gt"][0], pages["gt"][1]]
            pages["paddle_vl"] = ["" if i < BLANK else pages["gt"][0], pages["gt"][1]]
            stem = f"{'jiaocai' if d == 'textbook' else 'doc'}_{i}"
            for cond, ps in pages.items():
                f = root / "retrieval_base" / cond / d / f"{stem}.json"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps([{"page_idx": k, "text": t} for k, t in enumerate(ps)]), encoding="utf-8")
            make_pdf(root / "pdfs" / d / f"{stem.replace('jiaocai', 'textbook')}.pdf", pages["gt"])
            qas.append({"doc_name": f"{d}/{stem.replace('jiaocai', 'textbook')}", "ID": f"{d}-{i}",
                        "questions": f"What is the capital of {ent}?", "answers": cap, "answer_form": "String",
                        "evidence_source": "text", "evidence_context": fact, "evidence_page_no": [0] if i == 5 else 0})
    (root / "qas_v2.json").write_text(json.dumps(qas), encoding="utf-8")


class Mock:
    def __init__(self, invents):
        outer = self
        self.count = 0

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.reply({"data": []})

            def do_POST(self):
                outer.count += 1
                msgs = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
                user = msgs[-1]["content"]
                if user.startswith("Text:"):                            # judge call
                    ent, ans = re.search(r'capital of (\w+)\?" is "(.*)"\.$', user).groups()
                    text = "YES" if f"capital of {ent} is {ans}." in user.split("Claim:")[0] else "NO"
                else:
                    ent = re.search(r"capital of (\w+)\?", user).group(1)
                    hit = re.search(rf"capital\s+of\s+{ent}\s+is\s+(\w+)\.", user.split("\n\n", 1)[-1])
                    text = hit.group(1) if hit else "Atlantis" if invents else "cannot answer"
                    text = f"<response>{text}</response>"
                self.reply({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})
        server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
        threading.Thread(target=server.serve_forever, daemon=True).start()


def exact(pairs):
    out = []
    for doc, claim in pairs:
        ent, ans = re.search(r'capital of (\w+)\?" is "(.*)"\.$', claim).groups()
        out.append(.95 if re.search(rf"capital\s+of\s+{ent}\s+is\s+{re.escape(ans)}\.", doc) else .05)
    return out


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    root = tmp_path_factory.mktemp("p2")
    data = root / "data"
    make_data(data)
    base = data / "retrieval_base"
    src = ocr.find_sources(base / "gt", data / "pdfs")
    if shutil.which("tesseract"):
        ocr.run("tesseract", src, base / "tesseract", workers=2)
    else:
        shutil.copytree(base / "gt", base / "tesseract")
    a, b = Mock(False), Mock(True)
    cfg = {"data_dir": str(data), "out_dir": str(root / "p1"), "seed": 0, "domains": DOMAINS, "n_eval": 21, "n_dev": 9,
           "retriever": "bm25", "embedder_revision": None, "chunk_chars": 1024, "top_k": 2, "conditions": ["gt"],
           "temperature": 0.0, "max_tokens": 128,
           "models": {"faithful": {"url": a.url, "gguf": "m"}, "inventor": {"url": b.url, "gguf": "m"}}}
    subset.run(cfg)
    retrieve.run(cfg)
    for m in cfg["models"]:
        generate.run(cfg, m)
    p1 = {f.relative_to(root / "p1"): f.read_bytes() for f in (root / "p1").rglob("*") if f.is_file()}
    cfg2 = {**cfg, "out_dir": str(root / "p2"), "conditions": ["gt", "tesseract", "ppocr", "paddle_vl"]}
    prepare.copy(root / "p1", root / "p2", cfg2["models"])
    before = a.count
    q = quality.run(cfg2)
    for split in ("dev", "eval"):
        retrieve.run(cfg2, split)
        for m in cfg2["models"]:
            generate.run(cfg2, m, split)
    asked = a.count - before
    c = verify.run(cfg2, exact)
    return {"root": root, "cfg": cfg2, "src": src, "quality": q, "claims": c, "asked": asked, "p1": p1}


def ids(ran, limit):
    """Eval questions whose document number is below the limit, i.e. those with a planted error."""
    return {q["id"] for q in read_json(Path(ran["cfg"]["out_dir"]) / "subset_eval.json") if int(q["id"].split("-")[1]) < limit}


def test_sources_found_despite_renaming(ran):
    assert len(ran["src"]) == 30 and all(s for _, s, _ in ran["src"]) and ocr.check(ran["src"]) == 0


def test_missing_pdf_is_reported(ran, tmp_path):
    src = ocr.find_sources(Path(ran["cfg"]["data_dir"]) / "retrieval_base" / "gt", tmp_path)
    assert ocr.check(src) == 30
    with pytest.raises(SystemExit):
        ocr.run("tesseract", src, tmp_path / "x")


@pytest.mark.skipif(not shutil.which("tesseract"), reason="Tesseract is not installed")
def test_real_tesseract_and_pilot(ran, tmp_path):
    assert ran["quality"].loc["tesseract", "cer_median"] < .05
    ocr.run("tesseract", ran["src"], tmp_path / "pilot", limit=6)
    done = [json.loads(f.read_text(encoding="utf-8")) for f in (tmp_path / "pilot").rglob("*.json")]
    assert sum(map(len, done)) == 6


def test_quality_sees_planted_errors(ran):
    q, n = ran["quality"], 21
    assert q.loc["ppocr", "answer_survival"] == pytest.approx(1 - len(ids(ran, WRONG)) / n)
    assert q.loc["paddle_vl", "answer_survival"] == pytest.approx(1 - len(ids(ran, BLANK)) / n)
    assert q.loc["paddle_vl", "blank_pages"] == 3 * BLANK


def test_phase1_answers_are_reused(ran):
    assert ran["asked"] == 9 * 5 + 21 * 3                               # dev: all 5; eval: only the three OCR engines
    for f, content in ran["p1"].items():
        assert (ran["root"] / "p1" / f).read_bytes() == content         # Phase 1 untouched


def test_repro_check(ran):
    p2 = Path(ran["cfg"]["out_dir"])
    prepare.repro(ran["cfg"], p2, "faithful", n=10)
    with pytest.raises(SystemExit):                                     # the wrong model behind the port is noticed
        bad = {**ran["cfg"], "models": {"faithful": {"url": Mock(False).url}}}
        g = p2 / "gen/eval/faithful/gt.jsonl"
        text = g.read_text(encoding="utf-8")
        g.write_text(text.replace('"answer": "', '"answer": "x'), encoding="utf-8")
        try:
            prepare.repro(bad, p2, "faithful", n=10)
        finally:
            g.write_text(text, encoding="utf-8")


def test_verify_resumes(ran):
    def never(pairs):
        raise AssertionError("nothing should be scored again")
    again = verify.run(ran["cfg"], never)
    assert len(again) == len(ran["claims"]) == 30 * 2 * 5


def test_labels_then_results(ran):
    cfg = ran["cfg"]
    out = Path(cfg["out_dir"])
    early = analyse.run(cfg)                                            # before any human labels
    assert "corrected" not in early and (out / "results_provisional/attribution.csv").exists()
    assert not (out / "results").exists()
    labels.sample(cfg, n_dev=50, n_eval=90, n_second=40)
    with pytest.raises(SystemExit):
        labels.sample(cfg)                                              # never overwrites a sample
    A = pd.read_csv(out / "labels/person_A.csv", encoding="utf-8-sig", keep_default_na=False)
    assert not {"model", "cond", "id", "split"} & set(A.columns)        # blind
    with pytest.raises(SystemExit):
        labels.evaluate(cfg)                                            # unfinished sheets are refused
    for who in "AB":
        f = out / f"labels/person_{who}.csv"
        s = pd.read_csv(f, encoding="utf-8-sig", keep_default_na=False)
        ent = s["question"].str.extract(r"capital of (\w+)\?")[0]
        for col, text in (("supported_by_context", "context"), ("supported_by_clean", "clean_text")):
            s[col] = [int(bool(re.search(rf"capital\s+of\s+{e}\s+is\s+{re.escape(a)}\.", t)))
                      for e, a, t in zip(ent, s["answer"], s[text])]
        s.to_csv(f, index=False, encoding="utf-8-sig")
    before = {w: pd.read_csv(out / f"labels/person_{w}.csv", encoding="utf-8-sig", keep_default_na=False, dtype=str) for w in "AB"}
    labels.extend(cfg, n_ocr=4, n_anyway=0, n_second=2)
    with pytest.raises(SystemExit):
        labels.extend(cfg)                                              # never adds them twice
    key = pd.read_csv(out / "labels/key.csv", keep_default_na=False)
    assert not key.duplicated(["split", "model", "cond", "id"]).any()
    for who in "AB":
        f = out / f"labels/person_{who}.csv"
        s = pd.read_csv(f, encoding="utf-8-sig", keep_default_na=False, dtype=str)
        pd.testing.assert_frame_equal(s.head(len(before[who])), before[who])        # filled-in labels are kept
        added = s.index >= len(before[who])
        assert added.sum() > 0 and (s.loc[added, "supported_by_context"] == "").all()
        s.loc[added, ["supported_by_context", "supported_by_clean"]] = ["1", "0"]
        s.to_csv(f, index=False, encoding="utf-8-sig")
    labels.judge(cfg, "faithful")
    det = labels.evaluate(cfg)
    assert min(det["kappa"].values()) == 1
    assert det["context"]["rates"]["noisy"]["sensitivity"] == 1

    t = analyse.run(cfg)
    a, n = t["attribution"].set_index(["model", "cond"]), 21
    wrong, blank = len(ids(ran, WRONG)) / n, len(ids(ran, BLANK)) / n
    assert wrong > 0 and blank > 0
    for m in cfg["models"]:
        assert a.loc[(m, "gt"), "supported"] == 1
        assert a.loc[(m, "ppocr"), "ocr_propagated"] == pytest.approx(wrong)        # faithful to a wrong text
    assert a.loc[("faithful", "paddle_vl"), "refused"] == pytest.approx(blank)
    assert a.loc[("inventor", "paddle_vl"), "model_hallucination"] == pytest.approx(blank)

    g = t["gate"].set_index(["model", "cond"])
    ge = t["gate_errors"].set_index(["model", "cond"])
    assert ge.loc[("inventor", "paddle_vl"), "ocr_caused_blocked"] == 1             # the gate catches invention...
    assert ge.loc[("faithful", "ppocr"), "ocr_caused_blocked"] == 0                 # ...but not faithful use of a wrong text
    assert (g["correct_answers_lost"] == 0).all()

    e = t["effects"].set_index(["model", "measure", "comparison"])
    row = e.loc[("faithful", "f1", "ppocr minus gt")]
    assert row["difference"] == pytest.approx(-wrong) and row["lo"] <= row["difference"] <= row["hi"]
    r = t["retrieval"].set_index("cond")["recall_at_k"]
    assert r["gt"] == 1 and r["paddle_vl"] == pytest.approx(1 - blank)
    c = t["corrected"].set_index(["model", "cond", "unsupported_by"])
    assert c.loc[("faithful", "ppocr", "clean"), "corrected_rate"] == pytest.approx(wrong)
    assert (out / "results/attribution.png").exists() and (out / "results/risk_coverage.png").exists()


def test_abstention(ran):
    cfg = ran["cfg"]
    abstain.retrieve(cfg, n=21, depth=20)
    qs = read_jsonl(Path(cfg["out_dir"]) / "abstain/questions.jsonl")
    assert not any(r["had_evidence"] for r in qs if r["arm"] == "removed")
    assert len(qs) == 21 * 3 * 2
    for m in cfg["models"]:
        abstain.generate(cfg, m)
        abstain.generate(cfg, m)                                        # resume adds nothing
        assert len(read_jsonl(Path(cfg["out_dir"]) / f"abstain/{m}.jsonl")) == len(qs)
    t = abstain.report(cfg)
    assert (t.loc["faithful", "false_answer_rate"] == 0).all() and (t.loc["inventor", "false_answer_rate"] == 1).all()
    assert (t["false_refusal_rate"] == 0).all()


def test_phase1_report_runs_on_phase2(ran):
    _, s, _ = report.run(ran["cfg"])
    assert set(s["cond"]) == {"none", "gt", "tesseract", "ppocr", "paddle_vl"}


def test_load_doc_alias(ran):
    base = str(Path(ran["cfg"]["data_dir"]) / "retrieval_base")
    assert load_doc(base, "gt", "textbook/textbook_1") == load_doc(base, "gt", "textbook/jiaocai_1") is not None

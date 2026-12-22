"""Tests on a synthetic dataset in OHR-Bench's documented schema, with two mock model servers.

Mock A reads literally: it answers correctly only if the gold answer appears verbatim in the retrieved text.
Mock B tolerates OCR damage: it matches words ignoring vowels and digits (our noise swaps vowels for digits).
So A must lose F1 as noise rises and B must not; if the pipeline mixes up conditions, questions, or models,
these expectations break.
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
import pytest

from ohr import generate, report, retrieve, subset
from ohr.common import evidence_inclusion, extract_answer, f1_em, lcs_len, norm_tokens

# ------------------------------------------------------------------ metric unit tests


def test_normalisation_keeps_numbers_intact():
    assert norm_tokens("$1,234.50") == ["1234.50"]
    assert norm_tokens("842.") == ["842"]
    assert norm_tokens("The 842 loans") == ["842", "loans"]


def test_f1_and_em():
    assert f1_em("842", "842") == (1.0, 1.0)
    f1, em = f1_em("the 842 loans", "842")
    assert em == 0.0 and f1 == pytest.approx(2 * 0.5 * 1 / 1.5)
    assert f1_em("abc", "xyz") == (0.0, 0.0)
    assert f1_em("", "xyz") == (0.0, 0.0)


def test_lcs_and_evidence_inclusion():
    assert lcs_len(list("abcd"), list("xaybzcd")) == 4
    assert lcs_len([], ["a"]) == 0
    assert evidence_inclusion("a b c d", "x a b y c d") == 1.0
    assert evidence_inclusion("a b c d", "a b") == 0.5
    assert evidence_inclusion("", "anything") == 0.0


def test_extract_answer():
    assert extract_answer("<response> 842 </response>") == ("842", True)
    assert extract_answer("junk <response>a</response> more <response>b</response>") == ("b", True)
    assert extract_answer("<response>cut off") == ("cut off", True)
    assert extract_answer("plain") == ("plain", False)


# ------------------------------------------------------------------ synthetic dataset

SYL = ["ka", "ro", "mi", "tu", "ven", "sol", "dra", "pen", "lo", "qua", "zi", "bre", "fa", "gu"]
FILLER = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore "
          "et dolore magna aliqua enim minim veniam quis nostrud exercitation ullamco laboris nisi").split()
N_DOCS = 10
MILD, SEVERE = 3, 8          # docs with index % 10 < threshold get a damaged answer word


def damage(word):
    return word.translate(str.maketrans("aeiou", "12345"))


def skeleton(s):
    return re.sub(r"[aeiou0-9]", "", s.lower())


def make_dataset(root):
    rng = random.Random(1)
    used = set()

    def name():
        while True:
            w = "".join(rng.choice(SYL) for _ in range(3)).capitalize()
            if w not in used:
                used.add(w)
                return w

    docs, qas = {}, []
    for domain in ["law", "textbook", "newspaper"]:
        for i in range(N_DOCS):
            ent, cap = name(), name()
            fact = f"The capital of {ent} is {cap}."
            filler = " ".join(rng.choice(FILLER) for _ in range(180))
            docs[(domain, i)] = {"ent": ent, "cap": cap, "fact": fact, "filler": filler}
            qas.append({"doc_name": f"{domain}/doc{i}", "ID": f"{domain}-{i}",
                        "questions": f"What is the capital of {ent}?", "answers": cap, "doc_type": domain,
                        "answer_form": "String", "evidence_source": "text" if i % 2 else "table",
                        "evidence_context": fact, "evidence_page_no": 0})
    # records that must be filtered out
    qas.append({**qas[0], "ID": "cjk", "questions": "首都是什么？"})
    qas.append({**qas[0], "ID": "empty", "questions": "What is the capital of Nowhere?", "answers": "  "})

    (root / "qas_v2.json").write_text(json.dumps(qas), encoding="utf-8")

    def page_text(doc, cond, i):
        cap = doc["cap"]
        if cond.startswith("semantic_noise_mild") and i % 10 < MILD:
            cap = damage(cap)
        if cond.startswith("semantic_noise_severe") and i % 10 < SEVERE:
            cap = damage(cap)
        fact = f"The capital of {doc['ent']} is {cap}."
        if cond.startswith("formatting_noise"):
            fact = f"**{fact}**\n"
        return f"Report on {doc['ent']}. {fact} {doc['filler']}"

    for cond in ["gt", "formatting_noise_mild", "semantic_noise_mild", "semantic_noise_severe"]:
        for (domain, i), doc in docs.items():
            d = root / "retrieval_base" / cond / domain
            d.mkdir(parents=True, exist_ok=True)
            pages = [{"page_idx": 0, "text": page_text(doc, cond, i)}, {"page_idx": 1, "text": doc["filler"]}]
            (d / f"doc{i}.json").write_text(json.dumps(pages), encoding="utf-8")


class MockServer:
    def __init__(self, qa_answers, tolerant):
        self.count = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send({"data": [{"id": "mock-tolerant" if tolerant else "mock-literal"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.count += 1
                user = body["messages"][-1]["content"]
                if "Retrieved Documents:" not in user:
                    reply = "Paris"                                   # no retrieval: a confident wrong guess
                else:
                    question = re.search(r"Question: (.*)\n", user).group(1)
                    gold = qa_answers[question]
                    docs = user.split("Retrieved Documents:", 1)[1]
                    if tolerant:
                        hit = any(skeleton(w) == skeleton(gold) for w in re.findall(r"\w+", docs))
                    else:
                        hit = gold in docs
                    reply = gold if hit else "not answerable"
                self._send({"choices": [{"message": {"content": f"<response>{reply}</response>"},
                                         "finish_reason": "stop"}], "usage": {"completion_tokens": 5}})

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1/chat/completions"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    root = tmp_path_factory.mktemp("mock")
    (root / "data").mkdir()
    make_dataset(root / "data")
    qa =json.loads((root / "data" / "qas_v2.json").read_text(encoding="utf-8"))
    answers = {q["questions"]: q["answers"] for q in qa}
    a, b = MockServer(answers, tolerant=False), MockServer(answers, tolerant=True)
    cfg = {
        "data_dir": str(root / "data"), "out_dir": str(root / "runs"), "seed": 0,
        "domains": ["law", "textbook"], "n_eval": 16, "n_dev": 4,
        "retriever": "bm25", "embedder_revision": None, "chunk_chars": 400, "top_k": 2,
        "conditions": ["gt", "formatting_noise_mild", "semantic_noise_mild", "semantic_noise_severe"],
        "temperature": 0.0, "max_tokens": 128,
        "models": {"literal": {"url": a.url, "gguf": "mock"}, "tolerant": {"url": b.url, "gguf": "mock"}},
    }
    meta = subset.run(cfg)
    retrieve.run(cfg)
    generate.run(cfg, "literal")
    generate.run(cfg, "tolerant")
    calls_after_first_run = (a.count, b.count)
    generate.run(cfg, "literal")                    # resume: must send nothing new
    df, summary, eff = report.run(cfg)
    return {"cfg": cfg, "meta": meta, "df": df, "summary": summary, "eff": eff, "servers": (a, b),
            "calls_after_first_run": calls_after_first_run}


# ------------------------------------------------------------------ pipeline tests

def eval_questions(ran):
    return json.loads((Path(ran["cfg"]["out_dir"]) / "subset_eval.json").read_text())


def test_subset_filters_and_balance(ran):
    m = ran["meta"]
    assert m["dropped"] == {"cjk": 1, "empty_answer": 1}
    assert m["n_eval"] == 16
    qs = eval_questions(ran)
    assert {q["domain"] for q in qs} == {"law", "textbook"}            # 'newspaper' excluded by config
    assert sum(q["domain"] == "law" for q in qs) == 8
    assert not {q["id"] for q in qs} & {"cjk", "empty"}
    dev = json.loads((Path(ran["cfg"]["out_dir"]) / "subset_dev.json").read_text())
    assert not {q["id"] for q in qs} & {q["id"] for q in dev}           # dev and eval are disjoint


def test_subset_is_frozen(ran):
    with pytest.raises(SystemExit):
        subset.run(ran["cfg"])


def test_unknown_domain_fails_loudly(ran, tmp_path):
    cfg = {**ran["cfg"], "domains": ["law", "nonexistent"], "out_dir": str(tmp_path / "x")}
    with pytest.raises(SystemExit):
        subset.run(cfg)


def test_resume_sends_nothing_new(ran):
    a, _ = ran["servers"]
    assert a.count == ran["calls_after_first_run"][0]
    n = len(eval_questions(ran))
    assert a.count == n * 5                                             # none + 4 conditions


def expected_literal_f1(ran, cond):
    qs = eval_questions(ran)
    limit = {"semantic_noise_mild": 3, "semantic_noise_severe": 8}.get(cond, 0)
    ok = [int(q["doc_name"].split("doc")[1]) % 10 >= limit for q in qs]
    return sum(ok) / len(qs)


def test_literal_reader_loses_exactly_the_damaged_questions(ran):
    s = ran["summary"].set_index(["model", "cond"])
    for cond in ran["cfg"]["conditions"]:
        assert s.loc[("literal", cond), "f1"] == pytest.approx(expected_literal_f1(ran, cond))
    assert expected_literal_f1(ran, "semantic_noise_severe") < expected_literal_f1(ran, "gt") == 1.0


def test_tolerant_reader_is_unaffected(ran):
    s = ran["summary"].set_index(["model", "cond"])
    assert all(s.loc[("tolerant", c), "f1"] == 1.0 for c in ran["cfg"]["conditions"])


def test_no_retrieval_is_confidently_wrong(ran):
    s = ran["summary"].set_index(["model", "cond"])
    assert s.loc[("literal", "none"), "f1"] == 0.0
    assert s.loc[("literal", "none"), "confident_miss_rate"] == 1.0     # answered "Paris", did not abstain
    assert s.loc[("literal", "semantic_noise_severe"), "abstain_rate"] > 0
    assert s.loc[("literal", "gt"), "confident_miss_rate"] == 0.0


def test_retrieval_metric_tracks_damage(ran):
    s = ran["summary"].set_index(["model", "cond"])
    assert s.loc[("literal", "gt"), "evidence_lcs"] == pytest.approx(1.0)
    assert s.loc[("literal", "semantic_noise_severe"), "evidence_lcs"] < s.loc[("literal", "semantic_noise_mild"), "evidence_lcs"] < 1.0


def test_effects_and_confidence_intervals(ran):
    eff = ran["eff"].set_index(["kind", "model", "cond"])
    row = eff.loc[("relative_drop_vs_gt", "literal", "semantic_noise_severe")]
    assert row["estimate"] == pytest.approx(1 - expected_literal_f1(ran, "semantic_noise_severe"))
    assert row["lo"] <= row["estimate"] <= row["hi"]
    assert eff.loc[("relative_drop_vs_gt", "tolerant", "semantic_noise_severe"), "estimate"] == 0.0
    diff = eff.loc[("relative_drop_difference", "literal minus tolerant", "semantic_noise_severe")]
    assert diff["estimate"] == pytest.approx(1 - expected_literal_f1(ran, "semantic_noise_severe"))
    assert diff["lo"] > 0                                               # clearly different from zero
    assert eff.loc[("f1_gain_gt_over_none", "literal", "gt"), "estimate"] == 1.0


def test_meta_records_the_setup(ran):
    meta = json.loads((Path(ran["cfg"]["out_dir"]) / "meta" / "literal_eval.json").read_text())
    assert meta["server_reports"]["data"][0]["id"] == "mock-literal"
    assert meta["settings"]["top_k"] == 2 and meta["settings"]["chunk_chars"] == 400
    assert meta["subset_meta"]["eval_ids_sha256"]


def test_incomplete_model_is_compared_like_with_like(ran, tmp_path):
    """A question a model never answered under some condition is dropped for that model, not silently averaged."""
    cfg = {**ran["cfg"], "out_dir": str(tmp_path / "copy")}
    shutil.copytree(ran["cfg"]["out_dir"], cfg["out_dir"])
    path = Path(cfg["out_dir"]) / "gen" / "eval" / "literal" / "semantic_noise_severe.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")                       # lose one answer
    df, _ = report.collect(cfg, "eval")
    n = len(eval_questions(ran))
    counts = df.groupby("model")["id"].nunique()
    assert counts["literal"] == n - 1 and counts["tolerant"] == n
    assert (df[df.model == "literal"].groupby("cond").size() == n - 1).all()


# ------------------------------------------------------------------ dense path, with a stub encoder

class StubEncoder:
    """Stands in for BGE-M3: a collision-free bag-of-words embedding with the same encode() interface."""

    def __init__(self):
        self.vocab = {}

    def encode(self, texts, **kw):
        out = np.zeros((len(texts), 4096), np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, self.vocab.setdefault(w, len(self.vocab))] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_dense_search_finds_the_fact_chunk(ran):
    cfg = {**ran["cfg"], "retriever": "bge-m3"}
    chunks = retrieve.load_chunks(cfg, "gt", "law")
    qs = eval_questions(ran)
    law = [q for q in qs if q["domain"] == "law"]
    hits = retrieve.search(chunks, [q["question"] for q in law], cfg, StubEncoder())
    for q, hit in zip(law, hits):
        top_text = " ".join(chunks[j]["text"] for j, _ in hit)
        assert q["answer"] in top_text
        assert len(hit) == cfg["top_k"]

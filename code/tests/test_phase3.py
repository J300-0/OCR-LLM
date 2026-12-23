"""Phase 3 tests on a small dataset with planted damage.

Documents 0-3 of each domain are garbled by the first engine; the second engine reads everything correctly. So the
reliability score must find those pages, re-reading them must bring the answers back, and the risk score must flag
answers that came from garbled pages. Documents 8 and 9 name a wrong capital in BOTH engines, in clean-looking text:
nothing can repair those. Test documents are even-numbered, training documents odd-numbered.
"""
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ohr import generate, retrieve
from ohr.common import read_json, read_jsonl, write_json
from phase2 import quality, verify
from phase3 import analyse, answers, reliability
from phase3 import retrieve as retrieve3
from test_phase2 import Mock, exact, words

DOMAINS, N, BAD, LOST = ["law", "administration", "textbook"], 24, 8, 2


def garble(rng, text):
    """Misread some letters as digits or signs, the way poor OCR does. The question's subject stays readable."""
    return " ".join(w if rng.random() < .3 else "".join(rng.choice("1|l~0#5") if rng.random() < .4 else c for c in w)
                    for w in text.split(" "))


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    root = tmp_path_factory.mktemp("p3")
    rng, used, qas = random.Random(5), set(), []
    data, stock = root / "data", "alpha beta gamma delta river stone paper window garden".split()
    for d in DOMAINS:
        for i in range(N):
            ent, cap, wrong = words(rng, used), words(rng, used), words(rng, used)
            fact, fill = f"The capital of {ent} is {cap}.", " ".join(rng.choice(stock) for _ in range(80))
            good = [f"{fact}\n{fill}", f"{fill} end"]
            first = [f"The capital of {ent} is {wrong}.\n" + garble(rng, fill), good[1]] if i < BAD else good
            lost = [good[0].replace(cap, wrong), good[1]]
            if BAD <= i < BAD + LOST:
                first = lost
            for cond, ps in {"gt": good, "tesseract": first, "ppocr": [garble(rng, p) for p in good],
                             "paddle_vl": lost if BAD <= i < BAD + LOST else good}.items():
                f = data / "retrieval_base" / cond / d / f"doc_{i}.json"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps([{"page_idx": k, "text": t} for k, t in enumerate(ps)]), encoding="utf-8")
            qas.append({"doc_name": f"{d}/doc_{i}", "ID": f"{d}-{i}", "questions": f"What is the capital of {ent}?",
                        "answers": cap, "answer_form": "String", "evidence_source": "text", "evidence_context": fact,
                        "evidence_page_no": 0})
    write_json(data / "qas_v2.json", qas)
    rows = [{"id": q["ID"], "doc_name": q["doc_name"], "domain": q["doc_name"].split("/")[0], "question": q["questions"],
             "answer": q["answers"], "evidence_source": "text", "evidence_context": q["evidence_context"],
             "evidence_page_no": 0, "answer_form": "String"} for q in qas]
    test = [r for r in rows if int(r["id"].split("-")[1]) % 2 == 0]
    a, b = Mock(False), Mock(True)
    cfg2 = {"data_dir": str(data), "out_dir": str(root / "p2"), "seed": 0, "domains": DOMAINS, "retriever": "bm25",
            "embedder_revision": None, "chunk_chars": 1024, "top_k": 2, "temperature": 0.0, "max_tokens": 128,
            "conditions": ["gt", "tesseract", "ppocr", "paddle_vl"],
            "models": {"faithful": {"url": a.url, "gguf": "m"}, "inventor": {"url": b.url, "gguf": "m"}}}
    for s, qs in (("eval", test), ("dev", test[:3])):
        write_json(root / "p2" / f"subset_{s}.json", qs)
        retrieve.run(cfg2, s)
    write_json(root / "p2/subset_meta.json", {"eval_ids_sha256": "x"})
    for s in ("dev", "eval"):
        for m in cfg2["models"]:
            generate.run(cfg2, m, s)
    quality.run(cfg2)
    verify.run(cfg2, exact)
    write_json(root / "p2/detector.json", {"clean": {"column": "p_clean", "threshold": .5}})
    before = {f: f.read_bytes() for f in (root / "p2").rglob("*") if f.is_file()}

    cfg = {**cfg2, "out_dir": str(root / "p3"), "phase2_dir": str(root / "p2"), "conditions": ["adaptive", "random"],
           "first_engine": "tesseract", "second_engines": ["ppocr", "paddle_vl"], "budget": .2, "bad_below": .8,
           "n_train": 36, "target_coverage": .8}
    info, table = reliability.run(cfg)
    got = retrieve3.run(cfg)
    for m in cfg["models"]:
        answers.generate(cfg, m)
    claims = answers.verify(cfg, exact)
    return {"cfg": cfg, "info": info, "sweep": table.set_index("budget"), "retrieval": got, "claims": claims,
            "tables": analyse.run(cfg), "before": before, "root": root}


def test_phase2_is_untouched(ran):
    after = {f: f.read_bytes() for f in (ran["root"] / "p2").rglob("*") if f.is_file()}
    assert after == ran["before"]


def test_training_and_test_documents_never_overlap(ran):
    out = Path(ran["cfg"]["out_dir"])
    train, test = ({q["doc_name"] for q in read_json(out / f"subset_{s}.json")} for s in ("train", "eval"))
    assert train and test and not train & test
    pages = pd.read_csv(out / "pages.csv")
    assert set(pages.loc[pages["test_document"], "doc"]) == test
    info = ran["info"]                                      # the reliability score has not seen a test document either
    assert info["trained_on"]["documents"] == info["tested_on"]["documents"] == N * 3 / 2
    assert info["trained_on"]["pages"] == N * 3 / 2 * 2


def test_bad_pages_are_found_and_the_better_engine_is_chosen(ran):
    assert ran["info"]["auroc"] == 1 and ran["info"]["bad_test_pages_reread"] == 1
    assert ran["info"]["second_engine"] == "paddle_vl"
    half = 2 * N * 3 / 2                                    # pages in the test documents, and in the training documents
    assert ran["info"]["pages_reread"] == 2 * round(.2 * half)
    assert ran["info"]["test_pages_reread"] == pytest.approx(round(.2 * half) / half)
    pages = pd.read_csv(Path(ran["cfg"]["out_dir"]) / "pages.csv")
    assert (pages.groupby("test_document")[["reread", "reread_random"]].sum() == round(.2 * half)).all(axis=None)


def test_knowledge_bases_mix_the_engines_exactly(ran):
    base = Path(ran["cfg"]["data_dir"]) / "retrieval_base"
    pages = pd.read_csv(Path(ran["cfg"]["out_dir"]) / "pages.csv")
    for name, col in (("adaptive", "reread"), ("random", "reread_random")):
        n = 0
        for r in pages.itertuples():
            row = read_json(base / name / f"{r.doc}.json")[r.page]
            src = "paddle_vl" if getattr(r, col) else "tesseract"
            assert row["text"] == read_json(base / src / f"{r.doc}.json")[r.page]["text"]
            n += row["reread"]
        assert n == ran["info"]["pages_reread"]


def test_sweep_ends_at_the_two_engines(ran):
    s, before, after = ran["sweep"], pytest.approx(1 - (BAD + LOST) / N), pytest.approx(1 - LOST / N)
    assert s.loc[0, "adaptive"] == before and s.loc[0, "random"] == before
    assert s.loc[1, "adaptive"] == after and s.loc[1, "random"] == after
    assert s.loc[.2, "adaptive"] == after and s.loc[.2, "best_possible"] == after
    assert s.loc[.2, "random"] < s.loc[.2, "adaptive"]


def test_knowledge_bases_are_frozen(ran):
    with pytest.raises(SystemExit):
        reliability.run(ran["cfg"])


def test_out_of_fold_scores_for_training_pages():
    """A training page must not be scored by a model that has seen its document."""
    pages = {(f"law/{i}", p): "river stone paper window" if (i + p) % 2 else "r1v~ s|0ne p#p5r w1nd0~" for i in range(20) for p in (0, 1)}
    m = reliability.Reliability(pages, {k: "~" in t for k, t in pages.items()}, {k[0] for k in pages})
    assert len({id(x) for x in m.fold.values()}) == 5 and all(x is not m.model for x in m.fold.values())


def test_ranking_uses_reliability():
    c = [{"score": .80, "p_bad": .9}, {"score": .79, "p_bad": .1}, {"score": .5, "p_bad": 0}]
    assert retrieve3.rank(c, 0, 2) == c[:2] and retrieve3.rank(c, .1, 2) == [c[1], c[0]]


def test_plain_adaptive_ranking_matches_phase1(ran):
    cfg = {**ran["cfg"], "out_dir": str(ran["root"] / "check")}
    write_json(Path(cfg["out_dir"]) / "subset_eval.json", read_json(Path(ran["cfg"]["out_dir"]) / "subset_eval.json"))
    retrieve.run(cfg, "eval", ["adaptive"])
    a, b = (read_jsonl(Path(c["out_dir"]) / "retrieved/eval/adaptive.jsonl") for c in (cfg, ran["cfg"]))
    key = lambda rows: [[(c["doc"], c["page"], c["text"], round(c["score"], 6)) for c in r["chunks"]] for r in rows]
    assert key(a) == key(b)


def test_rereading_repairs_the_answers(ran):
    s = ran["tables"]["systems"].set_index(["model", "system", "policy"])
    for m in ran["cfg"]["models"]:
        assert s.loc[(m, "tesseract", "answer everything"), "wrong"] == pytest.approx((BAD + LOST) / N)
        assert s.loc[(m, "adaptive", "answer everything"), "wrong"] == pytest.approx(LOST / N)
        assert s.loc[(m, "random", "answer everything"), "wrong"] > LOST / N
    e = ran["tables"]["effects"].set_index(["model", "comparison"])
    row = e.loc[("faithful", "adaptive minus tesseract")]
    assert row["f1_difference"] == pytest.approx(BAD / N) and row["lo"] > 0


def frame(n=400, seed=0):
    """Answers whose risk depends on page quality only, which the Phase 2 gate cannot see."""
    rng = np.random.default_rng(seed)
    rows = []
    for split in ("train", "eval"):
        for i in range(n):
            bad = rng.random()
            rows.append({"split": split, "model": "m", "cond": "adaptive", "id": f"{split}{i}", "doc": f"{split}{i // 2}",
                         "refused": i % 50 == 0, "wrong": rng.random() < bad, "unsupported": rng.random() < bad,
                         "p_context": rng.random(), "s_context": 1.0, "top_score": .7, "score_gap": .1, "worst_page": bad,
                         "answer_words": 1.0, "f1": 0.0})
    return pd.DataFrame(rows)


def test_risk_score_learns_and_declines():
    df, info = analyse.add_scores(frame(), {"models": {"m": {}}, "target_coverage": .8})
    assert set(df["id"].str[:4]) == {"eval"} and info["trained_on"] == 392
    r = analyse.risk_table(df, "adaptive", np.random.default_rng(0)).iloc[0]
    assert r["auroc_risk_score"] > .7 and abs(r["auroc_phase2_gate"] - .5) < .1 and r["lo"] > 0
    s = analyse.system_table(df).set_index("policy")
    assert s.loc["answer everything", "answered"] == .98 and .7 < s.loc["risk score", "answered"] < .85
    assert s.loc["risk score", "wrong_among_answered"] < s.loc["Phase 2 gate", "wrong_among_answered"]


def test_headline_formula():
    df = pd.DataFrame([{"model": "m", "cond": c, "id": i, "doc": i, "wrong": i < w, "unsupported": i < w, "keep_all": True,
                        "keep_risk": i >= 2} for c, w in (("tesseract", 5), ("adaptive", 4)) for i in range(10)])
    r = analyse.headline(df, "tesseract", "adaptive", np.random.default_rng(0)).iloc[0]
    assert r["baseline_Hb"] == .5 and r["framework_Hp"] == .2 and r["reduction_percent"] == pytest.approx(60)
    assert r["reduction_if_declining_at_random"] == pytest.approx(20)          # answers 80% of the questions
    assert r["correct_baseline"] == .5 and r["correct_framework"] == .6
    assert r["reduction_without_rereading"] == pytest.approx(40) and r["correct_without_rereading"] == .5
    t = analyse.rereading_table(df, "tesseract", "tesseract", "adaptive", np.random.default_rng(0)).set_index("measure").iloc[:2]
    assert t.loc["correct", "difference"] == pytest.approx(.1) and t.loc["wrong", "difference"] == pytest.approx(-.1)


def test_results_are_marked_provisional_without_hand_labels(ran, capsys):
    out, f = Path(ran["cfg"]["out_dir"]), Path(ran["cfg"]["phase2_dir"]) / "detector.json"
    final, saved = (out / "results/headline.csv").read_bytes(), f.read_bytes()
    f.unlink()
    try:
        t = analyse.run(ran["cfg"])
    finally:
        f.write_bytes(saved)
    assert "PROVISIONAL" in capsys.readouterr().out and (out / "results_provisional/headline.csv").exists()
    assert (out / "results/headline.csv").read_bytes() == final         # final results are never overwritten
    a, b = (x["headline"].query("measure == 'wrong'").reset_index(drop=True) for x in (t, ran["tables"]))
    pd.testing.assert_frame_equal(a, b)


def test_figures_exist(ran):
    out = Path(ran["cfg"]["out_dir"]) / "results"
    assert (out / "sweep.png").exists() and (out / "risk_coverage.png").exists()

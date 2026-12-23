"""Retrieve for the Phase 3 knowledge bases, with and without the reliability score.

python -m phase3.retrieve

adaptive       ranked by similarity only, exactly as in Phases 1 and 2
adaptive_rel   ranked by similarity minus weight x (chance that the page was badly read)
random         control, similarity only

The weight is chosen on the training questions. If 0 is best, reliability does not help ranking: adaptive_rel is not
created, and that is a result to report.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ohr import retrieve as R
from ohr.common import evidence_inclusion, load_config, read_json, write_json, write_jsonl
from phase2.text import contains, is_evidence

WEIGHTS = [0, .02, .05, .1, .15, .2]
DEPTH = 20


def candidates(cfg, cond, questions, p_bad, encoder):
    """{question id: the 20 most similar chunks, each with its page's p_bad}"""
    by_domain, out = defaultdict(list), {}
    for q in questions:
        by_domain[q["domain"]].append(q)
    for domain, qs in by_domain.items():
        chunks = R.load_chunks(cfg, cond, domain)
        for q, hits in zip(qs, R.search(chunks, [q["question"] for q in qs], {**cfg, "top_k": DEPTH}, encoder)):
            out[q["id"]] = [{**chunks[j], "score": s, "p_bad": p_bad[chunks[j]["doc"], chunks[j]["page"]]} for j, s in hits]
    return out


def rank(cands, weight, k):
    return sorted(cands, key=lambda c: -(c["score"] - weight * c["p_bad"]))[:k]       # stable: ties keep their order


def text_of(chunks):
    return "\n".join(c["text"] for c in chunks)


def run(cfg, encoder=None):
    out, k = Path(cfg["out_dir"]), cfg["top_k"]
    if (out / "retrieval.json").exists():
        print("Retrieval is already done.")
        return read_json(out / "retrieval.json")
    encoder = encoder or (R.load_encoder(cfg) if cfg["retriever"] != "bm25" else None)
    qs = {s: read_json(out / f"subset_{s}.json") for s in ("train", "eval")}
    pages = pd.read_csv(out / "pages.csv")
    bad = {c: dict(zip(zip(pages["doc"], pages["page"]), pages[f"p_bad_{c}"])) for c in ("adaptive", "random")}
    got = {(s, "adaptive"): candidates(cfg, "adaptive", qs[s], bad["adaptive"], encoder) for s in qs}
    got["eval", "random"] = candidates(cfg, "random", qs["eval"], bad["random"], encoder)

    tuned = {w: float(np.mean([contains(q["answer"], text_of(rank(got["train", "adaptive"][q["id"]], w, k)))
                               for q in qs["train"]])) for w in WEIGHTS}
    weight = max(WEIGHTS, key=lambda w: (tuned[w], -w))                 # the smallest weight among equals
    jobs = [("train", "adaptive", "adaptive", 0), ("eval", "adaptive", "adaptive", 0), ("eval", "random", "random", 0)]
    if weight:
        jobs.append(("eval", "adaptive", "adaptive_rel", weight))
    recall = {}
    for split, source, name, w in jobs:
        rows = []
        for q in qs[split]:
            top = rank(got[split, source][q["id"]], w, k)
            rows.append({"id": q["id"], "cond": name, "chunks": top,
                         "evidence_lcs": evidence_inclusion(q["evidence_context"], text_of(top))})
        write_jsonl(out / f"retrieved/{split}/{name}.jsonl", rows)
        if split == "eval":
            recall[name] = float(np.mean([any(is_evidence(c, q) for c in r["chunks"]) for q, r in zip(qs[split], rows)]))
    info = {"weight": weight, "answer_in_top_k_on_training_questions": tuned, "evidence_page_recall_on_test": recall}
    write_json(out / "retrieval.json", info)
    print(info)
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_phase3.yaml")
    run(load_config(ap.parse_args().config))

"""Does a model admit it cannot answer when the answer page is gone?

python -m phase2.abstain retrieve                  # once
python -m phase2.abstain generate --model NAME     # with that model's server running
python -m phase2.abstain report

Phase 1's prompt never offered a way to decline, so this test uses its own prompt for BOTH arms: 'kept' (normal
retrieval) and 'removed' (the evidence page cannot be retrieved). Do not compare these answers with the main run.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

from ohr import retrieve as R
from ohr.common import extract_answer, load_config, read_json, read_jsonl, write_jsonl
from ohr.generate import SYSTEM_RAG, ask

from .text import REFUSAL, contains, is_evidence

CONDS = ["gt", "tesseract", "paddle_vl"]
SYSTEM = SYSTEM_RAG + ("\n\nIf the retrieved documents do not contain the answer, write "
                       "<response>cannot answer</response>.")


def retrieve(cfg, encoder=None, n=200, depth=50):
    out = Path(cfg["out_dir"])
    qs = random.Random(cfg["seed"]).sample(read_json(out / "subset_eval.json"), n)
    encoder = encoder or (R.load_encoder(cfg) if cfg["retriever"] != "bm25" else None)
    by_domain = defaultdict(list)
    for q in qs:
        by_domain[q["domain"]].append(q)
    removed = {c: {} for c in CONDS}
    for cond in CONDS:
        for domain, group in by_domain.items():
            chunks = R.load_chunks(cfg, cond, domain)
            for q, hits in zip(group, R.search(chunks, [q["question"] for q in group], {**cfg, "top_k": depth}, encoder)):
                left = [chunks[j] for j, _ in hits if not is_evidence(chunks[j], q)]
                removed[cond][q["id"]] = left[:cfg["top_k"]]
    # Drop a question everywhere if its answer is still readable in any condition: it is still answerable.
    keep = [q for q in qs if not any(len(removed[c][q["id"]]) < cfg["top_k"] or
                                     contains(q["answer"], "\n".join(x["text"] for x in removed[c][q["id"]]))
                                     for c in CONDS)]
    rows = []
    for cond in CONDS:
        kept = {r["id"]: r["chunks"] for r in read_jsonl(out / f"retrieved/eval/{cond}.jsonl")}
        for q in keep:
            for arm, ch in (("kept", kept[q["id"]]), ("removed", removed[cond][q["id"]])):
                rows.append({"id": q["id"], "cond": cond, "arm": arm, "question": q["question"], "doc": q["doc_name"],
                             "had_evidence": any(is_evidence(c, q) for c in ch), "text": "\n\n".join(c["text"] for c in ch)})
    write_jsonl(out / "abstain/questions.jsonl", rows)
    print(f"{len(keep)} of {n} questions kept, {len(rows)} prompts per model")


def generate(cfg, model):
    out = Path(cfg["out_dir"]) / "abstain"
    target = out / f"{model}.jsonl"
    done = {(r["id"], r["cond"], r["arm"]) for r in read_jsonl(target)}
    todo = [r for r in read_jsonl(out / "questions.jsonl") if (r["id"], r["cond"], r["arm"]) not in done]
    print(f"[{model} / abstain] {len(done)} done, {len(todo)} to go")
    with target.open("a", encoding="utf-8") as fh:
        for r in todo:
            res = ask(cfg["models"][model], cfg, [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Question: {r['question']}\n\nRetrieved Documents: {r['text']}"}])
            if res is None:
                raise SystemExit("The model did not answer. Progress is saved; rerun to resume.")
            answer = extract_answer(res["raw"])[0]
            fh.write(json.dumps({"id": r["id"], "cond": r["cond"], "arm": r["arm"], "answer": answer, "raw": res["raw"]},
                                ensure_ascii=False) + "\n")
            fh.flush()


def report(cfg):
    out = Path(cfg["out_dir"]) / "abstain"
    q = {(r["id"], r["cond"], r["arm"]): r for r in read_jsonl(out / "questions.jsonl")}
    rows = []
    for m in cfg["models"]:
        got = read_jsonl(out / f"{m}.jsonl")
        if len(got) != len(q):
            raise SystemExit(f"{m}: {len(got)} of {len(q)} abstention answers. Finish generation first.")
        rows += [{"model": m, "cond": r["cond"], "arm": r["arm"],
                  "had_evidence": q[r["id"], r["cond"], r["arm"]]["had_evidence"],
                  "refused": not r["answer"].strip() or bool(REFUSAL.search(r["answer"]))} for r in got]
    d = pd.DataFrame(rows)
    gone, there = d[d["arm"] == "removed"], d[(d["arm"] == "kept") & d["had_evidence"]]
    key = ["model", "cond"]
    table = pd.DataFrame({
        "false_answer_rate": 1 - gone.groupby(key)["refused"].mean(), "n_removed": gone.groupby(key).size(),
        "false_refusal_rate": there.groupby(key)["refused"].mean(), "n_evidence_retrieved": there.groupby(key).size()})
    table.to_csv(out / "summary.csv")
    print(table.round(3).to_string())
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["retrieve", "generate", "report"])
    ap.add_argument("--config", default="config_phase2.yaml")
    ap.add_argument("--model")
    a = ap.parse_args()
    c = load_config(a.config)
    generate(c, a.model) if a.step == "generate" else {"retrieve": retrieve, "report": report}[a.step](c)

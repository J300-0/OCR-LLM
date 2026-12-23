"""Generate the Phase 3 answers, then score them with the Phase 2 detector.

python -m phase3.answers generate --model NAME     # with that model's server running
python -m phase3.answers verify                    # needs a GPU; writes runs/phase3/claims.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from ohr import generate as G
from ohr.common import f1_em, load_config, read_json, read_jsonl
from phase2.text import REFUSAL
from phase2.verify import MiniCheck, clean_text, score


def jobs(cfg):
    """[(split, system)]: the training questions are answered with the adaptive system only."""
    return [("train", "adaptive")] + [("eval", f.stem) for f in sorted((Path(cfg["out_dir"]) / "retrieved/eval").glob("*.jsonl"))]


def generate(cfg, model):
    for split, cond in jobs(cfg):
        G.run(cfg, model, split, [cond])


def verify(cfg, checker=None):
    out, base = Path(cfg["out_dir"]), str(Path(cfg["data_dir"]) / "retrieval_base")
    rows = []
    for split, cond in jobs(cfg):
        qs = read_json(out / f"subset_{split}.json")
        got = {r["id"]: r["chunks"] for r in read_jsonl(out / f"retrieved/{split}/{cond}.jsonl")}
        for model in cfg["models"]:
            gen = {r["id"]: r["answer"] for r in read_jsonl(out / f"gen/{split}/{model}/{cond}.jsonl")}
            if len(gen) != len(qs):
                raise SystemExit(f"{split}/{model}/{cond}: {len(gen)} of {len(qs)} answers. Finish generation first.")
            for q in qs:
                a, chunks = gen[q["id"]], got[q["id"]]
                rows.append({"split": split, "model": model, "cond": cond, "id": q["id"], "doc": q["doc_name"],
                             "question": q["question"], "answer": a, "f1": f1_em(a, q["answer"])[0],
                             "refused": not a.strip() or bool(REFUSAL.search(a)),
                             "context": "\n\n".join(c["text"] for c in chunks), "clean": clean_text(q, chunks, base)})
    df = score(pd.DataFrame(rows), checker or MiniCheck()).drop(columns=["context", "clean"])
    df.to_csv(out / "claims.csv", index=False)
    print(f"{len(df)} answers in {out / 'claims.csv'}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["generate", "verify"])
    ap.add_argument("--config", default="config_phase3.yaml")
    ap.add_argument("--model")
    a = ap.parse_args()
    c = load_config(a.config)
    generate(c, a.model) if a.step == "generate" else verify(c)

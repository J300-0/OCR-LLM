"""Set up runs/phase2 from Phase 1, and check that the models still answer as they did.

python -m phase2.prepare                          # copy the frozen questions and the Phase 1 'none' and 'gt' answers
python -m phase2.prepare --repro qwen2-7b         # with that model's server running: re-ask 20 Phase 1 questions
"""
import argparse
import shutil
import sys
from pathlib import Path

from ohr.common import extract_answer, load_config, read_json, read_jsonl
from ohr.generate import ask, build_messages


def copy(p1, p2, models):
    files = ["subset_eval.json", "subset_dev.json", "subset_meta.json", "retrieved/eval/gt.jsonl"]
    files += [f"gen/eval/{m}/{c}.jsonl" for m in models for c in ("none", "gt")]
    for f in files:
        if not (p2 / f).exists():
            (p2 / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p1 / f, p2 / f)
    n = len(read_json(p2 / "subset_eval.json"))
    for f in files[3:]:
        rows = read_jsonl(p2 / f)
        if len(rows) != n or len({r["id"] for r in rows}) != n:
            sys.exit(f"{f}: expected {n} unique rows, found {len(rows)}")
    print(f"{p2} is ready: {n} eval questions, {len(models)} models")


def repro(cfg, p2, model, n=20):
    qs = read_json(p2 / "subset_eval.json")[:n]
    chunks = {r["id"]: r["chunks"] for r in read_jsonl(p2 / "retrieved/eval/gt.jsonl")}
    old = {r["id"]: r["answer"] for r in read_jsonl(p2 / f"gen/eval/{model}/gt.jsonl")}
    same = 0
    for q in qs:
        res = ask(cfg["models"][model], cfg, build_messages(q["question"], chunks[q["id"]]))
        if res is None:
            sys.exit(f"{model} did not respond")
        new = extract_answer(res["raw"])[0]
        same += new == old[q["id"]]
        if new != old[q["id"]]:
            print(f"  changed: {old[q['id']]!r} -> {new!r}")
    print(f"[{model}] {same}/{n} Phase 1 answers reproduced")
    if same < 0.9 * n:
        sys.exit("Too many answers changed. Something in the setup differs from Phase 1; fix that before going on.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_phase2.yaml")
    ap.add_argument("--phase1", default="runs/phase1")
    ap.add_argument("--repro", metavar="MODEL")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.repro:
        repro(cfg, Path(cfg["out_dir"]), a.repro)
    else:
        copy(Path(a.phase1), Path(cfg["out_dir"]), cfg["models"])

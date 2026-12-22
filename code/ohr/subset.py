"""Build the frozen question subset (eval + dev) from OHR-Bench's qas_v2.json.

python -m ohr.subset --config config.yaml
"""
import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .common import CJK, load_config, read_json, sha256_text, write_json

REQUIRED = {"doc_name", "ID", "questions", "answers", "evidence_source", "evidence_context"}


def _clean(q, dropped):
    """Map one raw QA record to the fields we use, or return None and count why it was dropped."""
    if not isinstance(q["doc_name"], str):
        dropped["doc_name_not_a_string"] += 1
        return None
    ans = q["answers"]
    ans = ", ".join(map(str, ans)) if isinstance(ans, list) else str(ans)
    ev = q["evidence_context"]
    ev = "\n".join(map(str, ev)) if isinstance(ev, list) else str(ev)
    question = str(q["questions"])
    if not ans.strip():
        dropped["empty_answer"] += 1
        return None
    if CJK.search(question) or CJK.search(ans):
        dropped["cjk"] += 1
        return None
    return {
        "id": q["ID"],
        "doc_name": q["doc_name"],
        "domain": q["doc_name"].split("/")[0],
        "question": question,
        "answer": ans,
        "evidence_source": str(q["evidence_source"]),
        "evidence_context": ev,
        "evidence_page_no": q.get("evidence_page_no"),
        "answer_form": q.get("answer_form"),
    }


def stratified(pool, n, rng):
    """Equal share per domain; within a domain, proportional to evidence_source."""
    by_domain = defaultdict(list)
    for r in pool:
        by_domain[r["domain"]].append(r)
    per_domain = n // len(by_domain)
    chosen = []
    for _, rows in sorted(by_domain.items()):
        by_ev = defaultdict(list)
        for r in rows:
            by_ev[r["evidence_source"]].append(r)
        for _, group in sorted(by_ev.items()):
            k = max(1, round(per_domain * len(group) / len(rows)))
            chosen += rng.sample(group, min(k, len(group)))
    return chosen


def run(cfg, force=False):
    out = Path(cfg["out_dir"])
    if (out / "subset_eval.json").exists() and not force:
        sys.exit(f"{out / 'subset_eval.json'} already exists. The subset is frozen so every model sees the "
                 "same questions. Use --force only if you are starting a new experiment.")

    raw = read_json(Path(cfg["data_dir"]) / "qas_v2.json")
    print(f"qas_v2.json: {len(raw)} records. Fields in the first record: {sorted(raw[0])}")
    missing = REQUIRED - set(raw[0])
    if missing:
        sys.exit(f"The data is missing fields {sorted(missing)}. The schema differs from the README's; "
                 "update _clean() in subset.py before going on.")

    dropped = Counter()
    rows = [r for r in (_clean(q, dropped) for q in raw) if r]
    available = Counter(r["domain"] for r in rows)
    unknown = [d for d in cfg["domains"] if d not in available]
    if unknown:
        sys.exit(f"Domains {unknown} not found. Domains in the data (after filtering): {dict(available)}")
    rows = [r for r in rows if r["domain"] in cfg["domains"]]
    rows.sort(key=lambda r: str(r["id"]))

    seed = cfg["seed"]
    eval_rows = stratified(rows, cfg["n_eval"], random.Random(seed))
    eval_ids = {r["id"] for r in eval_rows}
    dev_rows = stratified([r for r in rows if r["id"] not in eval_ids], cfg["n_dev"], random.Random(seed + 1))

    write_json(out / "subset_eval.json", eval_rows)
    write_json(out / "subset_dev.json", dev_rows)
    meta = {
        "seed": seed,
        "domains": cfg["domains"],
        "pool_size_after_filters": len(rows),
        "dropped": dict(dropped),
        "n_eval": len(eval_rows),
        "n_dev": len(dev_rows),
        "eval_by_domain_and_evidence": dict(Counter(f"{r['domain']}/{r['evidence_source']}" for r in eval_rows)),
        "eval_ids_sha256": sha256_text("\n".join(sorted(str(r["id"]) for r in eval_rows))),
        "note": "English-only: questions or answers containing CJK characters were dropped.",
    }
    write_json(out / "subset_meta.json", meta)
    print(f"eval: {len(eval_rows)} questions, dev: {len(dev_rows)}, dropped: {dict(dropped)}")
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    run(load_config(a.config), a.force)

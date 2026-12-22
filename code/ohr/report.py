"""Score every generation and write summary tables with bootstrap confidence intervals.

python -m ohr.report --config config.yaml

Outputs (runs/.../report_<split>/): scores.csv (one row per answer), summary.csv, effects.csv, by_evidence.csv

Reading the numbers:
  * f1 / em           answer quality against the gold answer.
  * evidence_lcs      how much of the gold evidence the retrieved chunks contain (retrieval quality).
  * confident_miss    F1 == 0 and the model did not decline. A crude PROXY for hallucination. It is not the
                      NLI-based hallucination rate planned for phase 2 and must not be reported as one.
  * Intervals are 95% percentile bootstrap over questions. Comparisons across conditions or models are
    PAIRED (the same resampled questions are used for both sides).
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ABSTAIN, f1_em, load_config, read_json, read_jsonl

B = 2000


def paired_boot(arrays, stat, seed=0):
    """arrays: equal-length 1-D score arrays over the same questions.
    stat: function of the per-resample means (and of the plain means for the point estimate)."""
    n = len(arrays[0])
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = stat(*[a[idx].mean(axis=1) for a in arrays])
        point = float(stat(*[a.mean() for a in arrays]))
    lo, hi = np.nanpercentile(dist, [2.5, 97.5])
    return point, float(lo), float(hi)


def collect(cfg, split):
    out = Path(cfg["out_dir"])
    sub = {r["id"]: r for r in read_json(out / f"subset_{split}.json")}
    conds = ["none"] + list(cfg["conditions"])
    rows = []
    for model in cfg["models"]:
        for cond in conds:
            retrieved = {r["id"]: r for r in read_jsonl(out / "retrieved" / split / f"{cond}.jsonl")}
            for g in read_jsonl(out / "gen" / split / model / f"{cond}.jsonl"):
                s = sub.get(g["id"])
                if s is None:
                    continue
                f1, em = f1_em(g["answer"], s["answer"])
                abstain = bool(ABSTAIN.search(g["answer"]))
                rows.append({
                    "model": model, "cond": cond, "id": g["id"], "domain": s["domain"],
                    "evidence_source": s["evidence_source"], "f1": f1, "em": em, "abstain": abstain,
                    "confident_miss": f1 == 0 and not abstain, "tag_found": g["tag_found"],
                    "completion_tokens": g.get("completion_tokens"), "reasoning_leaked": g.get("reasoning_leaked"),
                    "evidence_lcs": retrieved.get(g["id"], {}).get("evidence_lcs", np.nan),
                })
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No generations found. Run ohr.generate first.")
    # Compare like with like: keep only questions a model answered under every condition it ran.
    kept = []
    for model, d in df.groupby("model"):
        full = d.groupby("id")["cond"].nunique()
        ok = full[full == d["cond"].nunique()].index
        if len(ok) < d["id"].nunique():
            print(f"WARNING {model}: {d['id'].nunique() - len(ok)} questions lack some condition and are excluded")
        kept.append(d[d["id"].isin(ok)])
    return pd.concat(kept), conds


def summarise(df, order):
    out = []
    for (model, cond), d in df.groupby(["model", "cond"]):
        _, lo, hi = paired_boot([d["f1"].to_numpy()], lambda x: x)
        out.append({
            "model": model, "cond": cond, "n": len(d), "f1": d["f1"].mean(), "f1_lo": lo, "f1_hi": hi,
            "em": d["em"].mean(), "evidence_lcs": d["evidence_lcs"].mean(),
            "abstain_rate": d["abstain"].mean(), "confident_miss_rate": d["confident_miss"].mean(),
            "tag_rate": d["tag_found"].mean(), "median_completion_tokens": d["completion_tokens"].median(),
            "reasoning_leaked": int(d["reasoning_leaked"].fillna(False).sum()),
        })
    s = pd.DataFrame(out)
    s["cond"] = pd.Categorical(s["cond"], order, ordered=True)
    return s.sort_values(["model", "cond"]).reset_index(drop=True)


def effects(df, cfg):
    """Paired effects: RAG gain over no retrieval, drop under noise, and how much those drops differ between models."""
    f1 = {m: d.pivot(index="id", columns="cond", values="f1") for m, d in df.groupby("model")}
    noisy = [c for c in cfg["conditions"] if c != "gt"]
    rows = []

    def add(kind, model, cond, arrays, stat):
        point, lo, hi = paired_boot(arrays, stat)
        rows.append({"kind": kind, "model": model, "cond": cond, "n": len(arrays[0]),
                     "estimate": point, "lo": lo, "hi": hi})

    for m, p in f1.items():
        if "gt" in p and "none" in p:
            add("f1_gain_gt_over_none", m, "gt", [p["gt"].to_numpy(), p["none"].to_numpy()], lambda g, n: g - n)
        for c in noisy:
            if "gt" in p and c in p:
                a = [p["gt"].to_numpy(), p[c].to_numpy()]
                add("f1_drop_vs_gt", m, c, a, lambda g, x: g - x)
                add("relative_drop_vs_gt", m, c, a, lambda g, x: 1 - x / g)
    for a, b in itertools.combinations([m for m in cfg["models"] if m in f1], 2):
        shared = f1[a].index.intersection(f1[b].index)
        for c in noisy:
            if all(c in f1[m] and "gt" in f1[m] for m in (a, b)):
                arrs = [f1[a].loc[shared, "gt"].to_numpy(), f1[a].loc[shared, c].to_numpy(),
                        f1[b].loc[shared, "gt"].to_numpy(), f1[b].loc[shared, c].to_numpy()]
                add("relative_drop_difference", f"{a} minus {b}", c, arrs,
                    lambda ga, xa, gb, xb: (1 - xa / ga) - (1 - xb / gb))
    return pd.DataFrame(rows)


def run(cfg, split="eval"):
    df, conds = collect(cfg, split)
    summary, eff = summarise(df, conds), effects(df, cfg)
    by_ev = df.pivot_table(index=["model", "cond"], columns="evidence_source", values="f1")
    out = Path(cfg["out_dir"]) / f"report_{split}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scores.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    eff.to_csv(out / "effects.csv", index=False)
    by_ev.to_csv(out / "by_evidence.csv")
    return df, summary, eff


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", default="eval", choices=["eval", "dev"])
    a = ap.parse_args()
    _, summary, eff = run(load_config(a.config), a.split)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print()
    print(eff.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

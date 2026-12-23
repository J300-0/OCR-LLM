"""Final Phase 2 tables and figures.

python -m phase2.analyse       # writes runs/phase2/results/

  attribution.csv   share of all answers: supported / ocr_propagated / recovered / model_hallucination / refused
  corrected.csv     share of answers unsupported by each text: as flagged, and corrected for the detector's own errors
  effects.csv       paired differences between conditions (the comparisons fixed in the plan)
  retrieval.csv     Recall@k and MRR@k of the evidence page
  gate.csv          what happens if answers the retrieved text does not support are replaced by "cannot answer"
  gate_errors.csv   does the gate catch wrong answers that the OCR caused as often as other wrong answers?
  predictors.csv    does answer survival predict a correct answer better than CER?

Before the human labels exist, the same tables go to runs/phase2/results_provisional/, without corrected.csv.

Intervals are 95% bootstrap over documents, because questions from one document share its OCR errors.
"Correct" means F1 >= 0.5.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ohr.common import load_config, read_json, read_jsonl

from .labels import claims, error_cause, rates
from .text import is_evidence

B = 2000
LABELS = ["supported", "recovered", "ocr_propagated", "model_hallucination", "refused"]
COLOURS = ["#1F3A6E", "#8FB0DC", "#D4691E", "#8C2F39", "#C9CED6"]
PROVISIONAL = {s: {"column": f"p_{s}", "threshold": 0.5} for s in ("context", "clean")}      # MiniCheck at its default


def attribute(in_context, in_clean):
    if in_context:
        return "supported" if in_clean else "ocr_propagated"
    return "recovered" if in_clean else "model_hallucination"


def corrected_rate(flagged, sensitivity, specificity):
    """Rogan-Gladen: turn the share a detector flags into an estimate of the true share. NaN if it is no better than chance."""
    if sensitivity is None or specificity is None or sensitivity + specificity <= 1:
        return float("nan")
    return float(np.clip((flagged + specificity - 1) / (sensitivity + specificity - 1), 0, 1))


def doc_weights(docs, rng):
    """B x n matrix: how often each row is drawn when whole documents are resampled."""
    codes, names = pd.factorize(pd.Series(docs))
    k = len(names)
    return np.stack([np.bincount(rng.integers(0, k, k), minlength=k)[codes] for _ in range(B)]).astype(float)


def ci(x):
    x = np.asarray(x, float)
    return tuple(np.nanpercentile(x, [2.5, 97.5])) if np.isfinite(x).any() else (np.nan, np.nan)


def prepare(cfg, det):
    df = claims(cfg)
    df = df[df["split"] == "eval"].copy()
    c, k = det["context"], det["clean"]
    df["in_context"], df["in_clean"] = df[c["column"]] >= c["threshold"], df[k["column"]] >= k["threshold"]
    df["label"] = ["refused" if r.refused else
                   ("supported" if r.in_clean else "model_hallucination") if r.cond == "none" else
                   attribute(r.in_context, r.in_clean) for r in df.itertuples()]
    df["correct"], df["cause"] = df["f1"] >= 0.5, error_cause(df)
    return df


def corrected_table(df, det, rng):
    rows = []
    for (m, cond), d in df.groupby(["model", "cond"], sort=False):
        W = doc_weights(d["doc"], rng)
        for side in ("context", "clean"):
            if side == "context" and cond == "none":
                continue
            info, group = det[side], "clean" if cond in ("gt", "none") else "noisy"
            flag = (~d["refused"] & ~d[f"in_{side}"]).to_numpy(float)
            made = (~d["refused"]).to_numpy(float)              # refusals make no claim, so correct among claims only
            if not made.any():
                continue
            lab = pd.DataFrame([r for r in info["eval_rows"] if r["group"] == group])
            r = info["rates"][group]
            point = corrected_rate(flag.sum() / made.sum(), r["sensitivity"], r["specificity"])
            boot = []
            for w in W:                                         # resample documents and labels together
                s = lab.iloc[rng.integers(0, len(lab), len(lab))]
                q = rates(s["label"], s["score"], info["threshold"])
                boot.append(corrected_rate((w @ flag) / max(w @ made, 1), q["sensitivity"], q["specificity"]))
            lo, hi = ci(boot)
            rows.append({"model": m, "cond": cond, "unsupported_by": side, "claims": int(made.sum()),
                         "flagged_rate": flag.sum() / made.sum(), "corrected_rate": point, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def effect_table(df, cfg, rng):
    engines = [c for c in cfg["conditions"] if c != "gt"]
    pairs = [(e, "gt") for e in engines] + [("tesseract", "paddle_vl"), ("gt", "none")]
    rows = []
    for m, d in df.groupby("model", sort=False):
        for what in ("f1", "ocr_propagated", "model_hallucination", "refused"):
            val = d["f1"] if what == "f1" else (d["label"] == what).astype(float)
            p = d.assign(v=val).pivot(index="id", columns="cond", values="v")
            W = doc_weights(d.drop_duplicates("id").set_index("id")["doc"].loc[p.index], rng)
            for a, b in pairs:
                if a not in p or b not in p or (b == "none" and what == "ocr_propagated"):
                    continue
                diff = (p[a] - p[b]).to_numpy()
                lo, hi = ci(W @ diff / W.sum(1))
                rows.append({"model": m, "measure": what, "comparison": f"{a} minus {b}",
                             "difference": diff.mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def retrieval_table(cfg):
    out = Path(cfg["out_dir"])
    qs = {q["id"]: q for q in read_json(out / "subset_eval.json")}
    rows = []
    for cond in cfg["conditions"]:
        rank = []
        for r in read_jsonl(out / f"retrieved/eval/{cond}.jsonl"):
            hits = [i for i, c in enumerate(r["chunks"], 1) if is_evidence(c, qs[r["id"]])]
            rank.append(1 / hits[0] if hits else 0.0)
        rows.append({"cond": cond, "recall_at_k": float(np.mean(np.array(rank) > 0)), "mrr_at_k": float(np.mean(rank)),
                     "k": cfg["top_k"], "questions": len(rank)})
    return pd.DataFrame(rows)


def gate_table(df):
    """The gate sees only the retrieved text, as a real system would.

    The attribution labels are left out on purpose: they use the same check as the gate, so the gate would remove
    all "model_hallucination" and no "ocr_propagated" by definition.
    """
    rows = []
    for (m, cond), d in df[df["cond"] != "none"].groupby(["model", "cond"], sort=False):
        blocked = ~d["refused"] & ~d["in_context"]
        answered, left = ~d["refused"], ~d["refused"] & ~blocked
        rows.append({"model": m, "cond": cond, "blocked": blocked.mean(),
                     "correct_answers_lost": (blocked & d["correct"]).sum() / max(d["correct"].sum(), 1),
                     "wrong_among_answered_before": 1 - d.loc[answered, "correct"].mean(),
                     "wrong_among_answered_after": 1 - d.loc[left, "correct"].mean()})
    return pd.DataFrame(rows)


def gate_error_table(df, rng):
    """Share of wrong answers the gate blocks, for errors the OCR caused (right with clean text) and for the rest."""
    rows = []
    for (m, cond), d in df[~df["cond"].isin(["gt", "none"]) & ~df["refused"] & (df["cause"] != "")].groupby(["model", "cond"], sort=False):
        ocr, blocked = (d["cause"] == "ocr").to_numpy(float), (~d["in_context"]).to_numpy(float)
        W = doc_weights(d["doc"], rng)
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = W @ (ocr * blocked) / (W @ ocr) - W @ ((1 - ocr) * blocked) / (W @ (1 - ocr))
        a, b = d.loc[ocr == 1, "in_context"], d.loc[ocr == 0, "in_context"]
        lo, hi = ci(boot)
        rows.append({"model": m, "cond": cond, "ocr_caused": len(a), "wrong_anyway": len(b), "ocr_caused_blocked": 1 - a.mean(),
                     "wrong_anyway_blocked": 1 - b.mean(), "difference": b.mean() - a.mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def predictor_table(df, cfg, rng):
    f = Path(cfg["out_dir"]) / "ocr" / "answers.csv"
    a = pd.read_csv(f).rename(columns={"engine": "cond"})
    d = df.merge(a[["cond", "id", "survived", "cer"]], on=["cond", "id"])
    rows = []
    for m, x in d.groupby("model", sort=False):
        y, s, c = x["correct"].to_numpy(), x["survived"].to_numpy(float), -x["cer"].to_numpy()
        if len(set(y)) < 2:
            continue
        diffs = []
        for w in doc_weights(x["doc"], rng)[:500]:
            if len(set(y[w > 0])) == 2:
                diffs.append(roc_auc_score(y, s, sample_weight=w) - roc_auc_score(y, c, sample_weight=w))
        lo, hi = ci(diffs)
        A, C = roc_auc_score(y, s), roc_auc_score(y, c)
        rows.append({"model": m, "answers": len(x), "auroc_answer_survival": A, "auroc_low_cer": C,
                     "difference": A - C, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def figures(df, cfg, det, out):
    models, conds = list(cfg["models"]), list(cfg["conditions"])
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.6), sharey=True, squeeze=False)
    share = df.groupby(["model", "cond"])["label"].value_counts(normalize=True).unstack(fill_value=0)
    for ax, m in zip(axes[0], models):
        low = np.zeros(len(conds))
        for lab, col in zip(LABELS, COLOURS):
            v = np.array([share.loc[(m, c)].get(lab, 0) for c in conds]) * 100
            ax.bar(conds, v, bottom=low, color=col, label=lab.replace("_", " "), width=0.7)
            low += v
        ax.set_title(m)
        ax.tick_params(axis="x", rotation=30)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Share of answers (%)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "attribution.png", dpi=300)
    fig.savefig(out / "attribution.pdf")

    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.2), sharey=True, squeeze=False)
    col = det["context"]["column"]
    for ax, m in zip(axes[0], models):
        for c, colour in zip(conds, ["#1F3A6E", "#D4691E", "#5B8C5A", "#7A5195"]):
            d = df[(df["model"] == m) & (df["cond"] == c)]
            a = d[~d["refused"]]
            pts = [(len(k) / len(d), 1 - k["correct"].mean()) for t in np.unique(a[col]) for k in [a[a[col] >= t]]]
            ax.plot([p[0] * 100 for p in pts], [p[1] * 100 for p in pts], color=colour, label=c,
                    marker="o" if len(pts) < 5 else None)
        ax.set_title(m)
        ax.set_xlabel("Questions still answered (%)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Wrong among answered (%)")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "risk_coverage.png", dpi=300)
    fig.savefig(out / "risk_coverage.pdf")
    plt.close("all")


def run(cfg):
    f = Path(cfg["out_dir"]) / "detector.json"          # written by phase2.labels evaluate
    final = f.exists()
    det = read_json(f) if final else PROVISIONAL
    rng = np.random.default_rng(cfg["seed"])
    df = prepare(cfg, det)
    out = Path(cfg["out_dir"]) / ("results" if final else "results_provisional")
    if not final:
        print("PROVISIONAL: no human labels yet, so nobody has checked how often the detector is wrong.")
    out.mkdir(parents=True, exist_ok=True)
    share = df.groupby(["model", "cond"])["label"].value_counts(normalize=True).unstack(fill_value=0)
    tables = {"attribution": share.reindex(columns=LABELS, fill_value=0).reset_index(),
              **({"corrected": corrected_table(df, det, rng)} if final else {}), "effects": effect_table(df, cfg, rng),
              "retrieval": retrieval_table(cfg), "gate": gate_table(df), "predictors": predictor_table(df, cfg, rng),
              "gate_errors": gate_error_table(df, rng)}
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{t.round(3).to_string(index=False)}")
    figures(df, cfg, det, out)
    return tables


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_phase2.yaml")
    run(load_config(ap.parse_args().config))

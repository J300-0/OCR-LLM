"""Predict which answers are wrong, decline the risky ones, and compare the whole framework with plain RAG.

python -m phase3.analyse       # writes runs/phase3/results/, or results_provisional/ while Phase 2 has no human labels

  systems.csv    every knowledge base x every way of declining
  headline.csv   the framework against the baseline: Hr = (Hb - Hp) / Hb x 100, as in the project proposal
  rereading.csv  the framework against the same risk score without re-reading, and with every page re-read
  effects.csv    what re-reading and reliability-aware ranking add, in F1
  risk.csv       does the risk score find wrong answers better than the Phase 2 gate?

Everything is fitted on training questions, whose documents contain no test question. "Wrong" means F1 < 0.5.
"Unsupported" means the Phase 2 detector finds no support in the clean text; it is a detector's count, not a hand count.
Declining always lowers the number of wrong answers, so headline.csv also shows what declining at random would give, and
what the risk score gives on plain Tesseract text, without any re-reading.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ohr.common import load_config, read_json, read_jsonl, write_json
from phase2.analyse import PROVISIONAL, ci, doc_weights
from phase2.labels import claims

FEATURES = ["p_context", "s_context", "top_score", "score_gap", "worst_page", "answer_words"]


def load(cfg):
    """All answers, from Phase 2 (baselines) and Phase 3, with the features a real system would have."""
    out, p2 = Path(cfg["out_dir"]), Path(cfg["phase2_dir"])
    second = read_json(out / "reliability.json")["second_engine"]
    old = claims({"out_dir": str(p2)})
    old = old[(old["split"] == "eval") & old["cond"].isin([cfg["first_engine"], second, "gt"])]
    df = pd.concat([old, claims(cfg)], ignore_index=True)
    pages = pd.read_csv(out / "pages.csv").set_index(["doc", "page"])
    column = {cfg["first_engine"]: "p_bad", second: "p_bad_second", "adaptive": "p_bad_adaptive",
              "adaptive_rel": "p_bad_adaptive", "random": "p_bad_random"}
    info = {}
    for split, cond in df[["split", "cond"]].drop_duplicates().itertuples(index=False):
        root = p2 if cond in (cfg["first_engine"], second, "gt") else out
        lookup = pages[column[cond]].to_dict() if cond in column else {}
        for r in read_jsonl(root / f"retrieved/{split}/{cond}.jsonl"):
            s = sorted((c["score"] for c in r["chunks"]), reverse=True)
            info[split, cond, r["id"]] = (s[0], s[0] - s[-1], max(lookup.get((c["doc"], c["page"]), 0) for c in r["chunks"]))
    extra = [info[k] for k in zip(df["split"], df["cond"], df["id"])]
    df[["top_score", "score_gap", "worst_page"]] = pd.DataFrame(extra, index=df.index)
    df["answer_words"] = np.log1p(df["answer"].str.split().str.len())
    df["wrong"] = df["f1"] < 0.5
    side = (read_json(p2 / "detector.json") if (p2 / "detector.json").exists() else PROVISIONAL)["clean"]
    df["unsupported"] = ~df["refused"] & ~(df[side["column"]] >= side["threshold"])
    return df, second


class Risk:
    """Chance that an answer is wrong. One model for all LLMs, with a separate starting level for each."""

    def __init__(self, train, models):
        self.models = models
        self.m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(self.x(train), train["wrong"])

    def x(self, d):
        return np.column_stack([d[FEATURES].to_numpy(float)] + [(d["model"] == m).to_numpy(float) for m in self.models[1:]])

    def __call__(self, d):
        return self.m.predict_proba(self.x(d))[:, 1]


def add_scores(df, cfg):
    """risk = the new score; gate = the Phase 2 rule (no support in the retrieved text). Higher means riskier."""
    df = df.copy()
    made = ~df["refused"]
    train = df[made & (df["split"] == "train")]
    model = Risk(train, list(cfg["models"]))
    df["risk"], df["gate"] = np.nan, np.nan
    df.loc[made, "risk"], df.loc[made, "gate"] = model(df[made]), 1 - df.loc[made, "p_context"]
    limits = {}
    for m in cfg["models"]:
        t = df[made & (df["split"] == "train") & (df["model"] == m)]
        limits[m] = {s: float(np.quantile(t[s], cfg["target_coverage"])) for s in ("risk", "gate")}
    for s in ("risk", "gate"):
        df[f"keep_{s}"] = made & (df[s] <= df["model"].map(lambda m: limits[m][s]))
    df["keep_all"] = made
    weights = dict(zip(FEATURES + [f"is {m}" for m in list(cfg["models"])[1:]], model.m[-1].coef_[0].round(3).tolist()))
    return df[df["split"] == "eval"].drop(columns="split"), {"limits": limits, "weights": weights, "trained_on": len(train)}


POLICIES = {"answer everything": "keep_all", "Phase 2 gate": "keep_gate", "risk score": "keep_risk"}


def system_table(df):
    rows = []
    for (m, cond), d in df.groupby(["model", "cond"], sort=False):
        for policy, keep in POLICIES.items():
            k = d[keep]
            rows.append({"model": m, "system": cond, "policy": policy, "answered": k.mean(),
                         "correct": (k & ~d["wrong"]).mean(), "wrong": (k & d["wrong"]).mean(),
                         "unsupported": (k & d["unsupported"]).mean(),
                         "wrong_among_answered": d.loc[k, "wrong"].mean(), "f1": d["f1"].where(~d["refused"], 0).mean()})
    return pd.DataFrame(rows)


def headline(df, first, best, rng):
    rows = []
    for m, d in df.groupby("model", sort=False):
        a = d[d["cond"] == first].set_index("id")
        b = d[d["cond"] == best].set_index("id").loc[a.index]
        W = doc_weights(a["doc"], rng)
        for what in ("wrong", "unsupported"):
            hb, hp = (a["keep_all"] & a[what]).to_numpy(float), (b["keep_risk"] & b[what]).to_numpy(float)
            plain = (a["keep_risk"] & a[what]).sum()            # the risk score on the first engine's text, no re-reading
            base, prop = W @ hb, W @ hp
            lo, hi = ci(np.where(base > 0, 1 - prop / np.maximum(base, 1e-9), np.nan) * 100)
            rate = hb.sum() / a["keep_all"].sum()               # declining at random keeps the same share of wrong answers
            by_chance = 100 * (1 - rate * b["keep_risk"].sum() / hb.sum()) if hb.sum() else np.nan
            rows.append({"model": m, "measure": what, "baseline_Hb": hb.mean(), "framework_Hp": hp.mean(),
                         "reduction_percent": 100 * (1 - hp.sum() / hb.sum()) if hb.sum() else np.nan, "lo": lo, "hi": hi,
                         "reduction_if_declining_at_random": by_chance,
                         "reduction_without_rereading": 100 * (1 - plain / hb.sum()) if hb.sum() else np.nan,
                         "answered_framework": b["keep_risk"].mean(), "answered_without_rereading": a["keep_risk"].mean(),
                         "correct_baseline": (a["keep_all"] & ~a["wrong"]).mean(),
                         "correct_framework": (b["keep_risk"] & ~b["wrong"]).mean(),
                         "correct_without_rereading": (a["keep_risk"] & ~a["wrong"]).mean()})
    return pd.DataFrame(rows)


def rereading_table(df, first, second, best, rng):
    """All three systems decline by the same risk score, so the differences come from the text alone."""
    rows = []
    for m, d in df.groupby("model", sort=False):
        b = d[d["cond"] == best].set_index("id")
        W = doc_weights(b["doc"], rng)
        for other in (first, second):
            a = d[d["cond"] == other].set_index("id").loc[b.index]
            for what in ("correct", "wrong"):
                x, y = ((s["keep_risk"] & (s["wrong"] == (what == "wrong"))).to_numpy(float) for s in (b, a))
                lo, hi = ci(W @ (x - y) / W.sum(1))
                rows.append({"model": m, "comparison": f"{best} minus {other}", "measure": what, "framework": x.mean(),
                             "other": y.mean(), "difference": (x - y).mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def effect_table(df, pairs, rng):
    rows = []
    for m, d in df.groupby("model", sort=False):
        p = d.pivot(index="id", columns="cond", values="f1")
        W = doc_weights(d.drop_duplicates("id").set_index("id")["doc"].loc[p.index], rng)
        for a, b in pairs:
            if a in p and b in p:
                diff = (p[a] - p[b]).to_numpy()
                lo, hi = ci(W @ diff / W.sum(1))
                rows.append({"model": m, "comparison": f"{a} minus {b}", "f1_difference": diff.mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def risk_table(df, best, rng):
    rows = []
    for m, d in df[(df["cond"] == best) & ~df["refused"]].groupby("model", sort=False):
        y = d["wrong"].to_numpy()
        if len(set(y)) < 2:
            continue
        auc = {s: roc_auc_score(y, d[s]) for s in ("risk", "gate")}
        diffs = [roc_auc_score(y, d["risk"], sample_weight=w) - roc_auc_score(y, d["gate"], sample_weight=w)
                 for w in doc_weights(d["doc"], rng)[:500] if len(set(y[w > 0])) == 2]
        lo, hi = ci(diffs)
        rows.append({"model": m, "answers": len(d), "auroc_risk_score": auc["risk"], "auroc_phase2_gate": auc["gate"],
                     "difference": auc["risk"] - auc["gate"], "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def figures(df, cfg, best, out):
    s = pd.read_csv(Path(cfg["out_dir"]) / "sweep.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for c, colour, label in (("best_possible", "#A9B2BF", "Best possible choice"), ("adaptive", "#D4691E", "Reliability score"),
                             ("random", "#1F3A6E", "Random pages")):
        ax.plot(s["budget"] * 100, s[c] * 100, color=colour, label=label, marker="o", markersize=3)
    ax.axvline(cfg["budget"] * 100, color="#A9B2BF", lw=.8, ls=":")
    ax.set_xlabel("Pages re-read by the second engine (%)")
    ax.set_ylabel("Answers still readable (%)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sweep.{ext}", dpi=300)

    models = list(cfg["models"])
    fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.2), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        d = df[(df["cond"] == best) & (df["model"] == m)]
        a = d[~d["refused"]]
        for s, colour, label in (("gate", "#1F3A6E", "Phase 2 gate"), ("risk", "#D4691E", "Risk score")):
            y = a.sort_values(s, kind="stable")["wrong"].to_numpy(float)
            n = np.arange(1, len(y) + 1)
            keep = n >= 0.1 * len(d)                            # the first few answers are too noisy to plot
            ax.plot(100 * n[keep] / len(d), 100 * np.cumsum(y)[keep] / n[keep], color=colour, label=label)
        ax.set_title(m)
        ax.set_xlabel("Questions answered (%)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Wrong among answered (%)")
    axes[0][-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"risk_coverage.{ext}", dpi=300)
    plt.close("all")


def run(cfg):
    final = (Path(cfg["phase2_dir"]) / "detector.json").exists()
    if not final:
        print("PROVISIONAL: no human labels yet. The 'unsupported' figures use an unchecked detector; 'wrong' is not affected.")
    df, second = load(cfg)
    df, info = add_scores(df, cfg)
    rng, first = np.random.default_rng(cfg["seed"]), cfg["first_engine"]
    best = "adaptive_rel" if "adaptive_rel" in set(df["cond"]) else "adaptive"
    pairs = [("adaptive", first), ("adaptive", "random"), ("adaptive", second), ("adaptive_rel", "adaptive"), (second, first),
             ("adaptive_rel", second)]
    tables = {"systems": system_table(df), "headline": headline(df, first, best, rng),
              "effects": effect_table(df, pairs, rng), "risk": risk_table(df, best, rng),
              "rereading": rereading_table(df, first, second, best, rng)}
    out = Path(cfg["out_dir"]) / ("results" if final else "results_provisional")
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{t.round(3).to_string(index=False)}")
    write_json(out / "risk_model.json", {**info, "framework": best, "second_engine": second})
    figures(df, cfg, best, out)
    return tables


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_phase3.yaml")
    run(load_config(ap.parse_args().config))

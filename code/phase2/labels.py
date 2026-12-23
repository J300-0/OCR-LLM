"""Human labels: make the sheets, then measure how good each detector really is.

python -m phase2.labels sample      # writes runs/phase2/labels/person_A.csv (300 rows) and person_B.csv (100 of them)
python -m phase2.labels extend      # adds 90 rows with wrong answers to person_A.csv (30 of them to person_B.csv)
python -m phase2.labels judge       # optional third detector: Qwen3.5-9B as judge (its server must be running)
python -m phase2.labels evaluate    # agreement, detector accuracy, thresholds -> runs/phase2/detector.json

Fill in the two label columns with 1 (supported) or 0 (not supported). Do not open key.csv before you finish: it
shows which model and condition each row came from.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support, roc_auc_score

from ohr.common import load_config, read_json, write_json
from ohr.generate import ask

from .verify import KEY, collect, to_claim

CONDS = ["gt", "tesseract", "paddle_vl"]
OCR_CONDS = ["tesseract", "paddle_vl"]
SIDES = {"context": "supported_by_context", "clean": "supported_by_clean"}
DETECTORS = {"minicheck": "p", "string": "s", "judge": "j"}


def folder(cfg):
    return Path(cfg["out_dir"]) / "labels"


def claims(cfg):
    num = [f"{p}_{s}" for p in "ps" for s in SIDES]
    return pd.read_csv(Path(cfg["out_dir"]) / "claims.csv", keep_default_na=False, na_values={c: [""] for c in num})


def error_cause(df):
    """Why an answer from OCR text is wrong: "ocr" if the same model is right with the clean text, "anyway" if not, else ""."""
    who = ["split", "model", "id"]
    right = df["f1"] >= 0.5
    clean = right[df["cond"] == "gt"].to_numpy()
    lookup = dict(zip(df.loc[df["cond"] == "gt", who].itertuples(index=False, name=None), clean))
    with_clean = np.array([lookup[k] for k in df[who].itertuples(index=False, name=None)])
    cause = np.where(with_clean, "ocr", "anyway")
    return pd.Series(np.where(right | df["cond"].isin(["gt", "none"]), "", cause), index=df.index)


def sheet_of(s):
    return pd.DataFrame({"row": s["row"], "question": s["question"], "answer": s["answer"],
                         "context": s["context"], "clean_text": ["\n\n=====\n\n".join(c)[:32000] for c in s["clean"]],
                         "supported_by_context": "", "supported_by_clean": "", "note": ""})


def sample(cfg, n_dev=100, n_eval=200, n_second=100):
    out = folder(cfg)
    if (out / "key.csv").exists():
        raise SystemExit(f"{out} already has a sample. Delete the folder yourself if you really want a new one.")
    df = collect(cfg)
    df = df[df["cond"].isin(CONDS) & ~df["refused"]]
    picked = []
    for split, n in (("dev", n_dev), ("eval", n_eval)):
        pool = df[df["split"] == split].sample(frac=1, random_state=cfg["seed"])
        pool["turn"] = pool.groupby(["model", "cond"]).cumcount()       # deal rows out evenly over the 9 cells
        picked.append(pool.sort_values("turn", kind="stable").head(n))
    s = pd.concat(picked).sample(frac=1, random_state=cfg["seed"] + 1).reset_index(drop=True)
    s.insert(0, "row", range(1, len(s) + 1))
    sheet = sheet_of(s)
    out.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out / "person_A.csv", index=False, encoding="utf-8-sig")       # -sig so Excel reads accents
    second = sheet.sample(min(n_second, len(sheet)), random_state=cfg["seed"] + 2).sort_values("row")
    second.to_csv(out / "person_B.csv", index=False, encoding="utf-8-sig")
    s[["row"] + KEY + ["answer"]].assign(picked="random").to_csv(out / "key.csv", index=False)
    print(f"{len(sheet)} rows for person A, {len(second)} for person B, in {out}")


def extend(cfg, n_ocr=60, n_anyway=30, n_second=30):
    """Add wrong answers to both sheets, because the random rows hold too few errors that the OCR caused.

    Existing rows, and any labels in them, stay as they are. The new rows mix both kinds of wrong answer.
    """
    out = folder(cfg)
    key = pd.read_csv(out / "key.csv", keep_default_na=False)
    if "picked" not in key:
        key["picked"] = "random"
    if (key["picked"] != "random").any():
        raise SystemExit(f"{out} already has the extra rows.")
    df = collect(cfg)
    df["cause"] = error_cause(df)
    seen = set(key[KEY].astype(str).itertuples(index=False, name=None))
    df = df[(df["split"] == "eval") & df["cond"].isin(OCR_CONDS) & ~df["refused"]]
    df = df[[k not in seen for k in df[KEY].astype(str).itertuples(index=False, name=None)]]
    picked = []
    for cause, n in (("ocr", n_ocr), ("anyway", n_anyway)):
        pool = df[df["cause"] == cause].sample(frac=1, random_state=cfg["seed"])
        pool["turn"] = pool.groupby(["model", "cond"]).cumcount()       # deal rows out evenly over the 6 cells
        picked.append(pool.sort_values("turn", kind="stable").head(n))
    s = pd.concat(picked).sample(frac=1, random_state=cfg["seed"] + 1).reset_index(drop=True)
    s.insert(0, "row", range(key["row"].max() + 1, key["row"].max() + 1 + len(s)))
    new = sheet_of(s)
    second = new.sample(min(n_second, len(new)), random_state=cfg["seed"] + 2).sort_values("row")
    for who, extra in (("A", new), ("B", second)):
        f = out / f"person_{who}.csv"
        old = pd.read_csv(f, encoding="utf-8-sig", keep_default_na=False, dtype=str)
        pd.concat([old, extra]).to_csv(f, index=False, encoding="utf-8-sig")
    pd.concat([key, s[["row"] + KEY + ["answer"]].assign(picked="wrong")]).to_csv(out / "key.csv", index=False)
    print(f"added {len(new)} rows for person A, {len(second)} for person B, in {out}")


JUDGE = ("You check whether a text supports an answer. Reply with exactly one word: YES if the text supports the answer, "
         "NO if it contradicts it or does not contain the information.")


def judge(cfg, model="qwen3.5-9b"):
    out = folder(cfg)
    key = pd.read_csv(out / "key.csv", keep_default_na=False)
    rows = key.merge(collect(cfg), on=KEY, suffixes=("", "_now"))
    rec = []
    for r in rows.itertuples():
        got = {"row": r.row}
        for side, parts in (("context", [r.context]), ("clean", r.clean)):
            votes = []
            for part in parts:
                msg = [{"role": "system", "content": JUDGE},
                       {"role": "user", "content": f"Text:\n{part[:8000]}\n\nClaim: {to_claim(r.question, r.answer)}"}]
                res = ask(cfg["models"][model], cfg, msg)
                if res is None:
                    raise SystemExit("The judge did not answer. Is the server running?")
                votes.append(res["raw"].strip().upper().startswith("YES"))
            got[f"j_{side}"] = float(any(votes))
        rec.append(got)
    pd.DataFrame(rec).to_csv(out / "judge.csv", index=False)
    print(f"judged {len(rec)} rows with {model}")


def read_labels(path):
    df = pd.read_csv(path, encoding="utf-8-sig", encoding_errors="replace", keep_default_na=False, dtype=str)[["row", *SIDES.values()]]
    df["row"] = df["row"].astype(int)
    for c in SIDES.values():
        bad = df.loc[~df[c].str.strip().isin(["0", "1"]), "row"].tolist()
        if bad:
            raise SystemExit(f"{path.name}, column {c}: rows {bad[:10]}{'...' if len(bad) > 10 else ''} need a 0 or a 1")
        df[c] = df[c].astype(int)
    return df


def rates(y, support, t):
    """y: 1 = supported. The detector FLAGS an answer when its support score is below t."""
    y, flag = np.asarray(y), np.asarray(support, float) < t
    un = y == 0
    return {"sensitivity": float(flag[un].mean()) if un.any() else None,
            "specificity": float((~flag[~un]).mean()) if (~un).any() else None,
            "n_unsupported": int(un.sum()), "n_supported": int((~un).sum())}


def best_threshold(y, support):
    """Largest sensitivity + specificity on the dev labels."""
    vals = np.unique(np.asarray(support, float))
    cuts = np.r_[(vals[:-1] + vals[1:]) / 2] if len(vals) > 1 else np.array([0.5])

    def j(t):
        r = rates(y, support, t)
        return (r["sensitivity"] or 0) + (r["specificity"] or 0) - 1
    scores = [j(t) for t in cuts]
    return float(cuts[int(np.argmax(scores))]), float(max(scores))


def error_check(df, side):
    """Would checking answers against the retrieved text catch the errors that the OCR caused? People's view, and the detector's."""
    d = df[(df["split"] == "eval") & df["cond"].isin(OCR_CONDS)]
    rows = []
    for cause in ("ocr", "anyway"):
        x = d[d["cause"] == cause]
        for who, no in (("people", x[SIDES["context"]] == 0), ("detector", x[side["column"]] < side["threshold"])):
            lo, hi = binomtest(int(no.sum()), len(x)).proportion_ci(method="wilson") if len(x) else (np.nan, np.nan)
            rows.append({"wrong_because": cause, "according_to": who, "rows": len(x), "unsupported_by_context": no.mean(),
                         "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def evaluate(cfg):
    out = folder(cfg)
    A, B = read_labels(out / "person_A.csv"), read_labels(out / "person_B.csv")
    both = A.merge(B, on="row", suffixes=("_a", "_b"))
    kappa = {s: float(cohen_kappa_score(both[c + "_a"], both[c + "_b"])) for s, c in SIDES.items()}
    print("Agreement (Cohen's kappa):", {k: round(v, 2) for k, v in kappa.items()})
    if not min(kappa.values()) >= 0.6:
        print("  WARNING: below 0.6. Agree on clearer rules and relabel before trusting the numbers below.")

    df = A.merge(pd.read_csv(out / "key.csv", keep_default_na=False), on="row")
    n = len(df)
    every = claims(cfg)
    every["cause"] = error_cause(every)
    df = df.merge(every, on=KEY + ["answer"])
    if len(df) != n:
        raise SystemExit("Some labelled answers have changed since the sample was made. Labels and claims.csv must match.")
    labelled, df = df, df[df["picked"] == "random"]     # the added rows are all wrong answers, so they would skew the rates
    if (out / "judge.csv").exists():
        df = df.merge(pd.read_csv(out / "judge.csv"), on="row")
    dev, ev = df[df["split"] == "dev"], df[df["split"] == "eval"]
    table, result = [], {"kappa": kappa, "n_dev": len(dev), "n_eval": len(ev)}
    for side, lab in SIDES.items():
        options = {}
        for name, p in DETECTORS.items():
            col = f"{p}_{side}"
            if col not in df:
                continue
            t, j = best_threshold(dev[lab], dev[col])
            if name != "judge":                     # the judge has only seen the labelled rows
                options[name] = (j, t, col)
            y, flag = 1 - ev[lab], (ev[col] < t).astype(int)
            pr, rc, f, _ = precision_recall_fscore_support(y, flag, average="binary", zero_division=0)
            auc = roc_auc_score(y, -ev[col]) if y.nunique() == 2 else float("nan")
            table.append({"checked_against": side, "detector": name, "threshold": t, "dev_youden_j": j,
                          "precision": pr, "recall": rc, "f1": f, "auroc": auc, **rates(ev[lab], ev[col], t)})
        name = max(options, key=lambda k: options[k][0])        # chosen on dev only
        _, t, col = options[name]
        groups = {"clean": ev[ev["cond"] == "gt"], "noisy": ev[ev["cond"] != "gt"]}
        result[side] = {"detector": name, "column": col, "threshold": t,
                        "rates": {g: rates(d[lab], d[col], t) for g, d in groups.items()},
                        "eval_rows": [{"group": g, "label": int(a), "score": float(b)} for g, d in groups.items()
                                      for a, b in zip(d[lab], d[col])]}
    pd.DataFrame(table).to_csv(out / "detectors.csv", index=False)
    write_json(Path(cfg["out_dir"]) / "detector.json", result)
    check = error_check(labelled, result["context"])
    check.to_csv(out / "error_check.csv", index=False)
    print("\nFinding unsupported answers, on eval labels:")
    print(pd.DataFrame(table).round(3).to_string(index=False))
    print("\nWrong answers that the retrieved text does not support:")
    print(check.round(3).to_string(index=False))
    for side in SIDES:
        print(f"Chosen against {side}: {result[side]['detector']} (threshold {result[side]['threshold']:.3f})")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "extend", "judge", "evaluate"])
    ap.add_argument("--config", default="config_phase2.yaml")
    a = ap.parse_args()
    {"sample": sample, "extend": extend, "judge": judge, "evaluate": evaluate}[a.step](load_config(a.config))

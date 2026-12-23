"""Score how reliably each page was read, using only the OCR text, then build the adaptive knowledge base.

python -m phase3.reliability       # CPU only; needs Phase 2's `ocr` and `quality` stages

Learns on documents that contain no test question. Writes to runs/phase3/:
  pages.csv         every page: chance that it was badly read, and whether it is re-read
  reliability.json  how well the score works on the test documents, and which second engine was chosen
  sweep.csv         answers still readable for each re-reading budget: adaptive, random and best possible
and the knowledge bases data/retrieval_base/adaptive and .../random.
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ohr.common import load_config, read_json, write_json
from ohr.subset import _clean, stratified
from phase2.text import MAX_PAGE_CHARS, contains, evidence_pages, plain

WORD = re.compile(r"[a-z]{2,}")
FEATURES = ["log_words", "known_words", "single_characters", "mixed_tokens", "symbol_tokens", "word_length", "number_tokens"]


def kb_name(doc):
    return doc.replace("textbook/textbook_", "textbook/jiaocai_")      # the name used in the knowledge bases


def load_pages(cfg, engine):
    """{(doc, page number): raw text} for one engine."""
    root, out = Path(cfg["data_dir"]) / "retrieval_base" / engine, {}
    for d in cfg["domains"]:
        for f in sorted((root / d).glob("*.json")):
            for p in read_json(f):
                out[f"{d}/{f.name[:-5]}", p["page_idx"]] = p["text"] or ""
    return out


def vocabulary(pages, docs):
    """Words seen in at least 3 of the given documents. Misread words rarely repeat across documents."""
    seen = defaultdict(set)
    for (doc, _), text in pages.items():
        if doc in docs:
            for w in set(WORD.findall(plain(text))):
                seen[w].add(doc)
    return {w for w, ds in seen.items() if len(ds) >= 3}


def features(text, vocab):
    text = plain(text[:MAX_PAGE_CHARS])
    tokens, words = text.split(), WORD.findall(text)
    if not tokens:
        return [0.0] * len(FEATURES)
    share = lambda test: float(np.mean([bool(test(t)) for t in tokens]))
    return [float(np.log1p(len(tokens))), float(np.mean([w in vocab for w in words])) if words else 0.0,
            share(lambda t: len(t) == 1),
            share(lambda t: re.search(r"[a-z]", t) and re.search(r"[^a-z.,;:!?()\"'\-]", t)),
            share(lambda t: re.fullmatch(r"[\W_]+", t)), float(np.mean([len(t) for t in tokens])),
            share(lambda t: re.search(r"\d", t))]


class Reliability:
    """Chance that a page was badly read. Pages of training documents get out-of-fold scores."""

    def __init__(self, pages, labels, train_docs):
        self.vocab = vocabulary(pages, train_docs)
        keys = [k for k in labels if k[0] in train_docs]
        X = np.array([features(pages[k], self.vocab) for k in keys])
        y, groups = np.array([labels[k] for k in keys]), [k[0] for k in keys]
        new = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        self.model = new().fit(X, y)
        self.fold = {}
        for a, b in GroupKFold(5).split(X, y, groups):
            m = new().fit(X[a], y[a])
            self.fold.update({groups[i]: m for i in b})
        self.weights = dict(zip(FEATURES, self.model[-1].coef_[0].round(3).tolist()))

    def __call__(self, pages):
        keys, out = list(pages), {}
        X = np.array([features(pages[k], self.vocab) for k in keys])
        by_model = defaultdict(list)
        for i, k in enumerate(keys):
            by_model[id(self.fold.get(k[0], self.model))].append(i)
        for idx in by_model.values():
            m = self.fold.get(keys[idx[0]][0], self.model)
            for i, p in zip(idx, m.predict_proba(X[idx])[:, 1]):
                out[keys[i]] = float(p)
        return out


def readable(q, pages):
    return contains(q["answer"], "\n".join(pages.get((kb_name(q["doc_name"]), p), "") for p in evidence_pages(q)))


def sweep(questions, first, second, order, true_order, seed):
    """Share of answers still readable on the evidence page when the first n pages of an order are re-read."""
    def score(chosen):
        return float(np.mean([readable(q, {k: (second if k in chosen else first).get(k, "") for k in
                                           [(kb_name(q["doc_name"]), p) for p in evidence_pages(q)]}) for q in questions]))
    rng, rows = random.Random(seed), []
    for share in (0, .05, .1, .15, .2, .3, .4, .5, .75, 1):
        n = round(share * len(order))
        rows.append({"budget": share, "adaptive": score(set(order[:n])),
                     "random": float(np.mean([score(set(rng.sample(order, n))) for _ in range(20)])),
                     "best_possible": score(set(true_order[:n]))})
    return pd.DataFrame(rows)


def write_kb(cfg, name, first, second, chosen):
    by_doc = defaultdict(list)
    for k, text in first.items():
        by_doc[k[0]].append({"page_idx": k[1], "text": second[k] if k in chosen else text, "reread": k in chosen})
    for doc, rows in by_doc.items():
        f = Path(cfg["data_dir"]) / "retrieval_base" / name / f"{doc}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def run(cfg):
    out, p2, e1 = Path(cfg["out_dir"]), Path(cfg["phase2_dir"]), cfg["first_engine"]
    if (out / "pages.csv").exists():
        raise SystemExit(f"{out / 'pages.csv'} exists. The knowledge bases are frozen, so that every answer uses the same one.")
    quality = pd.read_csv(p2 / "ocr" / "pages.csv")
    missing = {e1, *cfg["second_engines"]} - set(quality["engine"])
    if missing:
        raise SystemExit(f"No quality scores for {sorted(missing)}. Finish Phase 2's `ocr` and `quality` stages first.")
    recall = {e: dict(zip(zip(g["doc"], g["page"]), g["word_recall"])) for e, g in quality.groupby("engine")}
    test = read_json(p2 / "subset_eval.json")
    test_docs = {kb_name(q["doc_name"]) for q in test}
    first = load_pages(cfg, e1)
    train_docs = {k[0] for k in first} - test_docs
    bad = {k: r < cfg["bad_below"] for k, r in recall[e1].items()}

    model = Reliability(first, bad, train_docs)
    p_bad = model(first)

    # The second engine is chosen on badly read training pages only.
    worst = [k for k, b in bad.items() if b and k[0] in train_docs]
    options = {e: float(np.mean([recall[e][k] for k in worst])) for e in (e1, *cfg["second_engines"])}
    e2 = max(cfg["second_engines"], key=options.get)
    second = load_pages(cfg, e2)

    order = sorted(first, key=lambda k: (-p_bad[k], k))
    # The budget is spent separately on test and training documents. The training documents are messier, so a shared
    # budget would go mostly to them and leave the test documents with far less than the planned share.
    chosen, control, rng = set(), set(), random.Random(cfg["seed"])
    for group in ([k for k in order if k[0] in test_docs], [k for k in order if k[0] not in test_docs]):
        n = round(cfg["budget"] * len(group))
        chosen |= set(group[:n])
        control |= set(rng.sample(sorted(group), n))
    write_kb(cfg, "adaptive", first, second, chosen)
    write_kb(cfg, "random", first, second, control)

    # Reliability of the final text, for retrieval and for the risk model.
    final = model({k: second[k] if k in chosen else t for k, t in first.items()})
    control_final = model({k: second[k] if k in control else t for k, t in first.items()})
    full = model(second)
    page_table = pd.DataFrame([{"doc": k[0], "page": k[1], "test_document": k[0] in test_docs, "p_bad": p_bad[k],
                   "badly_read": bad.get(k), "reread": k in chosen, "reread_random": k in control,
                   "p_bad_adaptive": final[k], "p_bad_random": control_final[k], "p_bad_second": full[k]}
                  for k in first])

    held = [k for k in bad if k[0] in test_docs]
    y, s = np.array([bad[k] for k in held]), np.array([p_bad[k] for k in held])
    clean = {k: t[:MAX_PAGE_CHARS] for k, t in load_pages(cfg, "gt").items()}
    truth = [q for q in test if readable(q, clean)]
    inside = [k for k in order if k[0] in test_docs]
    table = sweep(truth, first, second, inside, sorted(inside, key=lambda k: recall[e1].get(k, 2)), cfg["seed"])
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "sweep.csv", index=False)
    info = {"trained_on": {"documents": len(train_docs), "pages": sum(k[0] in train_docs for k in bad)},
            "tested_on": {"documents": len(test_docs), "pages": len(held), "badly_read_share": float(y.mean())},
            "auroc": float(roc_auc_score(y, s)),
            "auroc_by_domain": {d: float(roc_auc_score(y[m], s[m])) for d in cfg["domains"]
                                for m in [np.array([k[0].startswith(d + "/") for k in held])] if len(set(y[m])) == 2},
            "bad_test_pages_reread": float(np.mean([k in chosen for k in held if bad[k]])),
            "test_pages_reread": float(np.mean([k in chosen for k in inside])),
            "second_engine": e2, "word_recall_on_bad_training_pages": options,
            "pages_total": len(first), "pages_reread": len(chosen), "weights": model.weights,
            "answers_tested_in_sweep": len(truth)}
    write_json(out / "reliability.json", info)
    make_train_questions(cfg, test_docs)
    page_table.to_csv(out / "pages.csv", index=False)       # last: this file marks the knowledge bases as finished
    print(json.dumps(info, indent=1))
    print(table.round(3).to_string(index=False))
    return info, table


def make_train_questions(cfg, test_docs):
    """Questions for tuning: only from documents that contain no test question."""
    out, p2 = Path(cfg["out_dir"]), Path(cfg["phase2_dir"])
    rows = [r for r in (_clean(q, Counter()) for q in read_json(Path(cfg["data_dir"]) / "qas_v2.json")) if r]
    rows = sorted((r for r in rows if r["domain"] in cfg["domains"] and kb_name(r["doc_name"]) not in test_docs),
                  key=lambda r: str(r["id"]))
    train = stratified(rows, cfg["n_train"], random.Random(cfg["seed"] + 3))
    write_json(out / "subset_train.json", train)
    write_json(out / "subset_eval.json", read_json(p2 / "subset_eval.json"))
    write_json(out / "subset_meta.json", {**read_json(p2 / "subset_meta.json"), "n_train": len(train)})
    print(f"{len(train)} training questions:", dict(Counter(r["domain"] for r in train)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_phase3.yaml")
    run(load_config(ap.parse_args().config))

"""Compare each OCR engine with the clean reference text.

python -m phase2.quality       # writes runs/phase2/ocr/: pages.csv, summary.csv, answers.csv, worst_pages.csv

Left out: blank reference pages, and pages that are mostly Chinese (the engines run in English). CER can exceed 1 when an engine invents text, so read the medians first.
"""
import argparse
from pathlib import Path

import pandas as pd

from ohr.common import CJK, load_config, read_json

from .text import contains, evidence_pages, load_doc, page_scores, plain


def run(cfg):
    base = str(Path(cfg["data_dir"]) / "retrieval_base")
    engines = [c for c in cfg["conditions"] if c != "gt" and (Path(base) / c).is_dir()]
    names = [f"{d}/{f.name[:-5]}" for d in cfg["domains"] for f in sorted((Path(base) / "gt" / d).glob("*.json"))]
    qs = read_json(Path(cfg["out_dir"]) / "subset_eval.json")
    rows, answers = [], []
    for e in engines:
        for name in names:
            gt, ocr = load_doc(base, "gt", name), load_doc(base, e, name)
            if ocr is None or set(ocr) != set(gt):
                raise SystemExit(f"{e}/{name}: pages do not match the ground truth. Finish the OCR run first.")
            for p in gt:
                text = plain(gt[p])
                if text and len(CJK.findall(text)) < 0.1 * len(text):
                    rows.append({"engine": e, "domain": name.split("/")[0], "doc": name, "page": p,
                                 "blank": not plain(ocr[p]), **page_scores(gt[p], ocr[p])})
        for q in qs:
            gt, ocr = load_doc(base, "gt", q["doc_name"]), load_doc(base, e, q["doc_name"])
            if gt is None:
                continue
            clean, noisy = ("\n".join(d.get(p, "") for p in evidence_pages(q)) for d in (gt, ocr))
            if contains(q["answer"], clean):        # paraphrased answers cannot be tested this way
                answers.append({"engine": e, "id": q["id"], "evidence_source": q["evidence_source"],
                                "survived": contains(q["answer"], noisy), "cer": page_scores(clean, noisy)["cer"]})
    pages, ans = pd.DataFrame(rows), pd.DataFrame(answers)
    g = pages.groupby("engine")
    summary = pd.DataFrame({
        "pages": g.size(), "blank_pages": g["blank"].sum(),
        "cer_median": g["cer"].median(), "cer_mean": g["cer"].mean(), "wer_median": g["wer"].median(),
        "word_recall_median": g["word_recall"].median(), "word_recall_mean": g["word_recall"].mean(),
        "answer_survival": ans.groupby("engine")["survived"].mean(),
        "questions_tested": ans.groupby("engine").size()}).reindex(engines)
    out = Path(cfg["out_dir"]) / "ocr"
    out.mkdir(parents=True, exist_ok=True)
    pages.to_csv(out / "pages.csv", index=False)
    ans.to_csv(out / "answers.csv", index=False)
    summary.to_csv(out / "summary.csv")
    pages.sort_values("word_recall").groupby("engine").head(10).sort_values("engine").to_csv(
        out / "worst_pages.csv", index=False)
    print(summary.round(3).to_string())
    print("\nAnswer survival by evidence type")
    print(ans.pivot_table(index="evidence_source", columns="engine", values="survived").round(3).to_string())
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_phase2.yaml")
    run(load_config(ap.parse_args().config))

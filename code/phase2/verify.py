"""Score every answer twice: against the text the model saw, and against the clean text.

python -m phase2.verify        # needs a GPU; writes runs/phase2/claims.csv; rerunning scores only new answers

Detector: MiniCheck-Flan-T5-Large, called directly through transformers with the input format of its own inference.py.
Clean text = the ground-truth version of the retrieved pages + the evidence page(s) + the benchmark's evidence passage.
"""
import argparse
from pathlib import Path

import pandas as pd

from ohr.common import f1_em, load_config, read_json, read_jsonl

from .text import REFUSAL, contains, evidence_pages, load_doc

CHUNK_WORDS = 500               # MiniCheck's own default for this model


def to_claim(question, answer):
    return f'The answer to the question "{question}" is "{answer}".'


def split_words(text, size=CHUNK_WORDS):
    words = text.split(" ")     # split on spaces only, so line breaks and table rows survive
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def clean_text(q, chunks, base):
    """List of clean passages to check an answer against."""
    wanted = [(q["doc_name"], p) for p in evidence_pages(q)] + [(c["doc"], c["page"]) for c in chunks]
    parts = [q["evidence_context"]]
    for name, page in dict.fromkeys(wanted):
        text = (load_doc(base, "gt", name) or {}).get(page, "")
        if text.strip():
            parts.append(text)
    return parts


class MiniCheck:
    def __init__(self, batch_size=4):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        repo = "lytang/MiniCheck-Flan-T5-Large"
        self.torch, self.batch = torch, batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":         # reuse freed memory instead of growing into slow shared memory
            torch.cuda.set_per_process_memory_fraction(0.7)
        self.tok = AutoTokenizer.from_pretrained(repo)
        # bfloat16 and batches of 4: otherwise long texts overflow an 8 GB card, which then crawls
        self.model = AutoModelForSeq2SeqLM.from_pretrained(repo, dtype=torch.bfloat16).to(self.device).eval()

    def __call__(self, pairs):
        """pairs: [(document, claim)] -> probability that the document supports the claim."""
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))      # similar lengths together
        out = [0.0] * len(pairs)
        for s in range(0, len(order), self.batch):
            ids = order[s:s + self.batch]
            enc = self.tok([f"predict: {pairs[i][0]}{self.tok.eos_token}{pairs[i][1]}" for i in ids],
                           max_length=2048, truncation="longest_first", padding=True, pad_to_multiple_of=128,
                           return_tensors="pt").to(self.device)
            start = self.torch.zeros((len(ids), 1), dtype=self.torch.long, device=self.device)
            with self.torch.no_grad():
                logits = self.model(**enc, decoder_input_ids=start).logits[:, 0, [3, 209]]      # "0", "1"
            for i, p in zip(ids, logits.float().softmax(-1)[:, 1].tolist()):
                out[i] = p
            if s // self.batch % 100 == 0:
                print(f"  {s}/{len(order)}", flush=True)
        return out


def collect(cfg):
    """One row per generated answer, with the texts it will be checked against."""
    out, base = Path(cfg["out_dir"]), str(Path(cfg["data_dir"]) / "retrieval_base")
    rows = []
    for split in ("dev", "eval"):
        qs = read_json(out / f"subset_{split}.json")
        for cond in ["none"] + list(cfg["conditions"]):
            got = {r["id"]: r["chunks"] for r in read_jsonl(out / f"retrieved/{split}/{cond}.jsonl")}
            for model in cfg["models"]:
                gen = {r["id"]: r for r in read_jsonl(out / f"gen/{split}/{model}/{cond}.jsonl")}
                if len(gen) != len(qs):
                    raise SystemExit(f"{split}/{model}/{cond}: {len(gen)} of {len(qs)} answers. Finish generation first.")
                for q in qs:
                    chunks, a = got.get(q["id"], []), gen[q["id"]]["answer"]
                    rows.append({
                        "split": split, "model": model, "cond": cond, "id": q["id"], "doc": q["doc_name"],
                        "question": q["question"], "answer": a, "f1": f1_em(a, q["answer"])[0],
                        "refused": not a.strip() or bool(REFUSAL.search(a)),
                        "context": "\n\n".join(c["text"] for c in chunks), "clean": clean_text(q, chunks, base)})
    return pd.DataFrame(rows)


def score(df, checker):
    """Add p_* (MiniCheck) and s_* (string match) columns. Refusals make no claim and stay empty."""
    pairs, owner = [], []
    for i, r in enumerate(df.itertuples()):
        if r.refused:
            continue
        claim = to_claim(r.question, r.answer)
        if r.cond != "none":
            pairs.append((r.context, claim))
            owner.append((i, "p_context"))
        for part in r.clean:
            for piece in split_words(part):
                pairs.append((piece, claim))
                owner.append((i, "p_clean"))
    unique = list(dict.fromkeys(pairs))
    print(f"{len(df)} answers, {len(unique)} distinct checks")
    probs = dict(zip(unique, checker(unique)))
    best = {}
    for key, pair in zip(owner, pairs):
        best[key] = max(best.get(key, 0.0), probs[pair])
    df = df.copy()
    for col in ("p_context", "p_clean"):
        df[col] = [best.get((i, col)) for i in range(len(df))]
    df["s_context"] = [None if r.refused or r.cond == "none" else float(contains(r.answer, r.context))
                       for r in df.itertuples()]
    df["s_clean"] = [None if r.refused else float(any(contains(r.answer, c) for c in r.clean)) for r in df.itertuples()]
    return df


KEY = ["split", "model", "cond", "id"]


def run(cfg, checker=None):
    target = Path(cfg["out_dir"]) / "claims.csv"
    df = collect(cfg)
    old = pd.read_csv(target, keep_default_na=False, na_values={c: [""] for c in ("p_context", "p_clean", "s_context", "s_clean")}) \
        if target.exists() else None
    if old is not None:
        same = set(map(tuple, old[KEY + ["answer"]].astype(str).to_numpy()))
        df = df[[tuple(map(str, k)) not in same for k in df[KEY + ["answer"]].to_numpy()]]
    if df.empty:
        print("Every answer is already scored.")
        return old
    new = score(df.reset_index(drop=True), checker or MiniCheck()).drop(columns=["context", "clean"])
    if old is not None:
        new = pd.concat([old, new]).drop_duplicates(KEY, keep="last")
    new.to_csv(target, index=False)
    print(f"{len(new)} answers in {target}")
    return new


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_phase2.yaml")
    run(load_config(ap.parse_args().config))

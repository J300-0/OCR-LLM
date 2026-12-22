"""Retrieve top-k chunks once per knowledge-base condition and cache them.

Every generator then reads the same cached context, so differences between models
come from generation alone.

python -m ohr.retrieve --config config.yaml [--split eval|dev]
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import evidence_inclusion, load_config, read_json, write_jsonl


def load_chunks(cfg, cond, domain):
    """Chunk every page of every document in one domain of one condition.
    Chunks never cross a page boundary, so page numbers stay exact."""
    base = Path(cfg["data_dir"]) / "retrieval_base" / cond
    if not base.is_dir():
        have = sorted(p.name for p in base.parent.iterdir()) if base.parent.is_dir() else []
        sys.exit(f"{base} not found. Folders under retrieval_base/: {have}")
    folder = base / domain
    if not folder.is_dir():
        sys.exit(f"{folder} not found. Domain folders in {base.name}: {sorted(p.name for p in base.iterdir())}")
    size, chunks = cfg["chunk_chars"], []
    for f in sorted(folder.glob("*.json")):
        for page in read_json(f):
            text = page["text"] or ""
            for i in range(0, len(text), size):
                piece = text[i:i + size]
                if piece.strip():
                    chunks.append({"doc": f"{domain}/{f.stem}", "page": page["page_idx"], "text": piece})
    if not chunks:
        sys.exit(f"No text found in {folder}")
    return chunks


def _tok(s):
    return re.findall(r"\w+", s.lower())


def load_encoder(cfg):
    """BGE-M3 dense encoder. Imported lazily so BM25-only runs need neither torch nor sentence-transformers."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("BAAI/bge-m3", device=device, revision=cfg.get("embedder_revision"))
    model.max_seq_length = 1024
    if device == "cuda":
        model.half()
    return model


def search(chunks, queries, cfg, encoder=None):
    """Return, for each query, a list of (chunk_index, score) for the top-k chunks."""
    k = cfg["top_k"]
    if cfg["retriever"] == "bm25":
        from rank_bm25 import BM25Okapi

        bm25 = BM25Okapi([_tok(c["text"]) for c in chunks])
        sims = np.array([bm25.get_scores(_tok(q)) for q in queries])
    else:
        docs = encoder.encode([c["text"] for c in chunks], batch_size=16, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        qs = encoder.encode(queries, batch_size=32, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)
        sims = qs.astype(np.float32) @ docs.astype(np.float32).T
    top = np.argsort(-sims, axis=1)[:, :k]
    return [[(int(j), float(sims[i, j])) for j in top[i]] for i in range(len(queries))]


def run(cfg, split="eval", conds=None):
    out = Path(cfg["out_dir"])
    questions = read_json(out / f"subset_{split}.json")
    by_domain = defaultdict(list)
    for q in questions:
        by_domain[q["domain"]].append(q)

    encoder = load_encoder(cfg) if cfg["retriever"] != "bm25" else None
    for cond in conds or cfg["conditions"]:
        target = out / "retrieved" / split / f"{cond}.jsonl"
        if target.exists():
            print(f"[{cond}] cached, skipping")
            continue
        rows = {}
        for domain, qs in by_domain.items():
            chunks = load_chunks(cfg, cond, domain)
            hits = search(chunks, [q["question"] for q in qs], cfg, encoder)
            for q, hit in zip(qs, hits):
                got = [{**chunks[j], "score": s} for j, s in hit]
                rows[q["id"]] = {
                    "id": q["id"], "cond": cond, "chunks": got,
                    "evidence_lcs": evidence_inclusion(q["evidence_context"], "\n".join(c["text"] for c in got)),
                }
            print(f"[{cond}] {domain}: {len(chunks)} chunks, {len(qs)} questions")
        write_jsonl(target, [rows[q["id"]] for q in questions])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", default="eval", choices=["eval", "dev"])
    ap.add_argument("--conds", nargs="*", help="only these conditions (default: all in the config)")
    a = ap.parse_args()
    run(load_config(a.config), a.split, a.conds)

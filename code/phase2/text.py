"""Text helpers and page lookup shared by the Phase 2 steps."""
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import jiwer

from ohr.common import ABSTAIN, read_json

from .ocr import aliases

REFUSAL = re.compile(r"(cannot|can't|unable to) answer|" + ABSTAIN.pattern, re.I)
MAX_PAGE_CHARS = 20000          # one glitched ground-truth page holds 11.7 million characters; the next longest, 10,015


def plain(s):
    """Remove markup from both sides, so an engine is not punished for lacking table tags."""
    s = re.sub(r"<[a-zA-Z/][^>]*>", " ", s)
    s = re.sub(r"[|#*_`$\\{}]", " ", s)
    s = re.sub(r"-{3,}", " ", s)
    return " ".join(s.lower().split())


def contains(answer, text):
    """Whole words or numbers only: '6' must not match inside '36.0'."""
    tokens = [re.escape(t) for t in plain(answer).strip(" .").split()]
    if not tokens:
        return False
    return re.search(r"(?<![\w.])" + r"\s*".join(tokens) + r"(?!\w|\.\d)", plain(text)) is not None


def page_scores(gt, ocr):
    g, o = plain(gt), plain(ocr)
    gw, ow = Counter(g.split()), Counter(o.split())
    return {"cer": jiwer.cer(g, o), "wer": jiwer.wer(g, o),
            "word_recall": sum((gw & ow).values()) / sum(gw.values())}


@lru_cache(maxsize=None)
def load_doc(base, cond, name):
    """{page number: text}, or None if the document is not in this knowledge base."""
    for a in aliases(name):
        f = Path(base) / cond / f"{a}.json"
        if f.exists():
            return {p["page_idx"]: (p["text"] or "")[:MAX_PAGE_CHARS] for p in read_json(f)}
    return None


def evidence_pages(q):
    e = q["evidence_page_no"]
    return e if isinstance(e, list) else [e]


def is_evidence(chunk, q):
    return chunk["doc"] in aliases(q["doc_name"]) and chunk["page"] in evidence_pages(q)

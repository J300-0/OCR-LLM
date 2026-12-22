"""Shared helpers: config and file IO, plus the metrics every stage uses."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import yaml

# Chinese/Japanese/Korean characters. Questions containing them are excluded from
# the subset because token-level F1 on whitespace tokens is meaningless for them.
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")

# Heuristic for "the model declined to answer". A proxy only, not a hallucination detector.
ABSTAIN = re.compile(
    r"not answerable|unanswerable|cannot be (determined|answered|found)|can't be (determined|answered)"
    r"|no (relevant )?information|not (provided|mentioned|specified|available|found|stated)"
    r"|insufficient|i (do not|don't) know|unknown",
    re.I,
)


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    """Write via a temp file so a crash never leaves a half-written file that looks finished."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- metrics

def norm_tokens(s):
    """SQuAD-style normalisation, but keeping decimal points and dropping thousands separators,
    so '1,234' == '1234' and '842.5' stays one token."""
    s = str(s).lower()
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"[^\w\s.]", " ", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)
    return [t for t in s.split() if t not in ("a", "an", "the")]


def f1_em(pred, gold):
    p, g = norm_tokens(pred), norm_tokens(gold)
    em = float(p == g)
    if not p or not g:
        return float(p == g), em
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0, em
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec), em


def _words(s):
    return re.findall(r"\w+", str(s).lower())


def lcs_len(a, b):
    """Longest common subsequence of two token lists (two-row dynamic programme)."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def evidence_inclusion(evidence, retrieved):
    """Fraction of the gold evidence's words that appear, in order, inside the retrieved text.
    1.0 means the evidence is fully present. Word-level LCS, so OCR noise lowers it gradually."""
    ev = _words(evidence)
    return lcs_len(ev, _words(retrieved)) / len(ev) if ev else 0.0


def extract_answer(text):
    """Return (answer, tag_found). The prompt asks for <response>...</response>."""
    found = re.findall(r"<response>(.*?)</response>", text, flags=re.S | re.I)
    if found:
        return found[-1].strip(), True
    unclosed = re.search(r"<response>(.*)", text, flags=re.S | re.I)
    if unclosed:
        return unclosed.group(1).strip(), True
    return text.strip(), False

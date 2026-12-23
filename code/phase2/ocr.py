"""Run one OCR engine over every page of the Phase 1 knowledge base.

python -m phase2.ocr check                                 # are all PDFs there, with matching page counts?
python -m phase2.ocr tesseract --workers 6
python -m phase2.ocr ppocr      --limit 20                 # pilot: about 20 pages, to runs/phase2/pilot/

Writes data/retrieval_base/<engine>/<domain>/<doc>.json, the layout Phase 1 reads. Finished documents are skipped.
A failed page is saved with empty text and an "error" field. This file imports no Phase 1 code, so it also runs in
the separate PaddleOCR environment.
"""
import argparse
import io
import json
import re
import sys
import tempfile
import threading
import time
from importlib.metadata import version
from itertools import groupby
from multiprocessing import Pool
from pathlib import Path

import pymupdf
from PIL import Image

DOMAINS = ["law", "administration", "textbook"]
DPI, MAX_EDGE = 300, 4000       # MAX_EDGE only affects pages larger than about A4
Image.MAX_IMAGE_PIXELS = None


def aliases(name):
    """Some textbook files are called jiaocai_* in one place and textbook_* in another."""
    return [name, name.replace("textbook/textbook_", "textbook/jiaocai_"),
            name.replace("textbook/jiaocai_", "textbook/textbook_")]


def find_sources(gt_root, pdf_root, domains=DOMAINS):
    """[(doc name, source file or None, page numbers)] for every ground-truth document."""
    index = {}
    for f in Path(pdf_root).rglob("*"):
        if f.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg"):
            index[f"{f.parent.name}/{f.name[:-len(f.suffix)]}"] = f
    out = []
    for d in domains:
        for g in sorted((Path(gt_root) / d).glob("*.json")):
            name = f"{d}/{g.name[:-5]}"
            pages = [p["page_idx"] for p in json.loads(g.read_text(encoding="utf-8"))]
            out.append((name, next((index[a] for a in aliases(name) if a in index), None), pages))
    return out


def render(path, pages):
    """Turn pages into images. This throws away any embedded text, so the OCR is really tested."""
    with pymupdf.open(path) as doc:
        for i in pages:
            page = doc[i]
            longest = max(page.rect.width, page.rect.height) / 72
            pix = page.get_pixmap(dpi=int(min(DPI, MAX_EDGE / longest)), alpha=False)
            yield i, Image.open(io.BytesIO(pix.tobytes("png")))


# ---------------------------------------------------------------- engines: each returns a function image -> text

def tesseract():
    import pytesseract
    return lambda img: pytesseract.image_to_string(img, lang="eng", config="--psm 3")


def ppocr():
    import numpy as np
    from paddleocr import PaddleOCR
    engine = PaddleOCR(lang="en", use_doc_orientation_classify=False, use_doc_unwarping=False,
                       use_textline_orientation=False)
    # ascontiguousarray: OpenCV copies a reversed view once per text line, which made pages about 3 times slower
    return lambda img: "\n".join(t for r in engine.predict(np.ascontiguousarray(np.array(img.convert("RGB"))[:, :, ::-1]))
                                 for t in r["rec_texts"])


def paddle_vl():
    import numpy as np
    from paddleocr import PaddleOCRVL
    # The model runs in llama-server (PaddlePaddle's own GGUF, not quantised): inside Paddle it does not fit in 8 GB
    engine = PaddleOCRVL(pipeline_version="v1.6", vl_rec_backend="llama-cpp-server",
                         vl_rec_server_url="http://127.0.0.1:8084/v1")

    engine.paddlex_pipeline.batch_sampler.batch_size = 8        # start on the first 8 pages instead of waiting for 64

    def many(images, window=24):
        """Yield one text per image, in order. Pages overlap inside the pipeline, so the GPU does not wait for slow ones."""
        room, stopped = threading.Semaphore(window), threading.Event()          # at most `window` pages in memory

        class Pages(list):                      # the pipeline wants a list, but only loops over it
            def __iter__(self):
                for img in images:
                    while not room.acquire(timeout=0.5):
                        if stopped.is_set():
                            return
                    yield np.ascontiguousarray(np.array(img.convert("RGB"))[:, :, ::-1])

        try:
            for r in engine.predict_iter(Pages()):         # predict() would collect everything first
                with tempfile.TemporaryDirectory() as out:
                    r.save_to_markdown(save_path=out, pretty=False)     # pretty adds ~60 characters of CSS per table cell
                    found = sorted(Path(out).rglob("*.md"))
                    if not found:
                        raise RuntimeError("PaddleOCR-VL wrote no markdown file")
                    text = "\n\n".join(f.read_text(encoding="utf-8") for f in found)
                room.release()
                yield re.sub(r"!\[\]\(imgs/[^)]*\)", "", text)     # links to cropped pictures, which are not kept
        finally:
            stopped.set()

    def read(img):
        return next(many([img]))
    read.many = many
    return read

ENGINES = {"tesseract": tesseract, "ppocr": ppocr, "paddle_vl": paddle_vl}
_read = None


def _load(engine):
    global _read
    _read = ENGINES[engine]()


def ocr_doc(job):
    name, src, pages, target = job
    rows = []
    for i, img in render(src, pages):
        start = time.perf_counter()
        try:
            row = {"page_idx": i, "text": _read(img)}
        except Exception as e:
            row = {"page_idx": i, "text": "", "error": repr(e)}
        rows.append({**row, "seconds": round(time.perf_counter() - start, 3)})
    save(target, rows)
    return name, rows


def save(target, rows):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)


def ocr_docs_streamed(jobs):
    """Like ocr_doc for many documents, but the engine sees all pages as one stream. "seconds" is the time between pages."""
    pages = [(job, i) for job in jobs for i in job[2]]
    rows, pos = {}, 0

    def images(todo):
        for _, group in groupby(todo, key=lambda x: x[0][0]):
            group = list(group)
            for _, img in render(group[0][0][1], [i for _, i in group]):
                yield img

    def results():                              # one per page; after an error, read that page alone and carry on
        while pos < len(pages):
            try:
                for text in _read.many(images(pages[pos:])):
                    yield {"text": text}
            except Exception:
                try:
                    yield {"text": _read(next(images(pages[pos:pos + 1])))}
                except Exception as e:
                    yield {"text": "", "error": repr(e)}

    last = time.perf_counter()
    for res in results():
        (name, _, numbers, target), i = pages[pos]
        pos += 1
        now = time.perf_counter()
        done = rows.setdefault(name, [])
        done.append({"page_idx": i, **res, "seconds": round(now - last, 3)})
        last = now
        if len(done) == len(numbers):
            save(target, done)
            yield name, rows.pop(name)

def check(sources):
    """Print problems and return how many documents cannot be used."""
    bad = 0
    for name, src, pages in sources:
        problem = "no PDF found"
        if src:
            with pymupdf.open(src) as doc:
                problem = f"PDF has {len(doc)} pages, ground truth has {len(pages)}" if len(doc) != len(pages) else ""
        if problem:
            bad += 1
            print(f"  {name}: {problem}")
    print(f"{len(sources)} documents, {sum(len(s[2]) for s in sources)} pages, {bad} with problems")
    return bad


def run(engine, sources, out_root, workers=1, limit=None):
    out_root = Path(out_root)
    if any(src is None for _, src, _ in sources):
        sys.exit("Some PDFs are missing. Run `python -m phase2.ocr check` first.")
    if limit:                                   # spread the pilot over all domains
        by_domain = [[s for s in sources if s[0].startswith(d + "/")] for d in DOMAINS]
        mixed = [s for group in zip(*by_domain) for s in group]
        sources, total = [], 0
        for name, src, pages in mixed:
            if total >= limit:
                break
            take = pages[:min(3, limit - total)]
            sources.append((name, src, take))
            total += len(take)
    jobs = [(n, s, p, out_root / f"{n}.json") for n, s, p in sources]
    todo = [j for j in jobs if not j[3].exists()]
    print(f"[{engine}] {len(jobs) - len(todo)} documents done, {len(todo)} to go")
    pages = errors = 0
    start = time.perf_counter()
    if workers > 1:
        pool = Pool(workers, _load, (engine,))
        results = pool.imap_unordered(ocr_doc, todo)
    else:
        if todo:
            _load(engine)
        results = ocr_docs_streamed(todo) if engine == "paddle_vl" else map(ocr_doc, todo)
    for n, (name, rows) in enumerate(results, 1):
        pages += len(rows)
        for r in rows:
            if "error" in r:
                errors += 1
                print(f"  FAILED {name} page {r['page_idx']}: {r['error']}")
        if n % 25 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)} documents, {(time.perf_counter() - start) / pages:.2f} s per page", flush=True)
    if workers > 1:
        pool.close()
        pool.join()
    if todo:
        meta = {"engine": engine, "dpi": DPI, "max_edge": MAX_EDGE, "python": sys.version.split()[0],
                "pages_this_run": pages, "failed_pages_this_run": errors, "workers": workers,
                "wall_seconds_this_run": round(time.perf_counter() - start, 1)}
        if engine == "tesseract":
            import pytesseract
            meta["tesseract"] = str(pytesseract.get_tesseract_version())
        else:
            meta.update({p: version(p) for p in ("paddleocr", "paddlex")})
        with (out_root / "ocr_runs.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(meta) + "\n")
    print(f"[{engine}] finished: {pages} pages, {errors} failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["check", *ENGINES])
    ap.add_argument("--pdfs", default="data/pdfs")
    ap.add_argument("--base", default="data/retrieval_base")
    ap.add_argument("--workers", type=int, default=1, help="use more than 1 only for tesseract")
    ap.add_argument("--limit", type=int, help="pilot: OCR about this many pages into runs/phase2/pilot/")
    a = ap.parse_args()
    found = find_sources(Path(a.base) / "gt", a.pdfs)
    if a.engine == "check":
        sys.exit(1 if check(found) else 0)
    run(a.engine, found, Path("runs/phase2/pilot" if a.limit else a.base) / a.engine, a.workers, a.limit)

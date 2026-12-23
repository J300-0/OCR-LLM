# Phase 2: how to run it

Phase 2 adds the `phase2/` package, `config_phase2.yaml`, `run_phase2.ps1` and `tests/test_phase2.py`. No Phase 1 file
is edited, and Phase 1 results are only read. Retrieval, generation and F1 scoring reuse the Phase 1 code unchanged.

Run everything from the `code/` folder in PowerShell.

## 1. Set up (once)

```powershell
git tag phase1-final                                     # marks the committed Phase 1 version
Add-Content .gitignore ".venv-paddle/"

# Main environment
.\.venv\Scripts\python.exe -m pip install pymupdf pytesseract pillow jiwer matplotlib
scoop install tesseract tesseract-languages              # the first has no English data; open a new terminal afterwards
tesseract --list-langs                                   # must list eng

# PDFs (1.5 GB)
hf download opendatalab/OHR-Bench pdfs.zip --repo-type dataset --local-dir ohr_raw
7z x ohr_raw\pdfs.zip -odata\pdfs
# Then rename two PDFs in data\pdfs\textbook to match the shortened ground-truth names:
#   Goursat_-_Mathematical_Analysis_Vol3.pdf_304.pdf and Helgason_-_Differential_Geometry.pdf_143.pdf

# PaddleOCR gets its own Python 3.12, because PaddlePaddle's Windows guide lists Python 3.9 to 3.13 and .venv is 3.14
scoop bucket add versions
scoop install versions/python312
python312 -m venv .venv-paddle
.\.venv-paddle\Scripts\python.exe -m pip install paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
.\.venv-paddle\Scripts\python.exe -m pip install -U "paddleocr[doc-parser]>=3.6.0" setuptools pymupdf pillow nvidia-cudnn-cu12==9.9.0.52
scoop reset python                                       # python312 puts itself first on PATH; this puts 3.14 back

# PaddleOCR-VL runs in llama-server, because inside Paddle it does not fit in 8 GB. This is PaddlePaddle's own GGUF.
hf download PaddlePaddle/PaddleOCR-VL-1.6-GGUF --local-dir tools\PaddleOCR-VL-1.6-GGUF

.\.venv\Scripts\python.exe -m pytest -q                  # should end without failures
```

## 2. OCR

```powershell
.\run_phase2.ps1 check       # every PDF found, page counts equal to the ground truth
.\run_phase2.ps1 pilot       # about 20 pages per engine, saved in runs\phase2\pilot
```

**Look before you continue.** Open a few pilot files beside their PDFs. The pilot prints seconds per page; the full run
is 3,206 pages per engine, so multiply. On the RTX 4060 Laptop PP-OCR takes about 3 s per page and PaddleOCR-VL about 2 s,
because PaddleOCR-VL reads up to 16 pieces of text at once.

```powershell
.\run_phase2.ps1 ocr -Workers 6
.\run_phase2.ps1 quality     # runs\phase2\ocr\summary.csv
```

**Stop here and look again.** If answer survival is nearly the same for all three engines, clean page images are too
easy to separate them. Decide whether to add a degraded condition before using GPU time on generation.

## 3. Generate

```powershell
.\run_phase2.ps1 generate
```

Up to 10,548 answers: 5,418 for the main test, 1,530 for the dev questions and at most 3,600 for the abstention test. At the
Phase 1 speed of 0.7 to 0.8 seconds per answer that is a little over two hours, plus retrieval. Each model first
repeats 20 Phase 1 questions; the run stops if more than 2 answers changed.

## 4. Detect and label

```powershell
.\run_phase2.ps1 verify      # downloads MiniCheck-Flan-T5-Large the first time
```

This also writes `runs\phase2\labels\person_A.csv` (390 rows) and `person_B.csv` (130 of the same rows). The first 300 rows
are a random sample. The other 90 are all wrong answers given from OCR text, 60 of them caused by the OCR, because the random
rows hold only 18 of those. Two people fill the sheets in **separately**. For each row:

- `supported_by_context`: 1 if `context` supports the answer to the question, else 0.
- `supported_by_clean`: the same question for `clean_text`.
- Judge only what the text says, not what you know. Wrong units or a wrong row count as 0. Different wording of the same
  fact counts as 1.
- If the answer says that the text does not contain the information, use 1 when that is true of the text and 0 when it is not.
- Do not open `key.csv` until both sheets are finished.

## 5. Results

```powershell
.\run_phase2.ps1 judge       # optional: Qwen3.5-9B as a third detector
.\run_phase2.ps1 results
```

`results` needs both label sheets. Before they are filled in, this writes the same tables to `runs\phase2\results_provisional\`,
using MiniCheck at its default threshold and without `corrected.csv`:

```powershell
.\.venv\Scripts\python.exe -m phase2.analyse
```

Charts of all three phases in R (the Phase 3 ones appear once its results exist) (`scoop install r`, then `install.packages("ggplot2")`), saved in `runs\phase2\charts\`:

```powershell
& "$env:USERPROFILE\scoop\apps\r\current\bin\x64\Rscript.exe" phase2\charts.R
```

| File in `runs\phase2\` | What it answers |
|---|---|
| `ocr\summary.csv` | How good is each OCR engine? |
| `report_eval\` | F1 per model and engine, same format as Phase 1 |
| `labels\detectors.csv` | Can the detector be trusted? |
| `results\attribution.csv`, `.png` | Did the OCR or the model cause the error? |
| `results\corrected.csv` | Unsupported rates, corrected for detector mistakes |
| `results\effects.csv` | Differences between engines, with intervals |
| `results\gate.csv`, `risk_coverage.png` | Does blocking unsupported answers help? |
| `results\gate_errors.csv` | Does the gate catch errors that the OCR caused as often as other errors? |
| `labels\error_check.csv` | The same question, answered with the human labels |
| `results\predictors.csv` | Does answer survival predict correctness better than CER? |
| `abstain\summary.csv` | Does the model admit it cannot answer? |

The rates in `attribution.csv` are what the detector reports. Quote a hallucination rate only together with
`corrected.csv` and `detectors.csv`.

`attribution.csv` cannot be used to judge the gate. Both use the same check of the retrieved text, so the gate would remove all
`model_hallucination` and no `ocr_propagated` by definition. `gate_errors.csv` avoids this: an error counts as caused by the
OCR when the same model answers correctly with the clean text. Also, 3 to 4% of answers count as `ocr_propagated` even with
the clean text, which is detector noise.

## Choices to state in the paper

- One claim per answer, because the answers are only a few words long.
- `ocr_propagated` means the text the model saw supports the answer and the clean text does not. The clean text is the
  reference version of the same pages, plus the evidence page.
- The 90 added rows are used for `error_check.csv` only, never for the detector's accuracy or threshold.
- The detector and its threshold are chosen on dev labels only. String match can win over MiniCheck; the output says which.
- The abstention test uses its own prompt for both arms, because the Phase 1 prompt never offered a way to decline.
- Yes/no questions cannot be screened by string match, so a few "removed" questions may still be answerable.
- OCR quality leaves out blank reference pages and pages that are mostly Chinese.
- PaddleOCR-VL-1.6 ran through llama.cpp with the vendor's unquantised GGUF, not inside Paddle.
- PaddleOCR-VL ran with its default settings, which skip the text inside charts. Its low chart score reflects that setting.
- MiniCheck ran in bfloat16 to fit an 8 GB card. On 300 random checks, 1 verdict differed from full precision.
- PaddleOCR-VL writes tables as HTML. The CSS its "pretty" export adds to every cell is switched off, and links to cropped pictures are removed. The markup is kept, so it takes up part of each 1,024-character chunk.
- One reference page in the dataset holds 11.7 million characters. Quality and claim checks use its first 20,000.
- Llama's answers keep the Phase 1 rule: when it gives several, the last one counts.

## What has been tested

43 tests run the pipeline on small generated PDFs with real Tesseract, planted errors and mock models. The MiniCheck
wrapper gives the same numbers as the published recipe on a tiny random model. Not tested: the real PDFs, PaddleOCR,
the real MiniCheck weights and `run_phase2.ps1` on Windows (it was checked in PowerShell 7 on Linux with stand-ins).

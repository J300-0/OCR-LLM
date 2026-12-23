# Phase 3: the risk-adaptive framework

Phases 1 and 2 measure the problem. Phase 3 builds the system the project proposal describes and tests whether it
helps. It adds `phase3/`, `config_phase3.yaml`, `run_phase3.ps1` and `tests/test_phase3.py`. Nothing in Phases 1 and 2
is edited.

## How it works

1. **Reliability.** Every Tesseract page gets a score for how likely it was badly read. The score uses only the OCR
   text: the share of known words, stray symbols, single characters and so on. No clean text is needed.
2. **Selective re-reading.** The least reliable 20% of pages are read again by a second engine.
3. **Reliability-aware retrieval.** Passages from unreliable pages are ranked lower, if that helps on training questions.
4. **Risk prediction.** Each answer gets a chance of being wrong, from its support in the retrieved text, the retrieval
   scores and the reliability of its pages.
5. **Abstention.** The riskiest answers are replaced by "cannot answer".

Everything is tuned on 300 questions from documents that contain no test question.

## Run it

Before you start, run Phase 2 up to `verify`. Only one job should use the GPU at a time.

The hand labels can come later. Until Phase 2's `results` stage has used them, `results` here writes to
`runs\phase3\results_provisional\`: the "wrong" figures are already final, but the "unsupported" figures use a detector
nobody has checked. When the labels are done, run Phase 2's `results` and then this `results` again.

```powershell
.\.venv\Scripts\python.exe -m pytest -q      # all tests should pass
.\run_phase3.ps1 reliability                 # about a minute, CPU only
.\run_phase3.ps1 generate                    # 4,512 answers, or 6,318 if step 3 helps
.\run_phase3.ps1 verify
.\run_phase3.ps1 results
```

At the Phase 1 speed of 0.7 to 0.8 seconds per answer, `generate` takes about an hour to an hour and a half, plus
retrieval.

`reliability` freezes the new knowledge bases. To change the budget or the engines later, delete `runs\phase3` and the
folders `adaptive` and `random` in `data\retrieval_base` yourself, then start again.

## What the results answer

| File in `runs\phase3\` | Question |
|---|---|
| `reliability.json` | Can badly read pages be found without the clean text? Which second engine was chosen? |
| `sweep.csv`, `results\sweep.png` | How many pages must be re-read? |
| `retrieval.json` | Does reliability help ranking? A weight of 0 means no |
| `results\effects.csv` | Does re-reading improve answers? Does it beat re-reading random pages? |
| `results\risk.csv`, `results\risk_coverage.png` | Does the risk score beat the Phase 2 gate? |
| `results\headline.csv` | The whole framework against plain RAG: Hr = (Hb - Hp) / Hb x 100 |
| `results\rereading.csv` | What does re-reading add when every system uses the same risk score? |
| `results\systems.csv` | Every combination, for the ablation table |

**Read `headline.csv` with care.** Declining to answer always lowers the number of wrong answers. The framework is only
useful if `reduction_percent` is clearly above `reduction_if_declining_at_random`. Also compare it with
`reduction_without_rereading`, which is the risk score on plain Tesseract text: the fall in wrong answers comes from declining,
and re-reading shows up as more correct answers instead (`rereading.csv`). Always report `correct_framework`
beside it, because declining also loses correct answers.

## Comparisons fixed in advance

1. `adaptive minus tesseract`: does re-reading help?
2. `adaptive minus random`: does choosing the pages matter?
3. `adaptive minus` the second engine: what is lost by re-reading only 20%?
4. Risk score against the Phase 2 gate, by AUROC.

Everything else is exploratory.

## Demo

```powershell
.\.venv\Scripts\python.exe -m pip install streamlit
.\.venv\Scripts\python.exe -m streamlit run demo.py
```

It replays the saved answers question by question: plain Tesseract beside the framework.

## Choices to state in the paper

- A page counts as badly read when fewer than 80% of its words were recovered.
- The 20% budget was fixed before any Phase 3 answer was generated. However, the page scores and the sweep had already
  been looked at on the test documents while the code was being designed.
- The budget applies separately to test and training documents.
- The second engine is the one that reads the badly read training pages best.
- "Wrong" means F1 below 0.5. "Unsupported" is a count by the Phase 2 detector, not by hand.
- Tesseract's own confidence values are not used, because Phase 2 did not save them.
- The proposal names Unlimited-OCR for re-reading. This uses the engines already run in Phase 2 instead.

## What has been tested

The tests plant damaged pages and check that they are found, re-read exactly and lead to repaired answers. Seven
deliberate errors in the code are all caught. The `reliability` step also ran on the real OCR output with PaddleOCR as
the second engine. Not tested: real answers, the real detector model and `run_phase3.ps1` on Windows (checked in
PowerShell 7 on Linux with stand-ins).

# OCR-LLM: when bad OCR makes language models give wrong answers

Many question-answering systems read scanned documents with OCR, search the text, and let a language model answer from
what they find. When the OCR misreads a page, the model can give a wrong answer that sounds right.

This project measures how much that happens, then builds and tests a system that reduces it. Everything runs on one
laptop with an 8 GB graphics card.

## How it works

![Diagram: pages are read with Tesseract, scored for reliability, and the riskiest 20% are read again with PaddleOCR-VL. The question is matched to two passages, a language model drafts an answer, and a risk score decides whether to give it or say "cannot answer".](docs/how-it-works.svg)

**A. Read the documents**

1. **Fast OCR.** Tesseract reads every page.
2. **Reliability score.** Each page gets a chance of being badly read. The score uses only the OCR text, such as the share
   of known words and stray symbols, so it also works where no correct version exists.
3. **Second reading.** PaddleOCR-VL, a stronger engine, reads the riskiest 20% of pages again.

**B. Answer a question**

4. **Find passages.** BGE-M3 finds the two passages that best match the question. Passages from risky pages rank slightly
   lower.
5. **Language model.** Llama 3.1 8B, Qwen2 7B or Qwen3.5 9B drafts an answer from those passages.

**C. Check it before replying**

6. **Support check.** MiniCheck estimates whether the passages back up the answer.
7. **Risk score.** This combines the support, the search match, the reliability of the pages and the answer length. The
   riskiest answers are replaced by "cannot answer".

The scores and limits are tuned on 300 questions from documents that contain no test question.

## The three phases

| Phase | Question | Guide |
|---|---|---|
| 1 | How much does ready-made OCR noise hurt, and do newer models cope better? | [code/README.md](code/README.md) |
| 2 | What do real OCR engines do, and who causes the errors, the OCR or the model? | [code/PHASE2.md](code/PHASE2.md) |
| 3 | Does the system in the diagram help? | [code/PHASE3.md](code/PHASE3.md) |

## Results so far

The test uses 602 questions about law, administration and textbook documents from
[OHR-Bench](https://huggingface.co/datasets/opendatalab/OHR-Bench).

**Better OCR gives better answers.** These are F1 scores, from 0 to 1, where higher is better:

| Text given to the model | Llama 3.1 8B | Qwen2 7B | Qwen3.5 9B |
|---|---|---|---|
| None | 0.12 | 0.19 | 0.21 |
| Tesseract | 0.35 | 0.38 | 0.52 |
| PP-OCR | 0.41 | 0.43 | 0.57 |
| PaddleOCR-VL | 0.39 | 0.45 | 0.59 |
| Correct text | 0.42 | 0.48 | 0.63 |

**Holding back risky answers removes wrong ones, and re-reading risky pages adds correct ones.** The first row is plain
Tesseract with every answer given. The other two use the same risk score. All figures are shares of the 602 questions:

| | Llama 3.1 8B | Qwen2 7B | Qwen3.5 9B |
|---|---|---|---|
| Tesseract, every answer given | 35% correct, 61% wrong | 35% correct, 62% wrong | 52% correct, 36% wrong |
| Tesseract with the risk score | 32% correct, 42% wrong | 33% correct, 40% wrong | 47% correct, 21% wrong |
| Full system, with re-reading | 35% correct, 45% wrong | 38% correct, 42% wrong | 54% correct, 22% wrong |

The full system gives 27% (Llama), 32% (Qwen2) and 39% (Qwen3.5) fewer wrong answers than plain Tesseract. That fall comes
from the risk score, not from re-reading: the risk score alone gives 32%, 35% and 43%, but it answers fewer questions (68% to
74%, against 76% to 81%). Re-reading adds 2.8, 5.5 and 7.0 percentage points of correct answers, with about as many wrong
ones.

![Chart: reduction in wrong and unsupported answers for the framework, for the risk score without re-reading and for holding back answers at random](code/runs/phase2/charts/15_fewer_wrong_answers.png)

What to keep in mind:

- The **unsupported** figures are provisional. They come from an automatic checker that still has to be compared with
  labels made by two people.
- Choosing risky pages was clearly better than choosing random ones only for Qwen3.5.
- Ranking risky pages lower made no difference that we could measure.
- Reading every page with PaddleOCR-VL scores 0.02 F1 higher than the full system for all three models, but these gaps could
  be chance. By the logged times it needs about 1.9 seconds per page, against about 0.8 for Tesseract plus re-reading 20%.
- The support check does not have a general blind spot for errors that the OCR caused. It catches them more often than other
  errors for Qwen3.5, and less often for Qwen2 and Llama with PaddleOCR-VL.

All 17 charts are in [code/runs/phase2/charts](code/runs/phase2/charts).

## Run it

You need Windows with PowerShell, Python and an NVIDIA graphics card. The documents and models are not in this repository.
The guides above explain how to download them and set everything up. The scripts expect the three language models in Ollama's model folder and llama.cpp in
`code/tools`. Then, from the `code` folder, run the phases in order:

```powershell
.\run_all.ps1
.\run_phase2.ps1 check       # then pilot, ocr, quality, generate, verify, results
.\run_phase3.ps1 reliability # then generate, verify, results
```

To look through single questions, open the demo. It replays the saved answers, so it works without the documents, the models
or a graphics card:

```powershell
pip install streamlit numpy pandas requests pyyaml scikit-learn matplotlib pymupdf pillow jiwer
streamlit run demo.py
```

## What is where

| Folder | Contents |
|---|---|
| `code/ohr` | Phase 1: choosing questions, search, answering, scoring |
| `code/phase2` | Real OCR, support checks, labels, charts |
| `code/phase3` | Reliability score, second reading, risk score |
| `code/demo.py` | Demo that follows one question through the system |
| `code/runs` | Saved answers, tables and charts |
| `code/tests` | Automatic tests |
| `Major Project` | Project idea and background notes |

## Credits

The project builds on the paper [OCR Hinders RAG](https://arxiv.org/abs/2412.02592) and its OHR-Bench dataset, which is for
research use only.

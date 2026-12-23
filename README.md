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

**The full system gives fewer wrong answers** than Tesseract with every answer given:

| | Llama 3.1 8B | Qwen2 7B | Qwen3.5 9B |
|---|---|---|---|
| Fewer wrong answers | 27% | 32% | 39% |
| Same number of answers held back at random | 17% | 17% | 14% |
| Questions still answered | 80% | 81% | 76% |
| Correct answers, before and after | 35% and 35% | 35% and 38% | 52% and 54% |

![Chart: reduction in wrong and unsupported answers for each model, compared with holding back answers at random](code/runs/phase2/charts/15_fewer_wrong_answers.png)

What to keep in mind:

- The **unsupported** figures are provisional. They come from an automatic checker that still has to be compared with
  labels made by two people.
- Re-reading the risky pages improved F1 for all three models. Choosing risky pages was clearly better than choosing
  random ones only for Qwen3.5.
- Ranking risky pages lower made no clear difference.

All 16 charts are in [code/runs/phase2/charts](code/runs/phase2/charts).

## Run it

You need Windows with PowerShell, Python and an NVIDIA graphics card. The documents and models are not in this repository.
The guides above explain how to download them and set everything up. The scripts expect the three language models in Ollama's model folder and llama.cpp in
`code/tools`. Then, from the `code` folder, run the phases in order:

```powershell
.\run_all.ps1
.\run_phase2.ps1 check       # then pilot, ocr, quality, generate, verify, results
.\run_phase3.ps1 reliability # then generate, verify, results
```

## What is where

| Folder | Contents |
|---|---|
| `code/ohr` | Phase 1: choosing questions, search, answering, scoring |
| `code/phase2` | Real OCR, support checks, labels, charts |
| `code/phase3` | Reliability score, second reading, risk score |
| `code/runs` | Saved answers, tables and charts |
| `code/tests` | Automatic tests |
| `Major Project` | Project idea and background notes |

## Credits

The project builds on the paper [OCR Hinders RAG](https://arxiv.org/abs/2412.02592) and its OHR-Bench dataset, which is for
research use only.

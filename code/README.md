# OHR-Bench Phase 1: how much does OCR noise hurt, and does a newer generator cope better?

Builds on *OCR Hinders RAG* (arXiv 2412.02592). It takes OHR-Bench's ready-made noisy knowledge bases
(ground truth, formatting noise, semantic noise), retrieves once per knowledge base, then asks several LLMs
the same questions with the same retrieved text. The report compares how much each model's answer quality
falls as the text gets noisier, with confidence intervals.

Pipeline: `subset` (freeze the questions) -> `retrieve` (cache top-k chunks) -> `generate` (one model at a time,
resumable) -> `report` (scores, bootstrap intervals, paired comparisons).

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy pandas requests pyyaml rank_bm25 pytest
pip install sentence-transformers                        # BGE-M3 retriever; pulls in torch
python -c "import torch; print(torch.cuda.is_available())"   # want True; if False install the CUDA build of torch from pytorch.org
python -m pytest -q                                      # 16 tests, about a second, no GPU or data needed
```

## 2. Data (only two things; you do not need the PDFs for Phase 1)

```bash
pip install -U huggingface_hub
hf auth login                                            # token from huggingface.co/settings/tokens
hf download opendatalab/OHR-Bench --repo-type dataset --include "retrieval.zip" --include "*qas*" --local-dir ohr_raw
```

The file names come from the dataset's README; I could not open Hugging Face from my sandbox, so list `ohr_raw`
and adjust if they differ. Unzip `retrieval.zip`, then arrange:

```
data/
  qas_v2.json
  retrieval_base/
    gt/<domain>/<doc>.json            # [{"page_idx": 0, "text": "..."}, ...]
    formatting_noise_mild/...
    semantic_noise_MinerU_mild/...
```

Run `ls data/retrieval_base` and make `conditions:` in `config.yaml` match the folder names you actually have.
Dataset terms: research use only.

## 3. Serving the models

One `llama-server` per model, one at a time on an 8 GB card. Flags change between llama.cpp releases, so check
`llama-server --help`. Repo names below are what I found or expect; confirm each on Hugging Face.

| config name | command (use the port from `config.yaml`) |
|---|---|
| qwen2-7b | `llama-server -hf Qwen/Qwen2-7B-Instruct-GGUF:Q4_K_M -c 4096 -ngl 99 --port 8081` |
| llama3.1-8b | `llama-server -hf bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M -c 4096 -ngl 99 --port 8082` |
| qwen3.5-9b | `llama-server -hf bartowski/Qwen_Qwen3.5-9B-GGUF:Q4_K_M -c 4096 -ngl 99 --reasoning off --port 8083` |

All three use the same quantisation type (Q4_K_M), so quantisation is not a confound between them. I chose
bartowski's Q4_K_M over Unsloth's `UD-Q4_K_XL` for Qwen3.5 for that reason. Qwen3.5 is new, so use a recent
llama.cpp build; an old one may not know its architecture. Unsloth's notes say the small Qwen3.5 models have
thinking off by default, but the dev check in section 5 is what proves it.

## 4. Run order

```bash
python -m ohr.subset                                     # freezes 600 eval + 100 dev questions; refuses to overwrite

# Dev smoke test first: debug the prompt/servers on dev questions only. Never report dev numbers.
python -m ohr.retrieve --split dev --conds gt            # embeds one knowledge base, a few minutes
python -m ohr.generate --model qwen2-7b --split dev --conds gt none
python -m ohr.report --split dev

# Real run
python -m ohr.retrieve                                   # all conditions; the slow step with BGE-M3
python -m ohr.generate --model qwen2-7b                  # then start the next server and repeat per model
python -m ohr.report
```

`generate` and `retrieve` resume where they stopped. Outputs land in `runs/phase1/`.

## 5. Check these on your first real run

1. `ohr.subset` prints the fields of the first record. They should match `ID, doc_name, questions, answers,
   evidence_source, evidence_context, ...`. If `dropped` shows `doc_name_not_a_string`, the multi-page questions
   have a different shape than the README documents; tell me and I will adapt.
2. In the dev report, `tag_rate` should be about 1.0, `median_completion_tokens` small (single digits to a few
   dozen), and `reasoning_leaked` 0. Otherwise the model is thinking or ignoring the answer format.
3. Ground-truth F1 should be in the same ballpark as the paper's (roughly 0.3-0.45, its Table 2 averages two
   retrievers and two LLMs over all domains). About 0.9 or about 0 means something is wrong. Absolute numbers will
   not match the paper (see the next section); the trend across conditions should.

## 6. Assumptions and deviations from the paper

- **Chunking:** 1024 characters, no overlap, never crossing a page. The paper does not say characters or tokens.
- **English only:** questions or answers with CJK characters are dropped (count in `subset_meta.json`), because
  whitespace-token F1 is meaningless for them.
- **Metrics are my own implementations:** SQuAD-style F1/EM (keeping decimals, dropping thousands separators), and
  word-level LCS for evidence inclusion. The official evaluator may differ; I could not read its source.
- **No-retrieval prompt:** the paper's RAG prompt minus the retrieved documents.
- **Semantic noise:** MinerU variants only by default; the paper averaged MinerU, GOT and Qwen2.5-VL-72B.
- **Quantised GGUF models** instead of full precision; greedy decoding, thinking off for hybrid models.
- **Contamination risk:** OHR-Bench has been public since 2024, so newer models may have seen it. The `none`
  condition measures how much each model answers from memory.

## 7. Reading the report (`runs/phase1/report_eval/`)

- `summary.csv`: per model and condition: F1 with 95% interval, EM, `evidence_lcs` (retrieval quality),
  `abstain_rate`, `confident_miss_rate`, format compliance, token counts.
- `effects.csv`: paired comparisons. `relative_drop_vs_gt` is 1 minus noisy F1 over ground-truth F1.
  `relative_drop_difference` is how much two models' drops differ, which is the headline for "do newer models cope
  better". An interval that excludes 0 is evidence of a difference on these questions.
- `confident_miss` (wrong and did not decline) is a crude proxy for hallucination. It is **not** the NLI-based
  hallucination rate planned for phase 2; do not report it as one.
- A smaller drop for a newer model does not show that "newer" is the cause: the model families (Qwen vs Llama),
  training data and possibly architecture all differ. All three models are in the 7-9B range, which removes the
  biggest confound (size), but say the rest in the paper. Check Qwen3.5-9B's model card for its architecture.

## 8. What has been tested

Everything above runs on a synthetic dataset in the documented schema with two mock model servers (16 tests).
Breaking the code on purpose (wrong retrieval handed to a question, a sign error in the drop metric, an off-by-one
in top-k) makes the tests fail. Not tested: real OHR-Bench files, the BGE-M3 loading code (the dense search logic
is tested with a stand-in encoder), real llama-server responses.

"""Ask one model (served by llama-server, OpenAI-style API) every question under every condition.

Resumable: rows already written are skipped, so you can stop and restart freely.

python -m ohr.generate --config config.yaml --model qwen2-7b [--split eval|dev] [--conds gt none]
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from .common import extract_answer, load_config, read_json, read_jsonl, write_json

ANSWER_RULES = ("You MUST answer the questions briefly with one or two words or very short sentences, "
                "devoid of additional elaborations.\n\nWrite the answers within <response></response>.")
# The two prompts follow the paper's appendix (Table S12). The no-retrieval prompt is the same minus
# the retrieved documents; that is our adaptation, not the paper's.
SYSTEM_RAG = ("You are an expert, you have been provided with a question and documents retrieved based on "
              "that question. Your task is to search the content and answer these questions using the "
              "retrieved information.\n\n" + ANSWER_RULES)
SYSTEM_NONE = "You are an expert. Your task is to answer the question.\n\n" + ANSWER_RULES


def build_messages(question, chunks):
    if chunks is None:
        return [{"role": "system", "content": SYSTEM_NONE}, {"role": "user", "content": f"Question: {question}"}]
    docs = "\n\n".join(c["text"] for c in chunks)
    return [{"role": "system", "content": SYSTEM_RAG},
            {"role": "user", "content": f"Question: {question}\n\nRetrieved Documents: {docs}"}]


def ask(model_cfg, cfg, messages):
    body = {"messages": messages, "temperature": cfg["temperature"], "max_tokens": cfg["max_tokens"],
            "seed": cfg["seed"], **model_cfg.get("extra_body", {})}
    for attempt in range(3):
        try:
            r = requests.post(model_cfg["url"], json=body, timeout=600)
            r.raise_for_status()
            data = r.json()
            choice = data["choices"][0]
            return {
                "raw": choice["message"].get("content") or "",
                "reasoning_leaked": bool(choice["message"].get("reasoning_content")),
                "finish_reason": choice.get("finish_reason"),
                "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
            }
        except Exception as e:  # network error, HTTP 500, bad JSON
            err = e
            if attempt < 2:
                time.sleep(2 ** attempt)
    print(f"  request failed after 3 tries: {err}")
    return None


def write_meta(cfg, model, model_cfg, split):
    served = None
    try:
        served = requests.get(model_cfg["url"].replace("/chat/completions", "/models"), timeout=10).json()
    except Exception:
        pass
    keep = ["seed", "temperature", "max_tokens", "retriever", "embedder_revision", "chunk_chars", "top_k",
            "domains", "conditions"]
    write_json(Path(cfg["out_dir"]) / "meta" / f"{model}_{split}.json", {
        "model_label": model, "model_config": model_cfg, "server_reports": served,
        "written_at": datetime.now(timezone.utc).isoformat(),
        "settings": {k: cfg.get(k) for k in keep},
        "subset_meta": read_json(Path(cfg["out_dir"]) / "subset_meta.json"),
    })


def run(cfg, model, split="eval", conds=None):
    out = Path(cfg["out_dir"])
    model_cfg = cfg["models"][model]
    questions = read_json(out / f"subset_{split}.json")
    write_meta(cfg, model, model_cfg, split)
    failures = 0
    for cond in conds or ["none"] + list(cfg["conditions"]):
        target = out / "gen" / split / model / f"{cond}.jsonl"
        done = {r["id"] for r in read_jsonl(target)}
        retrieved = {}
        if cond != "none":
            retrieved = {r["id"]: r for r in read_jsonl(out / "retrieved" / split / f"{cond}.jsonl")}
            if not retrieved:
                sys.exit(f"No retrieval cache for '{cond}'. Run `python -m ohr.retrieve` first.")
        todo = [q for q in questions if q["id"] not in done]
        print(f"[{model} / {cond}] {len(done)} done, {len(todo)} to go")
        target.parent.mkdir(parents=True, exist_ok=True)
        consecutive = 0
        with target.open("a", encoding="utf-8") as fh:
            for n, q in enumerate(todo, 1):
                chunks = None if cond == "none" else retrieved[q["id"]]["chunks"]
                res = ask(model_cfg, cfg, build_messages(q["question"], chunks))
                if res is None:
                    failures += 1
                    consecutive += 1
                    if consecutive >= 5:
                        sys.exit("5 failures in a row: is llama-server running at the configured url? "
                                 "Progress is saved; rerun to resume.")
                    continue
                consecutive = 0
                answer, tagged = extract_answer(res["raw"])
                row = {"id": q["id"], "cond": cond, "model": model, "answer": answer, "tag_found": tagged, **res}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                if n % 50 == 0:
                    print(f"  {n}/{len(todo)}")
    if failures:
        sys.exit(f"{failures} requests failed; rerun the same command to retry only those.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="eval", choices=["eval", "dev"])
    ap.add_argument("--conds", nargs="*")
    a = ap.parse_args()
    run(load_config(a.config), a.model, a.split, a.conds)

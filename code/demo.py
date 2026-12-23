"""Small demo: follow one test question through plain Tesseract RAG and through the framework.

streamlit run demo.py       # from the code folder

It replays the saved Phase 2 and 3 answers, so it needs no graphics card, models or internet connection.
The scanned page is shown when the PDFs are in data/pdfs.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from ohr.common import load_config, read_json, read_jsonl
from phase2.ocr import find_sources, render
from phase3.analyse import add_scores, load

MODELS = {"qwen3.5-9b": "Qwen3.5 9B", "llama3.1-8b": "Llama 3.1 8B", "qwen2-7b": "Qwen2 7B"}
ENGINES = {"tesseract": "Tesseract", "ppocr": "PP-OCR", "paddle_vl": "PaddleOCR-VL"}


@st.cache_data(show_spinner="Loading the saved answers...")
def data():
    cfg = load_config("config_phase3.yaml")
    out, p2, first = Path(cfg["out_dir"]), Path(cfg["phase2_dir"]), cfg["first_engine"]
    df, second = load(cfg)
    df, info = add_scores(df, cfg)
    best = "adaptive_rel" if "adaptive_rel" in set(df["cond"]) else "adaptive"
    plain, ours = (df[df["cond"] == c].set_index(["model", "id"]) for c in (first, best))
    passages = {c: {r["id"]: r["chunks"] for r in read_jsonl(root / f"retrieved/eval/{c}.jsonl")}
                for c, root in ((first, p2), (best, out))}
    questions = {q["id"]: q for q in read_json(out / "subset_eval.json")}
    pages = pd.read_csv(out / "pages.csv").set_index(["doc", "page"])
    return plain, ours, passages[first], passages[best], questions, pages, info["limits"], first, second


@st.cache_data
def sources():
    root = Path("data/pdfs")
    return {name: pdf for name, pdf, _ in find_sources("data/retrieval_base/gt", root)} if root.exists() else {}


def escape(x):
    return str(x).replace("$", "\\$")          # otherwise Streamlit reads dollar signs as formulas


def result(row, declined):
    if declined:
        return "declined"
    return "wrong" if row["wrong"] else "correct"


def show_result(answer, kind):
    if kind == "declined":
        st.warning("**Cannot answer**", icon=":material/block:")
    elif kind == "correct":
        st.success(f"**{escape(answer)}** (correct)", icon=":material/check:")
    else:
        st.error(f"**{escape(answer)}** (wrong)", icon=":material/close:")


def show_passages(chunks, pages, reread, first, second):
    for n, c in enumerate(chunks, 1):
        page = pages.loc[(c["doc"], c["page"])]
        again = reread and page["reread"]
        with st.expander(f"Passage {n}: page {c['page'] + 1}, read by {ENGINES[second if again else first]}"):
            st.caption(f"{c['doc']}. Chance that {ENGINES[first]} read this page badly: {page['p_bad']:.0%}"
                       + (", so it was read again." if again else "."))
            st.text(c["text"])


st.set_page_config(page_title="OCR and wrong answers", layout="wide")
plain, ours, plain_text, our_text, questions, pages, limits, first, second = data()

st.title("Does better reading and a risk check prevent wrong answers?")
st.caption("This demo replays saved answers to the 602 test questions. Nothing is generated live.")

model = st.sidebar.selectbox("Language model", list(MODELS), format_func=MODELS.get)
outcome = {i: (result(plain.loc[(model, i)], plain.loc[(model, i), "refused"]), result(ours.loc[(model, i)], not ours.loc[(model, i), "keep_risk"]))
           for i in questions}
SHOW = {
    "Wrong before, correct now": lambda a, b: a == "wrong" and b == "correct",
    "Wrong before, declined now": lambda a, b: a == "wrong" and b == "declined",
    "Correct before, lost now": lambda a, b: a == "correct" and b != "correct",
    "Still wrong": lambda a, b: a == "wrong" and b == "wrong",
    "All questions": lambda a, b: True,
}
picks = {name: [i for i, ab in outcome.items() if test(*ab)] for name, test in SHOW.items()}
group = st.sidebar.radio("Show", list(SHOW), format_func=lambda n: f"{n} ({len(picks[n])})")
if not picks[group]:
    st.info("No question falls into this group.")
    st.stop()
qid = st.sidebar.selectbox("Question", picks[group], format_func=lambda i: questions[i]["question"])
q, a, b = questions[qid], plain.loc[(model, qid)], ours.loc[(model, qid)]

st.subheader(escape(q["question"]))
st.markdown(f"Expected answer: **{escape(q['answer'])}**")

left, right = st.columns(2)
with left:
    st.markdown(f"#### {ENGINES[first]} only")
    show_result(a["answer"], outcome[qid][0])
    show_passages(plain_text[qid], pages, False, first, second)
with right:
    st.markdown("#### The framework")
    show_result(b["answer"], outcome[qid][1])
    if b["refused"]:
        st.write("The language model itself declined.")
    else:
        limit = limits[model]["risk"]
        st.write(f"Draft answer: **{escape(b['answer'])}**. Chance that it is wrong: **{b['risk']:.0%}**, and the limit is {limit:.0%}. "
                 f"The support check gives it {b['p_context']:.0%}.")
    show_passages(our_text[qid], pages, True, first, second)

pdf = sources().get(q["doc_name"])
if pdf and isinstance(q["evidence_page_no"], int):
    with st.expander(f"The scanned page that holds the answer (page {q['evidence_page_no'] + 1})"):
        st.image(next(render(pdf, [q["evidence_page_no"]]))[1], width=700)

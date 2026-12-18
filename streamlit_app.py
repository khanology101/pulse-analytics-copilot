"""PULSE: Streamlit UI. Upload a CSV, ask questions in plain English, and get
back pandas code, Plotly charts, and a streamed plain-English insight.

agent.py does the LLM work + sandboxed execution; charter.py builds the charts.
Run locally with:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import io
import logging
import os
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import agent
import charter

MAX_COLUMNS = 200
MAX_QUESTION_CHARS = 500
CSV_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
DATETIME_SNIFF_ROWS = 200

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pulse")

st.set_page_config(page_title="PULSE", page_icon="📈", layout="wide")


# Config: GROQ_API_KEY / GROQ_MODEL come from the environment, a local .env
# file, or Streamlit secrets (Streamlit Cloud -> app settings -> Secrets).

def _load_config() -> None:
    load_dotenv()
    for key in ("GROQ_API_KEY", "GROQ_MODEL"):
        if os.getenv(key):
            continue
        try:
            value = st.secrets.get(key)
        except Exception:  # no secrets.toml at all
            value = None
        if value:
            os.environ[key] = str(value)


_load_config()


# CSV parsing

class CsvError(ValueError):
    pass


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip column names, name blank ones, and de-duplicate repeats."""
    cols = [str(c).strip() or f"column_{i}" for i, c in enumerate(df.columns)]
    seen: dict[str, int] = {}
    deduped = []
    for c in cols:
        if c in seen:
            seen[c] += 1
            deduped.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            deduped.append(c)
    df.columns = deduped
    return df


def _looks_like_dates(series: pd.Series) -> bool:
    """Cheap check on a sample before paying for a full-column datetime parse."""
    sample = series.dropna().head(DATETIME_SNIFF_ROWS)
    if sample.empty:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() > 0.9


def parse_csv(data: bytes) -> pd.DataFrame:
    if not data:
        raise CsvError("File is empty")

    df = None
    decode_error: Exception | None = None
    for encoding in CSV_ENCODINGS:
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            decode_error = exc
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise CsvError(f"Could not parse CSV: {exc}") from exc
    if df is None:
        raise CsvError(f"Could not parse CSV: {decode_error}")

    if df.empty or df.shape[1] == 0:
        raise CsvError("CSV has no rows or columns")
    if df.shape[1] > MAX_COLUMNS:
        raise CsvError(f"CSV has too many columns (max {MAX_COLUMNS})")

    df = _clean_columns(df).convert_dtypes()
    for col in df.columns:
        if df[col].dtype == "string" and _looks_like_dates(df[col]):
            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.9:
                df[col] = parsed
    return df


# Query pipeline: split -> (codegen -> sandboxed exec -> chart) per part -> insight

def answer_part(df: pd.DataFrame, question: str) -> dict[str, Any]:
    """One sub-question -> {label, code, figure, result} or {label, code, error}."""
    part: dict[str, Any] = {"label": question, "code": None}
    try:
        part["code"] = agent.generate_pandas_code(df, question)
    except Exception:
        logger.exception("Code generation failed: %r", question)
        part["error"] = "Couldn't reach the analysis engine. Please try again."
        return part
    try:
        result = agent.safe_execute(part["code"], df)
        # No in-figure title: the label is shown above each chart in multi-chart mode.
        part["figure"] = charter.generate_chart(result, question=question)
        part["result"] = result
    except agent.UnsafeQueryError as exc:
        logger.warning("Rejected unsafe query %r: %s", question, exc)
        part["error"] = "That part couldn't be answered safely."
    except Exception:
        logger.exception("Sub-question failed: %r", question)
        part["error"] = "That part didn't compute. Try rephrasing."
    return part


def render_part(part: dict[str, Any], show_label: bool, key: str) -> None:
    if show_label:
        st.markdown(f"**{part['label']}**")
    if "error" in part:
        st.warning(part["error"])
    else:
        st.plotly_chart(part["figure"], theme=None, key=key, config={"displaylogo": False})
    if part.get("code"):
        with st.expander("Pandas query"):
            st.code(part["code"], language="python")


def chart_slots(n: int) -> list:
    """One container per chart: full width for a single chart, a 2-column grid otherwise."""
    if n == 1:
        return [st.container()]
    slots = []
    for row_start in range(0, n, 2):
        cols = st.columns(2)
        slots.extend(cols[: min(2, n - row_start)])
    return slots


def render_message(msg: dict[str, Any], msg_index: int) -> None:
    with st.chat_message("user"):
        st.markdown(msg["question"])
    with st.chat_message("assistant"):
        parts = msg["parts"]
        for i, (slot, part) in enumerate(zip(chart_slots(len(parts)), parts)):
            with slot:
                render_part(part, show_label=len(parts) > 1, key=f"chart-{msg_index}-{i}")
        if msg.get("error"):
            st.error(msg["error"])
        elif msg.get("insight"):
            st.info(msg["insight"], icon="💡")


def run_query(df: pd.DataFrame, question: str, msg_index: int) -> dict[str, Any]:
    msg: dict[str, Any] = {"question": question, "parts": [], "insight": "", "error": None}

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Planning the analysis..."):
            subquestions = agent.split_into_subquestions(df, question)
        # A single-item split may have been lightly reworded by the LLM; keep the
        # user's original wording in that (by far the most common) case.
        if len(subquestions) <= 1:
            subquestions = [question]

        multi = len(subquestions) > 1
        for i, (slot, subq) in enumerate(zip(chart_slots(len(subquestions)), subquestions)):
            with slot:
                with st.spinner(f"Working on: {subq}" if multi else "Querying your data..."):
                    part = answer_part(df, subq)
                render_part(part, show_label=multi, key=f"chart-{msg_index}-{i}")
            msg["parts"].append(part)

        labeled_results = [(p["label"], p["result"]) for p in msg["parts"] if "result" in p]
        if not labeled_results:
            msg["error"] = "That didn't compute. Try rephrasing your question."
            st.error(msg["error"])
            return msg

        try:
            with st.container(border=True):
                st.caption("💡 Insight")
                msg["insight"] = st.write_stream(agent.stream_insight(question, labeled_results))
        except Exception:
            logger.exception("Insight streaming failed")
            st.caption("Couldn't generate an insight this time; the charts above are still valid.")

    # Results are only needed for the insight; don't keep whole frames in session state.
    for part in msg["parts"]:
        part.pop("result", None)
    return msg


# Page

st.session_state.setdefault("messages", [])
st.session_state.setdefault("df", None)
st.session_state.setdefault("file_id", None)

with st.sidebar:
    st.title("📈 PULSE")
    st.caption("AI business analytics copilot")

    uploaded = st.file_uploader("Upload a CSV", type=["csv"])
    if uploaded is None:
        st.session_state.update(df=None, file_id=None, messages=[])
    elif uploaded.file_id != st.session_state.file_id:
        with st.spinner("Processing file..."):
            try:
                st.session_state.df = parse_csv(uploaded.getvalue())
                st.session_state.filename = uploaded.name
            except CsvError as exc:
                st.session_state.df = None
                st.error(str(exc))
        st.session_state.file_id = uploaded.file_id
        st.session_state.messages = []

    df: pd.DataFrame | None = st.session_state.df
    if df is not None:
        st.success(f"**{st.session_state.filename}**  \n{len(df):,} rows × {df.shape[1]} columns")
        with st.expander("Columns"):
            st.dataframe(
                pd.DataFrame({"column": df.columns, "type": df.dtypes.astype(str).values}),
                hide_index=True,
            )
        if st.session_state.messages and st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()

if not os.getenv("GROQ_API_KEY"):
    st.error(
        "**GROQ_API_KEY is not set.** Add it to a `.env` file locally, or to the app's "
        "Secrets on Streamlit Cloud. Get a key at https://console.groq.com."
    )
    st.stop()

if df is None:
    st.title("Ask your data anything")
    st.markdown(
        "Upload a CSV in the sidebar, then ask a question in plain English. "
        "You'll get the pandas query, one or more interactive charts, and a short insight.\n\n"
        "**Try things like**\n"
        "- *average salary by department*\n"
        "- *monthly revenue trend as a line chart*\n"
        "- *give me a complete workforce analysis: attrition by department, "
        "salary distribution, and a correlation heatmap*"
    )
    st.stop()

with st.expander("Data preview", expanded=not st.session_state.messages):
    st.dataframe(df.head(20), hide_index=True)

for index, message in enumerate(st.session_state.messages):
    render_message(message, index)

question = st.chat_input("Ask about your data...", max_chars=MAX_QUESTION_CHARS)
if question and question.strip():
    new_index = len(st.session_state.messages)
    st.session_state.messages.append(run_query(df, question.strip(), new_index))

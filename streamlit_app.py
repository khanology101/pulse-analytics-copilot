"""PULSE: Streamlit UI. Upload a CSV, ask questions in plain English, and get
back pandas code, Plotly charts, and a streamed plain-English insight.

agent.py does the LLM work + sandboxed execution; charter.py builds the charts.
Run locally with:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import html
import io
import logging
import os
from pathlib import Path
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
CSS_PATH = Path(__file__).parent / "assets" / "pulse.css"
USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/insights:"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pulse")

st.set_page_config(page_title="PULSE · Analytics Copilot", page_icon="📈", layout="wide")
st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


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




# Rendering

def render_part(part: dict[str, Any], show_label: bool, key: str) -> None:
    with st.container(key=f"part-{key}"):
        if show_label:
            st.markdown(f'<div class="pulse-label">{html.escape(part["label"])}</div>', unsafe_allow_html=True)
        if "error" in part:
            st.warning(part["error"], icon=":material/error:")
        else:
            st.plotly_chart(part["figure"], theme=None, key=f"chart-{key}", config={"displaylogo": False})
        if part.get("code"):
            with st.expander("Pandas query", icon=":material/code:"):
                st.code(part["code"], language="python")


def chart_slots(n: int) -> list:
    """One slot per chart: full width for a single chart, a 2-column grid otherwise."""
    if n == 1:
        return [st.container()]
    slots = []
    for row_start in range(0, n, 2):
        cols = st.columns(2, gap="medium")
        slots.extend(cols[: min(2, n - row_start)])
    return slots


def render_question(question: str) -> None:
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(f'<div class="pulse-q">{html.escape(question)}</div>', unsafe_allow_html=True)


def escape_markdown(text: str) -> str:
    """Insights are full of "$85K" and "~31%": unescaped, Streamlit's markdown
    turns text between two $ into LaTeX and between two ~ into strikethrough."""
    return text.replace("$", r"\$").replace("~", r"\~")


def insight_box(key: str):
    box = st.container(key=f"insight-{key}")
    box.markdown('<div class="pulse-insight-label">✦ Insight</div>', unsafe_allow_html=True)
    return box


def render_message(msg: dict[str, Any], msg_index: int) -> None:
    render_question(msg["question"])
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        parts = msg["parts"]
        for i, (slot, part) in enumerate(zip(chart_slots(len(parts)), parts)):
            with slot:
                render_part(part, show_label=len(parts) > 1, key=f"{msg_index}-{i}")
        if msg.get("error"):
            st.error(msg["error"], icon=":material/error:")
        elif msg.get("insight"):
            insight_box(str(msg_index)).markdown(msg["insight"])


def run_query(df: pd.DataFrame, question: str, msg_index: int) -> dict[str, Any]:
    msg: dict[str, Any] = {"question": question, "parts": [], "insight": "", "error": None}
    render_question(question)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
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
                render_part(part, show_label=multi, key=f"{msg_index}-{i}")
            msg["parts"].append(part)

        labeled_results = [(p["label"], p["result"]) for p in msg["parts"] if "result" in p]
        if not labeled_results:
            msg["error"] = "That didn't compute. Try rephrasing your question."
            st.error(msg["error"], icon=":material/error:")
            return msg

        box = insight_box(str(msg_index))
        try:
            with box:
                tokens = agent.stream_insight(question, labeled_results)
                msg["insight"] = st.write_stream(escape_markdown(t) for t in tokens)
        except Exception:
            logger.exception("Insight streaming failed")
            box.caption("Couldn't generate an insight this time; the charts above are still valid.")

    # Results are only needed for the insight; don't keep whole frames in session state.
    for part in msg["parts"]:
        part.pop("result", None)
    return msg


def column_kinds(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Numeric, categorical and datetime columns, ignoring ID-like columns."""
    def id_like(col: str) -> bool:
        name = col.lower()
        return name == "id" or name.endswith(("_id", " id")) or df[col].nunique() == len(df)

    numeric = [c for c in df.select_dtypes("number").columns if not id_like(c)]
    dates = list(df.select_dtypes("datetime").columns)
    categorical = [
        c for c in df.columns
        if c not in numeric and c not in dates and not id_like(c) and 1 < df[c].nunique() <= 30
    ]
    categorical.sort(key=lambda c: df[c].nunique())
    return numeric, categorical, dates


def suggested_questions(df: pd.DataFrame) -> list[str]:
    numeric, categorical, dates = column_kinds(df)
    ideas = []
    # categorical is sorted by cardinality: the richest one makes a better bar
    # chart, the smallest one a better pie.
    if numeric and categorical:
        ideas.append(f"Average {numeric[0]} by {categorical[-1]}")
    if numeric:
        ideas.append(f"Distribution of {numeric[0]}")
    if dates and numeric:
        ideas.append(f"Trend of {numeric[0]} over time")
    if categorical:
        ideas.append(f"Share of records by {categorical[0]} as a pie chart")
    if len(numeric) >= 3:
        ideas.append("Correlation heatmap of all numeric columns")
    if len(ideas) >= 3:
        ideas.append("Give me a full overview: " + ", ".join(i[0].lower() + i[1:] for i in ideas[:3]))
    return ideas[:4]


def ask(question: str) -> None:
    st.session_state.pending_question = question


def reset_file() -> None:
    st.session_state.update(df=None, filename=None, messages=[], upload_error=None)


def header(df: pd.DataFrame | None) -> None:
    pill = ""
    if df is not None:
        pill = (
            f'<span class="pulse-pill"><span class="pulse-dot"></span>'
            f'{html.escape(st.session_state.filename)} · {len(df):,} rows</span>'
        )
    st.markdown(
        f'<div class="pulse-header"><span class="pulse-mark">PULSE</span>'
        f'<span class="pulse-tag">BUSINESS ANALYTICS COPILOT</span>{pill}</div>',
        unsafe_allow_html=True,
    )


# Page

for key, default in {"messages": [], "df": None, "filename": None, "upload_error": None}.items():
    st.session_state.setdefault(key, default)
df: pd.DataFrame | None = st.session_state.df

header(df)

if not os.getenv("GROQ_API_KEY"):
    st.error(
        "**GROQ_API_KEY is not set.** Add it to a `.env` file locally, or to the app's "
        "Secrets on Streamlit Cloud. Get a key at https://console.groq.com.",
        icon=":material/key:",
    )
    st.stop()

if df is None:
    st.markdown(
        """
<div class="pulse-hero">
  <h1>Ask your data anything.</h1>
  <p>Drop in a CSV and ask questions in plain English. PULSE writes the pandas query,
  picks the right chart, and explains what it found.</p>
</div>
<div class="pulse-features">
  <div class="pulse-feature"><b>PLAIN ENGLISH → PANDAS</b>
    <span>Every answer comes with the exact query that produced it.</span></div>
  <div class="pulse-feature"><b>AUTO DASHBOARDS</b>
    <span>Ask for several things at once and get a grid of charts plus one summary.</span></div>
  <div class="pulse-feature"><b>SANDBOXED</b>
    <span>Generated code is checked against an allow-list before it ever runs.</span></div>
</div>
""",
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader("Upload a CSV (up to 200 MB)", type=["csv"], key="uploader")
    if uploaded is not None and uploaded.file_id != st.session_state.upload_error:
        with st.spinner("Processing file..."):
            try:
                st.session_state.df = parse_csv(uploaded.getvalue())
                st.session_state.filename = uploaded.name
                st.session_state.messages = []
                st.rerun()
            except CsvError as exc:
                st.session_state.upload_error = uploaded.file_id
                st.session_state.upload_error_text = str(exc)
    if uploaded is not None and st.session_state.upload_error == uploaded.file_id:
        st.error(st.session_state.upload_error_text, icon=":material/error:")
    st.stop()

# Data loaded

numeric_cols, category_cols, date_cols = column_kinds(df)

with st.sidebar:
    st.markdown(
        f'<div class="pulse-file"><b>{html.escape(st.session_state.filename)}</b>'
        f"<span>{len(df):,} rows × {df.shape[1]} columns</span></div>",
        unsafe_allow_html=True,
    )
    st.button("Upload a different file", icon=":material/upload_file:", on_click=reset_file, width="stretch")
    if st.session_state.messages:
        st.button(
            "Clear chat", icon=":material/delete_sweep:", width="stretch",
            on_click=lambda: st.session_state.update(messages=[]),
        )
    st.markdown('<div class="pulse-section">Columns</div>', unsafe_allow_html=True)
    st.dataframe(
        pd.DataFrame({"column": df.columns, "type": df.dtypes.astype(str).values}),
        hide_index=True, width="stretch",
    )

stats = st.columns(4)
stats[0].metric("Rows", f"{len(df):,}")
stats[1].metric("Columns", df.shape[1])
stats[2].metric("Numeric", len(df.select_dtypes("number").columns))
stats[3].metric("Missing cells", f"{df.isna().mean().mean():.1%}")

with st.expander("Data preview", icon=":material/table:", expanded=not st.session_state.messages):
    st.dataframe(df.head(20), hide_index=True)

if not st.session_state.messages:
    ideas = suggested_questions(df)
    if ideas:
        st.markdown('<div class="pulse-section">Try asking</div>', unsafe_allow_html=True)
        cols = st.columns(2, gap="small")
        for i, idea in enumerate(ideas):
            cols[i % 2].button(idea, key=f"suggest-{i}", on_click=ask, args=(idea,), width="stretch")

for index, message in enumerate(st.session_state.messages):
    render_message(message, index)

typed = st.chat_input("Ask about your data...", max_chars=MAX_QUESTION_CHARS)
question = (typed or st.session_state.pop("pending_question", None) or "").strip()
if question:
    new_index = len(st.session_state.messages)
    st.session_state.messages.append(run_query(df, question, new_index))
    st.rerun()  # re-render through render_message so the suggestions/preview collapse

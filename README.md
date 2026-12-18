# PULSE

AI-powered business analytics copilot. Upload any CSV, ask a question in plain English, and get back a Pandas query, one or more interactive Plotly charts, and a plain-English insight, all generated and executed against your data.

## Stack

- **App**: Streamlit
- **Analysis**: LangChain (`langchain-groq`) + Pandas + Plotly
- **LLM**: Groq, model set via `GROQ_MODEL` (default: `openai/gpt-oss-120b`)
- **Storage**: uploaded CSVs live in the user's Streamlit session only (no disk, no database)

> Groq periodically retires models. If questions start failing with a "model not found" style error, the configured `GROQ_MODEL` has likely been deprecated. Check [console.groq.com](https://console.groq.com) for current models and update `GROQ_MODEL`.

## Features

- **Eight chart types, auto-selected from the shape of the query result**: bar, grouped bar, line, donut, histogram, scatter, box plot, and correlation heatmap. A chart type named explicitly in the question (e.g. "...as a pie chart") overrides the auto-pick when the data supports it.
- **Multi-chart dashboards**: a compound question ("give me a complete workforce analysis: attrition by department, salary distribution, and a correlation heatmap") is split into standalone sub-questions, each executed and charted independently and laid out in a grid, with one insight covering all of them. If one part fails, the rest still render.
- **Data-aware suggestions**: after upload, PULSE proposes starter questions built from your actual columns; one click runs them.
- **Transparent queries**: every chart has a "Pandas query" expander showing the exact code that produced it.
- **Uploads up to 200 MB** (`maxUploadSize` in `.streamlit/config.toml`).
- **Sandboxed query execution**: see [Safety](#safety) below.

## Project structure

```
├── streamlit_app.py      # UI: upload, CSV parsing, chat, chart grid, streamed insight
├── agent.py              # NL -> pandas codegen, question splitting, AST-sandboxed execution, insight streaming
├── charter.py            # Result -> themed Plotly figure, chart-type auto-selection
├── requirements.txt
├── assets/
│   └── pulse.css         # Custom styling layered on the Streamlit theme
└── .streamlit/
    └── config.toml       # Theme colors/fonts + upload limit
```

## Running locally

```powershell
py -3 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

Create a `.env` file in the project root (it is git-ignored):

```
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Get an API key at [console.groq.com](https://console.groq.com). Then:

```powershell
.\.venv\Scripts\streamlit run streamlit_app.py
```

Open `http://localhost:8501`, upload a CSV in the sidebar, and start asking questions.

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), create an app from the repo, branch `main`, main file `streamlit_app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```
4. Deploy.

The free tier has roughly 1 GB of RAM. A CSV takes several times its file size in memory once loaded into pandas, so files near the 200 MB limit may exhaust it.

## Safety

User questions are never executed as arbitrary code. The LLM is prompted to return a single pandas expression, which is then:

1. Parsed with `ast.parse` and walked against an allow-list of node types, identifiers (`df`, `pd`, `np`, lambda parameters, and a small builtin whitelist), and attribute names. Dunder access, imports, and known-dangerous methods (`eval`, `exec`, `to_csv`, `read_csv`, `os`/`sys` access, matplotlib plotting calls, etc.) are rejected before anything runs.
2. Evaluated with `__builtins__` replaced by that same small whitelist, in a namespace exposing only `df`, `pd`, and `np`. Nothing else is reachable by name, even if a node type slips past the first check.

See `agent.py` for the implementation.

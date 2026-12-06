"""
DocIntel - Streamlit UI.

Ask        ask a question, read the grounded answer with numbered citations, the
           verifier's verdict, and the sources it came from (with retrieval signals)
Benchmark  the saved evaluation reports in reports/, as KPI tiles, a chart and tables
Documents  the indexed corpus: every document and the chunks it was split into

Run:  streamlit run ui/streamlit_app.py      (from the docintel folder)
(The file is NOT called app.py on purpose: a script named app.py would shadow the
`app` package and break `from app...` imports.)
"""

from __future__ import annotations

import html
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.generation.generator import GroundedGenerator  # noqa: E402
from app.generation.verifier import verify_citations  # noqa: E402
from app.ingestion.chunker import load_chunks  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402
from app.retrieval.sparse import tokenize  # noqa: E402

st.set_page_config(page_title="DocIntel", layout="wide", initial_sidebar_state="expanded")
st.html(f"<style>{(Path(__file__).parent / 'theme.css').read_text(encoding='utf-8')}</style>")

MODES = {
    "hybrid": ("Hybrid", "Vector search + BM25, fused with Reciprocal Rank Fusion"),
    "hybrid_rerank": ("Hybrid + re-ranker", "Hybrid, then a cross-encoder re-orders the candidates"),
    "dense_only": ("Vector only", "Semantic similarity with MiniLM embeddings"),
    "sparse_only": ("Keyword only (BM25)", "Exact-term matching, strong on error codes"),
}
EXAMPLES = {
    "Error code lookup": "What does error code ERR-KMS-009 indicate?",
    "Paraphrased question": "How long can a developer stay signed in before their session ends?",
    "Two-section question": "What 5xx error rate fires a critical alert, and what 5xx error rate on a canary triggers an automated rollback?",
    "Not in the documents": "What is the discount rate for AWS EC2 Spot instances in the Sydney region?",
}
SERIES = ["#257de0", "#f47230", "#00b894"]   # validated categorical slots 1-3 (dataviz reference palette)
CHUNK_ID_RE = re.compile(r"\[((?:[0-9a-f]{12})(?:\s*,\s*[0-9a-f]{12})*)\]")


# ----------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading the index and models...")
def components():
    s = get_settings()
    chunks = load_chunks(s.chunks_path())
    return s, chunks, HybridRetriever(chunks, s), GroundedGenerator(s)


try:
    settings, CHUNKS, retriever, generator = components()
except Exception as exc:  # e.g. database not running, missing chunks file, bad API key
    st.error(f"DocIntel couldn't start: {exc}")
    st.markdown(
        "**Common fixes** (run in the docintel folder):\n"
        "- Database not running: open Docker Desktop, then `docker compose up -d db`, "
        "or set `VECTOR_BACKEND=chroma` in `.env`\n"
        "- No chunks yet: `python -m app.ingestion.chunker`\n\n"
        "Then refresh this page.")
    st.stop()


def esc(text: str) -> str:
    return html.escape(text or "", quote=False)


def leaf(section_title: str) -> str:
    return section_title.split(" > ")[-1]


DOC_TITLES = {c["doc_id"]: c["section_title"].split(" > ")[0] for c in CHUNKS}


def doc_label(doc_id: str) -> str:
    """The document's own H1 title, e.g. 'Enterprise Cloud Security & Compliance Standard (SEC-STD-2026)'."""
    return DOC_TITLES.get(doc_id) or doc_id.rsplit(".", 1)[0].replace("_", " ").capitalize()


INLINE_CODE = re.compile(r"`([^`]+)`")
BOLD = re.compile(r"\*\*([^*]+)\*\*")


def md_inline(escaped: str) -> str:
    """Render the two bits of Markdown the documents use inline: `code` and **bold**."""
    return BOLD.sub(r"<b>\1</b>", INLINE_CODE.sub(r"<code>\1</code>", escaped))


# ----------------------------------------------------------------------------- header
def header() -> None:
    chips = [
        ("Embeddings", retriever.dense.embedder.name.split(" (")[0]),
        ("Vector store", retriever.dense.store.name),
        ("Answers", generator.name.split(":")[-1]),
    ]
    chip_html = "".join(f'<span class="di-chip">{k} <b>{esc(v)}</b></span>' for k, v in chips)
    st.html(f"""
      <div class="di-header">
        <div><div class="di-brand">Doc<span>Intel</span></div>
             <div class="di-tagline">Grounded, cited answers from engineering and compliance documents</div></div>
        <div class="di-meta">{chip_html}</div>
      </div>""")


def sidebar() -> Dict[str, Any]:
    with st.sidebar:
        st.html('<div class="di-side-title">Retrieval settings</div>')
        mode = st.radio("Search strategy", list(MODES), format_func=lambda m: MODES[m][0],
                        captions=[MODES[m][1] for m in MODES], label_visibility="collapsed")
        top_k = st.slider("Chunks passed to the model", 1, 6, settings.default_top_k,
                          help="How many retrieved chunks the LLM is allowed to read (top k).")
        st.divider()
        st.html('<div class="di-side-title">Index</div>')
        rows = [
            ("Documents", len({c["doc_id"] for c in CHUNKS})),
            ("Chunks", len(CHUNKS)),
            ("Fusion", f"RRF, k = {settings.rrf_k}"),
            ("Candidate pool", f"{settings.candidate_pool} per engine"),
        ]
        st.html("".join(f'<div class="di-side-row">{k}<b>{esc(str(v))}</b></div>' for k, v in rows))
        st.caption("Source code: github.com/anbu0606/docintel")
    return {"mode": mode, "top_k": top_k}


# ----------------------------------------------------------------------------- ask tab
def highlight(text: str, query: str) -> str:
    """HTML-escape the chunk, then mark the query's meaningful terms."""
    out = esc(text)
    terms = sorted({t for t in tokenize(query) if len(t) > 2}, key=len, reverse=True)
    if terms:
        pattern = re.compile(r"(?<![\w-])(" + "|".join(re.escape(t) for t in terms) + r")(?![\w-])", re.IGNORECASE)
        out = pattern.sub(r"<mark>\1</mark>", out)
    return md_inline(out)


def render_answer_text(text: str, number_of: Dict[str, int]) -> str:
    """Turn [chunk_id] citations into numbered markers that point at the source cards."""
    def repl(m: re.Match) -> str:
        ids = [i.strip() for i in m.group(1).split(",")]
        return "".join(f'<span class="di-cite" title="{i}">{number_of.get(i, "?")}</span>' for i in ids)

    return md_inline(CHUNK_ID_RE.sub(repl, esc(text)))


def status_of(answer, audit) -> tuple:
    if answer.confidence_level == "REFUSAL":
        return "warn", "Not answered: evidence missing"
    if audit["status"] == "PASS":
        return "good", "Answered, citations verified"
    return "critical", "Answered, citations flagged"


def run_query(query: str, mode: str, top_k: int) -> Optional[Dict[str, Any]]:
    t0 = time.perf_counter()
    try:
        ret = retriever.search(query, top_k=top_k, mode=mode)
    except RuntimeError as exc:          # e.g. re-ranker extra not installed
        if "sentence-transformers" in str(exc):
            st.warning("The re-ranker is an optional install. In the docintel folder run "
                       "`pip install -r requirements-rerank.txt`, or choose another search strategy.")
        else:
            st.error(str(exc))
        return None
    answer, meta = generator.generate(query, ret["results"])
    audit = verify_citations(answer, ret["results"], settings.min_claim_overlap)
    return {"query": query, "mode": mode, "ret": ret, "answer": answer, "meta": meta, "audit": audit,
            "total_ms": (time.perf_counter() - t0) * 1000}


def ask_tab(opts: Dict[str, Any]) -> None:
    if "query" not in st.session_state:
        st.session_state.query = EXAMPLES["Error code lookup"]

    def use_example():
        choice = st.session_state.get("example")
        if choice:
            st.session_state.query = EXAMPLES[choice]

    st.pills("Try an example", list(EXAMPLES), key="example", on_change=use_example)
    with st.form("ask", border=False):
        col_q, col_b = st.columns([6, 1], vertical_alignment="bottom")
        query = col_q.text_input("Question", key="query", placeholder="Ask about policies, SLAs, error codes...")
        submitted = col_b.form_submit_button("Ask", type="primary", use_container_width=True)

    if submitted and query.strip():
        with st.spinner("Retrieving evidence and generating a grounded answer..."):
            st.session_state.result = run_query(query.strip(), opts["mode"], opts["top_k"])

    res = st.session_state.get("result")
    if not res:
        st.html('<div class="di-empty">Ask a question, or pick an example above. '
                'Every answer cites the document sections it came from, and DocIntel says so '
                'when the documents do not contain the answer.</div>')
        return

    answer, audit, ret = res["answer"], res["audit"], res["ret"]
    results = ret["results"]
    number_of = {c["chunk_id"]: i for i, c in enumerate(results, start=1)}
    cited = {cid for cl in answer.claims for cid in cl.supporting_chunk_ids}
    tone, label = status_of(answer, audit)

    # --- answer card
    claims_html = ""
    if answer.claims:
        flagged = {i.get("statement") for i in audit["issues"]}
        items = []
        for cl in answer.claims:
            ok = cl.statement not in flagged
            refs = "".join(f'<span class="di-cite">{number_of.get(c, "?")}</span>' for c in cl.supporting_chunk_ids)
            items.append(f'<div class="di-claim"><span class="di-tick {"ok" if ok else "bad"}">'
                         f'{"Verified" if ok else "Flagged"}</span><span>{md_inline(esc(cl.statement))} {refs}</span></div>')
        claims_html = ('<div class="di-claims"><div class="di-label" style="margin-top:0">Claims checked by the verifier</div>'
                       + "".join(items) + "</div>")
    reason = (f'<div class="di-reason">{esc(answer.refusal_reason)}</div>'
              if answer.confidence_level == "REFUSAL" and answer.refusal_reason else "")
    st.html(f"""
      <div class="di-label">Answer</div>
      <div class="di-card">
        <div class="di-card-top"><span class="di-status {tone}"><i></i>{label}</span>
          {"" if answer.confidence_level == "REFUSAL" else f'<span class="di-subtle">Confidence: {answer.confidence_level.title()}</span>'}</div>
        <div class="di-answer">{render_answer_text(answer.direct_answer, number_of)}</div>
        {reason}{claims_html}
      </div>""")

    if audit["issues"]:
        with st.expander(f"Verifier issues ({len(audit['issues'])})"):
            st.dataframe(pd.DataFrame(audit["issues"]), hide_index=True, use_container_width=True)
    if res["meta"].get("error"):
        st.warning(f"The language model call failed, so DocIntel refused instead of guessing: {res['meta']['error']}")

    verified = f'{audit["verified_claims_count"]}/{audit["total_claims"]}' if audit["total_claims"] else "n/a"
    stats = [
        ("Search", MODES[res["mode"]][0], f"top {len(results)} chunks"),
        ("Claims verified", verified, audit["status"].title()),
        ("Retrieval", f'{ret["retrieval_ms"]:.0f} ms', "dense + sparse + fusion" if "hybrid" in res["mode"] else "single engine"),
        ("End to end", f'{res["total_ms"] / 1000:.1f} s', generator.name.split(":")[-1]),
    ]
    st.html('<div class="di-stats">' + "".join(
        f'<div class="di-stat"><div class="k">{k}</div><div class="v">{esc(v)}</div><div class="s">{esc(s)}</div></div>'
        for k, v, s in stats) + "</div>")

    # --- sources
    st.html('<div class="di-label">Sources</div>')
    for i, c in enumerate(results, start=1):
        sig = []
        if c.get("sparse_rank"):
            sig.append(("BM25 #" + str(c["sparse_rank"]), c["sparse_rank"] == 1))
        if c.get("dense_rank"):
            sig.append(("Vector #" + str(c["dense_rank"]), c["dense_rank"] == 1))
        if c.get("rrf_score") is not None:
            sig.append((f'RRF {c["rrf_score"]:.4f}', False))
        if c.get("rerank_score") is not None:
            sig.append((f'Re-rank {c["rerank_score"]:.2f}', False))
        if c.get("dense_score") is not None and res["mode"] == "dense_only":
            sig.append((f'Cosine {c["dense_score"]:.3f}', False))
        if c.get("sparse_score") is not None and res["mode"] == "sparse_only":
            sig.append((f'BM25 {c["sparse_score"]:.2f}', False))
        sig_html = "".join(f'<span class="di-sig{" hit" if hit else ""}">{esc(t)}</span>' for t, hit in sig)
        st.html(f"""
          <div class="di-source{' cited' if c['chunk_id'] in cited else ''}">
            <div class="di-source-head">
              <div><div class="di-source-title"><span class="n">[{i}]</span>{esc(leaf(c['section_title']))}</div>
                   <div class="di-source-doc">{esc(doc_label(c['doc_id']))} · chunk {c['chunk_id']}</div></div>
              <div class="di-signals">{sig_html}</div>
            </div>
            <div class="di-source-body">{highlight(c['content'], res['query'])}</div>
          </div>""")

    with st.expander("How these sources were ranked"):
        rows = [{
            "Rank": i, "Section": leaf(c["section_title"]), "Document": c["doc_id"],
            "Vector rank": c.get("dense_rank"), "BM25 rank": c.get("sparse_rank"),
            "RRF score": c.get("rrf_score"), "Re-rank score": c.get("rerank_score"),
        } for i, c in enumerate(results, start=1)]
        st.dataframe(pd.DataFrame(rows).dropna(axis=1, how="all"), hide_index=True, use_container_width=True)
        st.caption("RRF score = sum of 1 / (60 + rank) over both engines. A chunk found by both engines usually "
                   "beats a chunk found by only one.")


# ----------------------------------------------------------------------------- benchmark tab
def parse_report(md: str) -> Dict[str, Any]:
    """Reads the markdown that app/evaluation/run_eval.py writes: header bullets + one table per section."""
    meta: Dict[str, str] = {}
    tables: Dict[str, pd.DataFrame] = {}
    section, rows = None, []

    def flush():
        if section and rows:
            head, body = rows[0], rows[2:]
            tables[section] = pd.DataFrame(body, columns=head)

    for line in md.splitlines():
        if line.startswith("- ") and ":" in line and not tables and section is None:
            key, _, val = line[2:].partition(":")
            meta[key.strip()] = val.strip()
        elif line.startswith("## "):
            flush()
            section, rows = line[3:].strip(), []
        elif line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    flush()
    return {"meta": meta, "tables": tables}


def pct(value: str) -> Optional[float]:
    try:
        return float(value.rstrip("%"))
    except (ValueError, AttributeError):
        return None


def benchmark_tab() -> None:
    reports = sorted((ROOT / "reports").glob("benchmark_*.md"))
    reports = [r for r in reports if r.name != "benchmark_latest.md"] or reports
    if not reports:
        st.html('<div class="di-empty">No benchmark yet. Run <code>python -m app.evaluation.run_eval</code>.</div>')
        return
    default = next((i for i, r in enumerate(reports) if "gemini" in r.name), len(reports) - 1)
    choice = st.selectbox("Report", reports, index=default, format_func=lambda p: p.stem.replace("_", " "))
    rep = parse_report(choice.read_text(encoding="utf-8"))
    overall = rep["tables"].get("Overall")
    if overall is None:
        st.warning("This report has no Overall table.")
        return
    overall = overall.set_index("Metric")
    modes = list(overall.columns)

    setup = "".join(f'<div class="k">{esc(k)}</div><div class="v">{esc(v.replace("`", ""))}</div>'
                    for k, v in rep["meta"].items() if k in ("Run", "Questions", "Embeddings", "Generator"))
    st.html(f'<div class="di-label">Setup</div><div class="di-setup">{setup}</div>')

    focus = "hybrid" if "hybrid" in modes else modes[-1]
    kpis = [
        ("Recall@3", "Recall@k (answerable)", "right chunk in the top 3"),
        ("Answer accuracy", "Answer accuracy (keywords)", "answers containing the facts"),
        ("Correct refusals", "Refusal accuracy (unanswerable)", "of unanswerable questions"),
        ("Citations verified", "Citation verifier pass rate", "answers passing the verifier"),
    ]
    tiles = []
    for title, row, sub in kpis:
        val = overall.loc[row, focus] if row in overall.index else "-"
        tiles.append(f'<div class="di-kpi"><div class="k">{title}</div><div class="v">{esc(val)}</div>'
                     f'<div class="s">{sub} · {esc(focus)}</div></div>')
    st.html(f'<div class="di-label">Headline ({esc(focus)} search)</div><div class="di-kpis">{"".join(tiles)}</div>')

    # Recall@3 by search strategy for three question groups (grouped bars, one axis)
    groups = {
        "All answerable": ("Overall", "Recall@k (answerable)"),
        "Exact error codes": ("Exact identifiers (codes like ERR-KMS-009), 7 questions", "Recall@k"),
        "Two-section questions": ("Multi-hop (needs 2 sections), 15 questions", "Recall@k"),
    }
    records = []
    for group, (table, row) in groups.items():
        t = rep["tables"].get(table)
        if t is None:
            continue
        t = t.set_index("Metric")
        for m in modes:
            v = pct(t.loc[row, m]) if row in t.index else None
            if v is not None:
                records.append({"Strategy": MODES.get(m, (m,))[0], "Questions": group, "Recall@3 (%)": v})
    if records:
        df = pd.DataFrame(records)
        st.html('<div class="di-label">Recall@3 by search strategy</div>')
        order = [MODES.get(m, (m,))[0] for m in modes]
        base = alt.Chart(df).encode(
            x=alt.X("Strategy:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=400, labelColor="#5f6368", domainColor="#e5e7eb", tickColor="#e5e7eb")),
            xOffset=alt.XOffset("Questions:N", sort=list(groups)),
        )
        bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.82}).encode(
            y=alt.Y("Recall@3 (%):Q", scale=alt.Scale(domain=[0, 105]), title="Recall@3 (%)",
                    axis=alt.Axis(grid=True, gridColor="#ececec", domain=False, tickCount=5, labelColor="#5f6368", titleColor="#5f6368")),
            color=alt.Color("Questions:N", sort=list(groups), scale=alt.Scale(domain=list(groups), range=SERIES),
                            legend=alt.Legend(orient="top", title=None, labelColor="#191919")),
            tooltip=["Strategy", "Questions", alt.Tooltip("Recall@3 (%):Q", format=".1f")],
        )
        labels = base.mark_text(dy=-7, fontSize=11, color="#191919").encode(
            y="Recall@3 (%):Q", text=alt.Text("Recall@3 (%):Q", format=".1f"), detail="Questions:N")
        st.altair_chart((bars + labels).properties(height=320).configure_view(stroke=None), use_container_width=True)
        st.caption("Share of answerable questions where the right section was in the top 3 retrieved chunks.")

    with st.expander("All metrics in this report"):
        for name, table in rep["tables"].items():
            st.markdown(f"**{name}**")
            st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption("End-to-end latency in these reports includes free-tier rate-limit pacing and cached replies; "
                   "use the retrieval times.")


# ----------------------------------------------------------------------------- documents tab
def documents_tab() -> None:
    docs: Dict[str, List[Dict[str, Any]]] = {}
    for c in CHUNKS:
        docs.setdefault(c["doc_id"], []).append(c)
    st.html(f'<div class="di-label">{len(docs)} documents, {len(CHUNKS)} chunks</div>')
    summary = pd.DataFrame([{
        "Document": doc_label(d), "File": d, "Chunks": len(cs),
        "Characters": sum(c["char_count"] for c in cs),
    } for d, cs in docs.items()])
    st.dataframe(summary, hide_index=True, use_container_width=True)
    for d, cs in docs.items():
        with st.expander(f"{doc_label(d)}  ·  {len(cs)} chunks"):
            for c in cs:
                st.html(f'<div class="di-source"><div class="di-source-title">{esc(leaf(c["section_title"]))}</div>'
                        f'<div class="di-source-doc">chunk {c["chunk_id"]} · {c["char_count"]} characters · '
                        f'{esc(c["section_title"])}</div><div class="di-source-body">{md_inline(esc(c["content"]))}</div></div>')


# ----------------------------------------------------------------------------- page
header()
opts = sidebar()
tab_ask, tab_bench, tab_docs = st.tabs(["Ask", "Benchmark", "Documents"])
with tab_ask:
    ask_tab(opts)
with tab_bench:
    benchmark_tab()
with tab_docs:
    documents_tab()

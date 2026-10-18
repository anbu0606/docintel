"""
DocIntel - Streamlit explorer.

Tab 1: ask a question, switch retrieval mode, see the answer, its claims, the
       verifier's audit, and every retrieved chunk with its dense/sparse/RRF ranks.
Tab 2: the latest saved benchmark (python -m app.evaluation.run_eval).

Run:  streamlit run ui/streamlit_app.py
(The file is NOT called app.py on purpose: a script named app.py would shadow the
`app` package and break `from app...` imports.)
"""

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.generation.generator import GroundedGenerator  # noqa: E402
from app.generation.verifier import verify_citations  # noqa: E402
from app.ingestion.chunker import load_chunks  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402

st.set_page_config(page_title="DocIntel", layout="wide")


@st.cache_resource
def components():
    s = get_settings()
    chunks = load_chunks(s.chunks_path())
    return HybridRetriever(chunks, s), GroundedGenerator(s)


retriever, generator = components()
st.title("DocIntel: hybrid RAG with citation checks")
st.caption(f"Embeddings: {retriever.dense.embedder.name} | Store: {retriever.dense.store.name} | "
           f"Generator: {generator.name}")

tab_query, tab_bench = st.tabs(["Ask", "Benchmark"])

with tab_query:
    left, right = st.columns([1, 2])
    with left:
        mode = st.radio("Retrieval mode", ["hybrid", "dense_only", "sparse_only", "hybrid_rerank"])
        top_k = st.slider("Chunks given to the generator (top k)", 1, 6, 3)
        example = st.selectbox("Examples", [
            "What does error code ERR-KMS-009 indicate?",
            "How long can a developer stay signed in before their session ends?",
            "What 5xx error rate fires a critical alert, and what 5xx error rate on a canary triggers an automated rollback?",
            "What is the discount rate for AWS EC2 Spot instances in the Sydney region?",
        ])
    with right:
        q = st.text_input("Question", value=example)
        if st.button("Ask", type="primary") and q.strip():
            try:
                ret = retriever.search(q, top_k=top_k, mode=mode)
            except RuntimeError as exc:
                st.error(str(exc))
                st.stop()
            chunks = ret["results"]
            answer, meta = generator.generate(q, chunks)
            audit = verify_citations(answer, chunks)

            st.subheader("Answer")
            (st.warning if answer.confidence_level == "REFUSAL" else st.success)(answer.direct_answer)
            if answer.refusal_reason:
                st.caption(f"Refusal reason: {answer.refusal_reason}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Confidence", answer.confidence_level)
            c2.metric("Verifier", audit["status"])
            c3.metric("Retrieval", f"{ret['retrieval_ms']} ms")
            if audit["issues"]:
                st.error("Verifier issues")
                st.json(audit["issues"])
            if answer.claims:
                st.markdown("**Claims and citations**")
                for cl in answer.claims:
                    st.markdown(f"- {cl.statement}  `{', '.join(cl.supporting_chunk_ids)}`")

            st.subheader(f"Retrieved chunks ({len(chunks)})")
            for c in chunks:
                ranks = {k: c.get(k) for k in ("fused_rank", "dense_rank", "sparse_rank", "rrf_score",
                                                "dense_score", "sparse_score", "rerank_score") if c.get(k) is not None}
                with st.expander(f"[{c['chunk_id']}] {c['section_title'].split(' > ')[-1]} ({c['doc_id']})"):
                    st.caption(json.dumps(ranks))
                    st.write(c["content"])

with tab_bench:
    path = get_settings().data_dir / "processed" / "benchmark_report.json"
    md = ROOT / "reports" / "benchmark_latest.md"
    if md.exists():
        st.markdown(md.read_text(encoding="utf-8"))
    elif path.exists():
        st.json(json.loads(path.read_text())["metadata"])
    else:
        st.info("No benchmark yet. Run: python -m app.evaluation.run_eval")

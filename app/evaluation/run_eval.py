"""
DocIntel - Evaluation harness.

Runs every golden-set question through retrieval -> generation -> verification for each
retrieval mode, computes the metrics in metrics.py, and saves:

  data/processed/benchmark_report.json   full results + run metadata (read by the UI/API)
  reports/benchmark_latest.md            human-readable tables

Examples
  python -m app.evaluation.run_eval                                  # offline, dense vs sparse vs hybrid
  python -m app.evaluation.run_eval --modes dense_only,hybrid,hybrid_rerank
  python -m app.evaluation.run_eval --judge                          # + LLM-as-judge (needs an LLM key)
  python -m app.evaluation.run_eval --fail-under-recall 60           # CI gate: exit 1 if hybrid recall drops
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import PROJECT_ROOT, Settings, get_settings
from app.evaluation.metrics import aggregate, keywords_present, resolve_sections, retrieval_scores
from app.generation.generator import GroundedGenerator
from app.generation.llm import DailyQuotaExceeded, LLMProvider, get_judge_llm
from app.generation.prompts import (JUDGE_SYSTEM_INSTRUCTION, PROMPT_VERSION, JudgeVerdict,
                                    build_judge_prompt, build_user_prompt)
from app.generation.verifier import verify_citations
from app.ingestion.chunker import load_chunks
from app.retrieval.hybrid import HybridRetriever

GOLDEN_PATH = Path(__file__).with_name("golden_set.json")


def load_golden(path: Path = GOLDEN_PATH) -> List[Dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def judge(llm: LLMProvider, tc: Dict[str, Any], chunks: List[Dict[str, Any]], answer: str) -> Optional[Dict[str, Any]]:
    try:
        v = llm.structured(JUDGE_SYSTEM_INSTRUCTION,
                           build_judge_prompt(tc["question"], build_user_prompt(tc["question"], chunks),
                                              answer, tc["reference_answer"]),
                           JudgeVerdict)
        return v.model_dump()
    except Exception as exc:
        return {"error": str(exc)[:200]}


def evaluate_mode(retriever: HybridRetriever, generator: GroundedGenerator, golden: List[Dict[str, Any]],
                  chunks: List[Dict[str, Any]], mode: str, top_k: int,
                  judge_llm: Optional[LLMProvider] = None, use_llm: bool = True) -> Dict[str, Any]:
    """use_llm=False -> retrieval metrics only (no generation calls, no quota spent)."""
    rows = []
    consecutive_errors = 0
    for i, tc in enumerate(golden, start=1):
        t0 = time.perf_counter()
        ret = retriever.search(tc["question"], top_k=top_k, mode=mode)
        results = ret["results"]
        ids = [r["chunk_id"] for r in results]
        expected = resolve_sections(tc["expected_sections"], chunks)
        scores = retrieval_scores(ids, expected, tc["match"]) or {"hit": 0.0, "recall": 0.0, "rr": 0.0}
        if not use_llm:
            rows.append({"id": tc["id"], "tier": tc["tier"], "query_type": tc["query_type"],
                         "question": tc["question"], "is_answerable": tc["is_answerable"],
                         "retrieved_ids": ids, **scores, "generated": False,
                         "retrieval_ms": ret["retrieval_ms"], "total_ms": ret["retrieval_ms"]})
            continue
        try:
            answer, meta = generator.generate(tc["question"], results)
        except DailyQuotaExceeded as exc:
            raise SystemExit(quota_message(exc))
        audit = verify_citations(answer, results)
        total_ms = (time.perf_counter() - t0) * 1000

        refused = answer.confidence_level == "REFUSAL"
        row = {
            "id": tc["id"], "tier": tc["tier"], "query_type": tc["query_type"], "question": tc["question"],
            "is_answerable": tc["is_answerable"], "retrieved_ids": ids, **scores,
            "generated": True, "refused": refused,
            "answer_correct": (not refused) and keywords_present(answer.direct_answer, tc["answer_keywords"]),
            "answer": answer.direct_answer, "confidence": answer.confidence_level,
            "citation_status": audit["status"], "citation_issues": [i["type"] for i in audit["issues"]],
            "generation_error": meta["error"],
            "retrieval_ms": ret["retrieval_ms"], "total_ms": round(total_ms, 1),
        }
        if judge_llm is not None and not meta["error"]:      # nothing to judge if generation failed
            v = judge(judge_llm, tc, results, answer.direct_answer)
            if v and "error" in v and ("perday" in v["error"].lower() or "per day" in v["error"].lower()):
                raise SystemExit(quota_message(v["error"]))
            if v and "error" not in v:
                row["judge"] = v
            elif v:
                row["judge_error"] = v["error"]
        rows.append(row)

        # Progress line per question, so a slow run never looks frozen.
        status = f"ERROR {meta['error'][:80]}" if meta["error"] else answer.confidence_level
        print(f"  [{mode}] {i}/{len(golden)} {tc['id']}  {total_ms / 1000:.1f}s  {status}", flush=True)

        consecutive_errors = consecutive_errors + 1 if meta["error"] else 0
        if consecutive_errors >= 3:
            raise SystemExit(
                f"[x] Stopping: the last 3 LLM calls failed. Latest error:\n    {meta['error']}\n"
                "    Fix that first (model name, key or quota), then run again.")

    summary = aggregate(rows)
    summary["by_tier"] = {t: aggregate([r for r in rows if r["tier"] == t])
                          for t in ("single_hop", "multi_hop", "unanswerable")}
    summary["by_query_type"] = {q: aggregate([r for r in rows if r["query_type"] == q])
                                for q in ("exact_identifier", "natural_language")}
    return {"mode": mode, "top_k": top_k, "summary": summary, "rows": rows}


def quota_message(exc) -> str:
    return ("\n[x] Stopping: the free-tier DAILY request quota for this model is used up.\n"
            f"    {str(exc)[:300]}\n"
            "    Every answer received so far is saved in data/llm_cache/, so nothing is lost.\n"
            "    Run the SAME command again after the quota resets (midnight US Pacific time,\n"
            "    about 7 pm Sydney time in summer) and it continues where it stopped.\n"
            "    Or set JUDGE_MODEL / GEMINI_MODEL in .env to another model, which has its own quota.")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def _cell(value, unit: str) -> str:
    return "-" if value in ("-", None) else f"{value}{unit}"


def to_markdown(report: Dict[str, Any]) -> str:
    m = report["metadata"]
    lines = [
        "# DocIntel benchmark", "",
        f"- Run: {m['timestamp']} (commit `{m['git_commit']}`)",
        f"- Questions: {m['golden_set_size']} ({m['tiers']}) over {m['chunk_count']} chunks from {m['doc_count']} documents",
        f"- Embeddings: {m['embedding_model']} | Vector store: {m['vector_backend']} | top_k = {m['top_k']}",
        f"- Generator: {m['generator']} | Prompt: {m['prompt_version']} | Judge: {m['judge'] or 'none'}",
        f"- Answer metrics measured for: {', '.join(m.get('llm_modes') or [])} (other modes: retrieval only)", "",
    ]
    if m["embedding_model"].startswith("hashing"):
        lines += ["> WARNING: hashing embeddings are a test-only stand-in. Do not quote these dense numbers.", ""]
    if m["generator"] == "offline-extractive":
        lines += ["> Note: answers come from the offline extractive baseline (no LLM). "
                  "Answer/refusal numbers describe that baseline, not an LLM.", ""]
    modes = [r["mode"] for r in report["runs"]]
    s = {r["mode"]: r["summary"] for r in report["runs"]}

    def table(title, getter, keys):
        out = [f"## {title}", "", "| Metric | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
        for label, key, unit in keys:
            out.append(f"| {label} | " + " | ".join(_cell(getter(s[mo]).get(key, '-'), unit) for mo in modes) + " |")
        return out + [""]

    core = [("Hit@k (answerable)", "hit_at_k", "%"), ("Recall@k (answerable)", "recall_at_k", "%"),
            ("MRR", "mrr", ""), ("Answer accuracy (keywords)", "answer_accuracy", "%"),
            ("Refusal accuracy (unanswerable)", "refusal_accuracy", "%"),
            ("False refusal rate (answerable)", "false_refusal_rate", "%"),
            ("Citation verifier pass rate", "citation_pass_rate", "%"),
            ("Generation errors", "generation_errors", "")]
    lines += table("Overall", lambda x: x, core)
    lat = [("Retrieval p50", "retrieval_p50", " ms"), ("Retrieval p95", "retrieval_p95", " ms"),
           ("End-to-end p50", "end_to_end_p50", " ms"), ("End-to-end p95", "end_to_end_p95", " ms")]
    lines += table("Latency", lambda x: x["latency_ms"], lat)
    rk = [("Recall@k", "recall_at_k", "%"), ("MRR", "mrr", "")]
    lines += table("Exact identifiers (codes like ERR-KMS-009), 7 questions", lambda x: x["by_query_type"]["exact_identifier"], rk)
    lines += table("Natural-language paraphrases, 8 questions", lambda x: x["by_query_type"]["natural_language"], rk)
    lines += table("Multi-hop (needs 2 sections), 15 questions", lambda x: x["by_tier"]["multi_hop"], rk)
    if any("judge" in s[mo] for mo in modes):
        jd = [("Faithfulness (1-5)", "faithfulness_avg", ""), ("Answer relevance (1-5)", "answer_relevance_avg", ""),
              ("Judge: correct", "correct_pct", "%")]
        lines += table("LLM-as-judge", lambda x: x.get("judge", {}), jd)
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None, settings: Optional[Settings] = None,
         retriever: Optional[HybridRetriever] = None, generator: Optional[GroundedGenerator] = None) -> Dict[str, Any]:
    p = argparse.ArgumentParser(description="DocIntel benchmark")
    p.add_argument("--modes", default="dense_only,sparse_only,hybrid")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--judge", action="store_true", help="score answers with an LLM judge (JUDGE_MODEL)")
    p.add_argument("--llm-modes", default="",
                   help="modes that call the LLM (comma list). Others get retrieval metrics only. "
                        "Default: all modes. Use 'hybrid' to save free-tier quota.")
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    p.add_argument("--fail-under-recall", type=float, default=None,
                   help="exit 1 if hybrid recall@k is below this percentage (CI quality gate)")
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args(argv)

    s = settings or get_settings()
    chunks = load_chunks(s.chunks_path())
    golden = load_golden()
    if args.limit:
        golden = golden[:args.limit]
    retriever = retriever or HybridRetriever(chunks, s)
    generator = generator or GroundedGenerator(s)
    judge_llm = get_judge_llm(s) if args.judge else None
    if args.judge and judge_llm is None:
        print("[!] --judge needs LLM_PROVIDER=gemini or anthropic; continuing without judge.")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    llm_modes = [m.strip() for m in args.llm_modes.split(",") if m.strip()] or modes
    runs = []
    for mode in modes:
        use_llm = mode in llm_modes
        print(f"[*] {mode} ({'retrieval + answers' if use_llm else 'retrieval only'}) ...", flush=True)
        runs.append(evaluate_mode(retriever, generator, golden, chunks, mode, args.k,
                                  judge_llm if use_llm else None, use_llm=use_llm))

    report = {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": git_commit(), "python": platform.python_version(),
            "golden_set_size": len(golden),
            "tiers": ", ".join(f"{t}={sum(1 for g in golden if g['tier'] == t)}"
                               for t in ("single_hop", "multi_hop", "unanswerable")),
            "chunk_count": len(chunks), "doc_count": len({c["doc_id"] for c in chunks}),
            "embedding_model": retriever.dense.embedder.name, "vector_backend": retriever.dense.store.name,
            "generator": generator.name, "judge": judge_llm.name if judge_llm else None,
            "llm_modes": llm_modes,
            "prompt_version": PROMPT_VERSION, "top_k": args.k, "rrf_k": s.rrf_k,
            "candidate_pool": s.candidate_pool,
        },
        "runs": runs,
    }
    md = to_markdown(report)
    print("\n" + md)
    if not args.no_save:
        out_json = s.data_dir / "processed" / "benchmark_report.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        (PROJECT_ROOT / "reports").mkdir(exist_ok=True)
        (PROJECT_ROOT / "reports" / "benchmark_latest.md").write_text(md, encoding="utf-8")
        print(f"\n[+] saved {out_json} and reports/benchmark_latest.md")

    if args.fail_under_recall is not None:
        hyb = next((r for r in runs if r["mode"] == "hybrid"), None)
        if hyb and hyb["summary"]["recall_at_k"] < args.fail_under_recall:
            print(f"[x] QUALITY GATE FAILED: hybrid recall {hyb['summary']['recall_at_k']}% < {args.fail_under_recall}%")
            sys.exit(1)
    return report


if __name__ == "__main__":
    main()

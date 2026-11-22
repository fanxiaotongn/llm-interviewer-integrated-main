"""Agent7 的教材查询改写与混合检索；教材只作知识核查参考。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from agents.deepseek_client import load_env
from standalone_query_rewrite import RewriteError, extract_query_items
from standalone_retrieval import RetrievalConfig, RetrievalError, TextbookRetriever


DEFAULT_HOST = "101.35.45.108"
DEFAULT_COLLECTION = "teaching_textbooks_rebuilt_76c42ab54374"
MAX_REFERENCES = 12
REFERENCE_CHAR_LIMIT = 1200


def textbook_enabled(env_file: Path | None = None) -> bool:
    """教材检索显式开启；未配置时保持原有 Agent7 工作流。"""
    load_env(env_file)
    flag = os.getenv("AGENT7_TEXTBOOK_RAG_ENABLED", "0").strip().lower()
    if flag in {"0", "false", "no", "off", ""}:
        return False
    if flag in {"1", "true", "yes", "on"}:
        return True
    raise ValueError("AGENT7_TEXTBOOK_RAG_ENABLED 只能是 0 或 1")


def teaching_transcript(facts: dict[str, Any]) -> str:
    """只提交试讲阶段 ASR，不混入考前答辩和考后答辩。"""
    stage = facts.get("teaching_stage", {})
    start, end = stage.get("start"), stage.get("end")
    items = facts.get("transcript", {}).get("items", [])
    selected = []
    for item in items:
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        item_stage = item.get("stage")
        in_time = (
            isinstance(start, (int, float)) and isinstance(end, (int, float))
            and isinstance(item.get("start"), (int, float))
            and start <= item["start"] < end
        )
        if item_stage == "teaching" or (not item_stage and in_time):
            selected.append(item)
    selected.sort(key=lambda item: float(item.get("start") or 0))
    transcript = "\n".join(str(item["text"]).strip() for item in selected)
    if not transcript:
        raise ValueError("Agent7 教材查询改写缺少试讲阶段转录文本")
    return transcript


def _config_from_env() -> RetrievalConfig:
    try:
        port = int(os.getenv("AGENT7_TEXTBOOK_CHROMA_PORT", "8000"))
        candidate_k = int(os.getenv("AGENT7_TEXTBOOK_CANDIDATE_K", "20"))
        rrf_k = int(os.getenv("AGENT7_TEXTBOOK_RRF_K", "60"))
    except ValueError as error:
        raise ValueError("Agent7 教材检索端口或候选数量配置不是整数") from error
    config = RetrievalConfig(
        chroma_host=os.getenv("AGENT7_TEXTBOOK_CHROMA_HOST", DEFAULT_HOST),
        chroma_port=port,
        chroma_ssl=os.getenv("AGENT7_TEXTBOOK_CHROMA_SSL", "0").strip() == "1",
        collection=os.getenv("AGENT7_TEXTBOOK_COLLECTION", DEFAULT_COLLECTION),
        candidate_k=candidate_k,
        top_k=2,
        rrf_k=rrf_k,
    )
    config.validate()
    return config


def retrieve_textbook_references(
    facts: dict[str, Any], env_file: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """一次查询改写，最多八次混合检索；同一考生仅初始化一次 BM25。"""
    load_env(env_file)
    transcript = teaching_transcript(facts)
    try:
        queries = extract_query_items(transcript)
        if not queries:
            return {"status": "no_topics", "queries": [], "references": []}, {"rewrite_calls": 1, "retrieval_calls": 0}
        config = _config_from_env()
        references: list[dict[str, Any]] = []
        by_chunk: dict[str, dict[str, Any]] = {}
        with TextbookRetriever(config) as retriever:
            for query_item in queries:
                result = retriever.retrieve(
                    query_item["query"], top_k=2, keywords=query_item["keywords"],
                )
                for row in result["retrieved"]:
                    chunk_id = row["id"]
                    if chunk_id in by_chunk:
                        by_chunk[chunk_id]["topics"].append(query_item["topic"])
                        continue
                    if len(references) >= MAX_REFERENCES:
                        continue
                    reference = {
                        "ref_id": f"KB{len(references) + 1:02d}",
                        "chunk_id": chunk_id,
                        "content": row["content"][:REFERENCE_CHAR_LIMIT],
                        "metadata": row.get("metadata") or {},
                        "topics": [query_item["topic"]],
                    }
                    references.append(reference)
                    by_chunk[chunk_id] = reference
        return {
            "status": "retrieved" if references else "no_hits",
            "collection": config.collection,
            "queries": queries,
            "references": references,
        }, {"rewrite_calls": 1, "retrieval_calls": len(queries), "reference_count": len(references)}
    except (RewriteError, RetrievalError, ImportError, OSError) as error:
        raise ValueError(f"Agent7 教材检索失败：{error}") from error

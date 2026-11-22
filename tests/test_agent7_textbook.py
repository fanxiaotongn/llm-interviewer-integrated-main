"""Agent7 教材改写、BM25 关键词和知识参考接线的离线测试。"""

from __future__ import annotations

import unittest
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from agents import agent7_legacy as agent7_implementation
from agents.agent7_textbook import retrieve_textbook_references, teaching_transcript
from scoring.report_builder import build_report
from standalone_query_rewrite import RewriteError, _parse_items
from standalone_retrieval import RetrievalConfig, TextbookRetriever, main as retrieval_main, tokenize


def sample_facts() -> dict:
    return {
        "teaching_stage": {"start": 10.0, "end": 30.0},
        "transcript": {"items": [
            {"stage": "structured_qa", "start": 1.0, "text": "考前答辩不要检索"},
            {"stage": "teaching", "start": 12.0, "text": "今天学习洋务运动。"},
            {"stage": "teaching", "start": 20.0, "text": "洋务运动主要内容包括创办企业。"},
            {"stage": "defense", "start": 31.0, "text": "考后答辩不要检索"},
        ]},
        "teaching_units": {"items": []},
        "events": {"items": []},
    }


class Agent7TextbookTests(unittest.TestCase):
    def test_only_teaching_transcript_is_rewritten(self) -> None:
        text = teaching_transcript(sample_facts())
        self.assertIn("洋务运动", text)
        self.assertNotIn("考前答辩", text)
        self.assertNotIn("考后答辩", text)

    def test_sample_facts_have_teaching_text_for_rewrite(self) -> None:
        sample = Path("outputs/1_62.8/processed/facts.json")
        if not sample.exists():
            self.skipTest("当前工作区没有示例 facts.json")
        facts = json.loads(sample.read_text(encoding="utf-8"))
        text = teaching_transcript(facts)
        expected = "\n".join(
            item["text"].strip() for item in sorted(
                (item for item in facts["transcript"]["items"] if item.get("stage") == "teaching" and item.get("text", "").strip()),
                key=lambda item: float(item.get("start") or 0),
            )
        )
        self.assertTrue(expected)
        self.assertEqual(text, expected)

    def test_cli_passes_keywords_to_bm25_without_treating_them_as_config(self) -> None:
        fake = MagicMock()
        fake.__enter__.return_value = fake
        fake.retrieve.return_value = {"retrieved": []}
        with patch("standalone_retrieval.TextbookRetriever", return_value=fake) as retriever_type, \
             redirect_stdout(StringIO()):
            code = retrieval_main([
                "--query", "洋务运动的主要内容是什么？", "--keywords", "洋务运动", "创办企业",
                "--chroma-host", "101.35.45.108", "--collection", "teaching_textbooks_rebuilt_76c42ab54374",
            ])
        self.assertEqual(code, 0)
        config = retriever_type.call_args.args[0]
        self.assertEqual(config.chroma_host, "101.35.45.108")
        self.assertEqual(fake.retrieve.call_args.kwargs["keywords"], ["洋务运动", "创办企业"])

    def test_rewrite_items_keep_distinct_semantic_query_and_keywords(self) -> None:
        items = _parse_items('{"items":[{"topic":"洋务运动","query":"洋务运动的主要内容是什么",'
                             '"keywords":["洋务运动","创办企业","洋务运动"]}]}')
        self.assertEqual(items[0]["query"], "洋务运动的主要内容是什么")
        self.assertEqual(items[0]["keywords"], ["洋务运动", "创办企业"])
        with self.assertRaises(RewriteError):
            _parse_items('{"items":[{"topic":"洋务运动","query":"洋务运动"}]}')

    def test_bm25_uses_rewritten_keywords_not_vector_query(self) -> None:
        retriever = TextbookRetriever.__new__(TextbookRetriever)
        retriever.closed = False
        retriever.config = RetrievalConfig(candidate_k=2, top_k=1)
        retriever.ids = ["chunk-1"]
        retriever.corpus = {"chunk-1": {"content": "洋务运动创办企业", "metadata": {"book": "历史"}}}
        retriever.collection = MagicMock()
        retriever.collection.name = "test"
        retriever.collection.query.return_value = {"ids": [["chunk-1"]], "distances": [[0.2]]}
        retriever.bm25 = MagicMock()
        retriever.bm25.get_scores.return_value = [1.5]
        retriever._embed = lambda _query: [1.0]

        result = retriever.retrieve("洋务运动有什么主要内容？", keywords=["创办企业"])

        retriever.bm25.get_scores.assert_called_once_with(tokenize("创办企业"))
        self.assertEqual(result["bm25_keywords"], ["创办企业"])
        self.assertEqual(result["retrieved"][0]["id"], "chunk-1")

    def test_rewrite_and_retrieval_run_once_per_candidate(self) -> None:
        items = [
            {"topic": "洋务运动", "query": "洋务运动的主要内容", "keywords": ["洋务运动", "企业"]},
            {"topic": "洋务企业", "query": "洋务企业有哪些", "keywords": ["洋务企业"]},
        ]
        fake = MagicMock()
        fake.__enter__.return_value = fake
        fake.retrieve.side_effect = [
            {"retrieved": [{"id": "chunk-1", "content": "创办军事工业", "metadata": {"book": "历史"}}]},
            {"retrieved": [{"id": "chunk-1", "content": "创办军事工业", "metadata": {"book": "历史"}}]},
        ]
        with patch("agents.agent7_textbook.extract_query_items", return_value=items) as rewrite, \
             patch("agents.agent7_textbook.TextbookRetriever", return_value=fake) as retriever_type:
            result, usage = retrieve_textbook_references(sample_facts())
        rewrite.assert_called_once()
        retriever_type.assert_called_once()
        self.assertEqual(fake.retrieve.call_count, 2)
        self.assertEqual(fake.retrieve.call_args_list[0].kwargs["keywords"], ["洋务运动", "企业"])
        self.assertEqual(result["references"][0]["topics"], ["洋务运动", "洋务企业"])
        self.assertEqual(len(result["references"]), 1)
        self.assertEqual(usage["retrieval_calls"], 2)

    def test_agent7_receives_textbook_as_reference_not_performance_evidence(self) -> None:
        textbook = {"status": "retrieved", "queries": [], "references": [{
            "ref_id": "KB01", "chunk_id": "chunk-1", "content": "洋务运动创办企业。",
            "metadata": {"book": "历史"}, "topics": ["洋务运动"],
        }]}
        prompt = agent7_implementation.build_prompt(sample_facts(), textbook)
        self.assertIn("KB01", prompt)
        self.assertIn("不是考生现场表现证据", prompt)
        self.assertNotIn("考前答辩不要检索", prompt)

        with patch.object(agent7_implementation, "textbook_enabled", return_value=True), \
             patch.object(agent7_implementation, "retrieve_textbook_references", return_value=(textbook, {"rewrite_calls": 1})), \
             patch.object(agent7_implementation, "call_deepseek_json", return_value=({"text_evidence": [
                 {"id": 4, "status": "部分支持", "reference_ids": ["KB01"],
                  "fact_evidence": ["试讲原话"], "interpretation": "教材核查"},
             ]}, {})):
            extracted, usage = agent7_implementation.extract(sample_facts())
        self.assertEqual(extracted["textbook_retrieval"]["status"], "retrieved")
        self.assertEqual(usage["textbook"]["rewrite_calls"], 1)
        report = build_report("candidate", {"teaching_implementation": {
            "status": "evidence_extracted", "evidence": extracted,
        }})
        agent7 = report["agents"]["agent7"]
        self.assertEqual(agent7["input_coverage"]["textbook"]["sources"][0]["ref_id"], "KB01")
        self.assertTrue(any("KB01" in note for note in agent7["evidence"][3]["notes"]))

    def test_unknown_textbook_reference_is_rejected(self) -> None:
        textbook = {"status": "retrieved", "queries": [], "references": []}
        with patch.object(agent7_implementation, "textbook_enabled", return_value=True), \
             patch.object(agent7_implementation, "retrieve_textbook_references", return_value=(textbook, {})), \
             patch.object(agent7_implementation, "call_deepseek_json", return_value=({"text_evidence": [
                 {"id": 4, "status": "部分支持", "reference_ids": ["KB99"]},
             ]}, {})):
            with self.assertRaisesRegex(ValueError, "不存在的教材片段"):
                agent7_implementation.extract(sample_facts())


if __name__ == "__main__":
    unittest.main()

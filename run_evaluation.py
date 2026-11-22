from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agents.agent3_appearance import prepare as prepare_appearance
from agents.agent4_verbal import prepare as prepare_verbal
from preprocessing.repository import CandidateFileRepository
from preprocessing.question import question_fields
from preprocessing.validate_dataset import assess_stage_completeness
from workflow.graph import empty_evaluation
from workflow.runner import run_candidate_workflow


def main() -> int:
    parser = argparse.ArgumentParser(description="run the evaluation workflow")
    parser.add_argument("--data-root", type=Path, default=Path("data/candidates"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--extract-evidence", action="store_true", help="run Agent7 text/board and Agent8 text evidence extraction")
    parser.add_argument("--score-teaching", action="store_true", help="score Agent7/8; Agent7 requires readable board images for its 35-point result")
    parser.add_argument("--extract-multimodal-evidence", action="store_true", help="run Qwen-Omni Agent3/4 evidence extraction")
    parser.add_argument("--score-multimodal", action="store_true", help="score Agent3/4 from Qwen-Omni evidence")
    parser.add_argument("--score-design", action="store_true", help="run and score Agent6 teaching design")
    parser.add_argument("--score-text-dimensions", action="store_true", help="run and score Agent1/2/5")
    parser.add_argument("--agent7-textbook-rag", action="store_true", help="enable Agent7 textbook query rewrite and Chroma hybrid retrieval")
    parser.add_argument("--identity-bundle", type=Path, help="Reuse source-bound verified defense identity only, never old scores")
    parser.add_argument("--env", type=Path, default=Path(".env"))
    args = parser.parse_args()
    if args.agent7_textbook_rag:
        os.environ["AGENT7_TEXTBOOK_RAG_ENABLED"] = "1"

    repository = CandidateFileRepository(args.data_root)
    repository.load_candidate(args.candidate_id)
    source = args.data_root / args.candidate_id
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    completeness = assess_stage_completeness(source, manifest)
    if completeness["status"] != "complete":
        raise ValueError(f"{args.candidate_id}: 原始三阶段资料未验收完整：{completeness['reasons'] or completeness['status']}")
    out = args.output_root / args.candidate_id
    out.mkdir(parents=True, exist_ok=True)
    agent_outputs = out / "agent_outputs"
    agent_outputs.mkdir(parents=True, exist_ok=True)
    if (agent_outputs / 'evaluation.json').exists() or (agent_outputs / 'agent7_seven').exists():
        raise FileExistsError('该目录已有评分结果或评分轨迹；请选择新的output-root，禁止覆盖或重复调用已完成评分')
    evaluation = empty_evaluation(args.candidate_id)
    facts_path = out / "processed" / "facts.json"
    if not facts_path.exists():
        raise FileNotFoundError("run run_preprocessing.py first to create facts.json")
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    # Also supports existing facts files: use the current manifest without rewriting old facts.
    facts["question"] = question_fields(manifest.get("question"))
    # 媒体资产以考生输出目录为根保存相对路径；只在内存中注入解析根目录。
    facts["_asset_root"] = str(out.resolve())
    facts["_facts_path"] = str(facts_path.resolve())
    facts["_data_root"] = str(args.data_root.resolve())
    facts["_agent_output_root"] = str(agent_outputs.resolve())
    if args.identity_bundle:
        facts["_identity_bundle"] = str(args.identity_bundle.resolve())
    if args.extract_evidence or args.score_teaching or args.extract_multimodal_evidence or args.score_multimodal or args.score_design or args.score_text_dimensions:
        evaluation = run_candidate_workflow(
            args.candidate_id,
            facts,
            args.env,
            score_teaching=args.score_teaching,
            score_multimodal=args.score_multimodal,
            score_design=args.score_design,
            score_text_dimensions=args.score_text_dimensions,
            extract_teaching=args.extract_evidence,
            extract_multimodal=args.extract_multimodal_evidence,
        )
        (agent_outputs / "evaluation.json").write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"evaluation workflow output: {agent_outputs / 'evaluation.json'}")
        return 0 if evaluation.get("status") != "incomplete" else 2
    appearance_inputs = prepare_appearance(facts)["inputs"]
    verbal_inputs = prepare_verbal(facts)["inputs"]
    evaluation["agents"]["agent3"]["input_coverage"]["units"] = {
        "total": len(appearance_inputs.get("units", [])), "observed": 0, "failed": [],
    }
    evaluation["agents"]["agent4"]["input_coverage"]["units"] = {
        "total": len(verbal_inputs.get("units", [])), "observed": 0, "failed": [],
    }
    (agent_outputs / "evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"evaluation template: {agent_outputs / 'evaluation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

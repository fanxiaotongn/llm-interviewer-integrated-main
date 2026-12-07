from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agents.agent3_appearance import prepare as prepare_appearance
from agents.agent4_verbal import prepare as prepare_verbal
from preprocessing.repository import CandidateFileRepository
from workflow.graph import empty_evaluation
from workflow.runner import run_candidate_workflow


def main() -> int:
    parser = argparse.ArgumentParser(description="run the evaluation workflow")
    parser.add_argument("--data-root", type=Path, default=Path("data/candidates"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--extract-evidence", action="store_true", help="run Agent7 text/board and Agent8 text evidence extraction")
    parser.add_argument("--score-teaching", action="store_true", help="score Agent7/8; Agent7 requires readable board images for its 35-point result")
    parser.add_argument("--agent7-only", action="store_true", help="run only the formal Agent7 service with text identity preparation; skip other agents, redline and chief")
    parser.add_argument("--identity-bundle", type=Path, help="with --agent7-only, reuse a verified identity bundle only after exact question/text/time binding")
    parser.add_argument("--extract-multimodal-evidence", action="store_true", help="run Qwen-Omni Agent3/4 evidence extraction")
    parser.add_argument("--score-multimodal", action="store_true", help="score Agent3/4 from Qwen-Omni evidence")
    parser.add_argument("--score-design", action="store_true", help="run and score Agent6 teaching design")
    parser.add_argument("--score-text-dimensions", action="store_true", help="run and score Agent1/2/5")
    parser.add_argument("--evaluate-chief", action="store_true", help="兼容参数，评分流程默认运行合并后的总考官")
    parser.add_argument("--agent7-textbook-rag", action="store_true", help="enable Agent7 textbook query rewrite and Chroma hybrid retrieval")
    parser.add_argument("--env", type=Path, default=Path(".env"))
    args = parser.parse_args()
    if args.identity_bundle and not args.agent7_only:
        parser.error('--identity-bundle目前用于--agent7-only；完整工作流不隐式复用身份包')
    if args.agent7_textbook_rag:
        os.environ["AGENT7_TEXTBOOK_RAG_ENABLED"] = "1"

    repository = CandidateFileRepository(args.data_root)
    candidate = repository.load_candidate(args.candidate_id)
    out = args.output_root / args.candidate_id
    out.mkdir(parents=True, exist_ok=True)
    agent_outputs = out / "agent_outputs"
    agent_outputs.mkdir(parents=True, exist_ok=True)
    if (agent_outputs / "evaluation.json").exists() or (agent_outputs / "agent7_seven").exists():
        raise FileExistsError(
            "该目录已有评估报告或Agent7轨迹；请指定新的--output-root，避免覆盖既有结果"
        )
    evaluation = empty_evaluation(args.candidate_id)
    facts_path = out / "processed" / "facts.json"
    if not facts_path.exists():
        raise FileNotFoundError("run run_preprocessing.py first to create facts.json")
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    # 媒体资产以考生输出目录为根保存相对路径；只在内存中注入解析根目录。
    facts["_asset_root"] = str(out.resolve())
    facts["_candidate_root"] = str(candidate.root.resolve())
    facts["_agent_output_root"] = str(agent_outputs.resolve())
    if args.agent7_only:
        from agents.agent7_service import evaluate
        from preprocessing.interview_identity.shared import prepare
        from scoring.report_builder import AGENTS, build_report
        if (facts.get('quality') or {}).get('status') != 'passed':
            raise ValueError('Agent7评分前须先生成并验收与当前事件一致的媒体，不能跳过预处理验收')
        identity_name = 'identity_verified' if args.identity_bundle else 'identity'
        if (agent_outputs / identity_name).exists():
            raise FileExistsError('该身份准备目录已存在；请使用新输出目录，不覆盖身份记录')
        enriched, identity = prepare(facts, args.env, bundle=args.identity_bundle,
                                     artifact_dir=agent_outputs / identity_name)
        roles_file = 'facts_with_roles_verified.json' if args.identity_bundle else 'facts_with_roles.json'
        (agent_outputs / roles_file).write_text(
            json.dumps(enriched, ensure_ascii=False, indent=2), encoding='utf-8')
        result, usage = evaluate(enriched, args.env)
        result['usage'] = usage
        (agent_outputs / 'agent7_raw.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        modules = {module: {'status': 'skipped'} for _, module, _, _ in AGENTS}
        modules['teaching_implementation'] = result
        report = build_report(args.candidate_id, modules, facts=enriched,
                              metadata={'speaker_role_identification': identity})
        report['runtime']['run_scope'] = 'agent7_only'
        (agent_outputs / 'evaluation.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"Agent7 status={result['status']}; score={result.get('score_details', {}).get('score')}")
        print(f"evaluation: {agent_outputs / 'evaluation.json'}")
        return 0 if result['status'] == 'scored' else 1
    if args.extract_evidence or args.score_teaching or args.extract_multimodal_evidence or args.score_multimodal or args.score_design or args.score_text_dimensions or args.evaluate_chief:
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
            evaluate_chief=args.evaluate_chief,
        )
        (agent_outputs / "evaluation.json").write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"evaluation workflow output: {agent_outputs / 'evaluation.json'}")
        return 0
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

"""单个考生的正式事件、媒体资产、音频与 Agent1–8 评估入口。"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run_step(command: list[str], title: str) -> None:
    print(f"\n=== {title} ===", flush=True)
    # 阶段命令改为 -m 后，仍允许从项目目录之外启动根入口；保留调用者的工作目录，
    # 因而 --data-root/--output-root 的相对路径语义不变。
    env = os.environ.copy()
    project_root = str(Path(__file__).resolve().parent)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (project_root, env.get("PYTHONPATH"))))
    subprocess.run(command, check=True, env=env)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="preprocess one candidate and run the complete evaluation workflow"
    )
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/candidates"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument(
        "--skip-audio",
        action="store_true",
        help="skip waveform-based audio preprocessing",
    )
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="only prepare facts.json and do not call Agent1-8",
    )
    parser.add_argument(
        "--reuse-semantic-raw",
        action="store_true",
        help="reuse a saved semantic-segmentation response during preprocessing",
    )
    parser.add_argument(
        "--agent7-textbook-rag",
        action="store_true",
        help="enable Agent7 textbook query rewrite and Chroma hybrid retrieval",
    )
    parser.add_argument(
        "--evaluate-chief",
        action="store_true",
        help="兼容参数，评分流程默认运行合并后的总考官",
    )
    args = parser.parse_args()
    if args.agent7_textbook_rag:
        os.environ["AGENT7_TEXTBOOK_RAG_ENABLED"] = "1"

    root = Path(__file__).resolve().parent
    python = sys.executable
    common = [
        python,
        str(root / "run_preprocessing.py"),
        "--data-root",
        str(args.data_root),
        "--output-root",
        str(args.output_root),
        "--candidate-id",
        args.candidate_id,
    ]
    run_step(common, "文本、教案和教学事件预处理")

    semantic_command = [
            python,
            "-m", "preprocessing.commands", "semantic-segmentation",
            "--data-root", str(args.data_root),
            "--output-root", str(args.output_root),
            "--candidate-id", args.candidate_id,
            "--env", str(args.env),
        ]
    if args.reuse_semantic_raw:
        semantic_command.append("--reuse-raw")
    run_step(
        semantic_command,
        "一次 DeepSeek 文本语义切分并生成教学组织单元媒体资产",
    )
    run_step(
        [
            python,
            "-m", "preprocessing.commands", "event-quality",
            "--data-root", str(args.data_root),
            "--output-root", str(args.output_root),
            "--candidate-id", args.candidate_id,
        ],
        "正式事件和媒体资产质量验收",
    )

    if not args.skip_audio:
        run_step(
            [
                python,
                "-m", "preprocessing.commands", "audio",
                "--data-root",
                str(args.data_root),
                "--output-root",
                str(args.output_root),
                "--candidate-id",
                args.candidate_id,
            ],
            "波形音频预处理",
        )

    if not args.skip_evaluation:
        evaluation_command = [
            python,
            str(root / "run_evaluation.py"),
            "--data-root",
            str(args.data_root),
            "--output-root",
            str(args.output_root),
            "--candidate-id",
            args.candidate_id,
            "--score-text-dimensions",
            "--score-design",
            "--score-teaching",
            "--score-multimodal",
        ]
        if args.evaluate_chief:
            evaluation_command.append("--evaluate-chief")
        evaluation_command.extend(("--env", str(args.env)))
        run_step(
            evaluation_command,
            "Agent1–8 全量评估" + ("及 Agent9 总考官评估" if args.evaluate_chief else ""),
        )

    output = args.output_root / args.candidate_id
    print(f"\nPipeline completed: {output}")
    print(f"facts: {output / 'processed' / 'facts.json'}")
    if not args.skip_evaluation:
        print(f"evaluation: {output / 'agent_outputs' / 'evaluation.json'}")
        evaluation = json.loads((output / "agent_outputs" / "evaluation.json").read_text(encoding="utf-8"))
        print(f"evaluation status: {evaluation.get('status')}")
        if evaluation.get("status") == "incomplete":
            print(f"incomplete agents: {evaluation.get('summary', {}).get('incomplete_agents', [])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

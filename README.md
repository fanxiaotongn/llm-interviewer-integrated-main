# llm-interviewer-integrated

默认Agent7已迁为runtime_fix_v2来源的七分项正式实现（2026-11-22），入口为`agents/agent7_implementation.py`，引擎在`agents/agent7_seven/`。共享身份准备、七项统一报告、内容段边界和可重建原话均已接入；完整运行与依赖说明见[Agent7主工作流迁移说明](docs/AGENT7_MAIN_WORKFLOW.md)。发布包含正式代码和远程教材RAG，不包含本地实验、历史评分和实际密钥，详见[发布范围](docs/RELEASE_SCOPE.md)。


基于文件数据集的教学面试评分工程，正式工作流包含预处理和 Agent1–8。

当前不依赖前端或成绩数据库，采用“文件数据集 + JSON 产物”的方式运行；Agent7 教材核查需要独立的 Chroma 教材数据库及嵌入服务。

## 安装与配置

推荐 Python 3.10/3.11，安装系统 FFmpeg 和 FFprobe，并在项目根目录执行：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

在本地 `.env` 填写自己的密钥和服务连接配置。模板中的所有密钥均为空；`.env` 及其本地变体不应提交。`requirements.txt` 已包含新版 Agent7 必需的教材检索依赖，但不会部署外部模型服务或教材库。

详细配置、服务要求及启动示例见 [安装与外部服务说明](docs/INSTALLATION_AND_SERVICES.md)。本次仅补齐安装材料，未进行全新环境独立安装验证。

## 数据流

```text
原始数据集
  -> 数据校验/标准化
  -> 事实底座（facts.json）
  -> Agent 证据提取
  -> Agent 评分
  -> JSON/Markdown 结果
```

## 目录职责

- `config/`：模型、路径和评分标准配置。
- `preprocessing/`：数据校验、标准化、文本事件切分、事实底座和教学组织单元资产。
- `workflow/`：状态结构和评分工作流编排。
- `agents/`：Agent1–8 的证据提取与评分；Agent9/10 尚未接入。
- `scoring/`：评分解析、计算和报告构建。
- 正式工作流入口为 `run_pipeline.py`、`run_preprocessing.py`、`run_evaluation.py`；独立事件和音频阶段由 `python -m preprocessing.commands` 运行。新版 Agent7 使用 `agents/agent7_seven/baseline/retrieval.py`；根目录的 `standalone_query_rewrite.py`、`standalone_retrieval.py` 和 `ragas/` 保留历史独立检索入口，不属于新版默认调用路径。

当前以 `data/candidates/` 下含 `manifest.json` 的样本格式为输入；新增考生应先经过数据校验与预处理。
也可用 `--data-root` 直接指向外部原始数据目录，不必复制视频到项目；预处理只写 `--output-root`。

当前 `D:\历史` 批次的只读核验与可续跑预处理示例（运行时会对每份有效样本调用一次 DeepSeek 进行文本教学事件切分）：

```powershell
python -m preprocessing.validate_dataset --data-root "D:\历史" --output .\outputs\prepared_v1\dataset_audit.json
python -m preprocessing.batch_prepare --data-root "D:\历史" --output-root .\outputs\prepared_v1 --env .env --skip-audio --dry-run
python -m preprocessing.batch_prepare --data-root "D:\历史" --output-root .\outputs\prepared_v1 --env .env --skip-audio
```

批处理默认只纳入核验为 Agent7 可用的考生，已通过事件、资产和质量验收的样本会跳过；逐考生日志在 `batch_logs/`，进度在 `batch_status.json`。`--skip-audio` 只延后心理素质的波形指标，不影响 Agent7 所需的文本、教学单元和板书帧。以后去掉 `--skip-audio` 再运行同一批处理命令，会只对缺音频的已完成样本执行独立音频阶段，不重跑 DeepSeek 切分或教学单元资产。

## 当前运行方式

考生数据统一放在 `data/candidates/` 下，例如 `data/candidates/1_62.8/`。默认命令会扫描该目录下包含 `manifest.json` 的考生目录：

```powershell
python run_preprocessing.py --output-root .\outputs
# 如需计算耗时的波形音频指标，再单独执行：
python -m preprocessing.commands audio --candidate-id 1_62.8
# 一次完成基础预处理、正式事件切分与 unit 资产验收、音频分析、Agent1–8 评估：
python run_pipeline.py --candidate-id 1_62.8 --env .env
python run_evaluation.py --output-root .\outputs --candidate-id 1_62.8
python -m preprocessing.commands semantic-segmentation --candidate-id 1_62.8 --dry-run
python -m preprocessing.commands event-quality --candidate-id 1_62.8
python run_evaluation.py --candidate-id 1_62.8 --extract-evidence
```

预处理产物不会写回原始考生目录，而是保存到：

```text
outputs/
└─ 1_62.8/
   ├─ processed/
   │  ├─ facts.json
   │  ├─ unit_assets/            # 仅教学组织单元的视频和关键帧
   │  └─ _work/                 # 运行中间文件，可不作为正式输入查看
   └─ agent_outputs/
      └─ evaluation.json
```

后续真正的教学组织单元资产会放在：

```text
outputs/1_62.8/processed/unit_assets/
```

各 Agent 的证据提取结果和评分结果统一放在：

```text
outputs/1_62.8/agent_outputs/evaluation.json
```

文本/教案预处理默认不读取整段音频波形。基于时间戳转写的轻量指标仍会写入
`facts.json`；耗时的波形音频指标由 `python -m preprocessing.commands audio` 独立计算，完成后
合并回同一个 `facts.json`，供 Agent2 等后续节点使用。

文本证据提取与评分使用 `DEEPSEEK_*`；Agent3 的视频/关键帧观察、Agent4 的原始音频观察，以及 Agent7 的板书图像观察使用 `DASHSCOPE_API_KEY` 与 `QWEN_OMNI_MODEL`。Agent7 的教材向量嵌入单独使用 `QWEN_BASE_URL`、`QWEN_API_KEY`，并连接已有 Chroma 集合。新版默认流程不需要旧查询改写服务的 `DEEP_*` 配置；完整字段见 `.env.example`。

```dotenv
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
DASHSCOPE_API_KEY=
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_OMNI_MODEL=qwen3.5-omni-plus
```

新生成的 `evaluation.json` 使用 `schema_version: "2.0"`，单文件按
`summary`、`agents.agent1` 至 `agents.agent8`、`reference_scores`、`runtime`
组织。每个 Agent 固定包含 `score`、`criteria`、`evidence`、`assessment`、
`input_coverage`、`warnings` 和 `rubric_version`；证据只保存一次，分项通过
`evidence_ids` 引用。`score.value` 为 `null` 表示未完成评分，不作为零分；
只有八维都有有效分数时，`summary.total_score` 才产生总分。
`score.method` 标明分项如何合成维度分：Agent1/2 暂按等权平均，其他维度按分项求和；
考官参考分只放在 `reference_scores`，不会作为 Agent 评分输入。
Agent8 总评由已有两项评分理由整理；Agent3/4 观察失败时只说明证据不完整，
保留成功单元观察，不生成未经评分的表现评语。Agent7 已有的分项优点与不足
会归入统一的 `assessment` 字段。
Agent3 视频超出模型单字段大小上限时改用该教学单元的关键帧，并在
`input_coverage.units.keyframe_fallback` 和 `warnings` 中说明动态行为判断受限。
Agent3/4 若收到非预期结构的观察结果，会在证据中保留原始 JSON，列入
`input_coverage.units.unstructured`，供人工复核，不把它默默当作有效分项证据。
已有的旧版输出不会自动迁移；需在输入和评分内容确认后统一重跑。

Agent1/2/5/6/7/8 的文本证据提取与评分使用 DeepSeek；Agent3 的视频/关键帧观察、Agent4 的原始音频观察和 Agent7 的板书图像观察使用 Qwen-Omni。Agent3/4 的评分也由 DeepSeek 完成。
Agent7 当前正式引擎在 `agents/agent7_seven/`，来源为 `task_defense_v2_1_no_core_cap_integrated_c1_v3_runtime_fix_v2`，七项满分为 A4、C1 6、C2 6、C3 4、I4、B5、O6，合计35分。正常生成调用为“题目分析 → 合并初评 → 板书观察 → 合并终审”，另有共享文字身份准备与教材向量检索。题目目标只分析一次，后续复用；C1依据可重建的原话取证。完整说明见 [主工作流迁移说明](docs/AGENT7_MAIN_WORKFLOW.md)。旧五维实现与此前 C1 接入文档仅保留作历史参考，不是默认运行流程。
板书关键帧只在试讲最后一个有可用图像的教学单元中选择：对预处理已生成的帧比较清晰度、对比度并去重，默认按时间顺序提交质量较好的两张；末单元不可用时向前回退。选帧不调用模型、不修改原视频或 `facts.json`，也不能凭本地图像指标保证板书无遮挡；Qwen-Omni 必须依据实际可见画面判断。若未安装 Pillow，回退为从该单元取较晚的两张帧。
这恢复了文本与视觉/音频任务各自使用原模型的分工。若板书图像不存在、
看不清或模型调用失败，不根据转写伪造板书表现；Agent7 标为 `incomplete`，统一总分
为 `null`。Agent3 视觉观察或 Agent4 音频观察失败时，同样标记 `incomplete`，不会当作零分。
Agent7 的内容段边界可能使最终分低于七项原分之和，统一报告使用引擎最终分并保留修正轨迹。旧版样本输出不会自动重算，不应把旧五维分数当作新版结果。流程接通不代表模型判断均已正确。

### Agent7 教材知识库

新版正式评分沿用题目标题基础检索、课堂命题及答辩的定向检索，使用Qwen向量/BM25/RRF及已有Chroma集合，不调用旧的整篇转写查询改写服务。需配置QWEN_BASE_URL、QWEN_API_KEY以及教材集合连接参数，详情见[迁移说明](docs/AGENT7_MAIN_WORKFLOW.md)。DEEPSEEK_*负责文字生成，DASHSCOPE_API_KEY与QWEN_OMNI_MODEL负责板书。

--agent7-textbook-rag仅为旧命令兼容保留；新版七项评分始终使用教材检索，服务失败会如实标记失败，不能静默跳过后给完整成绩。

Agent6 当前正式评分基线为 v2.8：在 v2.7 区间锚点上精简明确了 OCR 不确定性处理和跨要素重复扣分边界。已完成 15 份针对性试跑；100 份 Agent6/7/8 全量验证待执行。
评分标准及区间表现描述位于 `config/rubrics/`；执行接线的离线测试位于 `tests/`。

没有真实数据时，预处理命令会明确报告没有考生目录，不会生成伪造评分结果。

语义事件切分单独执行，每个考生只调用一次 DeepSeek 文本模型；该命令不发送视频、音频或图片。没有配置 `DEEPSEEK_API_KEY` 时不会发起调用。

事件资产生成后，使用 `python -m preprocessing.commands event-quality` 做本地验收；只有报告为 `passed`，才建议进入 Agent 评分阶段。

实验评估脚本现分别位于 `scoring/teacher_interview_experiment.py` 与 `preprocessing/psych_quality_metrics.py`。正式链路通过模块导入复用其中的评分/角色识别和声学指标函数；若要独立执行实验命令，使用 `python -m scoring.teacher_interview_experiment` 或 `python -m preprocessing.psych_quality_metrics`。

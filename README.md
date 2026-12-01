# llm-interviewer-integrated

固定考生数据集的教学面试评分实验工程。

当前阶段不依赖前端和数据库，采用“文件数据集 + JSON 产物”的方式运行。真实数据集到位后，只需要补充 `CandidateFileRepository` 的数据适配逻辑，不改变后续工作流的数据契约。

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
- `agents/` 包含八个评分 Agent、红线 Agent 和合并仲裁职责后的总考官 Agent。
- `scoring/`：评分解析、计算和报告构建。
- 正式工作流入口为 `run_pipeline.py`、`run_preprocessing.py`、`run_evaluation.py`；独立事件和音频阶段由 `python -m preprocessing.commands` 运行。根目录的 `standalone_query_rewrite.py`、`standalone_retrieval.py` 是 Agent7 复用的教材检索实现，`ragas/` 保留同名独立命令入口。

当前以 `data/candidates/` 下含 `manifest.json` 的样本格式为输入；新增考生应先经过数据校验与预处理。

## 当前运行方式

考生数据统一放在 `data/candidates/` 下，例如 `data/candidates/1_62.8/`。默认命令会扫描该目录下包含 `manifest.json` 的考生目录：

```powershell
python run_preprocessing.py --output-root .\outputs
# 如需计算耗时的波形音频指标，再单独执行：
python -m preprocessing.commands audio --candidate-id 1_62.8
# 一次完成基础预处理、正式事件切分与 unit 资产验收、音频分析、Agent1–8 评估：
python run_pipeline.py --candidate-id 1_62.8 --env .env
# `--evaluate-chief` 是兼容参数。评分流程会自动运行总考官。
python run_pipeline.py --candidate-id 1_62.8 --evaluate-chief --env .env
python run_evaluation.py --output-root .\outputs --candidate-id 1_62.8
python -m preprocessing.commands semantic-segmentation --candidate-id 1_62.8 --dry-run
python -m preprocessing.commands event-quality --candidate-id 1_62.8
python run_evaluation.py --candidate-id 1_62.8 --extract-evidence
python run_evaluation.py --candidate-id 1_62.8 --evaluate-chief --env .env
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

新生成的 `evaluation.json` 使用 `schema_version: "2.0"`，单文件按
`summary`、`agents.agent1` 至 `agents.agent8`、`chief_examiner`、`arbitration`、`reference_scores`、`runtime`
组织。每个 Agent 固定包含 `score`、`criteria`、`evidence`、`assessment`、
`input_coverage`、`warnings` 和 `rubric_version`；证据只保存一次，分项通过
`evidence_ids` 引用。`score.value` 为 `null` 表示未完成评分，不作为零分；
只有八维都有有效分数时，`summary.total_score` 才产生总分。
`score.method` 标明分项如何合成维度分：Agent1/2 暂按等权平均，其他维度按分项求和；
考官参考分只放在 `reference_scores`，不会作为 Agent 评分输入。
Agent8 总评由已有两项评分理由整理；Agent3/4 观察失败时只说明证据不完整，
保留成功单元观察，不生成未经评分的表现评语。Agent7 已有的分项优点与不足
会归入统一的 `assessment` 字段。
八个评分 Agent 并行运行。红线 Agent 随后结合评分输出定位线索，并核查转写、教案和可读板书。总考官读取八维结果及红线结果，核查跨 Agent 事实、证据和量表冲突。
维度分数按各自满分折算，相差 30 个百分点会触发复评。涉及争议的评分 Agent 并行提交复评分和逐条理由。总考官对仍有冲突的分项可依据可核验原文和量表裁定最终分，程序按维度原有权重和封顶规则计算总分。证据不足时标记人工复核。
`evaluation.json` 的 `chief_examiner` 记录首轮判断、各 Agent 的复评和终审裁定。兼容字段 `arbitration` 指向同一份结果。
Agent3 视频超出模型单字段大小上限时改用该教学单元的关键帧，并在
`input_coverage.units.keyframe_fallback` 和 `warnings` 中说明动态行为判断受限。
Agent3/4 若收到非预期结构的观察结果，会在证据中保留原始 JSON，列入
`input_coverage.units.unstructured`，供人工复核，不把它默默当作有效分项证据。
已有的旧版输出不会自动迁移；需在输入和评分内容确认后统一重跑。

Agent1/2/5/6/8 的文本评分、Agent3/4 的 Qwen-Omni 观察与 DeepSeek 评分均已接入。
Agent7 按“DeepSeek 提取12项文本证据 → Qwen 根据关键帧提取板书11/12项证据 → DeepSeek 五维评分”运行；
这保留了实验的三阶段方法，但模型分工与实验版全 Qwen 不同。若板书图像不存在、
看不清或模型调用失败，不根据转写伪造板书表现；Agent7 标为 `incomplete`，统一总分
为 `null`。Qwen 观察失败时 Agent3/4 同样标记 `incomplete`，不会当作零分。
Agent7 的 `agent67_v53_scope` 是在实验版 v5.2 基础上的评价边界修订：五维、满分和区间
数值不变，但证据5改为“关键内容解释的可理解性”，不再评价语速、赘词、发音或声音感染力；
问题/回应只看教学推进，环节节奏只看教学任务是否受影响。Agent7 的时间轴与事实卡片
不携带言语指标汇总；Agent8 的输入不受此过滤影响。Agent7 每维须选出决定区间的有效
证据编号，并分别说明主要优点、问题及上下相邻区间的依据；编号跨维、引用无法判断证据
或模型分数与其声明区间不一致时，评分将标记为不完整而不是静默修正。
旧版样本输出不会自动重算；新版尚未进行付费模型的成对效果验证，不应把旧版分数当作新版结果。

### Agent7 教材知识库（可选）

开启后，在 Agent7 文本证据提取之前，先仅用试讲阶段的转录调用 `deepseek-v4-flash`，生成最多 8 组“教材主题、语义 query、BM25 关键词”；随后读取指定 Chroma 集合构建 BM25 语料索引，每组以 query 做 Qwen 向量召回、以关键词做 BM25 召回，最后用 RRF 融合。单个考生只初始化一次检索器，不把整段转录直接作为检索 query。教材分块仅供证据4的史实核查和证据7的资源关联判断；考生表现仍须由带时间戳的试讲实录证明，未命中教材不能直接扣分。

默认关闭，不影响既有 Agent7。先在项目环境执行 `python -m pip install -r requirements-rag.txt`，再在 `.env` 配置以下四项（不要把密钥写入代码或提交到仓库）：

```dotenv
DEEP_BASE_URL=https://<支持 deepseek-v4-flash 的服务地址>/v1
DEEP_API_KEY=<查询改写服务密钥>
QWEN_BASE_URL=https://<支持 qwen3.7-text-embedding 的服务地址>/v1
QWEN_API_KEY=<向量服务密钥>
```

这里复用的是用户提供的两份独立脚本及其模型名称；这些变量与现有的 `DEEPSEEK_API_KEY`、`DASHSCOPE_API_KEY` 分开，后两者不会自动替代新服务的凭据。默认 Chroma 地址为 `101.35.45.108:8000`，集合为 `teaching_textbooks_rebuilt_76c42ab54374`；可用 `AGENT7_TEXTBOOK_CHROMA_HOST`、`AGENT7_TEXTBOOK_CHROMA_PORT`、`AGENT7_TEXTBOOK_CHROMA_SSL`、`AGENT7_TEXTBOOK_COLLECTION` 覆盖。需认证时可配置 `CHROMA_HEADERS_JSON`。仅评估已有 facts 的例子：

```powershell
python run_evaluation.py --candidate-id 1_62.8 --score-teaching --agent7-textbook-rag --env .env
# 从原始样本开始的完整链路：
python run_pipeline.py --candidate-id 1_62.8 --agent7-textbook-rag --env .env
# 单独验证知识库检索（关键词仅供 BM25，query 用于向量召回）：
python ragas/standalone_retrieval.py --chroma-host 101.35.45.108 --chroma-port 8000 --collection teaching_textbooks_rebuilt_76c42ab54374 --query "洋务运动的主要内容是什么？" --keywords 洋务运动 创办企业
```

开启后，`evaluation.json` 中 `agents.agent7.input_coverage.textbook` 记录改写的查询、参考分块编号和来源；Agent7 证据只引用 `KB01` 等编号，不在报告中重复保存教材正文。若查询改写或检索服务失败，Agent7 标记为 `incomplete`，不会悄悄跳过核查并给出完整分数。当前离线测试覆盖接线和数据约束；远程知识库与付费模型调用须在依赖及密钥就绪后再验证。

### 独立试讲史实 RAG 核查

`standalone_fact_check.py` 面向中文历史试讲文本，先过滤课堂组织语言并抽取原子史实断言，再为每条断言执行教材向量/BM25/RRF 混合检索，最后只依据返回的教材片段判定 `correct`、`incorrect`、`insufficient_evidence` 或 `asr_uncertain`。它不修改或调用正式 Agent7 评分逻辑。

文本抽取和证据判定复用 `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL`；教材检索复用上述 `QWEN_*`、`AGENT7_TEXTBOOK_CHROMA_*` 与 `CHROMA_HEADERS_JSON` 配置。示例：

```powershell
python standalone_fact_check.py --text "辛亥革命发生在1912年。请同学回答一下它的意义。" --env .env
python standalone_fact_check.py --input-file transcript.txt --output-file fact_check.json --env .env
Get-Content transcript.txt | python standalone_fact_check.py --stdin --env .env

# 真实服务烟测；会调用文本模型、Qwen embedding 和远程 Chroma：
python standalone_fact_check.py --text "辛亥革命发生在1911年。" --chroma-host 101.35.45.108 --chroma-port 8000 --collection teaching_textbooks_rebuilt_76c42ab54374 --top-k 3 --env .env
```

离线回归测试不调用付费服务：`python -m unittest tests.test_standalone_fact_check -v`。

Agent6 使用实验记录中的 v2.7 区间优先 Prompt；v2.7 尚未完成真实样本验证，
旧版 v2.3 的考官分对照不能当成 v2.7 的效果。
评分标准及区间表现描述位于 `config/rubrics/`；执行接线的离线测试位于 `tests/`。

没有真实数据时，预处理命令会明确报告没有考生目录，不会生成伪造评分结果。

语义事件切分单独执行，每个考生只调用一次 DeepSeek 文本模型；该命令不发送视频、音频或图片。没有配置 `DEEPSEEK_API_KEY` 时不会发起调用。

事件资产生成后，使用 `python -m preprocessing.commands event-quality` 做本地验收；只有报告为 `passed`，才建议进入 Agent 评分阶段。

实验评估脚本现分别位于 `scoring/teacher_interview_experiment.py` 与 `preprocessing/psych_quality_metrics.py`。正式链路通过模块导入复用其中的评分/角色识别和声学指标函数；若要独立执行实验命令，使用 `python -m scoring.teacher_interview_experiment` 或 `python -m preprocessing.psych_quality_metrics`。

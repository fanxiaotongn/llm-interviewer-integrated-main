# 正式工作流发布范围（2026-11-22）

本次发布包含历史学科正式评分链路：原始资料读取、预处理、事件切分、媒体资产、质量验收、共享身份准备、Agent1–8、统一报告及远程教材 RAG。默认 Agent7 为 `agents/agent7_seven/`，源版本为 `task_defense_v2_1_no_core_cap_integrated_c1_v3_runtime_fix_v2`，来源摘要保存在该包的 `MIGRATION_SOURCE.json`。

## 包含内容

- `run_pipeline.py`、`run_preprocessing.py`、`run_evaluation.py`：正式运行入口。
- `agents/`、`preprocessing/`、`workflow/`、`scoring/`、`config/`：模型调用、证据与评分、身份准备、数据契约、评分标准和报告。
- `agents/agent7_seven/baseline/retrieval.py`：新版正式教材检索，连接已有远程 Chroma 与向量嵌入服务，包含 BM25/RRF 等检索逻辑。
- 根目录 `standalone_query_rewrite.py`、`standalone_retrieval.py` 与 `ragas/`：保留兼容性独立入口；新版默认流程不调用整篇查询改写。
- `requirements.txt`、`requirements-rag.txt`、`.env.example`、文档：安装依赖与空白连接配置模板。
- `tests/`：不依赖本地实验目录的测试源码及人工构造的样例；不包含真实考生资料或模型响应。

部分历史实现和配置作为兼容模块随包保留；默认 Agent7 不切回旧版。`scoring/teacher_interview_experiment.py` 和 `preprocessing/psych_quality_metrics.py` 虽然名称含有实验含义，但正式链路仍导入其中的角色/评分和声学函数，因此必须保留。

## 不包含内容

- 实际 `.env`、API Key、认证头、私钥或 GitHub 登录凭据。
- 真实考生音视频、转写、教案、人工身份复核记录和成绩表。
- `outputs/`、`agent7_versions/`、`input_preparation/`、`migration_backups/`、`test/`、缓存和虚拟环境。
- 依赖上述本地实验、备份或真实资料的测试及验证结果。
- 服务器上的教材原文、向量集合和数据库备份。

教材 RAG 程序随代码发布；运行时填写模型与教材服务器的实际连接配置即可读取已授权的教材集合，无需将数据库复制进代码仓库。配置要求见[安装与外部服务说明](INSTALLATION_AND_SERVICES.md)。

## 检查边界

按需求，本次发布不重新安装依赖，不执行独立环境验证，也不调用模型重跑评分。发布前检查文件范围、必需模块和资源、配置模板、明显硬编码密钥模式及提交内容。静态检查不等同于证明模型评分判断全部正确或所有新机器均可直接运行。

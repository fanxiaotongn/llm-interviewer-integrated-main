# 安装与外部服务配置

适用于当前正式 Agent1–8 工作流，包括 `agents/agent7_seven/` 七分项 Agent7。正式运行不依赖实验目录 `agent7_versions/`、`input_preparation/` 或迁移备份。

本次补齐安装材料，不执行新环境独立安装或模型实跑。依赖版本来自当前开发环境的直接依赖快照，未锁定所有传递依赖，不等同于已完成全新机器兼容性验证。

## 1. 安装 Python 依赖

推荐 Python **3.10 或 3.11**。当前声学处理代码使用 `audioop`，不要选用已移除该模块的 Python 3.13 及以上版本。

Windows PowerShell，在项目根目录运行：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 保留已有配置；仅在 .env 不存在时复制模板。
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

使用 Python 3.11 时将第一行改为 `py -3.11 -m venv .venv`。如果已有虚拟环境，可以直接使用它，不必重建。使用虚拟环境内 Python 的完整路径，无需调整 PowerShell 脚本执行策略。

Linux/macOS 的对应步骤：

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
if [ ! -e .env ]; then cp .env.example .env; fi
```

`requirements.txt` 已包含 `requirements-rag.txt`。完整工作流必须安装教材检索依赖；不需要另行安装 OpenAI、DeepSeek 或 DashScope Python SDK，当前客户端通过 HTTP 接口调用模型。

## 2. 安装 FFmpeg 与 FFprobe

另外安装系统程序 [FFmpeg](https://ffmpeg.org/download.html)，并将同时包含 `ffmpeg`、`ffprobe` 可执行文件的目录加入 `PATH`。Windows 下载后应确认发行包同时含有两个程序；Linux/macOS 可使用系统包管理器安装 FFmpeg。

这两个程序用于视频切片、关键帧和音频资产处理，不是 Python 包。仅安装 `ffmpeg-python` 或 `imageio-ffmpeg` 不能替代完整工作流所需的两个系统命令。需要手动查看安装情况时，可运行 `ffmpeg -version` 和 `ffprobe -version`。

## 3. 配置外部服务

在本地 `.env` 填写以下配置。仓库只提供密钥为空的 `.env.example`；各使用者自行填写自己的密钥、服务地址和教材集合。进程中已有的同名环境变量优先于 `.env`。

| 服务 | 作用 | 主要配置 | 是否必需 |
| --- | --- | --- | --- |
| DeepSeek 文本生成 | 教学事件切分、纯文本身份准备、文字取证与评分 | `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL` | 完整工作流必需 |
| Qwen-Omni 多模态生成 | Agent3 视频/关键帧、Agent4 音频、Agent6 按需教案识别复核、Agent7 板书观察 | `DASHSCOPE_API_KEY`、`DASHSCOPE_BASE_URL`、`QWEN_OMNI_MODEL` | 完整工作流必需 |
| Qwen 向量嵌入 | Agent7 教材查询转为向量 | `QWEN_BASE_URL`、`QWEN_API_KEY` | 当前正式 Agent7 必需 |
| Chroma 教材服务 | 提供已有教材分块及向量，供语义/BM25/RRF 检索 | `AGENT7_TEXTBOOK_CHROMA_*`、`AGENT7_TEXTBOOK_COLLECTION` | 当前正式 Agent7 必需 |

模型服务可能产生调用费用；安装依赖本身不会调用模型。答辩身份准备只使用文字，不调用音频模型判断考官与考生。

### DeepSeek 与多模态服务

模板提供公开默认地址和当前模型名：

- 文本：`https://api.deepseek.com`，模型 `deepseek-chat`。
- 多模态：`https://dashscope.aliyuncs.com/compatible-mode/v1`，模型 `qwen3.5-omni-plus`。

如果使用其他兼容服务，需要填写实际地址，确认已开通相应模型，并支持当前客户端的 JSON 输出、流式返回及所需音视频/图像输入。仅替换模型名不能保证接口兼容。服务方的输出 token 上限也必须支持所配置的阶段预算。

### 教材嵌入服务

`QWEN_BASE_URL` 是**向量嵌入接口**的 HTTPS 基址，不是板书多模态接口地址。模板不填写该地址，也不假定某个公开提供方必然支持当前模型。

当前引擎在 `agents/agent7_seven/baseline/retrieval.py` 固定以下检索约定：

- 模型标识 `qwen3.7-text-embedding`；服务返回的模型标识须符合代码校验。
- 向量维度 1024，查询向量进行 L2 归一化，集合距离使用 `cosine`。
- 教材集合必须与当前模型及向量处理方式兼容；不能随意更换另一个模型后继续使用旧集合。

基址可带或不带 `/v1`，程序会构造 `/v1/embeddings`，也支持已包含 `/embeddings` 的完整端点。地址中不要携带密钥、账号密码或查询参数。

### 已有 Chroma 教材集合

| 字段 | 填写方式 |
| --- | --- |
| `AGENT7_TEXTBOOK_CHROMA_HOST` | 服务器主机名或 IP，不带 `http://`、端口或路径；模板留空，需显式填写 |
| `AGENT7_TEXTBOOK_CHROMA_PORT` | 部署的端口，模板示例为 `8000` |
| `AGENT7_TEXTBOOK_CHROMA_SSL` | HTTPS 填 `1`，HTTP 填 `0`，与实际部署一致 |
| `AGENT7_TEXTBOOK_COLLECTION` | 实际已存在的教材集合名；模板留空，需显式填写 |
| `CHROMA_HEADERS_JSON` | 如服务器要求认证，填写字符串键值 JSON 对象；不要求认证时留空 |

仓库**不包含教材语料、数据库备份或自动建库流程**。需要管理员事先提供可访问的非空教材集合和必要认证信息；当前评分只读取该集合，不创建或更新集合。Chroma 服务端应与清单中的 `chromadb` 客户端兼容，支持读取集合配置。

程序校验实际集合距离为 `cosine`、向量维度为 1024。集合如包含 `embedding_model`、`embedding_dimension`、`normalize_embeddings`、`document_prompt`、`query_prompt` 元数据，这些值还须分别匹配当前模型、1024、`true`、空字符串、空字符串。

新版默认采用题目标题和课堂/答辩命题定向检索，不调用旧的整篇转写查询改写服务，因此默认工作流**不需要** `DEEP_BASE_URL` 或 `DEEP_API_KEY`。`--agent7-textbook-rag` 仅保留旧命令兼容，不能用来关闭新版必需的教材核查。

### Agent7 阶段输出预算

`.env.example` 已按阶段保留当前默认值：题目分析、板书各 8192；合并初评、合并终审各 32768。它们是单次响应输出的最大 token 数，不是每次一定消耗的数量，也不包括输入 token。

对应字段为 `AGENT7_MAX_OUTPUT_TOKENS_C1_TASK`、`AGENT7_MAX_OUTPUT_TOKENS_BOARD`、`AGENT7_MAX_OUTPUT_TOKENS_ASSESS`、`AGENT7_MAX_OUTPUT_TOKENS_AUDIT`。不要重新统一设为 8192，否则较长 JSON 可能被截断。Agent7 使用 `AGENT7_NEW_TIMEOUT_SECONDS` 控制调用超时；其他文字/多模态客户端分别使用模板中的 `DEEPSEEK_TIMEOUT_SECONDS`、`QWEN_OMNI_TIMEOUT_SECONDS` 等配置。

## 4. 准备输入并启动工作流

原始考生目录需符合 `preprocessing/repository.py` 所读取的 manifest 数据契约，包括题目、已有时间戳转写、阶段划分、教案识别资料和原始媒体。不能只放一个视频文件就视为完整输入；当前流程不自动完成整段 ASR 转写与完整教案 OCR 前处理。

真实考生资料不随代码发布。可以通过 `--data-root` 指向自己的资料目录，预处理写入 `--output-root`，不写回原始考生目录。

以下是启动示例，不是本次执行的检查；请先替换目录和考生编号：

```powershell
.\.venv\Scripts\python.exe -B run_pipeline.py --candidate-id 12_54.7 --data-root D:/历史 --output-root outputs/full_run_new --env .env
```

入口完成预处理、教学事件切分、媒体资产和质量验收、波形指标及 Agent1–8 评分。评分前自动准备共享答辩身份。选择新的输出目录保留既有结果，不要为重跑直接覆盖旧成绩。

只对已通过质量验收的预处理数据执行评分，或显式复用已核验身份包，参见 [Agent7 主工作流说明](AGENT7_MAIN_WORKFLOW.md)。

成绩保存为 `outputs/<考生编号>/agent_outputs/evaluation.json`；当前应用不需要额外部署前端或成绩数据库，Chroma 教材数据库是独立的外部参考服务。

## 5. 常见配置问题

| 现象 | 排查方向 |
| --- | --- |
| 找不到 `ffmpeg` / `ffprobe` | 系统程序是否安装，当前终端的 `PATH` 是否已更新 |
| 缺少 API key 或 Chroma 主机/集合无效 | `.env` 是否已填写，`--env` 路径是否正确；检查已有环境变量是否覆盖文件 |
| HTTP 401 / 403 | 服务密钥、模型权限、区域或网关配置；重新安装 Python 包通常无法解决 |
| HTTP 402 或余额不足 | 服务账户额度；先恢复额度再运行 |
| 教材集合不存在、为空或向量不兼容 | 数据库连接、认证、集合名及模型/维度/距离配置 |
| JSON 被截断、输出未正常完成 | 服务支持的输出长度、阶段预算和返回格式 |
| `status=incomplete` 或总分为空 | 查看各 Agent 的 `warnings` 和运行轨迹；命令结束不代表八项评分均已成功 |

安装材料整理阶段未进行独立安装验证。实际 `.env`、候选人数据、评分输出、实验及备份目录已列入 Git 忽略规则。发布时仅提交 `.env.example`；忽略规则不会自动移除已被 Git 跟踪的文件，不能以忽略规则替代提交清单检查。具体发布内容见[发布范围](RELEASE_SCOPE.md)。

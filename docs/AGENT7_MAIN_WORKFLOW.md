# Agent7七分项主工作流迁移

默认Agent7现位于`agents/agent7_implementation.py`，调用正式包`agents/agent7_seven/`，评分来源为已验证的`task_defense_v2_1_no_core_cap_integrated_c1_v3_runtime_fix_v2`。正式运行不导入`agent7_versions/`或`input_preparation/`，不读取过去某考生评分目录的input或分数。

首次安装请先阅读[安装与外部服务说明](INSTALLATION_AND_SERVICES.md)：`requirements.txt`包含完整工作流及教材检索的直接依赖，`.env.example`仅留空白密钥与私有服务地址。还需安装系统FFmpeg/FFprobe，并配置文本模型、多模态模型、教材嵌入服务和已有Chroma教材集合。

## 入口与调用

从原始数据完整处理并运行八Agent：

```powershell
.\.venv\Scripts\python.exe -B run_pipeline.py --candidate-id 12_54.7 --data-root D:/历史 --output-root outputs/full_run_new --env .env
```

数据路径只作示例，替换为自己的原始资料目录。输出必须使用新目录，以保留旧结果。项目消费已有转写、教案识别和阶段边界，不新增整段ASR或OCR服务。

若已有通过质量验收的facts及媒体资产，仅运行评分：

```powershell
.\.venv\Scripts\python.exe -B run_evaluation.py --candidate-id 12_54.7 --data-root D:/历史 --output-root outputs/full_run_new --score-text-dimensions --score-design --score-teaching --score-multimodal --env .env
```

`--identity-bundle 路径`可选，显式复用可重建、绑定题目/原话/时间的已核验身份包；只复用身份和经授权的非证据决定，不沿用任何旧分。重新切分的教学事件允许变化，原始题目和逐句转写不允许变化。

## 八Agent与身份

共享节点先准备答辩身份。试讲按考生正文处理，保留明确首尾流程提示；不对试讲调用身份模型。不凭speaker数字猜身份。没有可信答辩身份时使用两次独立纯文本核验，并一并判断是否为无评分意义的语气词、流程语或插话；实质错误、答非所问、短答与否定不得作为无关内容删除。

共享结果提供给Agent1/2/5/7。结构化问答沿用原文字角色流程，只处理该阶段，不覆盖答辩已经确认的角色。身份准备产物持久化到`agent_outputs/agent7_identity/`；原始磁盘facts不被旧身份缓存改写。Agent3/4/6/8继续使用各自原有任务及评分标准。

Agent2的波形心理素质辅助指标与Agent4的言语音频观察属于原有评分用途，不是用音频大模型识别答辩身份。

## 新Agent7流程

正常生成调用为题目分析1次、合并初评1次、板书图像1次、合并终审1次。所有内容目标一起处理，不按目标或答辩问题逐个调用。身份与向量检索、网络异常恢复另计。

首次只看题目生成蓝图，后续由程序直接复用；C1选择真实T编号，程序附加原文，终审核对含义支持，不替考生补写。合并调用分阶段设置输出上限：题目/板书8192，初评/终审32768，可通过AGENT7_MAX_OUTPUT_TOKENS_*配置。终审普通档内犹豫当场裁决；契约异常最多一次有界恢复，保留已经通过的子任务。

教材检索沿用新版的题目标题与定向检索；需要配置QWEN_BASE_URL/QWEN_API_KEY及已有Chroma教材集合。默认正式七项评分需要教材服务，不再使用旧Agent7可选开关来跳过核查。`--agent7-textbook-rag`保留命令兼容，但新版不依赖该开关才检索，也不调用整篇查询改写服务。

文本评分使用DEEPSEEK_*，板书使用DASHSCOPE_API_KEY/QWEN_OMNI_MODEL。评分前身份准备只用文字；缺板书、输入未验收、实质身份未决或关键契约失败不生成完整35分。

## 报告与总分

Agent7七项为A4、C1 6、C2 6、C3 4、I4、B5、O6，满分35。主报告仍使用schema_version2.0，agents.agent7.criteria返回这七项。

内容段边界可能使最终分低于七项原分之和；主报告采用引擎最终score，method标为section_caps，不重新直接求和。sections、content_caps、boundaries、defense_adjustments、review_adjustments同时保留，证据用原始T/D/IMG与统一E编号对应。全部八维有效时才形成100分总成绩。

完整Agent7运行轨迹在`agent_outputs/agent7_seven/`，包括input、roles、board_images、knowledge、prompts、原始返回、stages、normalization、evaluation、calls及代码摘要。主报告位于`agent_outputs/evaluation.json`。

## 旧版本、验证及限制

旧入口及工作流文件在本地`migration_backups/agent7_seven_workflow_20261122/`保留，备份目录不随代码发布；兼容性历史实现为`agents/agent7_legacy.py`与`config/rubrics/agent7_implementation_legacy.json`。默认入口不会回退运行旧版。历史五维测试显式绑定legacy标准，新七项与主工作流另有回归覆盖。

迁移前后评分分值、五档及C3/O政策没有改动。已知C3可能将“不冲突”误作“直接支持”等语义问题仍需后续研究；流程通过不表示模型判断全部正确。

此前迁移验证记录保存在本地`outputs/agent7_main_migration_20261122/`，原始资料到八Agent实跑目录为`outputs/main_workflow_smoke_20261122/`。这些真实数据与运行结果不随代码发布。发布阶段仅做文件与静态检查，未新增独立安装或模型实跑验证，参见[发布范围](RELEASE_SCOPE.md)。

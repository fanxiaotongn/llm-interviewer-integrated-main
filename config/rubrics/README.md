# Rubrics

这里保存各 Agent 的证据提取标准和评分标准。Agent 代码只负责读取 rubric、构造模型输入、调用模型和解析输出。

当前已迁移：

- Agent1、2、5：实验评分框架和证据阶段范围；
- Agent1、2、5 的中档校准和各维评分细则保存在 `text_dimension_calibration.json`，模型评分和旧实验脚本均读取此文件。
- Agent3、4：分别读取 `agent3_appearance.json` 和 `agent4_verbal.json`，正式版本均为v3.4。Agent3采用v3.4档内定位标准；Agent4采用v3.4清晰度与互动评分标准。正式评分入口会检查分项档位、分数区间和必填理由，输出不一致时重试一次。两份文件保留正式 rubric_id，并通过 `rubric_version` 标记当前版本。原 `appearance_verbal_scoring_v3.json` 仅作历史记录，不再由评分流程读取。
- Agent6：正式基线 v2.8，保留 12 项教案证据和三项区间锚点；补充 OCR 不确定性与避免跨要素重复扣分的规则。15 份针对性试跑已完成，100 份全量验证待执行。
- Agent7：在实验 v5.2 上修订的 `agent67_v53_scope`，保留 12 项文本、2 项板书证据及五维分值区间，收紧与言语表达、教学评价重叠的取证边界；当前工作流由 DeepSeek、Qwen、DeepSeek 三阶段执行，看不清板书时保持不完整而非低分。
- Agent8：两个维度的证据要点及完整区间表现描述；正式评分入口为一次调用完成找证据和区间评分。

`loader.py` 是统一读取入口。修改评分标准时优先修改 JSON，不要在 Agent 文件中新增评分规则。

"""Agent 输入构建说明。

最终评分证据由 agents/ 下的 Agent 提取，本模块不直接伪造证据包。
当前事实底座由 prepare_dataset.build_facts 生成。
"""

from preprocessing.prepare_dataset import build_facts

__all__ = ["build_facts"]


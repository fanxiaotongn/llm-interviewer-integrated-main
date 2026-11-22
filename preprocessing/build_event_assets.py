"""教学组织单元媒体资产入口。

细粒度事件只保留时间和文本索引；正式媒体只按 teaching_units 生成。
"""

from preprocessing.prepare_dataset import build_unit_assets

__all__ = ["build_unit_assets"]


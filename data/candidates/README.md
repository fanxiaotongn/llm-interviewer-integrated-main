# Candidate data

真实考生数据不随代码发布。将符合 manifest 数据契约的考生目录放在这里，或通过 `--data-root` 指向外部资料目录；不要提交考生音视频、转写、教案或个人信息。

正式数据读取由 `preprocessing/repository.py` 的 `CandidateFileRepository` 完成，预处理结果写入指定输出目录，不写回原始资料。

安装、外部服务和输入要求见 [安装与外部服务说明](../../docs/INSTALLATION_AND_SERVICES.md)。

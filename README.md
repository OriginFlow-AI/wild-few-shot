# Task103 80 人 benchmark / 随机初始化 baseline

本分支固定 **Task103、80 人 Train、seed42、随机初始化、BSQ 标定 CMCU 标签** 的 Ring-RQ baseline，提供服务器数据划分、训练源码、模型三件套、固定 Val 评测及逐包在线推理。

入口：[完整 benchmark 说明](benchmarks/task103_80/README.md) · [80/8/8 人员名单](benchmarks/task103_80/data/SPLIT80.json) · [资产与 SHA256](benchmarks/task103_80/MANIFEST.json)。

| 固定 Val 模式 | MAE (N) ↓ | Corr ↑ | A-loss ↓ | 最佳更新步 |
|---|---:|---:|---:|---:|
| 独立 2 秒、原生 89 点 | 0.602247 | 0.594401 | 0.356288 | 2700 |

数据在 `10.20.20.1` 的私有冻结缓存，仓库包含精确划分和索引、训练脚本及约 72 MiB 的推理权重。固定 Test 保持封存，本分支没有新增 Test 评测。

原 Ring-RQ 架构与一期／二期资产保留在 [ring_rq/](ring_rq/README.md)，属于上游实验；Task103 baseline 请使用 `benchmarks/task103_80/` 的模型与配套资产。

# Task103 80 人 benchmark v1

固定 baseline：`task103-80-scratch-calibrated-seed42-v1`。随机初始化 Encoder、Decoder 和输出头，仅训练 Task103 phase2；RQ 和归一化由本实验 Train 拟合后冻结。标签是冻结快照中的 BSQ 标定 CMCU N。沿用原查表标定，不使用后续“八段＋低力”方法，也不加载一期模型。

## 1. 服务器与精确划分

主机 **`.1 = 10.20.20.1`**，原训练使用8张 NVIDIA H200。

```sh
PY=/data/lr_data/task103_ap304_recalibration_20261105/env/bin/python
SNAP=/pub_data/zjl/task103_full/snapshots/20261123T073810Z
REF=/pub_data/zjl/task103_ring_rq_scaling/runs/scratch_calibrated/n080/seed42
```

| 划分 | 人数 | 录制数 | 手侧条目 | 候选缓存窗 |
|---|---:|---:|---:|---:|
| Train | 80 | 3,250 | 6,488 | 386,995 |
| Val | 8 | 347 | 688 | 41,225 |
| Test（封存） | 8 | 470 | 940 | 55,542 |

候选窗是已通过 gap、EMG及配对标签有效性筛选的2秒窗。Val固定迭代器去除重叠尾窗后实际评分 **40,538窗、17,262,009个有效手指点**。Test数量仅由元数据统计，本次未读取其波形或计算指标。

精确人员见 [data/SPLIT80.json](data/SPLIT80.json)，三组互斥。`data/people_split.json` 是原160人嵌套实验的完整冻结划分；本 benchmark只取其 `subsets["80"]`，不是另抽80人。

```text
全局人员划分  /pub_data/zjl/task103_ring_rq_scaling/data/people_split.json
80人运行清单  REF/data/FULL_SPLIT.json.gz
每条窗口索引  REF/data/INDEX.json.gz
窗口起点      REF/data/starts_{train,val,test}.npz
缓存总清单    SNAP/prepared/paired/dataset.json
缓存总窗口    SNAP/prepared/paired/windows.npy
原生标签      SNAP/paired_labels/<recording_id>.npz
EMG与有效性   FULL_SPLIT条目的 emg / emg_valid 路径
```

`REF`和`SNAP`展开为上列绝对路径。仓库 `data/` 携带原80人运行的逐录制／手侧清单、索引、起点及统计，波形留在服务器。条目含冻结文件身份绑定，不能改路径或替换缓存后继续沿用旧评分。

共18个stage，具体名称和各划分条数见 [data/STATS.json](data/STATS.json)，包括 `mix-test-5`／`mix-test-7`。动作名称中的test与人员Test集不同。原生标签为五指N，沿用各手时间轴、配对共同有效掩码和最大40ms插值括号；无效点不进入loss或指标。

## 2. 模型、结果与资产

结构：Ring-RQ W304/E9/D4，8 heads、双stream；五指独立两级RQ、128 codes、latent8。18,743,770个可训练参数，18,746,975个总参数。输入每手 `float32[4000,16]`、2kHz、已滤波未归一化µV。

训练完成37个验证周期、3,700个global updates。最佳为 **周期27 / global step2700**，由完整Val最小A-loss选择。

| 固定Val、独立2秒原生89点 | 值 |
|---|---:|
| MAE (N) | 0.6022472773 |
| Pearson Corr | 0.5944008096 |
| A-loss | 0.3562876508 |
| MAPE (%) | 63.15096400 |
| Kendall τ-b | 0.1920863631 |

指标使用全部有效五指点：先在每个人内合并stage／窗口，按原指标实现处理五指，再对8人等权平均；不是混合所有人的点做单一全局MAE。MAPE评估仅纳入参考绝对值大于0.5N的点。分母、逐人、逐stage及力段结果见 [最佳Val归档](receipts/best_val.json.gz) 和 [history](receipts/runs/phase2/HISTORY.json)。本benchmark没有已发布Test分数。

资产必须成套使用：

| 文件 | 仓库位置 | `.1`原运行位置 |
|---|---|---|
| 纯推理权重 | `baseline/model.pt` | 原完整权重为 `REF/runs/phase2/best.pt` |
| 归一化 | `baseline/norm.npz` | `REF/data/norm.npz` |
| 冻结RQ | `baseline/RQ_FROZEN.pt` | `REF/data/RQ_FROZEN.pt` |

原完整checkpoint SHA256：`55eb6278160fb93602357a60a35bb4a01e5a9abc3291dfc10d15381d0e5b6525`。

仓库纯推理导出SHA256：`5c4422f890277d456f1b08881b2e701003d8e8ec8bb895b451d11d7e3fffbe62`。全部模型张量逐一比对相等；导出不含optimizer/RNG，不能用于断点续训。所有校验见 [MANIFEST.json](MANIFEST.json)。

## 3. 训练脚本与复现

冻结训练源码位于 `code/`；服务器原入口为 `REF/controller.py`、`REF/train.py`。数据适配为 `task103_data.py`，随机初始化路由为 `task103_initialization.py`，模型为 `model.py`、`source/ring_model.py`，损失为 `task103_losses.py`。`prepare_train.py` 建立独立新run，复用本baseline的Train-only norm/RQ，不加载baseline模型作为初始化。

训练：FP32确定性计算、关闭TF32；8 rank、每rank logical micro256、global batch2048、physical micro128；AdamW lr3e-4、weight decay1e-4、clip1；ReduceLROnPlateau factor0.5／patience2／cooldown1／minLR1e-5。增强为逐通道gain U(0.8,1.25)、5%概率清零一通道、归一化后高斯噪声std0.02。

损失 `L_A + λ L_ord`，其中 `L_A = 0.5(1-Corr) + 0.1 MAPE_ratio + 0.15 MAE_N`。ordinal在同窗同指有效时间对上排序，删除真值相同配对。λ在固定Train面板校准，使辅助／主损失参数梯度范数比中位数为7.5%，不是λ=0.075。精确加权与阈值见 [冻结协议](receipts/PROTOCOL.json) 及实现。

**采样／epoch定义**：本历史baseline采用stage→person→hand平衡、有放回窗口抽样。每 **100个global updates** 为一个验证周期，日志称epoch；这不是无放回遍历386,995窗的标准epoch。每周期完整Val，最少10、最多100周期，连续10周期无改善早停。比较预算请用global updates，不与后来的标准epoch重跑混用。

在`.1`显式执行以下命令才会创建并训练新实验：

```sh
git clone --single-branch --branch zjl/benchmark_103_80 \
  https://github.com/OriginFlow-AI/wild-few-shot.git
cd wild-few-shot
B="$PWD/benchmarks/task103_80"
PY=/data/lr_data/task103_ap304_recalibration_20261105/env/bin/python

"$PY" "$B/verify.py" --server-data
NEW=/pub_data/zjl/benchmark_task103_80/runs/scratch_calibrated_seed42_v1
"$PY" "$B/prepare_train.py" --run "$NEW"
"$PY" -u "$NEW/controller.py" all
```

`NEW`必须不存在。`controller all`先核验八卡连续2步与1步＋恢复1步一致，再校准Train梯度比例并正式训练phase2。恢复已通过资格检查的运行用 `controller.py formal`，校验代码／数据／资产后从last.pt恢复。完整状态每16 updates和周期边界保存。发布本分支没有重新启动训练。

本次验证环境：Python3.12.3、PyTorch2.8.0+cu128、NumPy2.5.2、SciPy1.18.0；通用依赖见 `requirements.txt`。其他软硬件环境的逐位确定性须另行核查。

## 4. 固定Val benchmark评分

```sh
"$PY" "$B/evaluate.py" --device cuda:0 --output /absolute/baseline_val.json
```

复用原固定64窗batch、配对掩码及聚合，在单卡依次执行原八rank样本分组并按原顺序合并。支持 `--checkpoint /path/new.pt --norm /path/new_norm.npz --rq /path/new_RQ.pt` 评分同接口模型；每个模型用自己的资产。仅支持固定Val，没有Test开关。

## 5. 离线与在线推理

**独立2秒模式**与benchmark分数一致，CPU/CUDA均可：

```sh
"$PY" "$B/code/infer.py" \
  --checkpoint "$B/baseline/model.pt" \
  --norm "$B/baseline/norm.npz" --rq "$B/baseline/RQ_FROZEN.pt" \
  --emg /absolute/filtered_windows.npy \
  --output /absolute/predictions.npz --device cpu
```

输入 `float32[B,4000,16]`，输出 `native_N[B,5,89]`、`dense_N[B,5,3572]`。原生时点为窗口起点＋`470+40*j`样本，即50Hz；指序拇、食、中、环、小。dense只是原生预测的插值，对应输入428..3999，不增加独立预测信息。内部完成EMG norm及N还原，不再套旧ex45 LUT、不平滑、不截零。

**连续W100在线模式**用 `online.py`，要求CUDA。保持Encoder递归状态、Decoder最近100 token及绝对位置，支持任意包长；通常每次送40样本（20ms）：

```python
from benchmarks.task103_80.online import OnlineRingRQ

engine = OnlineRingRQ(device="cuda:0")  # 默认本目录模型三件套
engine.reset()                        # 新录制／连续有效段
result = engine.push(filtered_uv)      # float32[T,16]，未做norm
force = result["force_N"]              # [新增时点,5]，N
indices = result["input_sample_indices"]  # 当前连续段采样坐标
```

初始累计不足约235ms输出为空，随后每40样本产生一个五指输出。每手各建一实例。新录制、人员或技术缺口时reset，不每2秒reset。默认容量200,000 token，达到容量须开始新段。CLI可回放一段连续 `float32[T,16]`：

```sh
"$PY" "$B/online.py" --emg /absolute/filtered_segment.npy \
  --output /absolute/online_prediction.npz --device cuda:0 --chunk-samples 40
```

W100与独立2秒使用不同上下文，不能将本页MAE/Corr称为W100指标。本次仅验证短段在线接口，没有新增完整Val的W100分数。

**预处理**：缓存已做2kHz规则化、因果50/100/.../950Hz陷波（Q30）、4阶40–850Hz带通，每连续段前500ms为滤波暖机无效。精确参考为 [preprocessing_reference.py](preprocessing_reference.py)，源自`.1:/pub_data/zjl/task103_full/code/signal/preprocessing.py`。接口接收预处理之后、norm之前的µV；已有缓存不要再滤波。原始设备流须先完成同等单位转换、规则化、带状态滤波及暖机，采样缺口同时重置滤波与模型；此接口不解析原始ADC／MCAP。

## 6. 发布核验

`python verify.py`在无PyTorch环境也可检查文件SHA、80/8/8人员互斥及清单；`.1`上加 `--server-data` 检查缓存SHA和Train/Val文件身份。

[VERIFICATION.json](VERIFICATION.json)记录了原完整权重与导出模型全部张量一致、CPU独立2秒输出逐位相同，以及一条Train短段连续推理检查。20ms推送与不规则包长输出逐位一致；首2秒在线与CPU独立窗最大差约 `6.56e-7 N`。本次核验没有读取Test，也不构成完整Val重跑。原完整Val结果、history及八卡恢复资格证明保存在 `receipts/`。

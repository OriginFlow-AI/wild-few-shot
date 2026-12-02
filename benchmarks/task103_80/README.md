# Task103 80 人 benchmark

**当前默认训练配方（v2，2026-12-02确定）**：随机初始化 Encoder、Decoder 和输出头，使用原查表标定 Train 标签、标准 epoch 和每50步／轮尾选模。可选一期 EP6 主干初始化，也可选八段＋1 N低力独立拟合。两条一期初始化标定曲线已全部完成；依据共同 CMCU Val 和独立 BSQ Val 保留原查表标定为默认，结论与完整结果见第7.6节。入口及命令见[第8节](#8-v2训练入口随机初始化默认一期初始化可选)。

**已发布的冻结 v1**：`task103-80-scratch-calibrated-seed42-v1`。随机初始化，仅训练 Task103 phase2；RQ 和归一化由本实验 Train 拟合后冻结。标签是原查表 BSQ 标定 CMCU N。仓库现有 `baseline/model.pt`、norm和RQ均属于这份旧标定v1；v2配方尚无新发布权重。

已完成的“一期初始化＋标准 epoch”scaling curve 用于标定对照，见[第7节](#7-当前训练修改与后续标定对照2026-11-30)。benchmark默认采用随机初始化，标定对照实验采用一期初始化。第1–6节和仓库模型资产对应上述冻结 v1。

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
| Test（固定留出） | 8 | 470 | 940 | 55,542 |

候选窗是已通过 gap、EMG及配对标签有效性筛选的2秒窗。Val固定迭代器去除重叠尾窗后实际评分 **40,538窗、17,262,009个有效手指点**。上表Test候选数量来自缓存元数据，冻结v1发布核验阶段未读取其波形或计算指标；后续一期初始化对照的Test评估单列于第7.5节。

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

## 7. 当前训练修改与后续标定对照（2026-11-30）

### 7.1 实验范围与初始化

`.1` 的 **一期初始化＋原查表标定** 标准epoch scaling curve 已完成，训练人数为冻结嵌套的 **10／20／40／80／160 人**，固定8人Val和8人Test。按最新安排，**暂时仅运行 seed42，共5组**；seed43、44留待以后补充。原查表与“八段＋低力单独拟合”五组均已完成并通过完成审计，两条曲线合计10组。历史多seed结果保留。这两条曲线使用一期EP6初始化；完成后的Val比较支持benchmark采用原查表标定，默认模型初始化仍为随机。

所有人数档共用原 Ring-RQ 一期最优 **EP6** 父权重，只迁移 Encoder／Decoder backbone，使用新 Task103 输出头与对应人数档的norm／RQ，重新建立下游优化器、调度器和Train面板的辅助损失梯度标定。它与本页v1的随机初始化属于不同实验配置。

父权重来自上游[一期EP6发布清单](https://github.com/OriginFlow-AI/wild-few-shot/blob/b5589a44efbae52ef9909abbaa1e3c194bf3757f/ring_rq/assets/phase1_ep6/MANIFEST.json)和[权重文件](https://github.com/OriginFlow-AI/wild-few-shot/blob/b5589a44efbae52ef9909abbaa1e3c194bf3757f/ring_rq/assets/phase1_ep6/best.pt)。EP6沿用原一期EP1–6中完整regular-stage Val的Kendall τ_b选模结果，所有人数档共用同一份父权重。发布文件为weights-only端点；本次初始化重建下游训练状态。

```text
一期父权重  /pub_data/zjl/task103_ring_rq_scaling/pretrained/phase1_ep6/best.pt
SHA256      0ca19153c97a10e0a16338697e60e92c4801405dc933caf9e5ed59e5a9284310
当前实验    /pub_data/zjl/task103_standard_epoch_20261130
后续新标定  /pub_data/zjl/task103_standard_epoch_q8_low1_20261130
```

### 7.2 标准 epoch、尾批与选模

主训练由原来的stage→person→hand平衡、有放回抽样，改为：**每个epoch对本档冻结Train的全部有效候选窗口全局打乱，每窗恰好使用一次**。这里的无放回针对窗口索引，缓存中原有的重叠尾窗仍属于既定训练总体。

| 训练人数 | 每epoch真实窗口数 N | 每epoch global updates `ceil(N/2048)` | 最后一个update的真实窗口数 |
|---:|---:|---:|---:|
| 10 | 35,613 | 18 | 797 |
| 20 | 71,789 | 36 | 109 |
| 40 | 173,029 | 85 | 997 |
| 80 | 386,995 | 189 | 1,971 |
| 160 | 831,310 | 406 | 1,870 |

仍使用8 rank、每rank logical micro256、global batch2048及physical micro128。**保留不足2048窗的末批**；补齐位置是全零输入和全False目标掩码，不重复真实窗口，也不进入损失或统计。各rank的损失／梯度按该批真实窗口数加权归并。epoch的真实样本预算是N，不是补齐后的 `2048 × updates`。

选模规则调整如下：

| 项目 | 原100-update验证周期 | 当前标准epoch实验 |
|---|---|---|
| Val触发 | 每100个global updates | **累计global step每逢50的倍数，以及每个epoch结束** |
| 边界处理 | 周期末一次 | 50步边界与轮尾重合时只评估一次 |
| 最佳权重 | 完整固定Val最小A-loss | 同一完整固定Val最小A-loss，每次评估都可更新best |
| LR调度 | 每验证周期一次 | **每个完整epoch一次**，使用该epoch各次Val的最小A-loss |
| 早停 | 连续10个验证周期无改善 | **连续10个完整epoch无改善**，任一评估刷新best即视为该epoch有改善 |
| 训练上下限 | 10至100个验证周期 | 10至100个完整epoch |

global step跨epoch累计，不在轮首归零。例如80人档首轮在50、100、150、189步评估，第二轮继续在200、250、300、350、378步评估。epoch之间不因“还差几步才到50”而漏掉轮尾选模。

模型结构、FP32确定性计算、优化器及其参数、增强和 `L_A + λ L_ord` 沿用第3节。训练和Val继续使用89个原生监督时点、五指共同有效掩码和原生N标签，旧ex45 LUT关闭；3572点仅用于推理插值。主训练全窗口遍历与资产拟合面板分开：原查表组复用同人数档原有的Train-only norm／RQ；norm／RQ及λ校准仍采用既定Train面板。

### 7.3 后续“八段＋低力单独拟合”对照

采用[LOW_FORCE.md](https://github.com/OriginFlow-AI/wild-few-shot/blob/d0e926faf50f51d53932bfebe42e8e2a90795769/experiments/calibration_search_20261130/LOW_FORCE.md)的 `quantile8_low1_preserve`，实现固定在提交 `d0e926faf50f51d53932bfebe42e8e2a90795769`：

1. 用同一历史标定录制、同一手指的AD与BSQ，拟合8段AD分位数三次单调样条基线。
2. 在基线上反解1 N对应的AD边界，仅对低力区域单独拟合三次补丁，高力部分保持八段基线。未满足补丁条件时按API规则保留八段基线，源AD观测范围外仍为NaN。
3. **只替换Train的 `calibrated_N`**。源录制沿用冻结缓存的历史绑定，先复现原LUT再拟合新模型；不使用目标录制的BSQ生成映射。
4. 每个人数档在新Train标签上重新拟合norm／RQ，并按原流程校准λ。人员、EMG、时间、原始力、配对掩码、训练窗口及其他训练参数沿用当前标准epoch组。

两组共用原固定Val的参考标签、人员、窗口和掩码，报告同一参考下的MAE和Corr；Test不参与训练、选模或标定方案选择。按2026-12-01用户请求，训练完成的权重另作第7.5节的固定Test报告。新标定不会改变Val／Test标签定义。

准备已完成：160人Train的841条历史源录制、7,061个“源录制×手指”模型及7,002条目标录制；其中7,021个模型应用低力补丁，40个按规则回退到八段基线。独立审计逐一核对674,529,833个有效原生标签点，并确认所有窗口、掩码、非标定字段及Val/Test元数据一致。五档CPU归一化已完成并核对与原组相同的Train面板。原查表五组完成后，新组已逐档完成GPU RQ拟合、八卡恢复资格检查和正式训练。

### 7.4 运行位置、恢复与当前状态

本页 `code/` 和 `prepare_train.py` 复现第1–6节的冻结v1。本节新实验由上述各自根目录下的 `code/experiment_queue.py` 执行，标准epoch实现在 `code/source/standard_sampling.py` 和 `standard_training.py`。新标定的 `code/materialize.py`、`audit.py`、`prepare_assets.py` 负责标签生成和Train-only资产准备。

每组位于各自根目录的 `runs/n{人数三位数}/seed42/`，关键记录为：

- `RUN_SCOPE.json`（实验根目录）：当前仅seed42、每条曲线5组，43／44暂缓。
- `PREPARED.json`、`PROTOCOL.json`、`data/TASK103.json`：窗口预算、超参数和数据绑定。
- `runs/phase2/HISTORY.json`、`runs/phase2/dev/step*.json.gz`：每次完整Val及其累计step。
- `runs/phase2/epoch*_SUMMARY.json`：每轮真实窗口数、Val触发点和早停计数。
- `runs/phase2/best.json`、`runs/phase2/RUN_DONE.json`：最佳epoch、累计step、权重SHA及最终完成状态。
- `checks/COMPLETED_RUN_AUDIT.json`（实验根目录）：逐档核对完整epoch预算、50步＋轮尾评估、最优权重、早停与八卡恢复资格，同时核对资格通过后的源码／输入SHA、冻结Train索引、固定Val／Test元数据及对应Train-only norm／RQ绑定。
- 后续组的 `PLAN.json`、`LABELS_READY.json`、`checks/LABEL_AUDIT.json`、`checks/CPU_ASSETS.json`：新标定来源、标签一致性及Train-only资产检查。

仍执行八卡“连续2步”与“1步＋保存恢复1步”的逐rank一致性资格检查。完整状态每16 updates及每次Val后保存，包含模型、优化器、调度器、逐rank RNG和抽样进度；安全停止在完成的update后保存，恢复时验证代码、数据和资产绑定。

**完成状态：2026-12-02复核。** 原查表五档和八段＋低力五档均已完成并通过 `PASS_COMPLETE` 全范围审计，分别222次和225次完整固定Val评估。下表为原查表各档整体Val A-loss选中的同一权重，均为seed42；新标定及最终比较见第7.6节。两个训练服务均已正常结束，历史权重和所有Val事件继续保留。

| 训练人数 | 最佳epoch | 最佳累计step | 完成epoch | 总训练step | Val MAE (N) | Val Corr |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 3 | 54 | 13 | 234 | 0.573958 | 0.631882 |
| 20 | 3 | 100 | 13 | 468 | 0.547373 | 0.634574 |
| 40 | 2 | 170 | 12 | 1,020 | 0.509737 | 0.669170 |
| 80 | 1 | 100 | 11 | 2,079 | 0.512395 | 0.702121 |
| 160 | 1 | 406 | 11 | 4,466 | 0.493278 | 0.721124 |

这五档属于一期初始化的标准epoch对照，仓库发布的v1随机初始化权重仍对应第1–6节。暂停中的Task83全动作实验保留在累计505步，保存点SHA与暂停收据一致，八个rank均有安全停止记录。训练与Val选模未使用固定Test，后续按第7.5节单独报告Test；原一期的人员独立性核验边界见第8节。

动态曲线分别位于本机同步页[标准epoch](http://127.0.0.1:8765/standard-epoch/)和[新旧标定对照](http://127.0.0.1:8765/q8-low1/)，需要现有SSH连接和本地8765服务。页面展示固定8人Val的MAE／Corr，实心点为完成结果、空心点为训练中的临时最优；当前仅seed42，图中 `n=1` 表示已完成1个seed。

两页另提供 `mix-test-5`／`mix-test-7` 的分项CMCU Val图表，以及独立BSQ后验评测（`#independent-bsq`）。BSQ参考沿用已发布explorer B的判指和共同掩码：固定8人、52录制、2,234窗，两项分别84,151和110,170个手指点；test5为确认单指，test7为确认拇指—对指，标量BSQ作为两接触指的共同参考，含各自确认的静息。BSQ主图/表按人、按指等权宏平均，详情另列点汇总、静息、非静息≤1N、1–5N、≥5N及拇指/对指结果。它们使用整体CMCU Val选定的同一权重，BSQ不参与此次选模。CPU推理入口在已发布80人随机初始化v1模型的8窗上核对，最大差4.77e-6 N，不新增训练或读取Test波形。评分、冻结参考与审计在 `.1:/pub_data/zjl/task103_standard_epoch_bsq_20261201/`，按模型SHA和参考SHA配对，已完成模型自动进入CPU评分队列。网页生成和本地同步在训练完成后继续运行，补入稍后完成的BSQ统计。

### 7.5 固定 Test 曲线（2026-12-01请求后单独评估）

用户请求Test曲线后，新增独立评测通道。只读取**训练已完成、由整体Val A-loss选出的冻结best权重**，各自绑定自己的norm／RQ。评估原查表标准epoch、八段＋低力标准epoch，以及原100-update周期对照，各含五档人数、seed42；现15份冻结权重的Test评测均已完成并通过 `PASS_ALL_15_TEST_SCORES` 审计。Test不用于选择epoch、超参数、训练子集或最终标定方案。

共同Test参考仍为原8人：去除重叠尾窗后 **54,610窗、20,619,207个有效手指点**，独立2秒、原生89点，统计口径与Val一致。另给出mix-test-5／mix-test-7的全部共同有效五指点MAE／Corr。独立BSQ Test沿用Val相同的判指、去皮、静息及共同掩码规则：test5覆盖7人、24录制、59,315点；test7覆盖8人、35录制、147,420点，确认拇指—对指共同有效。不同人数档和两种标定均使用这些固定参考，不把各模型对照各自不同的标签。

Test评估在 `.1:/pub_data/zjl/task103_standard_epoch_test_20261201/`：`AUTHORIZATION.json`记录本次请求和固定矩阵，`reference.json`及`targets.npz`冻结窗口、标签和BSQ子集；`scores/`按模型SHA与参考SHA配对，`predictions/`保留原生预测，`code/test_queue.py`只调度已完成模型。参考签名为 `58d0a5db62d1eabeaed7161af583618f9d33db71bdf7ed45b9e529872d3fa603`。正式评估前，新读取通道与原Val读取逐元素一致，32窗GPU推理相对缓存CPU预测最大差 `9.54e-6 N`；独立BSQ聚合在原2,234窗Val预测上核对一致。

[标准epoch Test](http://127.0.0.1:8765/standard-epoch/#fixed-test)与[新旧标定Test对照](http://127.0.0.1:8765/q8-low1/#fixed-test)分别展示已齐全的整体、分项和独立BSQ Test曲线。全部15份独立BSQ Val统计也通过 `PASS_ALL_15_BSQ_VAL_SCORES`，包含从缓存预测重算的力段／指角色统计。以上属于一期初始化迁移设置，预训练人员独立性仍按第8节的边界解释。

### 7.6 完整比较与标定选择（2026-12-02）

**决定：benchmark 默认保留原查表标定，随机初始化；八段＋低力与一期 EP6 初始化均保留为显式选项。** 本次比较只用 seed42，全部模型采用同一期 EP6 主干，因此结论限定当前迁移设置；尚未证明随机初始化 v2 下的两种标定排序。没有将 Test 用于标定方案选择，也没有额外训练或发布新的 scratch v2 权重。

共同 CMCU Val 上，原查表的 A-loss 在五档均更低、Corr 在五档均更高。新方法在20、80人的整体 MAE 略低，但没有带来一致改善。独立 BSQ Val 的10个“人数×任务”组合中，原方法7个 MAE更低、9个 Corr更高；新方法在40人的两项MAE、160人的test7 MAE有优势。80人这一benchmark档，新方法虽降低静息误差，两项非静息≤1 N及1–5 N误差均升高，两个任务整体BSQ MAE也升高，故不作为默认。

以下均为完成模型、整体 CMCU Val A-loss 选出的同一冻结权重；不是按分项或 BSQ 重新选模。

| 人数 | 新标定最佳epoch / step | 完成epoch / updates | 原Val MAE / Corr | 新Val MAE / Corr |
|---:|---|---|---|---|
| 10 | 5 / 90 | 15 / 270 | 0.573958 / 0.631882 | 0.574856 / 0.586016 |
| 20 | 3 / 108 | 13 / 468 | 0.547373 / 0.634574 | 0.546113 / 0.632334 |
| 40 | 2 / 170 | 12 / 1,020 | 0.509737 / 0.669170 | 0.511921 / 0.657179 |
| 80 | 1 / 100 | 11 / 2,079 | 0.512395 / 0.702121 | 0.508909 / 0.692275 |
| 160 | 1 / 406 | 11 / 4,466 | 0.493278 / 0.721124 | 0.499589 / 0.703599 |

![共同 CMCU Val 标定对照](results/calibration_val_seed42.png)

独立 BSQ Val，表内均为 **MAE (N) / Corr**：

| 人数 | test5 原标定 | test5 新标定 | test7 原标定 | test7 新标定 |
|---:|---|---|---|---|
| 10 | 4.3403 / 0.6657 | 4.7309 / 0.6395 | 3.4646 / 0.6946 | 4.0334 / 0.6154 |
| 20 | 4.4420 / 0.6704 | 4.7136 / 0.6684 | 3.7698 / 0.6927 | 3.8021 / 0.6730 |
| 40 | 4.2993 / 0.6854 | 4.1953 / 0.6951 | 3.6700 / 0.7041 | 3.6347 / 0.6986 |
| 80 | 3.9785 / 0.7364 | 4.2074 / 0.7250 | 3.4871 / 0.7697 | 3.6843 / 0.7684 |
| 160 | 3.6342 / 0.7667 | 3.6729 / 0.7623 | 3.4669 / 0.7594 | 3.4062 / 0.7224 |

![独立 BSQ Val 标定对照](results/calibration_bsq_val_seed42.png)

80人独立BSQ Val力段MAE (N)，静息与非静息低力分开统计：

| 任务 | 力段 | 原标定 | 新标定 |
|---|---|---:|---:|
| mix-test-5 | rest | 0.1363 | 0.0930 |
| mix-test-5 | active_le1N | 0.4693 | 0.5592 |
| mix-test-5 | active_1to5N | 1.7827 | 2.1330 |
| mix-test-5 | active_ge5N | 5.2879 | 5.5759 |
| mix-test-7 | rest | 0.1350 | 0.0772 |
| mix-test-7 | active_le1N | 0.4200 | 0.4700 |
| mix-test-7 | active_1to5N | 1.6230 | 1.8595 |
| mix-test-7 | active_ge5N | 5.4043 | 5.7068 |

固定 Test **仅作报告**，整体共同 CMCU 指标：

| 人数 | 原Test MAE (N) | 新Test MAE (N) | 原Test Corr | 新Test Corr |
|---:|---:|---:|---:|---:|
| 10 | 0.683637 | 0.667425 | 0.650081 | 0.625803 |
| 20 | 0.655585 | 0.642261 | 0.658869 | 0.656253 |
| 40 | 0.606291 | 0.607416 | 0.684984 | 0.683372 |
| 80 | 0.595393 | 0.592667 | 0.712083 | 0.706736 |
| 160 | 0.592387 | 0.590552 | 0.717294 | 0.711290 |

![固定 Test 标定对照，仅作报告](results/calibration_test_seed42.png)

精确数值、epoch/step、模型／norm／RQ SHA、两任务与各力段统计见 [聚合结果 JSON](results/calibration_comparison_seed42.json)。逐人波形、预测和完整恢复checkpoint继续保留在私有服务器；仓库仅提供聚合数值和图。两条曲线的独立BSQ统计与共同CMCU统计使用不同真值，不可混作同一条MAE。原一期参与人员独立性的边界仍按第8节解释。

## 8. v2训练入口：随机初始化默认，一期初始化可选

[`prepare_train_v2.py`](prepare_train_v2.py) 建立80人／seed42的独立新run，默认 `--initialization scratch --calibration historical`。模型、优化器和损失沿用本benchmark，训练循环使用 [`training_v2/`](training_v2/) 中与第7节一致的标准epoch实现。准备命令只复制源码、绑定标签并写入配置，norm／RQ拟合和正式训练由后续显式命令执行。

| 初始化方式 | 适用情况 | 权重处理 |
|---|---|---|
| `scratch`（默认） | benchmark基线；修改模型结构后从头训练 | Encoder、Decoder、输出头均随机初始化，不读取一期权重 |
| `pretrained_phase1`（可选） | 对齐当前标定对照；比较一期初始化效果 | 仅载入第7.1节EP6的Encoder／Decoder主干，重置输出头，使用本run的Train-only norm／RQ |

一期初始化要求主干张量名称、形状与EP6兼容。修改主干宽度、层数等结构后，通常应选 `scratch`；可选一期方式在不兼容时明确报错，不静默跳过张量。两种方式都重新建立下游AdamW和调度器，并按实际模型重新校准λ。当前原标定／新标定两条scaling curve仍使用一期初始化，未改成随机初始化。

**一期预训练的人员独立性尚未核实。** 现有来源审计未取得原一期的参与人员清单，尚未确认或排除其与当前固定Val／Test人员的重叠。已核对的人员互斥覆盖本次下游Train／Val／Test划分；一期初始化结果按迁移对照单独解释。benchmark主baseline采用默认随机初始化。来源记录保存在 `.1:/pub_data/zjl/task103_ring_rq_scaling/PRETRAINED_PHASE1_VERIFIED.json`。

默认原查表标签来自第1节冻结快照。可选新标定使用 `--calibration q8-low1`，已审计缓存位于 `.1:/pub_data/zjl/task103_standard_epoch_q8_low1_20261130`，其他标准epoch配置不变。两种标签选项共用原固定Val／Test参考，新标定仅改变Train标签；Test只作单独报告。

在 `.1` 创建新的随机初始化实验：

```sh
B="$PWD/benchmarks/task103_80"
PY=/data/lr_data/task103_ap304_recalibration_20261105/env/bin/python
NEW=/pub_data/zjl/benchmark_task103_80/runs/scratch_historical_seed42_v2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

# 可先修改 B/code/model.py、B/code/source/ring_model.py 等模型实现。
"$PY" "$B/prepare_train_v2.py" --run "$NEW"
"$PY" "$NEW/prepare_task103.py" norm --run "$NEW"
"$PY" "$NEW/prepare_task103.py" rq --run "$NEW" --device cuda:0
"$PY" -u "$NEW/controller.py" all
```

可选一期初始化的准备命令如下，之后同样显式拟合该run的norm／RQ并执行controller：

```sh
NEW=/pub_data/zjl/benchmark_task103_80/runs/phase1_historical_seed42_v2
"$PY" "$B/prepare_train_v2.py" --run "$NEW" \
  --initialization pretrained_phase1
```

默认父权重及SHA为第7.1节所列EP6。自定义父权重须同时指定 `--pretrained /absolute/checkpoint.pt --pretrained-sha256 SHA256`，并满足相同主干接口。如需八段＋低力对照，使用新的输出目录并显式添加 `--calibration q8-low1`，可与任一初始化选项组合。

**模型修改与校验边界**：v2准备入口校验冻结人员／窗口和标签来源，允许复制已修改的模型源码；实际复制的全部Python源码SHA记录在 `BENCHMARK.json`，每个新run仍须通过八卡资格检查后才能正式训练。通过资格检查后修改源码须另建run、重新资格检查，不能沿用旧的ADMISSION或恢复权重。`verify.py` 继续严格核验已发布v1包，修改其源码后出现哈希不符属于预期；新模型训练应使用v2入口。可训练模型仍需遵守16通道EMG输入和五指原生力／损失接口。

本次发布提供训练配方和可选初始化入口，未额外启动benchmark训练，也未用旧标定v1模型冒充新标定权重。标定默认值现为原查表，依据和限制见第7.6节；本次不追加随机初始化v2训练。

[V2_PREPARATION_VERIFICATION.json](V2_PREPARATION_VERIFICATION.json)记录了随机＋新标定、一期＋新标定、随机＋原标定及修改模型源码后准备新run四项实际检查；新Train归一化与已审计缓存的同档参数逐项一致。此检查只验证准备流程，未执行新benchmark的GPU RQ拟合或正式模型训练，也未读取Test波形。2026-12-02另以不传初始化／标定参数的实际CLI新建独立run，确认当前默认确为scratch＋historical、189步／轮，所有Train/Val/Test索引与冻结参考逐字节一致，见同文件 `default_update_20261202`。

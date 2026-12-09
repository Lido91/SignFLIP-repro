# SignFLIP 复现规格与指南

论文：*SignFLIP: A Unified Model for Sign Language Translation and Generation via Stage-wise Alignment at Scale*，Findings of EMNLP 2026，pp. 17562–17576（本地 `SignFLIP.pdf`，下文页码为 PDF 页码 1–15）。

标记含义：

- 【论文确认】正文或附录明确写出，后附页码、章节、公式或表号。
- 【代码确认】在本机已核实的代码里明确实现，后附文件与函数。
- 【复现假设】论文没写，为了能跑而做的工程选择，后附理由。
- 【原文未提及】论文没写，目前也没有可靠代码可以补充。

**官方代码**：本次未找到已验证的官方代码。ACL Anthology 页面只有 PDF 链接，没有 code/software 字段；一次网页搜索也没有搜到仓库。论文附录 G 只给了一个放视频样例的 Google Drive 链接（p.13）。

**当前状态一句话**：模型、三阶段训练入口、评估入口已经写好，在真实数据上通过了 Phase 1（工程连通）；Phase 2（32 条样本过拟合）只部分达标；双卡训练与续训已在 GPU 上验证。2026-12-09 起代码严格按论文字面精简（1.5）；在 CSL-Daily 上做过大幅缩短的三阶段试跑（6.8），流程跑通但数值远低于论文。没有做任何完整训练，论文里的任何指标都还没有复现。

---

## 1. 复现概览与关键细节拆解

### 1.1 维度符号

| 符号 | 含义 | 取值 |
|---|---|---|
| B | batch | Stage 1/2/3 = 256/128/64【论文确认 Table 10, p.12】 |
| T | pose 帧数 | 上限 256【复现假设，Uni-Sign 默认值】 |
| V | 单个部位的关键点数 | body 9，每只手 21，face 18，合计 69【论文确认 §3.1, p.3】 |
| C | GCN 通道数 | 256【复现假设，Uni-Sign】 |
| D | mT5-Base 隐层维度 | 768【代码确认 mt5-base config】 |
| U | 文本 token 数 | 随句子变化 |

### 1.2 三个阶段的数据流

```
Stage 1（预训练）                                  可训练：pose encoder、pose decoder；冻结：mT5
  parts {body[B,T,9,3], left[B,T,21,3], right[B,T,21,3], face[B,T,18,3]}
    └─ 每 24 帧窗口遮住连续 n 帧（mask token）
    └─ pose encoder ──► F^P [B,T,768] ──► pose decoder ──► p̂ {[B,T,V,2]}      L_recon = SmoothL1(p̂, p)        式(1)(2)
                          │ 按有效帧平均 ──► s [B,768]
  text ─ 冻结 mT5 encoder ─ 按 token 平均 ──► t [B,768]                        L_align = InfoNCE(s→t)           式(3)
                                                                               L = L_recon + 0.05·L_align       式(4)

Stage 2（SLT）                                     可训练：pose encoder、mT5 全部；冻结：pose decoder
  parts ─ pose encoder ─► F^P [B,T,768]
  [prompt 嵌入 ; F^P] ─► mT5 encoder ─► mT5 decoder ─► 文本                    L_SLT = 交叉熵                   式(5)

Stage 3（SLG）                                     可训练：NAR transformer（lr）、mT5 encoder 与 pose decoder（1% lr）
  prompt+text ─ mT5 encoder ─► F^T [B,U,768]                                  冻结：mT5 decoder、pose encoder（教师）
      ├─ MLP ─► 长度 L̂
      └─ 可学习 token [B,T,768] ─ cross-attn(F^T) ─► F̂^P [B,T,768] ─ pose decoder ─► p̂
  GT parts ─ 冻结教师 pose encoder ─► F^P（不回传梯度）
      L_SLG = L_recon + 1.0·L_distill + 0.5·L_hand                             式(6)(7)(8)
```

### 1.3 复现规格表

| 项目 | 论文设置 | 出处 | 当前实现 | 差异/缺失 | 处理方案 |
|---|---|---|---|---|---|
| 输入 | RTMPose-x（MMPose）提取的 133 个 2D 关键点，取 69 个：手 21×2、身体 9、脸 18 | §3.1 p.3；§4.1 p.5 | 本机 Uni-Sign 的 `pose-rtmpose-192` pickle，`signflip/data.py: parts_from_keypoints` | 69 点的具体索引、是否使用置信度通道【原文未提及】 | 【复现假设】沿用 Uni-Sign `datasets.py: load_part_kp` 的索引和 (x,y,conf) 输入；与其逐元素一致（冒烟测试已验证） |
| 坐标归一化、缺失点 | 未说明 | — | body 做方形裁剪归一到 [-1,1]；手相对手根、脸相对鼻尖，再除以 body 尺度；conf≤0.3 的点置零 | 【原文未提及】 | 【复现假设】沿用 Uni-Sign `crop_scale` |
| 帧率、时间采样、增强 | 未说明 | — | 超过 256 帧时：训练随机抽帧（Stage 1/2），评估与 Stage 3 均匀抽帧；无增强 | 【原文未提及】；How2Sign 约 20%、OpenASL 约 30% 的片段超过 256 帧（本机抽样 400 条统计），会被抽帧变速 | 【复现假设】；这对 SLG 是实质影响，完整训练前需决定是否改成更长上限或固定步长降采样 |
| Pose encoder | 三层空间 GCN，输出 F^P∈R^{L×N_i×C}，再投影到 mT5 隐层 | §3.1 p.3，§3.2 p.4 | 每个部位 Linear(3→64) → 3 层空间 GCN(64/128/256) → 关键点平均 → 4 部位拼接 → Linear(1024→768)；左右手共享权重。**没有时间卷积**（`temporal_layers: 0`） | L×N_i×C 如何变成 L×D、通道宽度、输入嵌入【原文未提及】 | 【复现假设】只保留跑通所必需的：关键点平均后拼接再投影（Uni-Sign 的做法）。此前版本里的时间 GCN、手/脸加 body 特征、part 偏置都是论文没有的，已去掉；`temporal_layers` 仍可配置，默认 0。后果见 1.5 |
| Pose decoder | 与 encoder 完全对称，三层空间 GCN | §3.1 p.3，§3.2 p.4 | Linear(768→1024) → 拆 4 份 → 每个关键点一个线性映射展开到 V 个点 → 3 层空间 GCN(128/64/64) → Linear(64→2) | "对称"的具体做法（如何从逐帧特征展开回逐关键点）【原文未提及】 | 【复现假设】只保留必需的展开层 |
| mT5 | mT5-Base，encoder 同时处理文本和 pose 特征 | §3.1 p.3，§4.1 p.5 | 本机 `Uni-Sign/pretrained_weight/mt5-base` | 无 | — |
| NAR transformer | 先由文本特征预测长度，再用可学习初始 token 与文本特征做 cross-attention | §3.1 p.3–4，§3.3 p.4 | 4 层、8 头、FFN 2048、pre-norm 的 TransformerDecoder；256×768 的可学习 query 表加正弦位置编码 | 层数、宽度、头数、query 形式【原文未提及】 | 【复现假设】，均可配置 |
| 长度预测 | MLP | §3.3 p.4 | 文本特征平均后过 2 层 MLP，回归 log(帧数)，SmoothL1 | 回归还是分类、损失形式、权重都【原文未提及】，式(8) 里也没有长度项 | 【复现假设】长度头读取 detach 后的文本特征，因此这项额外损失不改变式(8) 对其他模块的梯度 |
| Stage 1 掩码 | 在 24 帧窗口里随机遮住连续 n 帧，用可学习 mask token | §3.2 p.4；Table 13 p.13 | 序列按 24 帧切窗，每窗随机位置遮连续 8 帧；mask token 作用在 64 维关键点嵌入上 | n 的取值、"窗口"是平铺还是每条只取一个、token 作用位置【原文未提及】 | 【复现假设】n=8；`mpm_n`、`mpm_window` 可配置 |
| Stage 1 重建损失 | L_recon = SmoothL1(p̂, p) | 式(1)(2) p.4 | 对所有有效帧、conf>0 的点计算 | 是否只算被遮住的帧【原文未提及】 | 【复现假设】按式(2) 字面算全部帧；`recon_masked_only` 可切换 |
| Stage 1 对齐损失 | sign→text 单向 InfoNCE，以 LLM 文本特征为锚点；α=0.05 | 式(3)(4) p.4；附录 A p.12 | s=F^P 按帧平均，t=冻结 mT5 encoder 输出按 token 平均，τ=0.07；多卡时汇总所有进程的 t 作负样本 | 温度 τ、特征聚合方式、多 GPU 时负样本是否跨卡汇总【原文未提及】 | 【复现假设】 |
| Stage 2 | 解冻 pose encoder 和语言模型；先在带噪声的大规模语料上训练，再在目标数据集上微调；标准自回归交叉熵 | §3.3 p.4，式(5)；Fig. 2 p.3 | `forward_stage2`；prompt 用 Fig. 2 里的 "Generate sentence for the feature:" | label smoothing、目标最大 token 数、beam 大小、两段各训多少 epoch【原文未提及】 | 【复现假设】label smoothing 0、目标截断 50 token、beam 4（后两项为 Uni-Sign 取值） |
| Stage 3 可训练模块 | mT5 encoder、projector（NAR）、pose decoder | Fig. 2 说明 p.3 | `configure_stage(3)`：整个 mT5 encoder 参与训练，包括它的词嵌入 | mT5 的词嵌入由 encoder 和 decoder 共用，论文没有单独说明 | 按论文字面训练整个 encoder；此前"冻结共享词嵌入"是我加的，已改为默认关闭 |
| Stage 3 学习率 | mT5 encoder 和 pose decoder 的 lr 为 NAR transformer 的 1% | §3.3 p.5 | 三个参数组，比例 1 : 0.01 : 0.01（冒烟测试已验证） | 无 | 之前笔记里的"1%"核对无误 |
| Stage 3 损失 | L_distill=(1−cos)+L2；L_hand=SmoothL1(手相对腕部的坐标差)；L_SLG=L_recon+β·L_distill+γ·L_hand，β=1.0，γ=0.5 | 式(6)(7)(8) p.5；附录 A p.12 | `forward_stage3`；L2 取 MSE | 当前表示里手本来就是相对手根的坐标，所以 L_hand 等价于给手部重建额外加权 | 【复现假设】；若改成输出绝对坐标，L_hand 需按式(7) 重写 |
| 蒸馏教师 | "在重建任务上预训练的 pose encoder"，Fig. 2 中冻结 | §3.3 p.5；Fig. 2 | Stage 1 的 pose encoder 单独加载为 `teacher_encoder`，`torch.no_grad()` | 无 | 【论文确认】"重建任务上预训练"即 Stage 1 |
| 训练/推理长度 | 推理用预测长度 | §3.1 p.3–4 | 训练用真实长度（逐帧损失需要对齐），推理默认用预测长度；`--gt_length` 为显式的 oracle 选项 | 训练时用哪种长度【原文未提及】 | 【复现假设】；评估结果文件里记录 `length_source` |
| 优化器与日程 | AdamW，lr 3e-4，weight decay 1e-4，β=(0.9,0.999)，cosine decay；epoch 20/50/50 | Table 10 p.12 | `configs/stage{1,2,3}.yaml` | warmup、梯度裁剪、混合精度、batch 是单卡还是 4 卡合计【原文未提及】 | 论文没列的一律不加：无 warmup、无梯度裁剪、fp32；`batch_size` 按所有卡合计处理【复现假设】 |
| 硬件 | 4 张 NVIDIA H100 | §4.1 p.5 | 本机 4 张 L40S 46 GB，目前被其他任务占用 | 显存约为论文的一半 | 见 2.1 |
| 预训练数据 | CSL-News（约 700K 条，1,985 小时）和 YouTube-ASL（约 610K 条，984 小时） | §4.1 p.5；Table 11 p.12 | 本机都没有 2D pose | 完整规模的 Stage 1 和 Stage 2 大规模训练目前做不了 | 见 2.2；先用 OpenASL(+How2Sign) 做缩减规模复现 |
| 主表用哪个阶段的权重 | OpenASL 明确是 Stage 2 微调后（Table 12 标题）。CSL-Daily、How2Sign 没有明确写；正文说"尽管后面的 SLG 微调阶段带来性能下降，仍然……"，倾向于是 Stage 3 之后 | p.5 "Results on SLT"；Table 12 p.13 | 评估入口可以对任一阶段权重跑 SLT | 未明确 | Stage 2 后和 Stage 3 后各评一次 SLT，分开报告 |

### 1.4 待核对的目标数值

| 任务 | 数据集/划分 | 论文数值 | 出处 | 备注 |
|---|---|---|---|---|
| SLT BLEU-4 / ROUGE | CSL-Daily test | 26.10 / 55.24（dev 25.71 / 54.67） | Table 1 p.6 | 只用 pose；权重阶段未明确 |
| SLT BLEU-4 / ROUGE / BLEURT | How2Sign test | 15.1 / 36.8 / 49.8 | Table 2 p.6 | 同上 |
| SLT BLEU-4 / ROUGE-L / BLEURT | OpenASL | 19.77 / 41.56 / 59.35 | Table 12 p.13；正文 p.5 称为 test | Stage 2 微调后 |
| SLG DTW / DTW-MJE / 回译 BLEU-4 | How2Sign | 0.248 / 5.28e-4 / 7.10 | Table 3 p.7 | 划分未写；DTW 的定义和坐标尺度未给 |
| SLG DTW / DTW-MJE / 回译 BLEU-4 | CSL-Daily | 0.025 / 6.15e-5 / 9.75 | Table 3 p.7 | 同上 |
| 人工评分（1–5） | How2Sign / CSL-Daily | 生成 1.69 / 1.94，GT 3.48 / 3.44 | Table 4 p.7 | 2 位手语使用者，15 条样本；不在复现范围 |

其他消融（后续对照用）：Table 7 p.8（预训练对 SLT：CSL-News 18.24→21.61，YouTube-ASL 4.17→8.43）、Table 8 p.8（CSL-Daily SLG：DTW 0.034 / 0.030 / 0.025）、Table 9 p.8（LLM 选择）、Table 13 p.13（窗口 16/24/32）、Table 14 p.13（SLG 损失：DTW 0.044 / 0.029 / 0.037 / 0.025）。

指标对齐上的三个硬限制：

1. **回译 BLEU 不是直接翻译 BLEU**。回译用的 SLT 模型是哪个、用什么数据训练【原文未提及】。本实现默认用 Stage 2 的 SignFLIP 权重当固定裁判，并同时报告"GT pose 过同一个裁判"的上限。
2. **DTW 与 DTW-MJE 的绝对值无法对齐**。论文自己说明其尺度"受原始关键点数据尺度和归一化影响很大"（p.5–6），也没有给定义。本实现报告两套：自定义的 `dtw`（累计代价÷参考帧数）和 `dtw_mje`（累计代价÷路径长度），以及从 Uni-Sign 复制过来的 `DTW_MPJPE2D_*` 协议（与你现有 SLG 实验同口径）。它们只能用于本机内部比较。
3. **BLEURT 目前算不了**：`Uni-Sign` 环境里没有 `bleurt` 包。

CSLR / ISLR 迁移（Table 5、6）作为后续扩展，暂不做。

### 1.5 "不加料"核对（2026-12-09）

要求是完全按论文写的实现细节来，不加论文里没有的东西。逐项核对后的处理：

**已去掉（论文没有，也不是跑通所必需）**

| 之前加的东西 | 论文原文 | 处理 |
|---|---|---|
| encoder/decoder 里的 3 层时间 GCN（来自 Uni-Sign） | "a three-layer spatial GCN"（§3.1、§3.2） | 默认去掉（`temporal_layers: 0`） |
| 手、脸特征上加 body 腕部/鼻尖特征；part 偏置（来自 Uni-Sign） | 没有 | 删除 |
| 手 ×2、脸 ×10 的损失缩放 | 式 (2) 是普通 SmoothL1 | 删除 |
| encoder 的关节身份编码、decoder 的另一种展开方式 | 没有 | 删除 |
| 梯度裁剪 1.0 | Table 10 没有 | 设为 0 |
| Stage 3 冻结共享词嵌入 | "mT5 encoder" 参与训练 | 默认不冻结 |
| NAR 的可学习 token 上叠加的正弦位置编码；生成结果截断到 [-1,1] | "learnable initial tokens"；没有截断 | 删除（第二次核对时发现） |
| SLG 评估默认输出里的长度误差、手部幅度、分部位 DTW、"真实 pose 过裁判" | §4.2 只报告 DTW、DTW-MJE、回译 BLEU-4 | 默认只输出这三项；其余要加 `--diagnostics` 才输出 |

**保留（论文没写，但不定下来就无法运行），全部标为【复现假设】**：69 个关键点的索引与坐标归一化、关键点如何聚合成逐帧特征、decoder 如何展开回关键点、n、τ、NAR 的层数与宽度、长度预测的损失、最大帧数、label smoothing（取 0）、beam 数、DTW 与 DTW-MJE 的具体定义、回译模型的选择。

**按字面执行带来的一个矛盾（需要知道）**：论文说 encoder 和 decoder 都只是空间 GCN，也就是逐帧处理；但 §3.2 又说遮住连续 n 帧是为了让模型"根据上下文推断被遮住位置的特征"。逐帧的 encoder–decoder 看不到相邻帧，被遮住的帧只能输出一个固定姿态。两句话不能同时成立，论文的真实实现里应该有某种时间建模，但文中没有描述。现在的默认值严格按"三层空间 GCN"执行。

**回译管道（§4.2 的全部描述）**：论文只有一句："For the evaluation of semantic accuracy, following previous work (Saunders et al., 2020), we report the back-translation scores of BLEU-4."（p.5）没有说回译模型是什么。它引用的 Saunders et al. 2020（Progressive Transformers，§4.2）原文是："We utilise the state-of-the-art SLT as our back translation model, modified to take sign pose sequences as input"，并且该模型在同一个数据集上训练。据此本实现的回译是：

1. 回译模型 = 一个以 pose 序列为输入、在同一数据集训练集上训练的 SLT 模型。这里用本实现的 Stage 2 权重（【复现假设】：论文没说用哪个 SLT 模型）。
2. 用 Stage 3 模型在测试集文本上生成 pose（长度由模型自己预测，§3.1）。
3. 生成的 pose 输入回译模型得到译文，与原句计算 BLEU-4（SacreBLEU，和 SLT 评估同一套计算）。
4. 只报告 BLEU-4。

### 1.6 逐条核对：代码与论文是否对得上（2026-12-09 第二次核对）

核对范围：正文 §3、§4.1、§4.2、Fig. 2、附录 A–E，对照 `signflip/model.py`、`signflip/data.py`、`train.py`、`signflip/engine.py`、`signflip/metrics.py`、`configs/`。

**A. 与论文原文一致**

| 论文内容 | 出处 | 代码位置 |
|---|---|---|
| 133 个关键点取 69 个：每只手 21、身体 9、脸 18 | §3.1 | `data.py` 的四组索引 |
| pose encoder 是三层空间 GCN，再投影到 mT5 隐层；pose decoder 与之对称 | §3.1、§3.2 | `PoseEncoder`、`PoseDecoder`（每层 = 图卷积 + BatchNorm + ReLU + 残差，时间核为 1） |
| mT5-Base；mT5 encoder 同时处理文本和 pose 特征 | §3.1、§4.1 | `SignFLIP.__init__`、`_slt_inputs` |
| Stage 1 只训练 pose encoder 和 decoder，mT5 冻结 | §3.2、Fig. 2 | `configure_stage(1)` |
| 在 24 帧窗口里遮住连续 n 帧，用可学习 mask token | §3.2 | `span_mask`、`mask_token` |
| p̂ = D(E(p_mask))，L_recon = SmoothL1(p̂, p) | 式 (1)(2) | `forward_stage1` |
| 以冻结 LLM 的文本特征为锚点的 sign→text 对比损失，cos/τ | 式 (3)、Fig. 2 | `forward_stage1` |
| L = L_recon + α·L_align，α = 0.05 | 式 (4)、附录 A | `forward_stage1`、`stage1.yaml` |
| Stage 2 训练 pose encoder 和整个 mT5，pose decoder 冻结；自回归交叉熵；提示词 "Generate sentence for the feature:" | §3.3、式 (5)、Fig. 2 | `configure_stage(2)`、`forward_stage2` |
| Stage 3：文本和提示词过 mT5 encoder → MLP 预测长度 → 可学习 token 与文本特征做 cross-attention → pose decoder | §3.1、§3.3 | `NARGenerator`、`forward_stage3`、`generate_pose` |
| L_distill = (1−cos) + L2；L_hand 用相对手腕的坐标；L_SLG = L_recon + β·L_distill + γ·L_hand，β = 1.0，γ = 0.5 | 式 (6)(7)(8)、附录 A | `forward_stage3`、`stage3.yaml` |
| 蒸馏的教师是"在重建任务上预训练的 pose encoder"，冻结 | §3.3、Fig. 2 | `load_teacher`（读 Stage 1 权重） |
| Stage 3 训练 mT5 encoder、NAR、pose decoder；mT5 decoder 和 pose encoder 冻结 | Fig. 2 | `configure_stage(3)` |
| mT5 encoder 和 pose decoder 的学习率是 NAR 的 1% | §3.3 | `configure_stage(3)`，冒烟测试有检查 |
| batch 256/128/64，AdamW，lr 3e-4，weight decay 1e-4，β = (0.9, 0.999)，cosine decay，epoch 20/50/50 | Table 10 | `configs/stage{1,2,3}.yaml`、`train.py` |
| SLT 用 SacreBLEU 的 BLEU 和 ROUGE-L | §4.2 | `metrics.py` |
| SLG 报告 DTW、DTW-MJE、回译 BLEU-4；回译按 Saunders et al. 2020 | §4.2 | `engine.py: eval_slg` |

**B. 论文没写、但必须定下来才能运行的选择（全部是假设）**

| 选择 | 现在的做法 |
|---|---|
| 69 个关键点的具体索引、坐标归一化、缺失点处理 | 沿用 Uni-Sign：身体裁剪归一化，手相对手根、脸相对鼻尖；置信度 ≤ 0.3 的点置零 |
| 输入是否带置信度；缺失点是否计入损失 | 输入 (x, y, 置信度)；缺失点不计入损失 |
| 左右手是否共用 encoder | 共用（论文只写了 h、b、f 三组） |
| GCN 的宽度、输入嵌入 | Linear(3→64)，64/128/256；decoder 128/64/64 → Linear(64→2) |
| L×N_i×C 怎么变成逐帧特征；decoder 怎么展开回关键点 | 关键点平均后四组拼接再线性投影；decoder 每个关键点一个线性映射 |
| 遮帧数 n；"24 帧窗口"的含义 | n = 8；把序列按 24 帧切窗，每窗遮 8 帧（也可能指只取 24 帧的片段，论文没说清） |
| 重建损失是否只算被遮的帧 | 算全部有效帧（式 (2) 没有限制） |
| 对比损失的温度、特征怎么聚合成一个向量 | τ = 0.07；按帧/按 token 平均 |
| 提示词与 pose 特征的先后；目标最大长度；beam 数；label smoothing | 提示词在前；50 个 token；beam 4；不做 label smoothing |
| Stage 2 的 50 个 epoch 怎么分给"大规模语料"和"目标数据集" | 未定（没有大规模语料，尚未执行） |
| SLG 的提示词文字 | "Generate sign language pose for the sentence: "（论文只说有提示词） |
| NAR 的结构 | 4 层 pre-norm transformer decoder（自注意力、cross-attention、前馈），8 头，前馈 2048，dropout 0.1，末尾 LayerNorm + 线性层；每帧一个可学习 token |
| 长度预测怎么训练（式 (8) 里没有长度项） | MLP 回归 log(帧数)，SmoothL1，权重 1；读取 detach 后的文本特征；偏置初值 log(100) |
| 训练时可学习 token 的个数 | 用真实帧数（逐帧损失需要对齐）；推理用预测帧数 |
| 式 (6) 里 "L2" 的具体形式 | 均方误差 |
| 最大帧数与超长片段 | 256 帧；训练随机抽帧（Stage 3 均匀抽帧），评估均匀抽帧 |
| batch 是每卡还是合计；混合精度；warmup | 合计；fp32；无 warmup |
| 模型选择 | Stage 1 看验证损失，Stage 2 看 dev BLEU-4，Stage 3 看 dev DTW |
| BLEU 的分词；中文按字切分 | SacreBLEU 13a；中文按字（与 Uni-Sign 相同） |
| DTW、DTW-MJE 的定义 | 自定：帧代价 = 关键点平均欧氏距离；DTW = 累计代价 ÷ 参考帧数；DTW-MJE = 累计代价 ÷ 对齐路径长度 |
| 回译用哪个翻译模型 | 本实现的 Stage 2 权重 |

**C. 对不上或做不到的**

| 项目 | 情况 |
|---|---|
| DTW 与 DTW-MJE 的尺度 | 论文里两者相差约 360–490 倍（如 CSL-Daily 0.025 对 6.15e-5），我的两个定义只相差约 1.1 倍。说明至少有一个定义和论文不同，数值不可比 |
| BLEURT（ASL 数据集） | 没有实现，环境里缺 `bleurt` 包 |
| CSL-News、YouTube-ASL 预训练；Stage 2 "先大规模语料再目标数据集" | 本机没有这两套数据的 2D pose，未执行 |
| Stage 1 的重建 DTW（Table 13 报告了） | 没有实现这项评估 |
| CSLR、ISLR（Table 5、6） | 没有实现 |
| 4 张 H100 | 本机是 L40S；配置文件里保留了论文的 batch，试跑用的是合计 64 |
| 论文自身的矛盾 1 | encoder/decoder 只是空间 GCN（逐帧），却要求"根据上下文推断被遮住的帧" |
| 论文自身的矛盾 2 | F^P 定义为 L×N_i×C（逐关键点），但送入 mT5、做蒸馏时又是逐帧特征 |

---

## 2. 环境、数据与前置准备

### 2.1 本机环境（2026-12-08 实测）

| 项目 | 实测 |
|---|---|
| GPU | 4 × NVIDIA L40S，46 GB；测试时四张都在跑你的 Uni-Sign 任务，每张只剩 12–14 GB |
| CPU / 内存 | 128 核，566 GB |
| 磁盘 | `/` 剩 176 GB（90%）；`/data` 剩 2.4 TB（88%） |
| conda 环境 | `Uni-Sign`：Python 3.9.25，PyTorch 2.1.1+cu121，Transformers 4.40.0，sacrebleu 2.2.0，rouge 1.0.1；缺 `bleurt` |
| Uni-Sign 仓库 | `/home/student/hwu/Workplace/Uni-Sign`，分支 `main`，commit `4c1cac1`，152 处未提交修改 |
| mT5-Base | `/home/student/hwu/Workplace/Uni-Sign/pretrained_weight/mt5-base` |
| 本实现 | `/home/student/hwu/Workplace/SignFLIP`（本地 git 仓库）；输出在 `/data/hwu/SignFLIP_repo/out` |

环境建议（不是论文指定）：直接复用 `Uni-Sign` 环境即可，论文没有给任何软件版本。

### 2.2 数据集

| 数据集 | 论文用途 | 官方入口 | 本机状态 | 划分（本机标注） |
|---|---|---|---|---|
| CSL-News | Stage 1/2 大规模中文语料 | Uni-Sign `docs/DATASET.md` 给出的 HuggingFace `ZechengLi19/CSL-News_pose`（pose）与 `ZechengLi19/CSL-News`（RGB） | **没有**：`/data/hwu/Uni_sign_repo/data/CSL_News` 是空目录 | — |
| YouTube-ASL | Stage 1/2 大规模英文语料 | 原论文只发布视频 ID 列表，需要自行下载视频并提取 pose | **没有 2D pose**：`Workplace/Youtube_ASL_download` 是空的；`/data/hwu/youtube3d` 是约 8 万条片段的 SMPL-X 3D 参数，格式不同 | — |
| How2Sign | SLT、SLG 目标数据集 | how2sign.github.io | 有 RTMPose pickle | train 31,086 / test 2,349；**没有官方 val 标注** |
| OpenASL | SLT 目标数据集 | github.com/chevalierNoir/OpenASL | 有 | train 96,476 / dev 967 / test 976 |
| CSL-Daily | SLT、SLG 目标数据集 | ustc-slr.github.io（需申请） | 有（`pose-rtmpose-192-clean`，20,654 个文件） | train 18,401 / dev 1,077 / test 1,176 |
| WLASL100 | ISLR 迁移（扩展） | github.com/dxli94/WLASL | 有 WLASL-2000 的 pose 与标注 | 后续再核对 100 类子集 |

标注格式：gzip pickle 的字典，每条含 `name`、`text`、`video_path`（CSL-Daily 另有 `gloss`）。pose 格式：`keypoints` [帧,1,133,2]、`scores` [帧,1,133]，CSL-Daily 另有 `start`/`end` 裁剪范围。

已做的数据检查（本机实测）：

- 每个数据集的 train、test 各抽 400 条，pose 文件缺失数都是 0。
- 关键点处理与 Uni-Sign `load_part_kp` 逐元素一致（最大绝对误差 0）。
- 可视化确认手接在腕部、帧序正常：`/data/hwu/SignFLIP_repo/out/phase1_vis/gt_How2Sign.png`、`gt_CSL_Daily.png`。
- 片段名在 train 与 test 之间无重叠（三个数据集都是 0）。
- 来源视频重叠：How2Sign 0/149，CSL-Daily 0/798，**OpenASL 456/456**（OpenASL 官方划分本来就是同一批视频内按片段切分）。
- test 句子在 train 里也出现的条数：How2Sign 71/2349，OpenASL 99/976，CSL-Daily 2/1176。
- How2Sign test 的视频与 OpenASL train 无重叠（0）。
- YouTube-ASL 与 OpenASL 存在重叠：你之前在 3D 子集上的审计（`/data/hwu/youtube3d_without_openasl/summary.json`）排除了 812 个共有视频。论文没有提到去重；如果以后拿到 YouTube-ASL 并在 OpenASL test 上评估，需要先去重，否则有泄漏。

受数据缺失影响的实验：

- 完整规模的 Stage 1 预训练、Stage 2 大规模训练，以及 Table 7、Table 13 的消融（都在 CSL-News / YouTube-ASL 上）。
- 所有主表数值：用 OpenASL(+How2Sign) 约 127K 条代替 610K 条的 YouTube-ASL，或在中文上只用 CSL-Daily 的 18K 条，得到的结果都只能标为**缩减规模复现**。
- How2Sign 没有 val 标注：目前从 train 里按视频 ID 固定留出约 2.5% 作模型选择（`split=heldout`），test 只用于最终评估。拿到官方 val 标注后应替换。

### 2.3 与 Uni-Sign 的逐项比较

两者都有三个阶段，但不是同一个方法：

| 方面 | Uni-Sign（本机 `models.py`、`models_unified.py`） | SignFLIP（论文） |
|---|---|---|
| 任务 | 上游 `Uni_Sign` 只做理解（SLT/ISLR/CSLR）；你的 `Uni_Sign_Unified` 用 KL-VAE 潜变量 + 掩码生成 + 扩散头做生成 | 一个 mT5 同时做 SLT 和 SLG，生成是对 pose 特征的直接回归 |
| pose 解码 | 冻结的外部 KL-VAE decoder（138 维坐标） | 与 encoder 对称、在 Stage 1 联合训练的 GCN decoder |
| Stage 1 | 上游：在 CSL-News 上做 SLT 预训练 | 掩码重建 + sign–text 对比预对齐，mT5 冻结 |
| Stage 2/3 | 上游：pose 微调、再加 RGB 融合 | Stage 2 做 SLT，Stage 3 做 SLG（NAR + 蒸馏 + 手部损失） |
| 生成长度 | `generate_pose` 接收外部给定帧数，评估用 GT 长度 | 由文本特征预测长度 |
| 目标函数 | 交叉熵（label smoothing 0.2）；统一模型另加扩散 MSE | 式(2)–(8) |

可以直接复用（已复制或照搬逻辑）：

1. `stgcn_layers/`（图定义与 ST-GCN 块）→ 复制到 `signflip/stgcn_layers/`。
2. `datasets.py: load_part_kp / crop_scale` 的关键点索引与归一化、`Base_Dataset.collate_fn` 的补帧方式 → 在 `signflip/data.py` 里向量化重写，数值一致。
3. `models.py: Uni_Sign.encode_pose / forward / generate` 的 pose→mT5 接法 → `signflip/model.py: PoseEncoder`、`forward_stage2`、`translate`。
4. `SLRT_metrics.translation_performance` 与 `fine_tuning.py` 里 CSL-Daily 的按字切分 → `signflip/metrics.py`，BLEU-4 与 ROUGE 和 Uni-Sign 实现逐位一致（已验证）。
5. `pose2d_metrics.py`（DTW-MPJPE2D 协议）→ 原样复制到 `signflip/pose2d_metrics.py`。
6. 标注文件、pose pickle、mT5-Base 权重。

必须修改或替换：

1. 训练目标与阶段划分（Uni-Sign 的三个阶段含义不同）。
2. 生成路径：KL-VAE + 扩散头换成 NAR transformer + GCN decoder。
3. 长度来源：GT 长度换成预测长度。
4. 抽帧：Uni-Sign 评估时也是随机抽帧，这里评估改成确定性的均匀抽帧。

需要新增（已写）：pose decoder、mask token 与跨度掩码、对比对齐损失、NAR transformer 与长度头、蒸馏教师、手部损失、三阶段的冻结与参数组、阶段间权重交接。

后来补上的（参考 Uni-Sign `utils.py` 与 `train_unified.py` 的写法）：多卡训练（torchrun + DistributedSampler + SyncBatchNorm + DDP，rank 0 评估、其余进程在 barrier 等待；对比损失汇总所有进程的文本锚点作负样本）和断点续训（`--resume auto`）。两者只在 CPU 上用两个进程验证过，GPU 上的 nccl 与 SyncBatchNorm 路径还没有实测。

尚未实现：BLEURT、CSLR/ISLR 头。

---

## 3. 分步复现计划与验收标准

验收阈值是复现工程标准，不是论文结论。

### Phase 0：复现规格与差异审计 —— 已完成

- 读完正文与全部附录（A–I）；本文件即规格。
- 完整复现与当前资源的差距见 2.2；阻塞项按重要性排序见第 5 节。

### Phase 1：数据与模块 MVP —— 已完成并验证

- 目标：真实数据读入、三个阶段各做一次前向、反向、单步更新，检查冻结与交接。
- 代码：`signflip/data.py`、`signflip/model.py`、`tools/smoke_test.py`、`tools/visualize_pose.py`。
- 命令（已执行，CPU）：
  ```bash
  cd /home/student/hwu/Workplace/SignFLIP
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=32 /home/student/hwu/miniconda3/envs/Uni-Sign/bin/python \
    tools/smoke_test.py --dataset How2Sign --device cpu --out /data/hwu/SignFLIP_repo/out/smoke_how2sign
  # 同样对 --dataset CSL_Daily 执行，输出到 smoke_csl_daily
  ```
- 产物：`smoke_report.json`（逐项检查结果）。
- 验收：46 项检查全部通过。结果见第 6 节。
- 失败排查：先看 `smoke_report.json` 里第一个 `ok=false` 的项，按第 4 节对应行处理。

### Phase 2：小样本过拟合 —— 部分达标（How2Sign，32 条）

- 目标：固定 32 条真实样本，三个阶段分别能把损失压下去，输出有可解释的变化。
- 命令与结果见第 6 节。
- 验收：Stage 1 的自编码重建误差明显低于"平均姿态"基线，且检索准确率明显高于随机；Stage 2 能把训练句子译出来；Stage 3 的生成误差低于平均姿态基线、长度误差下降、手部幅度不塌缩。
- 失败排查：先查数据（配对、帧序）、掩码、梯度、损失实现，再扩大规模。

### Phase 3：完整训练与推理 —— 未执行

以下命令都**没有运行**，路径里的输出目录尚不存在。先缩减规模跑英文一条线：

```bash
PY=/home/student/hwu/miniconda3/envs/Uni-Sign/bin/python
OUT=/data/hwu/SignFLIP_repo/out/asl_reduced

# Stage 1：OpenASL+How2Sign 代替 YouTube-ASL（缩减规模）
$PY train.py --stage 1 --train_data OpenASL+How2Sign --output_dir $OUT/stage1

# Stage 2a：大规模语料（这里是 OpenASL）  Stage 2b：目标数据集微调
$PY train.py --stage 2 --init_from $OUT/stage1/best.pth --train_data OpenASL \
    --eval_data OpenASL --eval_split dev --output_dir $OUT/stage2_openasl
$PY train.py --stage 2 --init_from $OUT/stage2_openasl/best.pth --train_data How2Sign \
    --output_dir $OUT/stage2_how2sign

# Stage 3：SLG
$PY train.py --stage 3 --init_from $OUT/stage2_how2sign/best.pth --teacher_ckpt $OUT/stage1/best.pth \
    --judge_ckpt $OUT/stage2_how2sign/best.pth --train_data How2Sign --output_dir $OUT/stage3_how2sign

# 最终评估（test 只在这里用）
$PY evaluate.py --task slt --ckpt $OUT/stage2_how2sign/best.pth --dataset How2Sign --split test --out $OUT/eval/slt_stage2.json
$PY evaluate.py --task slt --ckpt $OUT/stage3_how2sign/best.pth --dataset How2Sign --split test --out $OUT/eval/slt_stage3.json
$PY evaluate.py --task slg --ckpt $OUT/stage3_how2sign/best.pth --judge_ckpt $OUT/stage2_how2sign/best.pth \
    --dataset How2Sign --split test --out $OUT/eval/slg_predlen.json
```

多卡时把 `$PY train.py` 换成 `torchrun --nproc_per_node N train.py`（用同一环境里的 torchrun），配置里的 `batch_size` 是所有卡合计的 batch；同一条命令重跑会从 `<output_dir>/resume.pth` 续训。多卡路径已在两张 GPU 上实测（6.7）。按论文的 batch 256 单卡放不下，见第 6 节的显存实测。

已经实际跑过的只有 CSL-Daily 上大幅缩短的一条线：`tools/run_reduced_csl.sh <输出目录> 0,1`（3/6/6 个 epoch，结果见 6.7）。

验收：每个阶段的 `run_meta.json`（配置、参数组、交接信息）、`log.jsonl`、`best.pth` 齐全；Stage 2 后与 Stage 3 后各有一份 SLT 结果；SLG 结果注明长度来源和裁判权重。

### Phase 4：指标对齐与消融 —— 未执行

- 先核对评估脚本再比数值：BLEU 已与 Uni-Sign 对齐；DTW 只做本机内部比较。
- 优先做论文已有的消融：Table 8（去掉预训练与 SLT / 只去掉 SLT，对应 `--init_from` 换成更早阶段的权重）、Table 14（`--set beta=0` / `--set gamma=0`）、Table 13（`--set mpm_window=16|32`）。
- 补充验证（论文没有，单独标注）：Stage 1 分别去掉重建项或对齐项；教师取 Stage 1 还是 Stage 2 的 encoder；`recon_masked_only`；不同的 `mpm_n`。
- 单次运行标为单次结果；资源允许时做多个随机种子。

---

## 4. 潜在卡点与指标对齐排查清单

| 现象 | 优先检查 | 验证方法 | 修复措施 | 是否偏离论文 |
|---|---|---|---|---|
| OOM，尤其是 Stage 1 | GCN 激活约 1 GB/样本（T≈256，fp32，实测） | `log.jsonl` 里的 `peak_mem_gb` | 多卡 DDP；`--amp bf16`；降低 `max_length`；按长度分桶减少补帧 | 降 batch 或改长度上限算偏离，需记录 |
| 长序列被抽帧变速 | How2Sign 约 20%、OpenASL 约 30% 的片段超过 256 帧 | `tools/` 里统计帧数分布 | 提高 `max_length`，或统一固定步长降采样 | 论文未说明，属假设 |
| 损失 NaN | mT5 在 fp16 下容易溢出；对比损失温度过小 | 训练脚本遇到非有限损失会直接报错并打印各分量 | 用 fp32 或 bf16，不用 fp16；调大 `temperature`；加 warmup | warmup 属假设 |
| 对比损失不降 | batch 太小、负样本太少；文本锚点是否冻结 | 看 `align_acc` 是否高于 1/B | 增大 batch；多卡时汇总负样本 | 否 |
| 译文为空或全是特殊 token | padding 标签是否置为 -100；prompt 与 pose 的 attention mask 是否拼对 | 冒烟测试的 Stage 2 项；小样本过拟合 | 检查 `forward_stage2` 的 labels 与 mask | 否 |
| 冻结失效 | `requires_grad`；BatchNorm 在 train 模式下仍会更新统计量 | 冒烟测试逐项比较更新前后的权重与 BN 统计量 | `SignFLIP.train()` 会把冻结模块保持在 eval | 否 |
| 权重交接遗漏 | `load_checkpoint` 返回的 `missing_groups` | 每次启动打印并写入 `run_meta.json` | Stage 1→2 只应缺 `mt5`、`teacher_encoder`；Stage 2→3 只应缺 `teacher_encoder` | 否 |
| 长度预测异常 | 长度头输入、目标是否为 log 帧数 | `len_mae`、`len_rel_err` | 调 `length_weight`；检查超过 256 帧的截断 | 长度损失本身属假设 |
| pose 塌向均值、手部幅度过小 | 蒸馏项与手部项是否生效；教师是否正确加载 | `hand_amp_ratio`（生成与 GT 的手部时间标准差之比）；可视化 | 调 β、γ；检查教师权重；论文自己也承认这一问题（Limitations, p.9） | 调权重算偏离 |
| 训练损失降但验证指标不动 | 过拟合；验证划分是否正确 | 对比 train 子集与 heldout 的指标 | 早停；加数据 | 否 |
| BLEU 偏差 | 分词、大小写、中文按字切分 | `signflip/metrics.py` 已与 Uni-Sign 逐位一致 | 保持同一实现；报告 sacrebleu 13a | 论文未给细节 |
| DTW 偏差 | 坐标空间、是否除以长度、有效关键点 | 结果里同时有三种口径 | 只做本机内部比较，不与 Table 3 的绝对值比 | 论文未给定义 |
| 回译 BLEU 偏差 | 裁判模型不同；生成 pose 的 conf 恒为 1 | 同时报告 `bt_bleu4_gt_pose` 上限 | 固定裁判权重并记录 | 论文未说明裁判 |
| 推理意外用了 GT 长度 | `eval_slg` 的 `gt_length` 参数 | 结果里的 `length_source` 字段；冒烟测试有专项检查 | 默认不传长度 | 否 |
| SLG 训练后 SLT 退化 | Stage 3 改了 mT5 encoder | Stage 3 前后各跑一次 `evaluate.py --task slt` | 论文用 1% 学习率缓解；本实现另外冻结了共享词嵌入 | 冻结词嵌入属假设 |

---

## 5. 阻塞项（按重要性）

1. **没有 CSL-News 和 YouTube-ASL 的 2D pose**：决定了只能做缩减规模复现。CSL-News 的 pose 有现成下载入口；YouTube-ASL 需要下载约 984 小时视频并提取 pose。
2. **GPU 与时间**：目前可用 GPU 0–1。按 6.7 的实测，只用 CSL-Daily、按论文的 20/50/50 个 epoch 跑完三个阶段，两张卡大约需要 5–6 小时（外推，未执行）；加上 CSL-News 预训练则是另一个量级。
3. **batch 大小**：论文的 256/128/64 在两张 46 GB 卡上放不下 Stage 1 和 Stage 2，试跑用的是合计 64。
4. **How2Sign 没有官方 val 标注**：目前用 train 留出集代替。
5. **BLEURT 不可用**：缺 `bleurt` 包。
6. **论文未给的超参数**（n、τ、NAR 结构、长度损失、教师来源、最大帧数等）：只能靠消融试探，无法保证与原实现一致。

---

## 6. 已执行的命令与结果（2026-12-08）

**注意**：6.1–6.7 都是用**旧版本**代码（git 提交 `5df8d80` 及之前，带时间 GCN 等论文没有的部分）得到的，`tools/dev/` 下的脚本也只存在于那个提交里。旧权重不能被现在的代码加载（会报错）。按论文字面精简后的版本的结果在 6.8。

所有命令都在 `/home/student/hwu/Workplace/SignFLIP` 下、用 `Uni-Sign` 环境的 python 执行。GPU 上的测试都加了 `--gpu_mem_fraction 0.18`（约 8 GB 硬上限），因为四张卡都在跑别的任务。

### 6.1 Phase 1：冒烟测试（CPU）

```bash
python tools/smoke_test.py --dataset How2Sign  --device cpu --out /data/hwu/SignFLIP_repo/out/smoke_how2sign
python tools/smoke_test.py --dataset CSL_Daily --device cpu --out /data/hwu/SignFLIP_repo/out/smoke_csl_daily
```

两个数据集都是 46/46 项通过，逐项结果在各自的 `smoke_report.json`。覆盖：与 Uni-Sign 关键点处理一致、张量形状、帧掩码、跨度掩码（每个完整 24 帧窗口恰好遮 8 帧）、三个阶段的损失与梯度有限、可训练参数都拿到梯度、冻结参数与 BatchNorm 统计量在一步更新后不变、Stage 3 学习率比例 1%、权重保存与重载、Stage 1→2→3 交接、推理使用预测长度、生成的 pose 能回译。

另外两项独立核对：BLEU-4 与 ROUGE 和 Uni-Sign `translation_performance` 在 How2Sign、CSL-Daily 各 300 句上逐位一致；GT pose 可视化正常。

### 6.2 Phase 2：32 条 How2Sign 训练样本过拟合

共同参数：`--train_data How2Sign --limit 32 --overfit`（评估就在这 32 条上）。"平均姿态基线"指每一帧都输出这 32 条的平均姿态。误差单位是归一化坐标（身体约占 [-1,1]）。

第一轮（当时 decoder 用的是 `broadcast` 展开）：

| 运行 | 命令要点 | 结果 |
|---|---|---|
| Stage 1，320 步 | `--stage 1 --batch_size 4 --epochs 40`，GPU | 训练重建损失 0.333 → 0.0018；32 条内 sign→text 检索 top-1 81%（随机为 3%）。**但自编码重建只略好于基线**：SmoothL1 0.00267（基线 0.00336），绝对关节误差 0.202（基线 0.292） |
| Stage 1，α=0，320 步 | 加 `--set alpha=0` | SmoothL1 0.0047，关节误差 0.241：去掉对齐损失并没有让重建更好 |
| Stage 1，1600 步 | `--epochs 200` | SmoothL1 0.00095，关节误差 0.125；检索 top-1 78% |
| Stage 1，`joint_linear` decoder，320 步 | 改 decoder 展开方式后 | SmoothL1 0.00215，关节误差 0.174（同样步数下比 `broadcast` 的 0.202 好），之后设为默认 |
| Stage 2，160 步 | `--stage 2 --device cpu --batch_size 8 --epochs 40`，从 Stage 1 权重初始化 | 损失 15.93 → 1.81；训练集上 BLEU-4 0.35 → 2.00。译文通顺但泛化成套话，**没有记住这 32 句** |
| Stage 3，480 步 | `--stage 3 --batch_size 4 --epochs 60`，从 Stage 1 权重初始化，教师为 Stage 1 encoder | 训练重建 0.040 → 0.0032，蒸馏 5.02 → 0.80，长度损失 0.25 → 0.02。**生成质量没有超过基线**：DTW 路径平均关节误差 0.349（预测长度）/ 0.300（GT 长度），基线 0.296；长度误差 29 帧（25%）；手部幅度为 GT 的 0.70 |

排查过并排除的原因：梯度量级正常（中位数约 1e-6，低于 Adam eps 的不到 1.5%），不是优化器数值问题。

目前的判断（尚未验证到底）：

- Stage 1 的对齐分支能学；重建分支学得慢，320 步远远不够，1600 步仍只到 0.125。Stage 3 的生成上限受这个自编码器限制。
- Stage 2 在 160 步内只学到了语言先验，还没有学会依赖 pose。
- 以上都只是 32 条样本上的工程检查，不能用来推断完整训练的效果。

第二轮（`joint_linear` decoder，Stage 1 跑 1600 步 → Stage 2 在 CPU 上跑 600 步 → Stage 3）的结果见 6.5。

### 6.3 速度与显存实测

| 阶段 | 条件 | 实测 |
|---|---|---|
| Stage 1 | batch 4，fp32，T≤256，与另一个满载任务共用一张 L40S | 0.36 秒/步，峰值 6.3 GB（其中冻结的 mT5 约 2.3 GB，即激活约 1 GB/样本） |
| Stage 3 | 同上 | 0.32 秒/步，峰值 6.2 GB |
| Stage 2 | batch 8，CPU 48 线程 | 约 7 秒/步；GPU 上未测 |

由此粗略外推（不是承诺）：Stage 1 按论文的 batch 256、fp32 需要约 250 GB 激活显存，四张 46 GB 的卡放不下，需要 bf16、更短的帧数上限或更小的 batch。按实测的共用卡速度，OpenASL+How2Sign（约 12.7 万条）跑 20 个 epoch 约需 60 多个 GPU 小时；独占卡会更快，但没有实测。Stage 2、Stage 3 的完整训练时间还没有可靠依据。

### 6.4 多卡训练与断点续训的验证（CPU）

GPU 没有空位，以下都用 `--device cpu`、8 条样本、Stage 1 做的，只验证流程，不代表 GPU 上的行为。

| 测试 | 做法 | 结果 |
|---|---|---|
| 断点续训 | 3 个 epoch 的任务用 `--exit_after_epoch 0` 中断，再用同一条命令重跑 | 从第 3 步接着跑，学习率日程连续。与不中断的对照相比，评估损失接近但不完全相同（第 4 步 0.1426 对 0.1430），因为没有恢复随机数状态（遮帧位置、数据顺序） |
| 两进程分布式 | `torchrun --nproc_per_node 2 train.py ... --batch_size 4` | 每个进程 batch 2，训练、rank 0 评估、保存都正常；对比损失出现过 1.62，高于 2 个候选时的上限 ln2≈0.69，说明确实用到了另一个进程的负样本 |
| 分布式下续训 | 上一条跑完 2 个 epoch 后改成 3 个 epoch 重跑 | 从第 5 步接着跑 |
| 新脚本的 Stage 2、Stage 3 | 各跑 2 步 | 正常 |

旧的单卡版 `train.py` 留在 `tools/dev/train_single_gpu_old.py`。

### 6.5 Phase 2 第二轮：完整交接链（32 条 How2Sign 训练样本）

脚本 `tools/dev/chain.sh`，输出 `/data/hwu/SignFLIP_repo/out/overfit_h2s32_v2`。链里"从 Stage 2 起的 Stage 3"第一次在回译评估时撞到显存上限退出，之后单独重跑成功；最后两条评估命令是：

```bash
python evaluate.py --task slg --ckpt $OUT/stage3/last.pth --judge_ckpt $OUT/stage2/last.pth \
    --dataset How2Sign --split train --limit 32 --batch_size 4 --gt_length --out $OUT/slg_gtlen.json
python evaluate.py --task slt --ckpt $OUT/stage3/last.pth --dataset How2Sign --split train --limit 32 \
    --batch_size 4 --out $OUT/slt_after_stage3.json
```

| 运行 | 结果 |
|---|---|
| Stage 1，1600 步 | 自编码重建：SmoothL1 0.0009（基线 0.00336），绝对关节误差 0.117（基线 0.292） |
| Stage 2，600 步，CPU | 损失 13.77 → 0.15；训练集 BLEU-4 34.64、ROUGE 44.66；完全译对 12/32，其余 20 句输出的是别的片段的训练句子 |
| Stage 3，从 Stage 2 起，1200 步 | 预测长度：`dtw_mje` 0.173，长度误差 13.3 帧（9.8%），手部幅度比 0.80，回译 BLEU-4 24.42。真实长度：`dtw_mje` 0.104，回译 BLEU-4 31.84。GT pose 过同一裁判 34.64 |
| Stage 3，从 Stage 1 起（跳过 SLT），1200 步 | 预测长度：`dtw_mje` 0.210，长度误差 21.2 帧（16.7%）。真实长度：0.107 |
| Stage 3 之后的 SLT | BLEU-4 33.59、ROUGE 44.91（Stage 2 时为 34.64 / 44.66） |

解读与限制：

- 这些都是在训练样本上的单次运行，只说明三个阶段和它们之间的交接在工程上是通的，不能当作方法有效性的证据，更不能与论文数值比较。
- Stage 2 的问题不是 BatchNorm 训练/评估差异（`tools/dev/diag_s2.py`：两种统计量下都是 12/32，带真实前缀的损失约 0.08）。模型背下了句子，但靠 pose 选对句子的能力还弱。
- 生成的可视化（`gen_from_stage1_*.png`）里身体大致对，手和脸的形状是乱的。
- "完整链优于跳过 SLT"和"Stage 3 后 SLT 略降"两个方向与论文 Table 8 和 p.5 的描述一致，但样本太少，不构成复现。

### 6.6 手和脸为什么是乱的：Stage 1 分部位诊断（旧版本）

脚本 `tools/dev/diag_parts.py`（分部位的平均关节误差，并画出放大的手）和 `tools/dev/s1_variants.sh`。数据仍是 32 条 How2Sign 训练样本；表里是"不遮帧自编码重建误差 ÷ 输出数据集平均姿态的误差"，越小越好，1.00 等于没学到。

| Stage 1 配置（batch 4） | body | 左手 | 右手 | 脸 |
|---|---|---|---|---|
| 每个片段各自的平均姿态（参照：不含任何动作） | 0.54 | 0.83 | 0.87 | 0.62 |
| 原配置，1600 步（6.5 用的权重） | 0.33 | 0.63 | 0.71 | 0.99 |
| 原配置，4800 步 | 0.19 | 0.76 | 0.56 | 0.46 |
| 手 ×2、脸 ×10 的损失缩放，1600 步 | 0.27 | 0.78 | 0.66 | 0.33 |
| encoder 加关节身份编码，1600 步 | 0.34 | 0.78 | 0.90 | 1.12 |
| 两者都加，1600 步 | 0.30 | 0.69 | 0.83 | 0.36 |

结论：

- 手和脸在 Stage 1 的重建里就是乱的（图 `/data/hwu/SignFLIP_repo/out/overfit_h2s32_v2/diag_parts_0.png`），Stage 3 只是继承了这个问题，不是 Stage 3 引入的。
- 脸：原配置 1600 步时等于没学（0.99）。原因是脸的坐标幅度约为身体的 1/10，在式 (2) 的平均里几乎没有权重。放大后降到 0.33，所以把缩放写进了三个配置文件（【复现假设】）。
- 手：缩放和关节身份编码都没有带来稳定的改善，两只手在不同运行之间互有高低（每个配置只跑了一次，差异在噪声范围内）。多训 3 倍也只有右手变好。手指重建目前仍是没解决的问题。
- `encoder_joint_embedding` 没有帮助，保留为可选项，默认关闭。

### 6.7 GPU 上的验证与 CSL-Daily 缩短试跑（旧版本，2026-12-08 至 12-09，GPU 0–1）

**冒烟测试（GPU）**：`python tools/smoke_test.py --dataset How2Sign|CSL_Daily --device cuda`，两个数据集都是 46/46 通过（最终代码上重跑过一次）。

**双卡小测试**（64 条 CSL-Daily，`torchrun --nproc_per_node 2`，bf16）：Stage 1 中断后续训、Stage 2、Stage 3（带回译裁判）都正常结束。这覆盖了之前只在 CPU 上测过的 nccl、SyncBatchNorm 和分布式续训。

**速度与显存**（CSL-Daily，独占 L40S）：

| 阶段 | 条件 | 实测 |
|---|---|---|
| Stage 1 | 单卡 batch 16，fp32 | 0.96 秒/步，17.3 GB |
| Stage 1 | 单卡 batch 32，bf16 | 0.51 秒/步，19.3 GB |
| Stage 2 | 单卡 batch 16，fp32 | 0.71 秒/步，26.2 GB |
| Stage 2 | 单卡 batch 32，bf16 | 0.51 秒/步，34.0 GB |
| Stage 1 / 2 / 3 | 双卡合计 batch 64，bf16 | 0.45 / 0.71 / 0.47 秒/步，每卡峰值 19 / 37 / 19 GB |

**缩短试跑**：`tools/run_reduced_csl.sh /data/hwu/SignFLIP_repo/out/reduced_csl 0,1`。与论文设置的差别：没有 CSL-News 预训练，只用 CSL-Daily 训练集（18,401 条）；epoch 是 3/6/6 而不是 20/50/50；合计 batch 64；bf16。总训练时间约 50 分钟。

| 项目 | 结果 | 论文对应数值 |
|---|---|---|
| Stage 1（3 epoch），dev 200 条 | 重建 SmoothL1 0.0127 → 0.0043；批内检索准确率 15%（32 选 1，随机约 3%） | — |
| Stage 2（6 epoch），dev BLEU-4 | 1.07 → 2.13 → 2.81（第 2/4/6 个 epoch 后） | — |
| Stage 2，test（1,176 条） | BLEU-4 2.93，ROUGE-L 20.20 | BLEU-4 26.10（Table 1，含 CSL-News 预训练与完整日程） |
| Stage 3（6 epoch）后的 SLT，test | BLEU-4 2.91，ROUGE-L 20.32 | — |
| Stage 3 生成，test，预测长度 | `dtw_mje` 0.290；长度误差 29.6 帧（22.5%）；手部幅度比 0.23；回译 BLEU-4 0.31 | 回译 BLEU-4 9.75 |
| Stage 3 生成，test，真实长度 | `dtw_mje` 0.301；回译 BLEU-4 0.69 | — |
| 真实 pose 过同一裁判 | BLEU-4 2.93（与 Stage 2 的 test 结果一致，说明回译评估与直接评估走的是同一条路径） | — |

解读：

- 这次试跑证明的是**流程**：三个阶段在真实数据、两张 GPU 上能训练、续训、交接、在官方 test 集上评估，各项输出文件齐全。
- 数值远低于论文，**不能**据此判断实现是否与论文等价。训练量大约是论文的 1/8（Stage 2），并且没有预训练语料；dev BLEU 在学习率降到零时仍在上升。
- 生成结果接近静止（手部幅度只有真实的 23%），回译几乎没有信息。裁判本身的 BLEU-4 只有 2.9，回译数值在这种条件下没有区分力。
- 回译用的裁判是本实现自己的 Stage 2 权重（【复现假设】，论文没有说明回译模型）。

### 6.8 按论文字面精简后的版本（2026-12-09，GPU 0–1）

代码改动见 1.5。验证：

- 冒烟测试 `python tools/smoke_test.py --dataset How2Sign|CSL_Daily --device cuda`：各 47/47 通过（比之前多一项：Stage 3 里共享词嵌入被更新）。
- 双卡小测试（64 条 CSL-Daily，`torchrun --nproc_per_node 2`）：Stage 1 中断后续训、Stage 2、Stage 3（带回译）正常结束。
- 旧版本的权重会被 `load_checkpoint` 拒绝加载（已实测报错）。

CSL-Daily 缩短试跑：`tools/run_reduced_csl.sh /data/hwu/SignFLIP_repo/out/reduced_csl_v2 0,1`，日程与 6.7 相同（3/6/6 个 epoch，合计 batch 64，bf16，无预训练），训练共约 42 分钟。

| 项目 | 按论文字面的版本（本节） | 旧版本（6.7） | 论文 |
|---|---|---|---|
| Stage 1，dev 200 条：重建 SmoothL1 / 批内检索准确率 | 0.0038 / 10% | 0.0043 / 15% | — |
| Stage 2，dev BLEU-4（第 2/4/6 个 epoch 后） | 0.29 → 0.24 → 0.22 | 1.07 → 2.13 → 2.81 | — |
| Stage 2，训练损失（结束时） | 3.39 | 2.08 | — |
| SLT，test BLEU-4 / ROUGE-L（Stage 2 后） | 0.27 / 15.89 | 2.93 / 20.20 | 26.10 / 55.24 |
| SLT，test BLEU-4 / ROUGE-L（Stage 3 后） | 0.25 / 15.93 | 2.91 / 20.32 | — |
| SLG，test：`dtw` / `dtw_mje`（预测长度） | 0.369 / 0.338 | 0.319 / 0.290 | 0.025 / 6.15e-5（定义与尺度未知，不可比） |
| SLG，test：回译 BLEU-4 | 0.29 | 0.31 | 9.75 |

**注意**：上表里依赖 Stage 3 的三行（Stage 3 后的 SLT、SLG 的 DTW、回译 BLEU-4）是在第二次核对（1.6）去掉"正弦位置编码"和"坐标截断"**之前**测的。去掉之后的 Stage 3 正在重跑，结果出来后会替换这三行。Stage 1、Stage 2 的行不受影响。

解读：

- 流程本身是通的：三个阶段、交接、测试集上的翻译、生成、回译都正常结束。
- 同样的缩短日程下，按论文字面的版本翻译明显更差，dev BLEU 还在下降。两个版本之间同时改了几处（去掉时间 GCN、去掉 body 特征叠加、去掉梯度裁剪、不再冻结共享词嵌入、去掉损失缩放），每个版本只跑了一次，所以不能把差距归到某一项上。
- 两个版本的回译 BLEU-4 都接近 0：回译模型自身的翻译水平太低，这个数没有区分力。
- 这仍然不是论文日程（约 1/8 的训练量、没有 CSL-News 预训练），不能据此判断"按字面实现"能否达到论文数值。

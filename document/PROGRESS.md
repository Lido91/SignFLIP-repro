# SignFLIP 复现进度

更新时间：2026-12-09 00:40（UTC）

完整的复现规格、假设清单、命令和排查表在 `../REPRODUCTION.md`。本文件只记录"做到哪了"。

## 一句话状态

代码已写好；冒烟测试、双卡训练、续训、三阶段交接和 test 集评估都在 GPU 上实际跑通。只做过小样本测试和一次大幅缩短的试跑，**论文的任何指标都还没有复现**。

## 各阶段进度

| 阶段 | 状态 | 说明 |
|---|---|---|
| Phase 0 规格与差异审计 | 完成 | 正文和附录 A–I 读完；规格表每项有出处或缺失标记 |
| Phase 1 数据与模块 MVP | 完成并验证 | How2Sign、CSL-Daily 冒烟测试各 46/46 项通过（CPU 和 GPU） |
| Phase 2 小样本过拟合 | 部分达标 | 身体和翻译能学到；手指重建没解决 |
| Phase 3 完整训练与推理 | 只做了缩短试跑 | CSL-Daily，3/6/6 个 epoch，流程通，数值远低于论文 |
| Phase 4 指标对齐与消融 | 未开始 | BLEU/ROUGE 的计算已与 Uni-Sign 对齐 |

## 已写好的代码

| 部分 | 文件 | 状态 |
|---|---|---|
| 数据读取、归一化、补帧 | `signflip/data.py` | 与 Uni-Sign `load_part_kp` 逐元素一致 |
| 模型与三阶段损失 | `signflip/model.py` | 冒烟测试通过 |
| 训练入口与配置 | `train.py`、`configs/stage{1,2,3}.yaml` | 三个阶段都在真实数据上训练过 |
| 多卡训练与断点续训 | `train.py`、`signflip/dist.py`（参考 Uni-Sign 的写法） | 两张 GPU 上实测通过 |
| 评估 | `evaluate.py`、`signflip/engine.py`、`signflip/metrics.py` | 翻译、生成（预测长度与真实长度）、回译都在 CSL-Daily test 集上跑过 |
| 从 Uni-Sign 复制 | `signflip/stgcn_layers/`、`signflip/pose2d_metrics.py` | 原样复制（Uni-Sign commit `4c1cac1`） |
| 工具 | `tools/smoke_test.py`、`tools/visualize_pose.py`、`tools/run_reduced_csl.sh` | 跑过 |
| 临时诊断脚本 | `tools/dev/` | 仅作记录，部分路径写死 |

还没写：BLEURT、CSLR/ISLR 识别头。

## 最近一轮做了什么（12-08 晚至 12-09）

1. **查清手和脸乱的来源**：在 Stage 1 的重建里就是乱的，不是 Stage 3 引入的。脸的坐标幅度只有身体的约 1/10，在损失里几乎没有权重，原配置下等于没学。给手、脸的坐标加了损失缩放（手 ×2、脸 ×10，论文没写，属复现假设），脸的重建误差从"和平均姿态一样"降到约三分之一。手指重建没有稳定改善，仍未解决。
2. **加了一个防错检查**：后一阶段读取前一阶段权重时，如果影响权重含义的配置不一致（例如坐标缩放），直接报错。
3. **GPU 上的验证**：冒烟测试 46/46；双卡下三个阶段、SyncBatchNorm、中断续训都正常。
4. **CSL-Daily 缩短试跑**（GPU 0–1，约 50 分钟，3/6/6 个 epoch，无预训练）：

| 项目 | 本次试跑 | 论文 |
|---|---|---|
| SLT，test BLEU-4（Stage 2 后） | 2.93 | 26.10 |
| SLT，test BLEU-4（Stage 3 后） | 2.91 | — |
| SLG 回译 BLEU-4（预测长度） | 0.31 | 9.75 |
| 真实 pose 过同一裁判 | 2.93 | — |

这些数只说明流程能跑通。训练量约为论文的 1/8 且没有 CSL-News 预训练，不能用来判断实现是否与论文等价。生成的动作接近静止（手部幅度只有真实的 23%）。

## Phase 2 的结果（32 条 How2Sign 训练样本）

| 阶段 | 结果 |
|---|---|
| Stage 1，1600 步 | 重建关节误差 0.117，"每帧输出平均姿态"基线 0.292 |
| Stage 2，600 步 | 32 句完全译对 12 句，BLEU-4 34.6；其余输出的是别的片段的训练句子 |
| Stage 3，从 Stage 2 起，1200 步 | 预测长度：关节误差 0.173，回译 BLEU-4 24.4；真实长度：0.104，回译 31.8；真实 pose 过同一裁判 34.6 |
| Stage 3，跳过 Stage 2 | 预测长度：关节误差 0.210 |
| Stage 3 之后的 SLT | BLEU-4 33.6（之前 34.6） |

回译的做法：生成的 pose 喂给本实现自己的 Stage 2 权重翻译回文本，再和原句算 BLEU。上表是训练样本上的数，裁判也背过这些句子，不能和论文的测试集数值比。

## 实测的速度与显存（CSL-Daily，独占 L40S，bf16）

| 阶段 | 双卡合计 batch 64 | 每卡峰值显存 |
|---|---|---|
| Stage 1 | 0.45 秒/步，约 2.2 分钟/epoch | 19 GB |
| Stage 2 | 0.71 秒/步，约 3.4 分钟/epoch（另加评估） | 37 GB |
| Stage 3 | 0.47 秒/步，约 2.3 分钟/epoch（另加评估） | 19 GB |

## 没解决的问题

1. 手指重建：Stage 1 自编码器重建不出清晰的手形，Stage 3 继承了这个问题。
2. 本机没有 CSL-News 和 YouTube-ASL 的 2D pose，只能做缩减规模复现。
3. 论文的 batch 256/128/64 在两张 46 GB 卡上放不下。
4. How2Sign 没有官方 val 标注，目前从 train 里按视频留出约 2.5% 做模型选择。
5. 环境里缺 `bleurt` 包。

## 等你决定

1. 要不要在 CSL-Daily 上按论文的 20/50/50 个 epoch 跑一次（两张卡估计 5–6 小时，外推值）。
2. 是否下载 CSL-News 的 pose；YouTube-ASL 是放弃还是自己提取。
3. 有没有 How2Sign 的 val 标注。

## 备注

- 没有找到已验证的官方代码（查了 ACL Anthology 页面，做了一次网页搜索）。
- Uni-Sign 仓库没有被改动。
- 输出都在 `/data/hwu/SignFLIP_repo/out`；试跑权重在 `reduced_csl/`。
- 之前在共用 GPU 上出过两次我自己的测试进程因显存上限退出的情况，都已重跑；其他人的任务未受影响。

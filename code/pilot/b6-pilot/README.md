# B6 单卡试跑 · 组内通过率与长度惩罚

目标是先看相同的 8 条回答在固定惩罚和通过率门控下有多少真实的 advantage 差异，再决定是否启动训练。默认模型为 Qwen2.5-Math-1.5B-Instruct，模型版本、两套数据的上游提交和本地题单哈希在 `data/manifest.json`。

## 云机首次启动

建议 RTX 4090 24 GB 单卡，Linux，Python 3.10 或 3.11，预装 CUDA 版 PyTorch 2.5/2.6，主机内存至少 32 GB，持久盘预留 30 GB。AutoDL 可将 ZIP 上传到数据盘，在其所在目录执行以下命令。

```bash
unzip b6-pilot.zip
cd b6-pilot
bash pilot.sh setup
bash pilot.sh sample 4
bash pilot.sh sample 64
```

setup 建立继承镜像 CUDA PyTorch 的独立虚拟环境、安装依赖、运行 CPU 自检，再下载和校验固定版本的模型。若机器无法直连 Hugging Face，可在 setup 前设置 `export HF_ENDPOINT=https://hf-mirror.com`。已校验完成的模型文件会复用。模型权重需另行下载，题单已随包提供。可用终端会话管理器运行长任务。把生成结果和 adapter 放在持久盘里。

每题生成 8 条回答，温度 0.8、top-p 0.95、最大生成 1,024 token。先看 4 题 × 8 条的解码时间、提取失败率和显存。用 4 题的实际墙钟时间乘以 16 可初估 64 题的采样用时，模型加载单独计，题目难度会带来波动。第二条 sample 命令复用已完成的 4 题。每题独立设种子并原子落盘，中断后重跑同一命令即可。更改 seed、生成上限或设备时为 `sample.py` 选择新输出目录。

## 读 64 题结果

| 输出 | 怎么读 |
|---|---|
| runs/base/diagnostics/summary.json | questions=64、responses=512 表明本轮完整。看 different_adv_groups、mean_fixed_gated_adv_l1、truncated_fraction 和 extract_failure_fraction。 |
| runs/base/diagnostics/by_correct_count.json | 按答对 0–8 次汇总题数及平均 advantage 差异；结合不同通过率桶的样本量解释。 |
| runs/base/diagnostics/groups.csv | 每题的来源、正确次数、平均长度、C/D 的平均绝对 advantage 差和 D 相对 Dr. GRPO 是否触发。 |
| runs/base/diagnostics/manual_pairs.jsonl | 最多 20 对通过 2–4 次且长度不同的正确回答，读一遍额外篇幅是否包含有用推导。 |
| runs/base/diagnostics/grading_audit.jsonl | 最多 40 条，按来源、提取状态、截断与正确性抽样，供人工核对。 |
| runs/base/groups/ | 按题保留原文、参考答案、8 条生成、判分、实际 token、是否正常结束及本组解码时间。 |

先复核判分，再解释信号。若 C/D 的 advantage 只在两三题上不同，或符合条件的长短对太少，运行 `bash pilot.sh sample 320` 补充同分布样本；原有 64 题会复用。若截断或答案提取明显主导结果，先查原始回答。4/64/320 三次诊断默认更新同名汇总，需保留某个阶段时请先复制 diagnostics 目录。

## 20 步训练连通性检查

```bash
bash pilot.sh train dr 20
bash pilot.sh train gated 20
```

每次从相同原始模型出发。单卡 microbatch=1，同一道题的 8 个回答一起生成打分，分 8 次反向传播，每批 rollout 更新两次。默认 20 个 optimizer steps 对应约 10 组新 rollout。20 步主要验证梯度、LoRA 更新、吞吐和显存。看两个运行目录的 `summary.json`、`reward_groups.jsonl`、`history.json` 和 `adapter/`。重点是参数变化量有限且大于零。训练目录已存在时脚本会要求使用新的输出位置。短训练中断后可指定新目录从基模型重跑。

四个 arm 分别为 grpo（组内 std 缩放与按回答长度归一化）、dr（Dr. GRPO）、fixed（Dr. GRPO 加固定惩罚）、gated（Dr. GRPO 加通过率权重）。公共训练配置为 LoRA rank 16、学习率 1e-5、clip=0.2、beta=0。默认 seed 41，换种子、校准固定惩罚系数或更改运行目录可直接调用：

```bash
export CUDA_VISIBLE_DEVICES=0 B6_LOCAL_MODEL="$PWD/model"
.venv/bin/python train.py --arm fixed --weight 0.1 --seed 43 --steps 20 --out runs/fixed-w01-s43
```

`core.py` 中的奖励用原始二元正确性计算通过率。只给正确且长于本组最短正确回答的样本扣分。长度尺度 128 token，最大惩罚 0.2，门控为 max(0, 2p−1)。错误回答奖励为零；全错组返回零；全对组保留长度信号。训练时把 shaped reward 交给 TRL 做一次组内中心化。诊断表中 B、C、D 都不除以标准差。所有长度均统计生成 token，包含首个 EOS，排除其后的 padding。

## 数据来源与复现

训练、开发、试跑集分别含 2,000、200、320 题。试跑题是训练题的固定前缀，前 64 题中 GSM8K 与 MATH 各 32 道。MATH 部分从 Level 1–3 分层抽取。题面去重，开发题独立。只使用原始训练划分。判分器优先提取最后一个完整 boxed/fbox 数学答案，也接受单独的最终数值行；不在中间推导里搜索答案。数学等价依赖 math-verify，仍应人工核对解析失败和符号答案。

- GSM8K 题目取自 [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)。
- MATH 题目取自 [DigitalLearningGmbH/MATH-lighteval](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval) 的默认训练划分。
- 模型取自 [Qwen2.5-Math-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B-Instruct)。

直接使用随包划分可复现本次 pilot。若需重新抽取数据，使用 `.venv/bin/python prepare.py --out data-new`。该命令会解析上游当时的版本，并在新 manifest 中记录。结果应按 manifest 比较。

本包覆盖立项前的诊断与单卡训练入口。正式测试集上的 Pass@32、OOD 和多种子准确率结果需在确定有训练信号后另行评测。

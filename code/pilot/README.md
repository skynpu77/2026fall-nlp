# B6 代码复现包

本包整理了已经运行过的 B6 实验代码。主实验使用 GRPO、Dr. GRPO、固定长度惩罚和通过率门控，训练种子为 41 和 73。已归档的脚本按字节保留，新增入口用于完整性检查和统一启动。

## 目录

| 路径 | 内容 |
|---|---|
| `b6-pilot/train.py`、`core.py` | 共享 LoRA trainer 和四种训练奖励配置 |
| `b6-pilot/prepare*.py`、`screening*.py`、`expand_cd_data.py` | 数据划分、通过率筛题、对齐生成上限及截断检查 |
| `b6-pilot/eval_b6_final.py` | MATH-500 的 100 道纯文本题，四方法 × 两种子 |
| `b6-pilot/eval_b6_pass8_small.py` | 16 道 Level 4–5 题的 Pass@8，固定惩罚与门控 |
| `b6-svamp-1h/` | 100 道 SVAMP 的独立评测、公开题库版本和原始许可 |
| `b6-pilot/data*/`、`b6-pilot/runs/*/benchmark/` | 随包提供的冻结题单、题号和哈希。Pass@8 附带另 16 道冻结备用题 |
| `SOURCE-MANIFEST.json`、`SHA256SUMS` | 原始归档位置以及发包时的 SHA-256 |

## 先验证安装

```bash
unzip b6-code.zip
cd b6-code
bash reproduce.sh verify
```

`verify` 只需 Python 3，核验打包文件和冻结题单。运行模型代码建议使用 Python 3.11 或 3.12。若已备好带 CUDA 的 PyTorch 镜像，运行以下命令建立环境并检查 CPU 路径。已有环境时可用 `B6_PYTHON` 指定其解释器。

```bash
bash reproduce.sh setup
bash reproduce.sh check
```

`setup` 会读取 `b6-pilot/requirements.txt`，检查 CUDA，并下载和核验固定的 Qwen2.5-Math-1.5B-Instruct 基座。基座的保存路径为 `b6-pilot/model/`，原实验使用的 LoRA adapter 需从先前实例复制，或用下列训练命令重新生成。离线训练自检使用微型模型和受控生成结果。

## 重建主训练和评测

```bash
bash reproduce.sh train-main
bash reproduce.sh eval-main
```

`train-main` 复用冻结的 48 题，每种方法、种子执行 96 步。固定惩罚和门控 checkpoint 的目录为 `b6-pilot/runs/cdtrial-expanded48/seed{41,73}/{fixed,gated}/adapter/`，GRPO 与 Dr. GRPO 对应 `b6-pilot/runs/b6-baselines48/seed{41,73}/{grpo,dr}/adapter/`。重新训练得到的文件可能随 GPU 和软件环境产生差异。完整的训练目录还包含主评测读取的配置、摘要和 rollout 日志。

`eval-main` 读取随包的 MATH-500 100 题清单，生成逐题记录、按题配对区间和汇总表。同一配置下重复运行会复用已落盘的评测批次。未完整写出的训练目录可在核对后另行保留，再以空输出目录重启该次训练。

## 使用原 checkpoint 补充评测

```bash
bash reproduce.sh eval-svamp --check
bash reproduce.sh eval-svamp
bash reproduce.sh eval-pass8
```

这两个入口沿用归档里原始 checkpoint 的 SHA-256，用于核对复用的模型是否和已发表结果对应。SVAMP 同时校验基座与分词器。使用重训的 checkpoint 做新实验时，应使用新的输出目录和相应的 checkpoint 清单，并在报告中保留版本。

原有的筛题、截断重放、24 题和 48 题扩容脚本也随包提供，运行前先按各脚本读取的路径准备上游输出。比如截断重放读取原始筛题批次，可先执行相应筛题脚本重新生成，或从此前的实验归档恢复。冻结题单可直接用于对应的主流程。

本版本覆盖四组已完成实验。后续正式方案中的等强度固定惩罚和五种子实验目前仍处于协议阶段。MATH 与 GSM8K 的许可附在 `b6-pilot/data/licenses/`，SVAMP 的许可附在 `b6-svamp-1h/data/`。

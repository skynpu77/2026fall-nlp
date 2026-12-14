# B6 · SVAMP 分布外评测

固定的 SVAMP 100 题，四种方法（GRPO、Dr. GRPO、固定惩罚、通过率门控）各用训练种子 41 和 73 的最终 adapter。每个 checkpoint 每题生成两次，共 1,600 条回答。全程复用已有权重。预计单张 RTX 4090 用时 30–60 分钟，开跑后以实际批次耗时更新。

题单从官方 SVAMP 提交 `78e727689e1c1bebfc4be39c446898e8e10b0518` 抽取。抽样种子 6128，和已有训练、开发、MATH-500 评测题单按规范化题面做了完全重复检查。题库许可附在 `data/LICENSE-SVAMP.txt`。评测沿用原 Qwen 提示、数学判分、temperature 0.8、top-p 0.95 和 2,048-token 上限，解码种子 35128。 [SVAMP 源码与题库](https://github.com/arkilpatel/SVAMP/tree/78e727689e1c1bebfc4be39c446898e8e10b0518)

## AutoDL 启动

在原 `b6-pilot` 的同一父目录解压本包。需要克隆后的 `b6-pilot/model/`、`.venv/` 和八份训练 adapter。程序校验题单、基座和 adapter 的 SHA-256。一些机器以 `python` 运行的环境可通过 `B6_PYTHON` 显式指定。依赖来自原实验环境。

```bash
cd /root/autodl-tmp/b6-trial
unzip -n b6-svamp-1h.zip
cd b6-svamp-1h
bash run.sh --check
screen -dmS b6-svamp bash -lc 'bash run.sh > svamp.log 2>&1'
tail -f svamp.log
```

`bash run.sh --smoke` 会先跑固定惩罚的首批。相同路径和配置继续 `bash run.sh` 时优先复用这些样本。运行中断后重跑原命令，已写出的批次会复用。更改 GPU 环境或 batch 时使用独立的 `--out`，以保持每组生成配置一致。默认每批 16 题，32 条并行回答。

## 结果

- `runs/svamp100/summary.csv` 含各训练种子及两种子均值，报告 Pass@1、Pass@2、生成 token、截断和答案提取失败。
- `runs/svamp100/comparison.json` 含三组方法差和按题配对的 bootstrap 区间。主比较为门控减固定惩罚。Pass@2 先在每个 checkpoint 的两次生成内计算，再平均两个种子。
- `runs/svamp100-results.zip` 包含逐题逐次结果、题单、配置、SHA-256 和脚本。

重新冻结题单可运行 `python freeze_svamp.py --raw SVAMP.json --prior-results <此前结果包目录> --out data`。源文件和重复检查的输入哈希见数据 manifest。

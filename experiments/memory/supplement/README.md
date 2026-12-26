# 复核与复现

[补充实验报告](REPORT.md) · [参考仓库的冻结版本](https://github.com/naivezip/fast-rua-memory/tree/695e21d6a6ac5bdc6a093c15341db21ea562fd6d) · [模型文件与 SHA-256](models.json)

[抓取残差的跨位姿验证方案](RESIDUAL_VALIDATION.md) 汇总相关论文、B4 前 300 局的朝向覆盖、四项待开展实验和判定标准；若验证未达标，按失败模式分流的转向预案见[验证失败时的退路设计](FALLBACK_PLAN.md)。

## 不需要 GPU 的复算

在本目录运行 `python verify.py`。它只使用标准库，检查每个配对键、动作长度、基线轨迹、各分组成功数、失准、时延、身份关联、几何误差和闭环回放。使用 `--components-only` 可单独核对闭环以外的部分。

- [主条件](results/radial.jsonl.gz)、[严格阈值](results/strict.jsonl.gz)、[已知身份](results/oracle.jsonl.gz)、[独立轴偏差](results/axis.jsonl.gz) 每个文件包含 45,360 行 gzip JSONL。每行按 model、mode、regime、noise、seed、family、i 配对，包含实际动作、反馈、来源、开局是否命中、耗时和 token 数。[矩阵汇总](results/matrix.json) 以相同顺序分层。
- [探索](results/explore.jsonl.gz)、[留出](results/holdout.jsonl.gz) 记录原图哈希、通用提示词、检测框、三维尺寸、SAM3 分数、标签覆盖率及各阈值的图库编号。[时延](results/latency.json) 是独立串行测量，每个模型 140 条。详见[身份与编码汇总](results/perception.json)。
- [旋转](results/rotation.json) 提供 SQLite 记录编号、原始偏移、等价偏航角和局部偏移。[闭环](results/closed.json) 提供策略、初态、图片哈希、推理时延、记忆事件与 MuJoCo 回放。[闭环汇总](results/closed-summary.json) 仅包含本轮新增回合。

## 本机环境

在 WSL Ubuntu-24.04 的 `/mnt/c/Users/614/.codex/worktrees/rua-memory/Fast-RUA/experiments/memory` 中执行下方命令。原有 `~/fast-rua-run` 提供策略、SAM3、仿真器、27B 权重和 CUDA PyTorch。模型计算在独立进程运行，未给原环境升级依赖。两项已存在的本地服务分别为 Fast-RUA 19780 和 SAM3 19790。仅仿真。

本轮文件在 `~/rua-695e21d`。bge、gemma、wemm 子目录只使用 [models.json](models.json) 中的文件。来源分别为 [BAAI](https://modelscope.cn/models/BAAI/bge-small-en-v1.5)、[Google](https://modelscope.cn/models/google/embeddinggemma-2)、[WeChat Vision](https://modelscope.cn/models/WeChat-Vision/WeMM-Embedding-Omni-0.9B)，目录内按文件名平铺，BGE 的 onnx/model.onnx 在本地为 bge/model.onnx。模型从本地读取，WeMM 额外加载随模型发布的 Python 文件。Gemma 已关闭音频，WeMM 使用原生 MRL 256 维输出，两者均为 BF16。BGE 使用 CPU ONNX Runtime 1.23.2 和 CLS 384 维。向量写入 vectors.db 时按模型、维数和观测编号隔离，并做 L2 归一化。

服务端 Python 3.12.3 运行 PyTorch 2.13.0，另用两个独立的依赖目录。gemma-deps 包含 transformers 5.27.1、tokenizers 0.23.3、huggingface-hub 2.8.0、kernels 0.19.3。wemm-deps 包含模型提供的 requirements-inference.txt 指定版本及 decord 0.6.0、cffi 2.1.1、pycparser 3.12、requests 2.34.2、urllib3 2.8.1、charset-normalizer 3.5.3。运行时仅显示 GPU 0 给视觉编码器，GPU 1 上的原 27B 服务与另一项评测共享。

## 重新运行

以下命令在上一级 experiments/memory 执行。已完成的矩阵单元、向量或场景会复用，整条闭环序列在已有第六局时跳过。报告从原始结果重新生成。要采新样本，使用独立的 WSL 输出根目录和实验副本，避免把新旧权重、阈值或种子混在同一次运行。不要将未完成的闭环目录当作空库重跑。所有阶段都不发送真实机器人动作。

```bash
bash run.sh -m pytest -q tests supplement/test_supplement.py
bash run.sh -m supplement.fixtures
R=$HOME/fast-rua-run
for split in 0 1; do
  export RUA_HOLDOUT=$split
  (source "$R/libero-env.sh"
   PYTHONPATH="$R/repo/harness/src" "$R/sim/bin/python" -Bu supplement/render.py)
  bash run.sh -m supplement.crops
  for model in bge gemma wemm; do bash supplement/encode.sh "$model"; done
done
bash supplement/latency.sh
for model in bge gemma wemm; do
  bash run.sh -m supplement.matrix "$model"
  bash run.sh -m supplement.matrix "$model" --strict
  bash run.sh -m supplement.matrix "$model" --oracle
done
bash run.sh -m supplement.analyze
bash run.sh -m supplement.transfer
for model in bge gemma wemm; do bash supplement/replay_transfer.sh "$model"; done
bash run.sh -m supplement.closed
python3 supplement/verify.py
```

`analyze.py` 的旋转部分还需已有的 `~/rua-memory-120/m1/B[1234]?/memory.db`。历史回执只读。新闭环的轨迹、事件、画面、SQLite 和独立回放位于 `~/rua-695e21d/transfer/<模型名>/`。同机服务批处理与缓存状态会改变时延，模型输出也可能改变。

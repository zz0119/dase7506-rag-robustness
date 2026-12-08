# 实验 3 · BM25 排序与 Top-3 筛选

在同一批 200 道正式测试题、证据居中起点和三档干扰下，对直接拼接、BM25 全量排序与 Top-3 筛选进行了 1,800 条评测。实验环境为单卡 NVIDIA Tesla V100S-PCIE-32GB、CUDA 12.4、llama.cpp b12973（提交 59b716523f1ba73be12a9f0f51eb4c072b7fa523）。沿用基线冻结的 Qwen3-4B Q4_K_M 权重、提示词、生成参数和评分实现。

开发阶段共 600 条记录，包含 515 个实测请求。按平均 F1 选择并冻结 k=3。正式阶段耗时约 7.82 分钟，包含 1,680 个实测请求，120 条共享完全相同的请求。4 条达到 128 token 输出上限，保留实际 token 并按零分计入 EM/F1。离线复核通过，见 `results/validation.json`。

| 方法 | EM | F1 | 完整证据保留率 | 平均总 token |
| --- | ---: | ---: | ---: | ---: |
| 直接拼接 | 43.00% | 55.18% | 100.00% | 906.92 |
| BM25 全量排序 | 45.00% | 56.95% | 100.00% | 905.89 |
| Top-3 筛选 | 35.17% | 44.94% | 61.83% | 494.66 |

全量排序的同题 F1 提高 1.77 个百分点，95% 配对区间为 -2.17 至 +5.64 个百分点。Top-3 筛选节省 45.46% 的平均总 token，F1 下降 10.24 个百分点。

## 结果文件

| 路径 | 内容 |
| --- | --- |
| `reports/PAPER_RESULTS_EN.md` | 英文结果段落 |
| `reports/RESULTS_ZH.md`、`reports/references_member4.bib` | 中文结果稿和可导入的参考文献 |
| `reports/condition_summary.csv`、`reports/paired_contrasts.csv` | 分条件结果和同题配对对照 |
| `reports/answer_quality.png`、`reports/qualitative_cases.json` | 对比图和逐题案例 |
| `results/dev/`、`results/test/` | 原始响应、逐题评分、运行清单和开发集 k 选择记录 |
| `methods.py`、`run.py`、`analyze.py` | 排序筛选、推理与离线复核源码 |

## 运行和复核

目标环境为单卡 NVIDIA V100 32 GB、Ubuntu 22.04、CUDA 12.4 开发镜像、Python 3.9 或较新版本。AutoDL 基础镜像可选择 PyTorch 2.5.1 / Python 3.12（Ubuntu 22.04）/ CUDA 12.4。本实验使用 llama.cpp 进行推理，Python 代码使用标准库。

在工作副本的 `experiment_3/` 目录中运行。

```bash
mv results results_archived
bash v100.sh setup
bash v100.sh smoke
bash v100.sh dev
bash v100.sh test
bash v100.sh verify
```

- `setup` 检查 GPU、工具和 CUDA 12.4，使用固定的 llama.cpp b12973 源码编译 V100 的 sm_70 CUDA 版本，再核对模型权重的 SHA-256。
- `smoke` 检查 12 个开发组合。每次真实推理使用本机 127.0.0.1 上的独立服务，终止后关闭。
- `dev` 从 50 道开发题的三档干扰上选择并冻结 k。中断后用相同命令续跑。
- `test` 使用已冻结的 k，覆盖同一批 200 道测试题、三档干扰和三种方法。完全相同的请求共享实测响应。三种方法在同一 V100S 运行中配对比较。
- `verify` 复核处理顺序、输入哈希、实际 token、EM/F1、证据保留和开发集决策，生成结果表格和案例。

如已上传同一 GGUF，可在执行命令前用 `MEMBER4_MODEL=/absolute/path/Qwen3-4B-Q4_K_M.gguf` 指定本机文件。默认缓存放在包目录的 `.v100-assets`，可用 `MEMBER4_ASSET_DIR` 指向其他数据盘目录。安装和下载只取官方固定版本，权重约 2.50 GB。

运行结果写入 `results/` 和 `reports/`。PDF 报告可在 Mac 用 ReportLab 和 STHeiti 字体运行 `python3 -B render_report.py` 后生成。压缩包附有候选输入、离线 gold、统一评分代码和固定配置。来源及许可见 `inputs/source_manifest.json` 和 `licenses/`。

来源：[AutoDL 基础镜像](https://www.autodl.com/docs/base_config/)、[llama.cpp b12973 CUDA 编译](https://github.com/ggml-org/llama.cpp/blob/b12973/docs/build.md)、[固定的 Qwen 模型快照](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b)。

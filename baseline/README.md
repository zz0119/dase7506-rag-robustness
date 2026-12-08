# 无额外干扰基线

使用量化 Qwen3-4B 和两篇完整支持文档建立无额外干扰的基准。后续实验复用冻结的模型、提示词、生成参数和答案评分规则。

## 数据与模型

- 使用项目数据版本 `1.0.0`，种子 `20261203`；已校验其 manifest 中全部数据哈希。开发集 50 题，测试集 200 题。
- `d0` 是两个**完整支持文档**，没有额外非支持文档；文档内部仍有背景句。项目测试集来自 HotpotQA 官方 dev 的再划分，不是官方 test。
- 本地模型：`Qwen/Qwen3-4B-GGUF` 的 `Qwen3-4B-Q4_K_M.gguf`。固定 revision、权重 SHA256 见 `asset_manifest.json`；引擎为 llama.cpp `b12973` Windows CPU。
- CPU 4 线程，8192 token 上下文，最大输出 128 token，关闭 thinking，temperature=0，固定种子。其余参数见 `configs/local_qwen3_4b.json`。
- 最终提示词原文和配置标识见 `configs/frozen.json`。正式测试必须使用冻结配置，不能根据测试答案调提示词、换模型或改评分规则。

## 快速运行

在 `baseline/` 目录打开 PowerShell。使用 Python 3.10+，推荐 Python 3.12（标准库实现，不需要安装 OpenAI、PyTorch 或 Transformers）。`$py` 可设为本机 Python 的路径。

```powershell
$py = 'python'
& $py -m unittest discover -s tests -v
& $py -B scripts/setup_local.py
& $py run.py run --split study_dev --input data/model/study_dev_d0.jsonl --gold data/gold/study_dev.jsonl --out reproduced/dev
& $py run.py run --split study_test --input data/model/study_test_d0.jsonl --gold data/gold/study_test.jsonl --out reproduced/test_d0
```

程序启动隐藏的本机 CPU 推理进程，仅监听 `127.0.0.1:18766`，运行结束自动关闭。**不读取 API 密钥，不调用收费云端接口。** 不要同时启动多个本包的运行任务。

相同命令可断点续跑：已成功的 variant 不再请求，失败记录保留、重跑后采用最后一条；同一结果目录不能混用数据、配置或方法。完整请求和原始响应缓存在 `cache/`，正式记录保存在 `results/`。

如不包含权重/运行引擎，先执行 `scripts/setup_local.py` 从官方固定版本下载并验证哈希。权重约 2.50 GB，CPU 引擎压缩包约 26 MB。

## 结果文件

- `predictions.jsonl`：逐题真实推理日志，不附带金标准答案；支持断点续跑。
- `inputs.jsonl`：实际运行的候选资料及顺序。
- `scored_predictions.jsonl` / `predictions.csv`：离线连接 gold 后的回答、标准答案、EM/F1、token、证据保留和题型。
- `summary.json`：全分母 EM/F1、成功/失败数、实际 token、平均请求耗时与 bridge/comparison 分组。
- `run_manifest.json` / `server_command.json`：固定配置、输入哈希、命令与引擎记录。
- `configs/frozen.json`：测试开始前的配置冻结凭证、开发结果哈希与运行引擎哈希。

## 评分与边界

EM/F1 对齐 HotpotQA 官方 answer 评分：小写、移除 ASCII 标点、移除 a/an/the、折叠空格；F1 使用词元多重集合重叠。**不使用数据构造阶段的 NFKC 或 noise_filter_answers，不增加答案别名，不人工修正模型答案。** 只去掉响应外侧空白，保留内部措辞供严格评分。

缺失或失败回答在全分母指标中记 0；同时报告失败数。token 是推理引擎返回的实际 tokenizer 计数，不能当成云端账单。默认请求耗时包含本次推理，模型启动与预检耗时另计；缓存复用保留原请求耗时，不代表本次重放速度。部分失败请求可能已产生计算开销，成功请求 token 合计不代表所有失败成本。

仅测量两个 gold 文档已召回时的问答能力，不构成完整检索系统，不报告 HotpotQA 官方 joint/supporting-fact 排行榜成绩。量化、小模型、单次贪心输出及公开数据污染均限制泛化；temperature=0 也不保证跨硬件位级一致。

## 来源与许可

HotpotQA 数据与派生记录保持 CC BY-SA 4.0，作者、固定来源与修改说明见 [数据来源与许可](../data_preparation/docs/SOURCES_AND_LICENSE.md)。Qwen 权重为 Apache-2.0，llama.cpp 为 MIT；随包保留官方许可。最初的数据交接包中 README 校验值存在差异，数据清单中的文件哈希均一致。原始核对记录见 `reports/data_verification.json`。

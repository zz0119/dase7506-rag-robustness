# 实验 1 和 2 · 干扰数量与证据位置

本包研究同一问题在两篇正确支持文档已经给定时，加入非支持文档和移动证据位置会怎样影响 Qwen3-4B 的短答案。中文结果见 `reports/RESULTS_ZH.md`，英文结果见 `reports/PAPER_RESULTS_EN.md`。

## 实验怎样配对

实验沿用统一的 HotpotQA 项目测试集。200 道英文题各有两篇完整支持文档，四档干扰分别取同一题有序干扰序列的前 0、2、4、6 篇。模型提示中只有固定指令、问题、中性段落 ID、标题和正文。

| 研究问题 | 控制条件 | 实际比较 |
|---|---|---|
| 增加干扰有什么影响 | 支持文档始终置首 | 每题比较 0、2、4、6 篇干扰 |
| 证据放在什么位置有什么影响 | 固定同题、同档、相同候选与内部顺序 | 两篇证据连在一起，移到开头、正中、末尾 |

无干扰时三种位置顺序相同，只计算一次。其余三档各有三种位置，每题共 10 个条件，置首结果由两项分析共享。每个条件的 EM 和 F1 均以同样的 200 道题为分母。位置指文档序列中的位置，各文档的 token 长度可不同。

## 模型、配对与评分

- 保留 Qwen3-4B Q4_K_M 的同一份 GGUF、llama.cpp b12973、提示词、禁用 thinking、生成参数和评分代码。生成使用温度 0、固定种子和最多 128 个输出 token。
- 为压缩时间，使用 Windows Vulkan GPU 并行处理 4 个请求，每个请求的上下文上限为 4096 token。程序在生成前用引擎核对完整模板的 token 数并预留最大输出空间。完整启动命令和校验值在 `configs/server_identity.json`。
- 新后端对 d0 重新作答。数量和位置效应统一在本次 GPU 运行内配对，另在 `reports/historical_control.csv` 比较独立的 CPU 基线。合并记录时保留 `config_id`、`question_id` 和 `variant_id`。
- 标准答案只参与离线评分。逐题 EM 使用基线的 HotpotQA 规范化规则，F1 是归一化答案词元多重集合的重叠 F1。所有条件使用单一原标准答案。
- 触及 128 token 输出上限、以 `length` 结束的回答保留原始响应，标记 `error=output_limit`，EM/F1 计零并计入每组的 200 题分母。各条件的失败数在汇总表中列出。续跑将这些记录视为已经处理。
- 数据来自 HotpotQA 官方验证集的筛选子集，全为 hard 且排除 yes/no 题。结果适用于支持文档已给定的情境，检索召回率、其他模型和更长上下文需要额外实验。
- 定性复核发现题号 `5a7280105542994cef4bc2e4` 的问题写 Jumpship，支持文档将 Limbo 的开发者列为 Playdead。各条件按原题与原金标准评分，该来源问题已在案例中注明。

## 文件索引

| 路径 | 内容 |
|---|---|
| `reports/RESULTS_ZH.md`、`reports/PAPER_RESULTS_EN.md` | 中文分析和英文结果段落 |
| `reports/condition_summary.csv`、`reports/paired_contrasts.csv` | 各条件表现、成本、同题差值及配对区间 |
| `reports/qualitative_cases.json`、`reports/answer_quality.png` | 具体回答变化、支持句与可用于汇报的图 |
| `inputs/study_test.jsonl` | 实际 2,000 条测试输入与段落顺序 |
| `results/raw_test.jsonl`、`results/study_test.jsonl` | 引擎原始响应和离线评分后的逐条记录 |
| `results/run_manifest.json`、`results/validation.json` | 设置、运行时间、覆盖和独立复核记录 |
| `inputs/member2_test_d0.jsonl`、`inputs/member2_frozen.json` | CPU 逐题基线和冻结配置 |
| `inputs/source_verification.json`、`licenses/` | 源数据校验、来源、许可 |

`elapsed_seconds` 是单条请求从发出到取得回答的用时，包含批量服务的调度时间。请求有重叠，不能把各请求用时相加作为总墙钟时间。整批实测时间见运行清单的 `invocations[].wall_seconds`。每条的输入、输出 token 为引擎返回值。

客户端通过 `http.client` 直连本机服务，省去了逐请求创建 HTTPS 客户端时的 Windows 证书库初始化。正式计时使用修复后的完整运行。归档运行的 UTC 起止时间见 `results/run_manifest.json`。

初次正式运行在重复输出上限错误后中断，随后保留 464 条已保存预测继续运行。失败评分沿用基线的全分母计零规则。中断前未保存原始响应的失败尝试记在 `results/raw_test.errors.jsonl`，这些额外尝试的 token 用量无法从最终逐题记录汇总。表中 token 总量对应每个变体最终保存的响应，是全部计算量的下界。运行清单保留中断区间的用时下界与续跑的实测墙钟时间。

## 复核现成结果

在 `experiments_1_2/` 目录运行。逐条复核只需要 Python 3.10 或更新版本。重画图表需 NumPy 和 Matplotlib。

```powershell
python -B scripts/verify_results.py
python -B scripts/analysis_results.py
```

重排中文 PDF 可运行 `python -B scripts/render_report.py`。该步骤使用 ReportLab 和支持中文的字体，脚本默认查找 Windows 等线字体。

从项目根目录运行 `python -B reproduce.py` 可以重新构造实验输入并核对保存的结果。

## 从头运行模型

在一个新的解压副本中，将原 `results` 目录重命名为 `results_original` 以保留记录。默认模型资源目录为仓库根目录的 `.local/`。首次下载需约 2.5 GB 权重和 39 MB 引擎，已有且哈希正确的本地文件可复用。推理在本机 GPU 上运行。

在第一个 PowerShell 窗口运行服务。实验完成后在此窗口按 Ctrl+C 即可释放显存。

```powershell
python -B scripts/model_server.py setup
python -B scripts/model_server.py serve
```

在第二个窗口执行开发集试运行、正式实验和复核。本轮复用已冻结的提示词，开发联调按题号及输入长度预先选取 20 个变体，涉及 3 道题并覆盖每种条件。正式实验使用完整 200 题，按变体 ID 的确定性哈希打乱执行顺序。

```powershell
python -B scripts/run_experiment.py dev
python -B scripts/run_experiment.py test
python -B scripts/verify_results.py
python -B scripts/analysis_results.py
```

中断时保留 `results` 后再次执行相同阶段即可续跑。每条返回的正常或输出上限响应都立即落盘，输入或配置改变时程序会中止，避免混合不同运行。不同硬件和并行批次的数值差异可能改变个别贪心输出。

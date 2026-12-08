# 成员1：数据整理与实验交接包

**已完成：真实公开数据、项目开发/测试划分、完整支持证据、0/2/4/6段递增干扰、构造与质检脚本。**

数据版本 `1.0.0`；日期 2026-12-03；固定种子 `20261203`。本包没有运行大模型问答；模型调用、EM/F1、token成本由成员2/3/4实际测量。

# 各成员接口：

各成员可按以下入口接手，无需重新下载源数据。

| 接收人 | 数据入口与操作 | 已提供的辅助材料 |
|---|---|---|
| 成员2 | 开发用 `data/model/study_dev_d0.jsonl`；冻结配置后评测 `study_test_d0.jsonl`；评分按 question_id 连接 `data/gold/study_test.jsonl` | `scripts/example_reader.py`、字段字典、日志schema |
| 成员3 | 数量实验用四档 `study_test_d*.jsonl`；位置实验用 `scripts/export.py` 导出；0段复用成员2基线 | 2,000条测试位置索引；相同候选、只移动证据块 |
| 成员4 | 先在开发集选参数；建议固定 `middle` 初始位置；拼接/全量排序/top-k三种方法从同一记录开始 | 中性段落ID、gold证据映射、完整证据保留率定义 |
| 成员5 | 整合 `docs/PAPER_METHODS.md` / `.tex` 及统计；效果结论等成员2/3/4实测后补入 | 方法正文、局限性、BibTeX、来源与许可 |

**给推理程序或排序器的只有 `question` 和 `paragraphs` 中的中性ID、标题、正文。** 不把 gold、provenance、原始快照或整包内容送入模型。管理字段 variant_id、noise_count、position 只写日志。段落正文自然包含答案不属于字段泄漏。

## 数据与筛选结果

使用 HotpotQA distractor validation 的 Hugging Face 分发版本，固定提交 `1908d6afbbead072334abe2965f91bd2709910ab`。CMU原地址本次连接失败，故使用镜像；文件SHA-256与固定提交的LFS指针一致。官方主页、论文、镜像和许可均记录在 `docs/SOURCES_AND_LICENSE.md`。

从7,405道原题中排除：yes/no或空答案460题；答案未在支持资料中显式出现39题；支持句索引无效1题；过滤后不足六段干扰664题，另按审查记录排除4道存在源标注或间接支持问题的题，剩6,237题。按固定哈希顺序先选50道项目开发题，再选200道项目测试题；因开发/测试候选文档重叠跳过1题。每题处理状态可查 `reports/source_screening.jsonl`。

| 指标 | study_dev | study_test |
|---|---:|---:|
| 题目数 | 50 | 200 |
| bridge / comparison | 39 / 11 | 181 / 19 |
| 原始难度 hard | 50 | 200 |
| 支持段落 + 干扰段落 | 100 + 300 | 400 + 1,200 |
| 四档可直接读取的模型记录 | 200 | 800 |
| 含位置变化的条件索引 | 500 | 2,000 |

两组均由官方 validation 派生，**不是 HotpotQA 官方test**。保留英文原问题、英文原文与原答案，不引入翻译。开发集用于调提示词和选择k，测试集仅用于冻结后的评估。本次不包含yes/no题；结论只能覆盖本筛选子集，不能直接与完整HotpotQA排行榜比较。

## 构造规则

1. 根据官方 `supporting_facts` 找到两个支持文档，保留完整标题与全部原句，句级标签另存。两个文档按原 `context` 顺序排列，不宣称每一句均为逻辑必要证据。
2. **0段 = 不加入额外非支持文档。** 完整支持文档内部仍有背景句；这是段落级 gold-only 基线，不能写成“只含支持句”。保留完整文档是为了避免截断指代和上下文。
3. 干扰仅从本题原有非支持文档中选择。排除空文、题内重复正文，以及标题+正文显式包含标准答案的候选；不足六段则排除整题，不跨题补充、不生成假事实。
4. 归一化为NFKC、小写、去ASCII标点、去英语冠词a/an/the、折叠空白，再匹配完整连续词元序列。另取两个支持标题去括号消歧；若标题是完整答案中的连续词元片段且归一化后不少于3字符，也作为过滤别名。这些别名只用于离线构造，不增加评分可接受答案。
5. 干扰顺序以 seed、question_id、标题计算SHA-256确定，取前六段。四档分别取同一序列前0/2/4/6段，问题、答案及证据完全不变。
6. 数量实验将证据置首；位置实验只移动连续证据块。begin为E1,E2,D1…Dn；middle在前n/2段干扰后放证据块；end放在最后。证据内部和干扰相对顺序保持一致。0段只提供一个标准顺序。
7. 模型段落ID为每题中性的p01…p08，由独立哈希排序分配；不使用A/B/D、gold、support等类别标签。跨条件ID稳定，跨题连接须用(question_id, paragraph_id)。

标准答案与标签可以用于离线构造和评分，禁止用于成员4的实际排序/筛选。原始非支持标签、完整答案及标题别名过滤仍不能证明不存在其他别名或隐含支持；抽检范围和修复记录见独立审查报告。

## 目录与字段

```text
data/model/                 四档证据置首的推理输入（8个JSONL文件）
data/catalog/               每题完整8段候选库，无答案/证据角色字段
data/gold/                  原答案、两个证据ID、支持句、构造过滤别名
data/variants/              数量/位置条件的段落顺序索引
data/splits/                固定题号清单
data/provenance.jsonl       逐段来源、原句、角色（仅审计）
data/selected_source_records.json  250题原始来源记录（仅审计）
raw/                        7405题规范化压缩快照，离线可重建
scripts/                    构造、校验、导出、读取示例、包哈希检查
reports/                    统计、源题筛选记录、独立抽检、复现验证
config/                     四道审查排除题及具体理由
docs/                       字段字典、方法稿、引用与许可
manifest.json               源版本、种子、数据文件哈希
quality_report.json         程序性质检结果
SHA256SUMS.json              整包文件校验清单
```

完整字段与连接方式见 `docs/DATA_DICTIONARY.md`。成员2的评分程序可按gold中单一原答案计算EM/F1；数据构造归一化并非最终评分工具，统一评分工具由成员2固定。

## 运行与复现

在解压后的 `member1_handoff` 目录打开终端。Python 3.10+；构建、校验、导出、读取示例只用标准库，无需API key或额外安装。

```powershell
python scripts/verify_package.py
python scripts/validate_dataset.py
python scripts/example_reader.py --out example_prompt.txt
python scripts/export.py --split study_test --noise 4 --position middle --out exported/study_test_d4_middle.jsonl
```

导出位置条件不读gold，不重新采样干扰。成员4三种方法应读取同一导出文件作为起点，筛选后完整证据保留率按每题两个gold证据ID是否都在最终保留集合计算。实际段落ID顺序、处理耗时、输入/输出token与状态均应保存，推荐日志字段见 `docs/run_record.schema.json`。

离线重建到另一个目录，避免覆盖已经用于正式测试的数据：

```powershell
python scripts/build_dataset.py --out rebuilt
```

默认固定源快照与种子。仅在需要重新获取镜像源时执行以下命令；下载文件和规范化内容都强制校验哈希，不接受未经核实的新源：

```powershell
python -m pip install -r requirements-optional.txt
python scripts/download_source.py --out downloaded_source.json.gz
```

## 验收与边界

已逐题回溯250题的源文档和全部支持句；程序校验1,000条四档输入、2,500条位置索引、2,000条来源记录。题号、归一化问题、全部候选文档标题和归一化正文哈希均在开发/测试间不重叠。18项检查通过；重复构建的数据文件与manifest逐字节一致，见 `reports/reproducibility.json`。

独立内容抽检与首次发现的全名/短名泄漏修复详见 `reports/independent_review.json`。这是代理辅助的有限抽检，未对250题逐一作人工语义认证。精确标题/文本隔离不等于实体、主题或近重复语义隔离；公开数据还可能存在预训练污染。支持文档已保证在初始候选中，结论主要针对证据已召回时的生成鲁棒性。

本包不包含伪造的模型回答、EM/F1或token统计。后续成员需冻结模型、提示词、参数和k，实际调用并按日志评分。模板中的空值不是实验结果。

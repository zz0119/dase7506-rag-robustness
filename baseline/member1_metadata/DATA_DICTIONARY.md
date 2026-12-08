# 数据接口与字段字典

本字典对应 `scripts/build_dataset.py`、`scripts/export.py` 和 `scripts/example_reader.py` 的实际接口。文本编码为 UTF-8；`.jsonl` 为每行一个 JSON 对象，`.json` 为单个 JSON 文档。成员2、3、4应以同一包内的 `manifest.json` 冻结版本、种子与文件哈希。

## 1. 标识符与作用域

| 名称 | JSON 字段 | 含义与作用域 |
| --- | --- | --- |
| qid | `question_id` | 沿用 HotpotQA `_id` 的字符串；在本包所有划分与条件中唯一标识同一道题。模型数据、gold、变体和来源记录均用它连接。 |
| pid | `paragraph_id` | 如 `p01`；只在一个 qid 内唯一。完整键是 `(question_id, paragraph_id)`，不能仅用 pid 跨题去重、连接或计数。 |
| 变体编号 | `variant_id` | 格式为 `{qid}__d{noise_count}__{position}`；在本包中唯一标识一个题目与输入排列，供日志复用和查找。 |

pid 根据标题的带种子哈希顺序分配。编号不编码 support/noise 身份，也不等于原始 context 索引。相同 qid 的所有条件沿用相同 pid；跨题的同名 pid 没有内容相同的含义。

## 2. 推荐接入：`data/model/{split}_d{n}.jsonl`

`split` 为 `study_dev` 或 `study_test`；`n` 为0、2、4、6。已保存文件均为 `begin` 顺序；每行的 `paragraphs` 数组就是当前条件的候选集和初始输入顺序。

| 字段 | 类型 | 用途 |
| --- | --- | --- |
| `variant_id` | string | 实验日志键；不写入提示词。 |
| `question_id` | string | 日志、离线评分连接键；不写入提示词。 |
| `question` | string | 原始英文问题；模型和排序器可读取。 |
| `noise_count` | integer | 实验条件，取0/2/4/6；仅用于实验控制与日志。 |
| `position` | string | `begin`、`middle` 或 `end`；仅用于实验控制与日志。 |
| `paragraphs` | array[object] | 按实际顺序排列的候选段落；对象仅含以下三个字段。 |
| `paragraphs[].paragraph_id` | string | 中性段落编号；可用于段落展示、排序映射和记录最终顺序。 |
| `paragraphs[].title` | string | 原 context 标题；模型与排序器可读取。 |
| `paragraphs[].text` | string | 原完整段落句子去除首尾空白后以空格拼接；模型与排序器可读取。 |

**模型输入白名单**：固定任务指令、`question`，以及当前 `paragraphs` 中的 `paragraph_id`、`title`、`text`。`scripts/example_reader.py::render_prompt` 展示这一接口，只生成英文提示词，不调用模型。问题与来源均为英文；该示例提示词仍应由成员2在开发集确认并冻结。

**排序/筛选白名单**：只能用当前行的 `question`、`paragraphs[].title` 和 `paragraphs[].text` 计算相关性，用中性 pid 关联结果。条件元数据及 `variant_id` 不参与打分。不能加载 gold、provenance 或原始标注来选段；不能把整个八段 catalog 当作 d2/d4 的候选集。

## 3. Catalog：`data/catalog/{split}.jsonl`

每题一行，仅含 `question_id`、`question`、`paragraphs`。段落对象与模型接口一致，但 `paragraphs` 包含该题全部八个入选段落，按中性 pid 分配顺序存储。此数组顺序不是某个实验条件的输入顺序。

Catalog 用于按 pid 查原文。需要某一数量、位置条件时，以 variants 中的 `paragraph_ids` 顺序选取它；推荐直接运行 `scripts/export.py`，避免漏选或额外加入段落。

## 4. 变体：`data/variants/{split}.jsonl`

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `variant_id` | string | 唯一变体键。 |
| `question_id` | string | 连接 catalog 的 qid。 |
| `noise_count` | integer | 当前加入的干扰段数。 |
| `position` | string | 完整证据块在候选序列中的初始位置。 |
| `paragraph_ids` | array[string] | 实际输入顺序；长度为 `2 + noise_count`。 |

同一道题的两个证据段落内部顺序固定为原始 context 顺序。六段干扰顺序冻结，n段条件使用前n段；移动证据块时不改变干扰相对顺序：

- `begin`：证据块＋全部当前干扰。
- `middle`：前 `n/2` 段干扰＋证据块＋剩余干扰。
- `end`：全部当前干扰＋证据块。

n=0仅保存 `begin`，其余位置等价，不重复生成。预计算变体是构造产物，不能作为排序器识别正确证据的依据。成员3可直接导出位置变体；成员4应从选定变体的相同候选和相同初始顺序比较方法。

在包根目录导出示例：

```powershell
python scripts/export.py --split study_test --noise 4 --position middle --out work/test_d4_middle.jsonl
```

导出器只读取 catalog 和 variants，不读取 gold；输出字段与模型接口完全相同。

## 5. 评分与证据标注：`data/gold/{split}.jsonl`

**本节全部为离线构造、评分或诊断资料，不得进入模型提示词或相关性排序/筛选输入。**

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `question_id` | string | 连接预测日志的 qid。 |
| `answer` | string | HotpotQA 原始标准答案；答案 EM/F1 的参考值。 |
| `type` | string | 原始题型，如 `bridge`、`comparison`；用于离线分组统计。 |
| `level` | string | 原始难度字段；用于离线统计。 |
| `noise_filter_answers` | array[string] | 仅用于构造阶段的干扰过滤，包括原答案和启发式发现的有限证据标题别名；不是评分可接受答案列表，不能取代或扩充 `answer`。 |
| `evidence_paragraph_ids` | array[string] | 两个完整证据段落的 pid，顺序与证据块一致。 |
| `noise_paragraph_ids` | array[string] | 六个干扰段落的冻结顺序。 |
| `supporting_facts` | array[object] | 全部原始 supporting facts，逐条保留。 |
| `supporting_facts[].paragraph_id` | string | 该事实所在段落在当前 qid 下的 pid。 |
| `supporting_facts[].title` | string | 原始段落标题。 |
| `supporting_facts[].sentence_index` | integer | **从0开始**的原始段落句子索引，不是拼接后字符偏移，也不是 token 索引。 |
| `supporting_facts[].text` | string | 原始句子字符串；保留原有句子空白。 |

完整必要证据保留率按题计算：只有当 `set(evidence_paragraph_ids)` 是最终保留 pid 集的子集，才记该题完整保留。判断须使用该题 qid 下的 pid。若方法修改段落文本而非整段保留，单靠 pid 不能证明证据句仍存在，需另行核对文本。

`noise_filter_answers` 的产生规则在 `common.py`：标准答案始终加入；将证据标题去掉括号消歧部分，若归一化长度至少3、且作为完整词序列包含在标准答案中，则去重后加入。它没有覆盖所有别名或语义改写。显式字符串检查通过不等于语义上绝不含答案。

## 6. 段落来源：`data/provenance.jsonl`

每个 `(question_id, paragraph_id)` 一行。该文件含 role，供审计和离线分析，不能输入模型或排序器。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `question_id` | string | 当前题目的 qid。 |
| `split` | string | `study_dev` 或 `study_test`。 |
| `paragraph_id` | string | qid 内唯一的 pid。 |
| `source_record_id` | string | 来源 HotpotQA `_id`；本包采用同题干扰，因此与 qid 相同。 |
| `source_title` | string | 来源段落标题。 |
| `source_context_index` | integer | 从0开始的原始 `context` 数组位置。 |
| `source_sentence_indices` | array[integer] | 完整段落的原始句子索引，从0至句子数减1。 |
| `source_sentences` | array[string] | 原始句子列表，便于核对索引与原文。 |
| `role` | string | `support` 或 `noise`；离线标签。 |
| `text_sha256` | string | 拼接后段落 `text` 的 UTF-8 字节 SHA256。 |
| `source_dataset` | string | 固定为 `HotpotQA/distractor/validation`；这里的 validation 对应官方 dev。 |

## 7. 划分、原始快照与元数据

- `data/splits/{split}_ids.json`：该划分 qid 的 JSON 数组；冻结题目成员及其顺序。
- `data/selected_source_records.json`：入选题目的原始语义结构，含 `_id`、问题、答案、题型、难度、`supporting_facts` 和 `context`。用于来源核对，不能作为模型输入。
- `raw/hotpot_dev_distractor.canonical.json.gz`：完整来源快照；字段结构同上。它是 HF Parquet 的规范化转换，不是从 CMU 取得的原 JSON 字节文件。
- `manifest.json`：`dataset_version`、`seed`、来源 URL/revision/哈希、许可、构造策略、划分信息以及 `data_sha256` 文件哈希表；以此核对所有成员是否使用同一冻结版本。
- `reports/dataset_statistics.json`：实际筛选、划分及段落长度统计。`mean_paragraph_words` 等按空白分词计数，不能用作模型 token 数。
- `quality_report.json`：结构、来源一致性、嵌套关系、位置排列及隔离检查结果；不包含模型效果结论。

脚本中的归一化步骤为 NFKC、转小写、移除 ASCII 标点、去掉英文冠词 a/an/the、合并空白。数据构造的确定性排序使用 SHA256，种子为 `20261203`；此种子不控制后续模型生成随机性。

## 8. 后续成员保存的结果接口

下列是建议日志字段，不是本包已运行的模型结果：`question_id`、`variant_id`、`noise_count`、`position`、`method`、最终 `paragraph_ids`、回答、EM/F1、实际输入/输出 token、状态、模型及提示词配置标识。成员2统一实现后，成员3、4复用；评分时才按 qid 连接 gold。不得将词数或段落数换算为实际 token 使用量。

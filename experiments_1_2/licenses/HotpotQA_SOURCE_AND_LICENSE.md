# 数据来源、版本与许可

本文件记录成员1交接包的数据来源链。核实及获取日期为2026年12月3日；具体构造配置和生成文件哈希以包内 `manifest.json` 为准。

## 1. 原始研究数据

数据为 HotpotQA 的 distractor development 集。HotpotQA 作者为 Zhilin Yang、Peng Qi、Saizheng Zhang、Yoshua Bengio、William W. Cohen、Ruslan Salakhutdinov 和 Christopher D. Manning。

- [HotpotQA 作者项目主页](https://hotpotqa.github.io/)
- [作者原论文：HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering](https://aclanthology.org/D18-1259/)
- [作者代码仓库及数据下载说明](https://github.com/hotpotqa/hotpot)
- [作者主页链接的 distractor dev JSON](http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json)

原论文第3节和 Table 1 说明：官方 dev 有7,405题；原 distractor 条件把两个 gold 段落与通过问题查询、bigram TF-IDF 检索得到的八个 Wikipedia 干扰段落混合。官方公开 fullwiki test 没有答案和 supporting facts，因此本项目使用有标注的 dev 来源。

## 2. 本包实际取得的分发文件

由于本次获取时 CMU 下载端点未能成功返回数据，本包使用 Hugging Face 上 `hotpotqa/hotpot_qa` 仓库提供的 Parquet 分发版本。该仓库的命名不能作为“作者官方镜像”的认证；本包保留实际分发地址、固定提交及文件哈希。

| 项目 | 固定值 |
| --- | --- |
| HF 仓库 | `hotpotqa/hotpot_qa` |
| 配置及来源划分 | `distractor` / `validation`，对应 HotpotQA dev |
| revision | `1908d6afbbead072334abe2965f91bd2709910ab` |
| 文件 | `distractor/validation-00000-of-00001.parquet` |
| 文件字节数 | `27452575` |
| Parquet SHA256 | `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6` |

- [HF 数据卡及字段元数据](https://huggingface.co/datasets/hotpotqa/hotpot_qa/blob/1908d6afbbead072334abe2965f91bd2709910ab/README.md)
- [Parquet 转换提交与 LFS 文件指针](https://huggingface.co/datasets/hotpotqa/hotpot_qa/commit/1908d6afbbead072334abe2965f91bd2709910ab)
- [固定版本下载地址](https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet)

该提交记录 Parquet 转换；其原加载器代码读取 CMU 的 HotpotQA JSON，将 `_id` 映射为 `id`，并把 context、supporting facts 转换为结构化字段。本包没有取得 CMU JSON 进行逐字节对比，因此只对固定 HF 文件和本地规范化快照的校验值作保证。

## 3. 本包的派生修改

`scripts/download_source.py` 将已验证的 Parquet 转为原始语义结构的 JSON 快照：`id` 恢复为 `_id`，context 恢复为 `[title, sentences]`，supporting facts 恢复为 `[title, sentence_index]`。快照使用 UTF-8、排序键、紧凑 JSON 和末尾换行，再用 gzip 保存。

- 快照路径：`raw/hotpot_dev_distractor.canonical.json.gz`
- 解压后规范化 JSON 的 SHA256：`674e6c8b4e8c7e020ddd59b9b9b801966c663ae170d4e177a214b8c8c6439e7e`
- 压缩文件及所有派生数据的 SHA256：见 `manifest.json`。

`scripts/build_dataset.py` 进一步执行以下研究设计：

1. 排除布尔/空答案、无效证据引用，以及不满足当前显式答案和干扰候选规则的题目；具体规则以脚本为准。
2. 保留两个被 supporting facts 标注引用的完整段落及标题，保留全部标注句；按原 context 顺序组成证据块。段落句子仅做首尾空白清理及空格拼接，没有改写事实。
3. 从同题非证据段落中过滤空段、重复文本、显式标准答案及有限标题别名重合，选择六段。这里的别名只是构造用启发式规则，不是新增加的评分答案。
4. 以种子 `20261203` 参与 SHA256 排序，生成固定样本、固定干扰顺序和中性段落编号；按同一干扰序列前缀生成0、2、4、6段条件及位置变体。
5. 生成项目开发/测试划分，并检查跨划分的题号、归一化问题、入选候选标题和文本隔离；模型记录、评分标注、来源记录分别保存。

本包的 `study_dev` 和 `study_test` 都来自官方 dev，是本项目重新划分的子集，不是 HotpotQA 官方 test。完整段落策略下，“0段干扰”指没有额外非证据段落，两个证据段落内部仍可能有未标注句。结果应表述为受控候选资料实验，不能等同于真实检索系统或官方排行榜评测。

## 4. 许可与署名

[作者主页](https://hotpotqa.github.io/) 声明 HotpotQA 数据采用 [Creative Commons Attribution-ShareAlike 4.0 International（CC BY-SA 4.0）](https://creativecommons.org/licenses/by-sa/4.0/)。本包保留的原数据与派生数据沿用该许可；继续分发时保留作者、论文、来源、许可链接和本文件的修改说明，并按该许可共享派生数据。完整条款见 [CC BY-SA 4.0 法律文本](https://creativecommons.org/licenses/by-sa/4.0/legalcode)。

建议在报告的数据部分写明：

> 数据基于 Yang et al. (2018) 的 HotpotQA。我们使用上述固定 HF Parquet 分发版本，从官方 distractor dev 构造项目子集，保留两个完整证据段落，重新划分并生成递增干扰与证据位置条件。原数据及派生数据采用 CC BY-SA 4.0。

正式论文使用同目录 `references.bib` 中的 `yang-etal-2018-hotpotqa` 条目。作者原仓库的基线代码采用 Apache 2.0；这与数据的 CC BY-SA 4.0 是不同许可，不能把原仓库代码许可写成数据许可。

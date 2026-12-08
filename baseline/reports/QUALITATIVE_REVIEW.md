# 基线案例核查（正式测试完成后）

以下检查使用已完成的 d0 输入、真实回答与原答案，不修改题目、标准答案、提示词或正式分数。案例是定性说明，不代表全部错误的分类占比。

## 1. 别名与严格文本指标

- question_id：`5a77a9df55429967ab10521c`
- 问题：出生于 1898 年 11 月、写作《Surprised by Joy》的英国小说家是谁？
- 模型回答：`C. S. Lewis`；原标准答案：`Clive Staples Lewis`。
- 实际 EM=0，F1=1/3。第一段标题为 C. S. Lewis，正文给出全名和生日；第二段把该书与 C. S. Lewis 关联。
- 这说明语义上指向同一实体的别名仍可能被严格单答案指标惩罚。只用于解释评分局限，不事后扩充答案别名或人工改分。

## 2. 答案对象层级错误

- question_id：`5a7d32af55429907fabef0ca`
- 问题问 Parental Advisory 标签对应的组织。
- 模型回答：`Parental Advisory`；原标准答案：`Recording Industry Association of America`。
- 实际 EM=0，F1=0。一个文档描述专辑与标签，另一文档明确描述该标签由 RIAA 引入。
- 模型给出了标签名称而不是组织名称；该例在候选支持文档已经存在时仍发生回答对象选择错误，不能解释为检索未召回。

## 3. 原题措辞也可能存在缺陷

- question_id：`5a7280105542994cef4bc2e4`
- 问题将“Jumpship 开发”与“2010 年 7 月发行的解谜平台游戏”连接；原答案为 `Limbo`，模型回答 `Inside`，EM/F1 均为0。
- 本题第一份资料明确说明 Limbo 的开发者是 Playdead、发行于2010年7月。第二份资料说明 Jumpship 的创始人此前创办过 Playdead 并参与 Limbo 和 Inside。
- 因此，问题把工作室与创始人的过往经历混在一起，不能从当前资料支持“Jumpship 开发 Limbo”的字面前提。模型输出 Inside 也没有满足资料给出的日期约束。
- 这一案例提示：忠实保留公开来源和完整 supporting documents，并不等于每道问题措辞都经过语义认证。保持原题、原答案和全200题分母不变，在局限性中说明源题质量；不据此事后删题、重抽样或调提示词。

详见 `results/test_d0/scored_predictions.jsonl`、`data/model/study_test_d0.jsonl`。后续成员可做独立人工抽检，并清楚区分原始主指标与另外定义的人工审查结果。

# 接入示例

`example_prompt.txt` 是开发集第一题的实际d4输入渲染示例，没有调用模型。示例提示词供成员2起步，正式提示词及参数由成员2在开发集冻结。

```python
import json
from pathlib import Path

inputs = [json.loads(x) for x in Path("data/model/study_test_d0.jsonl").read_text(encoding="utf-8").splitlines()]
# 传给模型/排序器：只选问题和可见段落。
for row in inputs:
    visible = {"question": row["question"], "paragraphs": row["paragraphs"]}
    # 调用模型由成员2实现；不要把gold加载到这个函数里。

# 评分/证据保留检查在单独流程中执行。
gold = {r["question_id"]: r for r in map(json.loads, Path("data/gold/study_test.jsonl").read_text(encoding="utf-8").splitlines())}
def complete_support_retained(question_id, final_ids):
    return set(gold[question_id]["evidence_paragraph_ids"]).issubset(final_ids)
```

评分仅使用gold.answer。noise_filter_answers是构造过滤信息，不是额外评分答案。基线和其他实验统一复用成员2的评分函数。日志schema中的null用于待运行或失败记录，不可当作0分或0token。

"""Write the paper paragraph and short group message from audited Experiment 3 results."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"


def load_csv(name):
    with (REPORTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def value(row, key):
    return float(row[key])


def percent(row, key):
    return f"{value(row, key):.2f}%"


def pair(row):
    return f"{percent(row, 'em_pct')}／{percent(row, 'f1_pct')}"


def main():
    validation = json.loads((ROOT / "results/validation.json").read_text())
    if validation["status"] != "PASS" or validation["test_n"] != 1800:
        raise ValueError("Verified full test results are required")
    k = validation["frozen_k"]
    records = load_csv("condition_summary.csv")
    aggregate = {row["method"]: row for row in records if row["noise"] == "all"}
    direct, rank, top = (aggregate[key] for key in ("concat", "rank_all", "top_k"))
    saving = 100 * (1 - value(top, "mean_total_tokens") / value(direct, "mean_total_tokens"))
    derived = {row["method"]: row for row in load_csv("paired_contrasts.csv") if row["noise"] == "all"}
    paired_rank = derived["rank_all"]
    paired_top = derived["top_k"]
    rank_inputs = value(rank, "mean_input_tokens")
    changes = [
        f"| {row['noise']} | {row['method']} | {row['n']} | "
        f"{percent(row, 'em_pct')} | {percent(row, 'f1_pct')} | {percent(row, 'complete_support_pct')} | "
        f"{value(row, 'mean_input_tokens'):.2f} | {value(row, 'mean_output_tokens'):.2f} | "
        f"{value(row, 'mean_total_tokens'):.2f} | {row['errors']} |"
        for row in records if row["noise"] != "all"
    ]
    paper = f"""# Experiment 3 — Passage reranking and filtering

## Methods

Experiment 3 used the same 200 HotpotQA study questions at each of three noise levels (2, 4, and 6 extra documents). The initial candidate order placed the two complete supporting documents together in the middle. Direct concatenation preserved that order. Full reranking reordered all candidates by BM25, and top-{k} retained only the highest-ranked documents. Retrieval features were limited to the question, passage title, and passage text. BM25 statistics were computed within each candidate list (k1=1.2, b=0.75), using stable initial order for ties. We selected k by mean answer F1 on 150 variants from the 50 development questions before evaluating the 600 test variants. Mean total tokens and then the smaller k served as tie breakers.

All three methods used the same frozen Qwen3-4B Q4_K_M weights, prompt, generation settings, and HotpotQA answer EM/F1 implementation. To hold the inference environment constant, direct concatenation and both interventions were evaluated on NVIDIA V100 CUDA with llama.cpp b12973. The test comprises 1,800 trials, with {validation['test_unique_requests']:,} distinct model requests. Exactly matching payloads share one measured response. A response reaching the 128-token cap remains in the denominator with zero EM and F1. Complete support requires both annotated supporting documents in the final input. Input and output token counts are returned by the inference engine.

## Results

Across the three equally sized noise conditions, direct concatenation obtained {percent(direct, 'em_pct')} EM and {percent(direct, 'f1_pct')} F1. Full reranking obtained {percent(rank, 'em_pct')} EM and {percent(rank, 'f1_pct')} F1 while retaining both support documents in {percent(rank, 'complete_support_pct')} of trials. Its mean input was {rank_inputs:.2f} tokens, compared with {value(direct, 'mean_input_tokens'):.2f} for direct concatenation. Top-{k} obtained {percent(top, 'em_pct')} EM and {percent(top, 'f1_pct')} F1, retained both supporting documents in {percent(top, 'complete_support_pct')} of trials, and reduced mean total tokens from {value(direct, 'mean_total_tokens'):.2f} to {value(top, 'mean_total_tokens'):.2f} ({saving:.2f}%).

Paired by question, the F1 change from direct concatenation was {value(paired_rank, 'f1_delta_pp'):+.2f} pp for full reranking (95% bootstrap interval {value(paired_rank, 'f1_ci_low_pp'):+.2f} to {value(paired_rank, 'f1_ci_high_pp'):+.2f}) and {value(paired_top, 'f1_delta_pp'):+.2f} pp for top-{k} ({value(paired_top, 'f1_ci_low_pp'):+.2f} to {value(paired_top, 'f1_ci_high_pp'):+.2f}). The rank-only F1 interval includes zero, while the top-{k} F1 interval is entirely below zero. Complete support with top-{k} fell from {percent(next(row for row in records if row['noise'] == '2' and row['method'] == 'top_k'), 'complete_support_pct')} at two distractors to {percent(next(row for row in records if row['noise'] == '6' and row['method'] == 'top_k'), 'complete_support_pct')} at six. The bootstrap resampled question IDs and retained all of a question's condition-level observations. These results describe a single quantized model and a controlled setting where the initial candidate pool already contains complete support.

| Extra passages | Method | Trials | EM | F1 | Complete support | Input tokens | Output tokens | Total tokens | Output capped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
""" + "\n".join(changes) + "\n"
    (REPORTS / "PAPER_RESULTS_EN.md").write_text(paper, encoding="utf-8")
    relay = (
        f"成员4：实验三已经跑完。在同一批 200 道正式测试题上，固定证据居中，比较 2／4／6 段干扰下的"
        f"直接拼接、BM25 全量排序和 Top-{k} 筛选，共 1,800 条记录。沿用成员二的 Qwen3-4B Q4_K_M、"
        f"提示词和生成参数，三种方法都在同一台 V100 上用 CUDA 实测。直接拼接、全量排序和 Top-{k} 的"
        f"EM／F1 分别是 {pair(direct)}、{pair(rank)} 和 {pair(top)}。Top-{k} 的完整证据保留率是 "
        f"{percent(top, 'complete_support_pct')}，平均总 token 减少 {saving:.2f}%。{validation['test_errors']} 条触顶响应按零分计入。"
        f"逐题结果、对比图表、案例和可直接写进论文的实验三段落都在压缩包里。\n"
    )
    (REPORTS / "接力信息.txt").write_text(relay, encoding="utf-8")


if __name__ == "__main__":
    main()

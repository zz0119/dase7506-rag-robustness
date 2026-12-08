"""Summarize paired Member 3 test predictions. This program performs no inference."""

import argparse
import csv
import hashlib
import json
import math
import re
import string
from collections import Counter
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
POSITIONS = ("begin", "middle", "end")
ZH = {"begin": "首部", "middle": "中部", "end": "尾部"}
SEED = 20261205
REPLICATES = 5000


def jsonl(path):
    with path.open(encoding="utf-8-sig") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def normalize(answer):
    text = answer.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(prediction, gold):
    """Independent check against the Hotpot answer metric used in the handoff."""
    pred, ref = normalize(prediction), normalize(gold)
    em = float(pred == ref)
    if pred != ref and ({pred, ref} & {"yes", "no", "noanswer"}):
        return em, 0.0
    left, right = pred.split(), ref.split()
    overlap = sum((Counter(left) & Counter(right)).values())
    return em, 2 * overlap / (len(left) + len(right)) if overlap else 0.0


def sorted_arms(groups):
    return sorted(groups, key=lambda a: (a[0], POSITIONS.index(a[1])))


def arm_name(arm):
    return f"d{arm[0]}_{arm[1]}"


def read_data(root):
    src = root / "inputs"
    inputs = jsonl(src / "study_test.jsonl")
    gold = {r["question_id"]: r for r in jsonl(src / "gold_test.jsonl")}
    questions = {r["question_id"]: r["question"].strip() for r in inputs}
    paragraphs = {}
    for item in inputs:
        for para in item.get("paragraphs", []):
            paragraphs[item["question_id"], para["paragraph_id"]] = para

    groups = {}
    configurations = set()
    for row in jsonl(root / "results" / "study_test.jsonl"):
        qid = row["question_id"]
        count, pos = row["noise_count"], row["position"]
        if count not in (0, 2, 4, 6) or pos not in POSITIONS or (count == 0 and pos != "begin"):
            raise ValueError(f"Unexpected condition: {(count, pos)}")
        group = groups.setdefault((count, pos), {})
        if qid in group:
            raise ValueError(f"Duplicate prediction: {row['variant_id']}")
        if row["variant_id"] != f"{qid}__d{count}__{pos}":
            raise ValueError(f"Variant identifier mismatch: {row['variant_id']}")
        ref = gold[qid]
        if "answer" in row and row["answer"] != ref["answer"]:
            raise ValueError(f"Reference answer mismatch: {qid}")
        if row["status"] == "ok" and row["finish_reason"] == "stop":
            em, f1 = score(row["answer_text"], ref["answer"])
        elif row["status"] == "error" and row["finish_reason"] == "length" and row["error"] == "output_limit":
            # Member 2's full-denominator policy assigns zero to failed completions.
            em, f1 = 0.0, 0.0
        else:
            raise ValueError(f"Unexpected completion status for {row['variant_id']}")
        if not (math.isclose(em, row["em"], abs_tol=1e-9) and math.isclose(f1, row["f1"], abs_tol=1e-9)):
            raise ValueError(f"Score mismatch: {row['variant_id']}")
        support = ref["evidence_paragraph_ids"]
        noise = ref["noise_paragraph_ids"][:count]
        offset = {"begin": 0, "middle": count // 2, "end": count}[pos]
        if row["paragraph_ids"] != noise[:offset] + support + noise[offset:]:
            raise ValueError(f"Paragraph order mismatch: {row['variant_id']}")
        configurations.add(row["config_id"])
        group[qid] = row
    if len(configurations) != 1:
        raise ValueError(f"Expected a single within-study configuration: {configurations}")
    ids = sorted(groups[(0, "begin")])
    if not all(set(group) == set(ids) for group in groups.values()):
        raise ValueError("Conditions have unequal question coverage. Resume missing predictions first.")
    if (not set(ids).issubset(questions)) or (not ids):
        raise ValueError("Missing questions in the model input.")
    if (not any(arm[0] > 0 for arm in groups)) or (not any(arm[1] != "begin" for arm in groups)):
        raise ValueError("No paired noise and position contrasts are available.")
    historical = {}
    for row in jsonl(src / "member2_test_d0.jsonl"):
        qid = row["question_id"]
        if qid in historical or row["status"] != "ok" or row["noise_count"] != 0:
            raise ValueError(f"Invalid historical control: {qid}")
        if qid in gold:
            em, f1 = score(row["answer_text"], gold[qid]["answer"])
            if not (math.isclose(row["em"], em) and math.isclose(row["f1"], f1, abs_tol=1e-9)):
                raise ValueError(f"Historical score mismatch: {qid}")
        historical[qid] = row
    if not set(ids).issubset(historical):
        raise ValueError("Some local questions are missing from the historical control.")
    return ids, groups, historical, gold, questions, paragraphs


def condition_stats(group):
    rows = list(group.values())
    n = len(rows)
    successful = sum(r["status"] == "ok" for r in rows)
    return {
        "n": n,
        "successful": successful,
        "failed_count": n - successful,
        "em_correct": sum(int(r["em"]) for r in rows),
        "em_pct": 100 * mean(r["em"] for r in rows),
        "f1_pct": 100 * mean(r["f1"] for r in rows),
        "mean_input_tokens": mean(r["input_tokens"] for r in rows),
        "mean_output_tokens": mean(r["output_tokens"] for r in rows),
        "total_input_tokens": sum(r["input_tokens"] for r in rows),
        "total_output_tokens": sum(r["output_tokens"] for r in rows),
        "mean_request_seconds": mean(r["elapsed_seconds"] for r in rows),
        "abstention_count": sum(r["status"] == "ok" and normalize(r["answer_text"]) == "cannot determine" for r in rows),
    }


def compare(label, base_name, target_name, base, target, ids, sample):
    result = {"contrast": label, "base": base_name, "target": target_name, "n": len(ids)}
    for metric in ("em", "f1"):
        delta = np.array([target[q][metric] - base[q][metric] for q in ids]) * 100
        low, high = np.quantile(delta[sample].mean(axis=1), [0.025, 0.975])
        result[metric + "_delta_pp"] = delta.mean()
        result[metric + "_ci_low_pp"] = low
        result[metric + "_ci_high_pp"] = high
    result["em_loss"] = sum(base[q]["em"] > target[q]["em"] for q in ids)
    result["em_gain"] = sum(base[q]["em"] < target[q]["em"] for q in ids)
    result["em_same"] = len(ids) - result["em_loss"] - result["em_gain"]
    result["normalized_answer_changed"] = sum(normalize(base[q]["answer_text"]) != normalize(target[q]["answer_text"]) for q in ids)
    return result


def contrasts(groups):
    out = []
    for n in sorted({a[0] for a in groups if a[0]}):
        start = (n, "begin")
        if start in groups:
            out.append(("noise", (0, "begin"), start))
        for p1, p2 in (("begin", "middle"), ("begin", "end"), ("middle", "end")):
            if (n, p1) in groups and (n, p2) in groups:
                out.append(("position", (n, p1), (n, p2)))
    return out


def draw_figure(path, summary, n):
    levels = sorted({k[0] for k in summary if k[1] == "begin"})
    colors = {0: "#525567", 2: "#147968", 4: "#345BA0", 6: "#B35229"}
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.5), layout="constrained")
    for i, metric in enumerate(("em_pct", "f1_pct")):
        left, right = axes[i]
        left.plot(levels, [summary[k, "begin"][metric] for k in levels],
                  color="#345BA0", lw=2, marker="o")
        left.set_xticks(levels)
        left.set_ylabel("Exact match (%)" if i == 0 else "Answer F1 (%)")
        for k in sorted({c[0] for c in summary if c[0]}):
            ps = [p for p in POSITIONS if (k, p) in summary]
            right.plot([POSITIONS.index(p) for p in ps], [summary[k, p][metric] for p in ps],
                       marker={2: "o", 4: "s", 6: "^"}[k], lw=1.8,
                       color=colors[k], label=f"{k} distractors")
        right.set_xticks(range(3), ["Beginning", "Middle", "End"])
        bounds = [r[metric] for r in summary.values()]
        lo = max(0, math.floor((min(bounds) - 3) / 5) * 5)
        hi = min(100, math.ceil((max(bounds) + 3) / 5) * 5)
        for ax in (left, right):
            ax.set_ylim(lo, hi)
            ax.grid(axis="y", color="#DCE1E6", lw=0.8)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(length=3)
    axes[0, 0].set_title("A. Distractor count, evidence first", loc="left", fontweight="semibold")
    axes[0, 1].set_title("B. Same passages, evidence moved", loc="left", fontweight="semibold")
    axes[1, 0].set_xlabel("Distractor paragraphs")
    axes[1, 1].set_xlabel("Evidence block position")
    axes[0, 1].legend(fontsize=8, ncol=3, loc="best", framealpha=.85,
                      handlelength=1.0, columnspacing=0.9)
    fig.suptitle(f"Answer quality on the same {n} HotpotQA questions", fontweight="semibold")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def format_delta(row, metric, brackets=True):
    val = row[metric + "_delta_pp"]
    if not brackets:
        return f"{val:+.2f}"
    low, high = row[metric + "_ci_low_pp"], row[metric + "_ci_high_pp"]
    return f"{val:+.2f} [{low:+.2f}, {high:+.2f}]"


def case_studies(pairs, groups, gold, qs, paragraphs, ids):
    """Select auditable examples by a published rule, without claiming a hidden cause."""
    cases, seen = [], set()
    for kind in ("noise", "position"):
        candidates = [(a, b) for label, a, b in pairs if label == kind]
        # Prefer the highest noise level; within each level try center vs beginning first.
        candidates.sort(key=lambda pair: -pair[1][0])
        for direction in ("loss", "gain"):
            for a, b in candidates:
                def is_flip(q):
                    if groups[a][q]["status"] != "ok" or groups[b][q]["status"] != "ok":
                        return False
                    d = groups[b][q]["em"] - groups[a][q]["em"]
                    return d == (-1 if direction == "loss" else 1)
                eligible = [q for q in ids if q not in seen and is_flip(q)]
                if not eligible:
                    continue
                q = eligible[0]
                seen.add(q)
                ref = gold[q]
                case = {
                    "effect": kind, "direction": direction, "question_id": q,
                    "question": qs[q], "gold_answer": ref["answer"],
                    "supporting_facts": ref["supporting_facts"],
                }
                if q == "5a7280105542994cef4bc2e4":
                    case["source_caveat"] = (
                        "原题把 Jumpship 与 2010 年作品关联，支持文档则把 Limbo 的开发者列为 Playdead，"
                        "并说明 Jumpship 创始人此前创办 Playdead。题目前提存在不一致，"
                        "该例只用于展示按原标准答案计分时的输出变化。")
                for key, arm in (("base", a), ("target", b)):
                    r = groups[arm][q]
                    case[key] = {k: r[k] for k in ("variant_id", "answer_text", "em", "f1", "paragraph_ids")}
                    case[key]["condition"] = arm_name(arm)
                    case[key]["paragraph_titles"] = [
                        paragraphs.get((q, pid), {}).get("title", pid) for pid in r["paragraph_ids"]
                    ]
                cases.append(case)
                break
    return cases


def explain_costs(manifest, summary):
    local = summary[0, "begin"]
    maximum = max(k for k, p in summary if p == "begin")
    highest = summary[maximum, "begin"]
    elapsed = [inv["wall_seconds"] for inv in manifest.get("invocations", []) if "wall_seconds" in inv]
    rows = list(summary.values())
    text = (
        f"证据置首时，平均每题输入从 {local['mean_input_tokens']:.1f} token 增至 "
        f"d{maximum} 的 {highest['mean_input_tokens']:.1f} token，"
        f"为原来的 {highest['mean_input_tokens'] / local['mean_input_tokens']:.2f} 倍。"
        f"每个题目和条件取一条最终保留响应，合计使用 {sum(r['total_input_tokens'] for r in rows):,} 个输入 token、"
        f"{sum(r['total_output_tokens'] for r in rows):,} 个输出 token。该统计涵盖输出触顶的响应。"
    )
    if elapsed and len(elapsed) == len(manifest["invocations"]):
        text += f"正式推理各次运行记录的墙钟时间合计 {sum(elapsed) / 60:.1f} 分钟。"
    if any(inv.get("status") == "interrupted_on_output_limit" for inv in manifest.get("invocations", [])):
        text += ("初次运行在重复输出上限错误后中断，已保存预测被保留并续跑。"
                 "部分失败尝试仅留下错误日志，额外 token 用量无法还原，以上用量是全部计算量的下界。"
                 "运行清单保留中断区间的用时下界与续跑的实测墙钟时间。")
    return text


def trend(values):
    deltas = np.diff(values)
    flat = np.isclose(deltas, 0, atol=1e-10)
    if np.all(flat):
        return "各档相同", "constant"
    if np.all((deltas < 0) | flat):
        return "逐档下降或持平", "non-increasing"
    if np.all((deltas > 0) | flat):
        return "逐档上升或持平", "non-decreasing"
    return "有升有降", "non-monotonic"


def reporting(out, summary, diffs, hist, historic_all, historic_matched, cases, ids, gold, manifest):
    n = len(ids)
    arms = sorted_arms(summary)
    local = summary[0, "begin"]
    high = max(k for k, p in arms if p == "begin")
    highrow = summary[high, "begin"]
    posrows = [r for r in diffs if r["contrast"] == "position"]
    noiserows = [r for r in diffs if r["contrast"] == "noise"]
    extreme = next(r for r in noiserows if r["target"] == f"d{high}_begin")
    design = manifest["design"]
    model = design["model"]
    types = Counter(gold[q]["type"] for q in ids)
    total = sum(r["n"] for r in summary.values())
    successful = sum(r["successful"] for r in summary.values())
    failed = total - successful
    cap = design["generation"]["max_tokens"]
    z = [
        "# 成员 3 实验结果｜干扰数量与证据位置",
        f"在同一组 {n} 道题上，{model} 仅看两篇支持文档时，EM 为 "
        f"{local['em_pct']:.2f}%，F1 为 {local['f1_pct']:.2f}%。证据固定在开头、"
        f"加入 {high} 段同题干扰后，EM 为 {highrow['em_pct']:.2f}%，"
        f"F1 为 {highrow['f1_pct']:.2f}%。其中 {extreme['em_loss']} 道题由完全匹配转为失配，"
        f"{extreme['em_gain']} 道题由失配转为完全匹配。",
        "## 实验设计",
        f"本研究使用成员 1 从 HotpotQA distractor 官方 validation 派生的项目测试题，"
        f"含 {types['bridge']} 道 bridge 题和 {types['comparison']} 道 comparison 题。"
        f"每题比较 {len(arms)} 个条件，共有 {total:,} 条评分记录。其中 {successful:,} 条正常停止，"
        f"{failed} 条达到 {cap} 个输出 token 的上限。沿用成员 2 的失败计分规则，输出触顶的题目 EM/F1 均计 0，"
        f"各条件分母均为 {n}。每个条件保留同样的两篇完整支持文档，"
        "证据块内部顺序固定。每题的干扰序列预先冻结，增加数量时依次追加同题非支持段落。"
        "移动证据块时仅改变其插入位置，段落集合和干扰相对顺序相同。中部按段落数平分，实际 token 位置随各段长度变化。",
        f"所有本组条件沿用同一模型、提示词和解码参数。正式测试使用 {design['concurrency']} 路并发，"
        f"每路上下文容量为 {design['context_per_slot']:,} token。原答案及支持句用于离线核验。"
        "EM 比较归一化后的整段短答，F1 按预测与原答案的词元多重集计算重叠，再对题目取平均。"
        "以下 d0 均采用本次后端重新推理的答案。",
        "## 条件结果",
        "| 干扰段数 | 证据位置 | 正常 / 触顶 | EM 正确题数 | EM（%） | F1（%） | 平均输入 token | 平均输出 token | 平均请求耗时（秒） |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        r = summary[arm]
        z.append(f"| {arm[0]} | {ZH[arm[1]]} | {r['successful']} / {r['failed_count']} | {r['em_correct']}/{n} | {r['em_pct']:.2f} | "
                 f"{r['f1_pct']:.2f} | {r['mean_input_tokens']:.1f} | {r['mean_output_tokens']:.1f} | "
                 f"{r['mean_request_seconds']:.2f} |")
    begin = [a for a in arms if a[1] == "begin"]
    noise_trends = {metric: trend([summary[a][metric] for a in begin]) for metric in ("em_pct", "f1_pct")}
    position_note = []
    for nlevel in sorted({a[0] for a in arms if a[0]}):
        available = [p for p in POSITIONS if (nlevel, p) in summary]
        if len(available) == 3:
            f1_values = [summary[nlevel, p]["f1_pct"] for p in available]
            middle_low = f1_values[1] < min(f1_values[0], f1_values[2]) - 1e-10
            position_note.append((nlevel, middle_low))
    lower = [str(v) for v, does in position_note if does]
    lower_text = "、".join(lower) if lower else "无"
    levels_text = " → ".join(str(a[0]) for a in begin)
    z += [
        "", "![同题比较的 EM 与 F1](answer_quality.png)", "",
        f"证据置首，沿 {levels_text} 段干扰，EM {noise_trends['em_pct'][0]}，F1 {noise_trends['f1_pct'][0]}。"
        "这些趋势描述各档平均值，个别题目可以沿相反方向变化。",
        f"在具备首、中、尾三种排列的 {len(position_note)} 个干扰档中，中部 F1 同时低于首尾的档位为"
        f" {lower_text}。下表给出同题比较的不确定性，以判断是否有证据支持稳定的位置效应。",
        explain_costs(manifest, summary),
        "## 变化幅度与逐题配对",
        f"下表用后一个条件减去前一个条件，差值单位为百分点。方括号为 95% 配对 bootstrap 百分位区间。"
        f"每次对 {n} 个独立题号有放回地抽样，两端使用完全相同的题号，共 {REPLICATES:,} 次，种子 {SEED}。"
        "区间逐项给出，多条件比较未作同时覆盖率校正。失配／恢复分别统计 EM 从 1 变 0、从 0 变 1 的题数。",
        "| 条件变化 | ΔEM [95% 区间] | ΔF1 [95% 区间] | 失配 / 恢复 |",
        "|:---|---:|---:|---:|",
    ]
    for row in diffs:
        z.append(f"| {row['base']} → {row['target']} | {format_delta(row,'em')} | {format_delta(row,'f1')} | "
                 f"{row['em_loss']} / {row['em_gain']} |")
    z.append("")
    middle = [r for r in posrows if r["base"].endswith("_begin") and r["target"].endswith("_middle")]
    for r in middle:
        count = r["target"].split("_")[0][1:]
        low, hi = r["f1_ci_low_pp"], r["f1_ci_high_pp"]
        if hi < 0:
            comment = "该比较的区间整体低于零。"
        elif low > 0:
            comment = "该比较的区间整体高于零。"
        else:
            comment = "该比较的区间包含零，现有题目不足以确定变化方向。"
        z.append(f"固定 {count} 段干扰，证据从首部移到中部，平均 F1 变化 "
                 f"{format_delta(r, 'f1')} 个百分点。{comment}")
    if all(r["f1_ci_low_pp"] <= 0 <= r["f1_ci_high_pp"] for r in posrows):
        z.append("所有同档位置比较的 F1 区间均包含零。该样本不能确认普遍的中部劣势，也不能排除小幅位置效应。")
    match = historic_matched
    z += [
        "## 与成员 2 的 d0 对照",
        f"交接包中原始 {historic_all['n']} 题的 EM/F1 为 {historic_all['em_pct']:.2f}% / "
        f"{historic_all['f1_pct']:.2f}%。只取本实验同一组 {n} 题，原始 EM/F1 为 {match['em_pct']:.2f}% / "
        f"{match['f1_pct']:.2f}%。本机重跑相对原始同题 d0，EM 变化 {format_delta(hist,'em')}，"
        f"F1 变化 {format_delta(hist,'f1')} 个百分点，{hist['normalized_answer_changed']}/{n} 个归一化答案发生变化。"
        "两批结果涉及不同执行后端，估计干扰与位置效应时统一采用本机的配对记录。",
        "## 逐题案例",
        "从两端均正常结束的答题记录中，选取干扰数量与位置两种比较的 EM 得失各一例。依次优先较高干扰档、预先列出的比较顺序以及字典序最小的新题号。"
        "每例列出实际输出、标准答案以及两个支持段落各一条原始标注句。完整标注句、提交顺序和标题见 qualitative_cases.json。",
    ]
    for case in cases:
        a, b = case["base"], case["target"]
        z.extend([
            f"### {case['question_id']} · {'干扰数量' if case['effect'] == 'noise' else '证据位置'}"
            f" · {'由对转错' if case['direction'] == 'loss' else '由错转对'}",
            f"**原题**　{case['question']}",
            f"标准答案为 “{case['gold_answer']}”。",
            f"- {a['condition']} 给出 “{a['answer_text']}”，EM {int(a['em'])}，F1 {a['f1']:.3f}。"
            f"段落顺序为 {' → '.join(a['paragraph_ids'])}。",
            f"- {b['condition']} 给出 “{b['answer_text']}”，EM {int(b['em'])}，F1 {b['f1']:.3f}。"
            f"段落顺序为 {' → '.join(b['paragraph_ids'])}。",
        ])
        used = set()
        for fact in case["supporting_facts"]:
            if fact["paragraph_id"] not in used:
                used.add(fact["paragraph_id"])
                z.append(f"- {fact['paragraph_id']}，{fact['title']}，第 {fact['sentence_index'] + 1} 句 “{fact['text'].strip()}”")
        if case.get("source_caveat"):
            z.append(case["source_caveat"])
        z.append("")
    if not cases:
        z.append("所比较的条件未找到满足上述规则的 EM 翻转。")
    z += [
        "## 解释范围",
        "本实验衡量已召回两个支持段落时的回答质量。数量比较同时增加同题干扰内容与输入长度，两项影响无法单独估计。"
        "同档的位置比较使用完全相同的段落，适合解释整块证据移位的影响。"
        "样本限于本项目筛选出的英文原题，已排除 yes/no 题；不同模型、检索器、上下文长度及干扰来源仍需单独验证。"
        "EM 依赖答案表述，部分词元重叠、别名和数值格式可使 EM 与 F1 呈现不同变化。",
        "定性复核发现题号 5a7280105542994cef4bc2e4 的问题写 Jumpship，支持文档将 Limbo 的开发者列为 Playdead。"
        "本轮保留全部原题与金标准，配对评分因此也受到源题前提质量的限制。",
    ]
    en = [
        "# Effects of distractor count and evidence position",
        f"We evaluated {model} on {n} paired questions from the project's filtered HotpotQA distractor validation subset. "
        f"Each question appeared in {len(arms)} conditions ({total:,} scored records). Of these, {successful:,} generations "
        f"stopped normally and {failed} reached the {cap}-token output limit. Under Member 2's scoring rule, "
        f"output-limit failures received zero EM and F1 and remained in each condition's denominator of {n}. We concatenated two complete supporting "
        "passages with nested sets of same-question distractors. Within each nonzero distractor count, the two supporting passages "
        "moved as an intact block. Passage texts, the order within the block, and the relative ordering of distractors were held "
        "constant. The middle position was defined by paragraph count. We scored each prediction against the original answer "
        "using HotpotQA exact match (EM) and token-overlap F1 and averaged each metric across questions.",
        "## Results",
        f"With the evidence first, adding {high} distractors changed EM from {local['em_pct']:.2f}% to "
        f"{highrow['em_pct']:.2f}% and F1 from {local['f1_pct']:.2f}% to {highrow['f1_pct']:.2f}%. "
        f"The paired effect on F1 was {format_delta(extreme,'f1')} percentage points "
        f"(pointwise 95% percentile interval from {REPLICATES:,} question-level bootstrap replicates). "
        f"{extreme['em_loss']} questions lost an exact match and {extreme['em_gain']} gained one.",
        f"Across the evidence-first count levels ({levels_text}), mean EM was {noise_trends['em_pct'][1]} "
        f"and mean F1 was {noise_trends['f1_pct'][1]}. The middle placement scored below both endpoints "
        f"on F1 at {len(lower)} of the {len(position_note)} noise levels with all three placements.",
    ]
    if middle:
        en.append("Moving the evidence block from the beginning to the middle changed F1 by "
                  + ", ".join(f"{format_delta(r,'f1')} points at {r['target'].split('_')[0][1:]} distractors" for r in middle)
                  + ". The intervals describe individual contrasts and are unadjusted for multiple comparisons.")
    en += [
        "| Distractors | Position | Questions | Output-limit failures | EM (%) | F1 (%) | Mean input tokens |",
        "|---:|:---|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        r = summary[arm]
        en.append(f"| {arm[0]} | {arm[1]} | {r['n']} | {r['failed_count']} | {r['em_pct']:.2f} | {r['f1_pct']:.2f} | {r['mean_input_tokens']:.1f} |")
    en += [
        "", "![Paired test conditions](answer_quality.png)", "",
        f"The previous implementation produced {match['em_pct']:.2f}% EM and "
        f"{match['f1_pct']:.2f}% F1 on the same {n} clean inputs. Comparing the local clean rerun to the "
        f"earlier answers yielded EM and F1 differences of {format_delta(hist,'em')} and {format_delta(hist,'f1')} points. "
        "All treatment contrasts use the local rerun under the same inference configuration as the distractor conditions.",
        "The count manipulation jointly changes input length and distractor content. Only the position manipulation preserves "
        "the full passage set. Inference is limited to this filtered English extractive-answer subset in which both supporting "
        "documents are present.",
        "A qualitative review found an inconsistent premise in question 5a7280105542994cef4bc2e4: "
        "the question names Jumpship, whereas the supporting passage attributes Limbo to Playdead. "
        "All original questions and references were retained, so source-question quality also limits interpretation.",
    ]
    for name, content in (("RESULTS_ZH.md", z), ("PAPER_RESULTS_EN.md", en)):
        # Collect tables and lists into continuous blocks; keep ordinary paragraphs separate.
        lines = []
        for part in content:
            last = lines[-1] if lines else ""
            continuation = (part.startswith("|") and last.startswith("|")) or (part.startswith("- ") and last.startswith("- "))
            if lines and last and part and not continuation:
                lines.append("")
            lines.append(part)
        (out / name).write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Extracted Member 3 handoff directory.")
    args = parser.parse_args()
    root = args.root
    manifest = json.loads((root / "results/run_manifest.json").read_text(encoding="utf-8-sig"))
    scored = root / "results/study_test.jsonl"
    if not manifest.get("completed_utc") or manifest["scored_sha256"] != hashlib.sha256(scored.read_bytes()).hexdigest():
        raise ValueError("A completed test manifest matching the scored predictions is required.")
    ids, groups, historical, gold, qs, paragraphs = read_data(root)
    count = len(ids) * len(groups)
    successful = sum(r["status"] == "ok" for g in groups.values() for r in g.values())
    if (len(ids) != 200 or count != 2000 or manifest["expected"] != count
            or manifest["completed"] != count or manifest["successful"] != successful):
        raise ValueError("Manifest totals do not match the paired dataset.")
    if {r["config_id"] for g in groups.values() for r in g.values()} != {manifest["config_id"]}:
        raise ValueError("Manifest configuration differs from the recorded predictions.")

    summary = {arm: condition_stats(groups[arm]) for arm in sorted_arms(groups)}
    sample = np.random.default_rng(SEED).integers(len(ids), size=(REPLICATES, len(ids)))
    pairs = contrasts(groups)
    diffs = [compare(label, arm_name(a), arm_name(b), groups[a], groups[b], ids, sample) for label, a, b in pairs]
    hist = compare("historical", "member2_d0_begin", "member3_d0_begin", historical, groups[0, "begin"], ids, sample)
    cases = case_studies(pairs, groups, gold, qs, paragraphs, ids)
    out = root / "reports"
    out.mkdir(exist_ok=True)
    write_csv(out / "condition_summary.csv", [
        {"noise_count": n, "position": p, **row} for (n, p), row in summary.items()
    ])
    write_csv(out / "paired_contrasts.csv", diffs)
    write_csv(out / "historical_control.csv", [hist])
    (out / "qualitative_cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    draw_figure(out / "answer_quality.png", summary, len(ids))
    reporting(out, summary, diffs, hist, condition_stats(historical), condition_stats({q: historical[q] for q in ids}),
              cases, ids, gold, manifest)
    print(f"Verified {count} paired predictions for {len(ids)} questions. Reports: {out}")


if __name__ == "__main__":
    main()

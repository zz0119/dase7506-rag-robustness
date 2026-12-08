"""Render the two-page Chinese report from the scored results and paired contrasts."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.colors import Color, HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


ROOT = Path(__file__).resolve().parents[1]
W, H = A4
LEFT, RIGHT = 45, W - 45
INK, MUTED, TEAL, RUST = "#172F34", "#485E61", "#006F68", "#A7462C"
LINE, TINT = "#CBD8D7", "#ECF5F2"
ZH = {"begin": "首部", "middle": "中部", "end": "尾部"}
TITLE = "干扰数量与证据位置如何影响问答"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def signed(x):
    val = float(x)
    return f"{val:+.2f}" if abs(val) >= 0.005 else "0.00"


def ci(row, metric):
    return (f"{signed(row[metric + '_delta_pp'])}   "
            f"[{signed(row[metric + '_ci_low_pp'])}, {signed(row[metric + '_ci_high_pp'])}]")


def label(arm):
    count, pos = arm[1:].split("_")
    return f"{count}段·{ZH[pos]}"


def paragraph(c, x, y, width, string, size=10.5, leading=18, color=INK, bold=False):
    style = ParagraphStyle("body", fontName="BodyBold" if bold else "Body", fontSize=size,
                           leading=leading, wordWrap="CJK", alignment=TA_LEFT,
                           textColor=HexColor(color), splitLongWords=True)
    para = Paragraph(escape(string), style)
    _, height = para.wrap(width, H)
    para.drawOn(c, x, H - y - height)
    return y + height


def text(c, x, y, value, size=10.5, color=INK, font="Body", align="left"):
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    draw = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align]
    draw(x, H - y, str(value))


def rule(c, x1, y, x2, color=LINE, thickness=0.65):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(thickness)
    c.line(x1, H - y, x2, H - y)


def box(c, x, y, width, height, fill):
    c.setFillColor(HexColor(fill) if isinstance(fill, str) else fill)
    c.rect(x, H - y - height, width, height, fill=1, stroke=0)


def header_footer(c, page):
    text(c, LEFT, 33, "DASE7506", 10, TEAL, "Helvetica-Bold")
    text(c, LEFT + 62, 33, "多跳问答实验", 9.5, MUTED)
    text(c, RIGHT, 33, "成员 3   /   实验报告", 9.5, MUTED, align="right")
    rule(c, LEFT, 44, RIGHT)
    rule(c, LEFT, 797, RIGHT)
    text(c, LEFT, 814, "HotpotQA 项目测试集  ·  数据版本 1.0.0", 8.8, MUTED)
    text(c, RIGHT, 814, f"{page} / 2", 9, MUTED, "Helvetica", "right")


def chart(c, rows, x, top, width, height):
    """Line chart with a shared, labeled score axis for EM and F1."""
    levels = [0, 2, 4, 6]
    values = {m: [float(rows[n, "begin"][m]) for n in levels] for m in ("em_pct", "f1_pct")}
    all_vals = values["em_pct"] + values["f1_pct"]
    lower = max(0, 5 * math.floor((min(all_vals) - 3) / 5))
    upper = min(100, 5 * math.ceil((max(all_vals) + 3) / 5))
    step = 5 if upper - lower <= 30 else 10
    left, end = x + 28, x + width - 9
    xs = [left + (end - left) * i / 3 for i in range(4)]
    def y(value):
        return top + height * (upper - value) / (upper - lower)
    for val in range(lower, upper + 1, step):
        yy = y(val)
        rule(c, left, yy, end, "#D9E3E1", 0.55)
        text(c, left - 6, yy + 3, f"{val}", 8.5, MUTED, "Helvetica", "right")
    for n, xx in zip(levels, xs):
        text(c, xx, top + height + 16, n, 9, MUTED, "Helvetica", "center")
    for m, color in (("em_pct", TEAL), ("f1_pct", RUST)):
        c.setLineWidth(1.8)
        c.setStrokeColor(HexColor(color))
        ys = [H - y(v) for v in values[m]]
        for i in range(3):
            c.line(xs[i], ys[i], xs[i + 1], ys[i + 1])
        c.setFillColor(HexColor(color))
        for xx, yy in zip(xs, ys):
            if m == "em_pct":
                c.circle(xx, yy, 3, fill=1, stroke=0)
            else:
                c.rect(xx - 2.8, yy - 2.8, 5.6, 5.6, fill=1, stroke=0)
    text(c, x + width / 2, top + height + 32, "干扰段数", 9, MUTED, align="center")


def matrix(c, x, y, width, rows, metric):
    heading = "完全匹配率  EM" if metric == "em_pct" else "答案词元重叠  F1"
    text(c, x, y, heading, 12, TEAL, "BodyBold")
    stub, cell = 43, (width - 43) / 3
    for i, pos in enumerate(ZH):
        text(c, x + stub + (i + .5) * cell, y + 27, ZH[pos], 9, MUTED, align="center")
    for i, n in enumerate((2, 4, 6)):
        yy = y + 37 + i * 32
        text(c, x, yy + 19, f"{n} 段", 10, MUTED)
        for j, pos in enumerate(ZH):
            v = float(rows[n, pos][metric])
            t = v / 100
            color = Color(1 - .24 * t, 1 - .09 * t, 1 - .12 * t)
            xx = x + stub + j * cell
            box(c, xx, yy, cell - 1.5, 30, color)
            text(c, xx + cell / 2, yy + 19, f"{v:.2f}", 11, INK, "Helvetica-Bold", "center")


def page_one(c, arms, contrast, n):
    header_footer(c, 1)
    text(c, LEFT, 97, TITLE, 28, INK, "BodyBold")
    text(c, LEFT, 124, f"同一批 {n} 道英文多跳问答题  /  10 个配对条件  /  Qwen3-4B Q4_K_M",
         11, MUTED)
    last = contrast["d0_begin", "d6_begin"]
    box(c, LEFT, 147, RIGHT - LEFT, 73, TINT)
    box(c, LEFT, 147, 3, 73, TEAL)
    text(c, LEFT + 13, 168, "从 0 段增加到 6 段干扰", 12, TEAL, "BodyBold")
    crosses_zero = float(last["f1_ci_low_pp"]) <= 0 <= float(last["f1_ci_high_pp"])
    ci_note = "其 95% 配对区间包含 0" if crosses_zero else "其 95% 配对区间位于 0 的一侧"
    lead = (f"证据置首时，EM 从 {float(arms[0, 'begin']['em_pct']):.2f}% 变为 "
            f"{float(arms[6, 'begin']['em_pct']):.2f}%（{last['em_loss']} 题由对转错，"
            f"{last['em_gain']} 题由错转对）。F1 变化 {signed(last['f1_delta_pp'])} 个百分点，{ci_note}。")
    paragraph(c, LEFT + 13, 176, RIGHT - LEFT - 26, lead, size=10.5, leading=16.5)
    text(c, LEFT, 256, "干扰数量", 17.5, INK, "BodyBold")
    text(c, LEFT + 91, 256, "两篇支持文档固定在开头", 10.5, MUTED)
    text(c, LEFT, 277, "得分（%）", 9, MUTED)
    text(c, LEFT + 99, 277, "●  EM", 9.5, TEAL)
    text(c, LEFT + 149, 277, "■  F1", 9.5, RUST)
    chart(c, arms, LEFT - 2, 295, 267, 117)
    x = LEFT + 285
    col = [x + 12, x + 66, x + 122, RIGHT - 2]
    for at, title in zip(col, ("段数", "EM (%)", "F1 (%)", "输入词元¹")):
        text(c, at, 285, title, 9.5, MUTED, align="center" if at != col[-1] else "right")
    rule(c, x - 3, 294, RIGHT)
    for i, count in enumerate((0, 2, 4, 6)):
        row = arms[count, "begin"]
        yy = 316 + 28 * i
        vals = (count, f"{float(row['em_pct']):.2f}", f"{float(row['f1_pct']):.2f}",
                f"{float(row['mean_input_tokens']):,.1f}")
        for j, value in enumerate(vals):
            text(c, col[j], yy, value, 10.5, INK, "Helvetica", "right" if j == 3 else "center")
        rule(c, x - 3, yy + 9, RIGHT, "#E4E9E8")
    text(c, x - 3, 430, "¹ 每题平均输入量，由推理引擎计数。", 8.25, MUTED)
    rule(c, LEFT, 466, RIGHT)
    text(c, LEFT, 501, "证据位置", 17.5, INK, "BodyBold")
    text(c, LEFT + 91, 501, "固定干扰数量，同一行可横向比较（%）", 10.5, MUTED)
    half = (RIGHT - LEFT - 23) / 2
    matrix(c, LEFT, 537, half, arms, "em_pct")
    matrix(c, LEFT + half + 23, 537, half, arms, "f1_pct")
    move = contrast["d6_begin", "d6_end"]
    lower_levels = [d for d in (2, 4, 6) if float(arms[d, "middle"]["f1_pct"]) <
                    min(float(arms[d, p]["f1_pct"]) for p in ("begin", "end"))]
    middle_note = ("在 " + "、".join(str(d) for d in lower_levels) + " 段干扰下，中部 F1 同时低于首、尾两端。"
                   if lower_levels else "三个档位的中部 F1 均至少与一端持平或更高。")
    if all(float(arms[d, "begin"]["f1_pct"]) > float(arms[d, "middle"]["f1_pct"])
           > float(arms[d, "end"]["f1_pct"]) for d in (2, 4, 6)):
        middle_note = "在 2、4、6 段干扰下，F1 均为首部最高、中部次之、尾部最低。"
    position_detail = (f"6 段干扰时，从首部移到尾部，EM、F1 分别变化 {signed(move['em_delta_pp'])} 和 "
                       f"{signed(move['f1_delta_pp'])} 个百分点。")
    text(c, LEFT, 705, position_detail, 10.5)
    text(c, LEFT, 725, middle_note, 10.5)
    failed = [f"{count}段·{ZH[pos]} {row['failed_count']} 条"
              for (count, pos), row in arms.items() if int(row["failed_count"])]
    failed_text = ("，".join(failed) + "。其余条件均为 0 条。") if failed else "全部条件均为 0 条。"
    text(c, LEFT, 759, "失败分布", 10, TEAL, "BodyBold")
    paragraph(c, LEFT + 63, 748, RIGHT - LEFT - 63, failed_text, 9.5, 15, MUTED)
    c.showPage()


def page_two(c, arms, pairs, historical, cases, design, n):
    header_footer(c, 2)
    text(c, LEFT, 91, "逐题比较与实验方法", 25, INK, "BodyBold")
    total_in = sum(int(r["total_input_tokens"]) for r in arms.values())
    total_out = sum(int(r["total_output_tokens"]) for r in arms.values())
    successes = sum(int(r["successful"]) for r in arms.values())
    failures = sum(int(r["failed_count"]) for r in arms.values())
    text(c, LEFT, 116, f"{len(arms) * n:,} 条最终保存的响应共记录 {total_in:,} 个输入词元和 "
         f"{total_out:,} 个输出词元。", 11, MUTED)
    text(c, LEFT, 158, "配对差值", 16, INK, "BodyBold")
    text(c, LEFT + 84, 157, "差值及逐项 95% 置信区间，单位为百分点", 10.5, MUTED)
    cols = [LEFT + 4, LEFT + 180, LEFT + 342]
    for xx, name in zip(cols, ("比较方向", "EM 差值 [区间]", "F1 差值 [区间]")):
        text(c, xx, 184, name, 10, MUTED)
    rule(c, LEFT, 193, RIGHT)
    xa = [("d0_begin", "d2_begin"), ("d0_begin", "d4_begin"), ("d0_begin", "d6_begin"),
          ("d6_begin", "d6_middle"), ("d6_begin", "d6_end")]
    for i, key in enumerate(xa):
        row = pairs[key]
        yy = 212 + i * 22
        if i == 3:
            rule(c, LEFT, yy - 13, RIGHT, "#E4E9E8")
        text(c, cols[0], yy, label(key[0]) + "  →  " + label(key[1]), 9.5)
        text(c, cols[1], yy, ci(row, "em"), 10, INK, "Helvetica")
        text(c, cols[2], yy, ci(row, "f1"), 10, INK, "Helvetica")
    rule(c, LEFT, 312, RIGHT)
    paragraph(c, LEFT, 322, RIGHT - LEFT,
              "按题有放回抽样 5,000 次，每次保留同题两次作答。区间取差值均值的第 2.5 和 97.5 百分位。"
              "正值表示后一条件得分更高。所有区间均按单项比较计算。", 9.4, 15, MUTED)

    text(c, LEFT, 381, "实验怎样控制变量", 16, INK, "BodyBold")
    item_y = 396
    def detail(title, body):
        nonlocal item_y
        text(c, LEFT, item_y + 12, title, 10.2, TEAL, "BodyBold")
        item_y = paragraph(c, LEFT + 64, item_y, RIGHT - LEFT - 64, body, 10.2, 15.5) + 7
    detail("题目与材料", f"从 HotpotQA 官方开发集划出 {n} 道项目测试题。每题保留两篇完整支持文档，"
           "依次追加来自同题的 2、4、6 篇非支持文档。干扰段的顺序固定。")
    detail("位置与评分", "将连续的两篇支持文档置于首、中、尾。零干扰只有一种排列。EM 衡量归一化后的完整匹配，"
           "F1 衡量与原答案的词元重叠，各题等权平均。")
    detail("失败与用量", f"{successes:,} 条成功，{failures} 条失败。达到输出上限的最终响应留档，EM、F1 均记 0。"
           "每组分母为 200。早期重试的额外词元未计入，上述用量为下界。")
    generation = design["generation"]
    slots = design.get("concurrency")
    backend = design["server_identity"]["backend"]
    context = design["context_per_slot"]
    detail("推理配置", f"沿用成员 2 的模型、英文提示词和生成参数。关闭思考，温度为 {generation['temperature']}，"
           f"最多输出 {generation['max_tokens']} 个词元。本轮采用 {backend} 后端，{slots} 路并发，"
           f"每路上下文 {context:,} 个词元。")
    hist = historical[0]
    hist_sentence = (f"成员 2 零干扰 EM 50.00%、F1 63.60%。本轮相同题目的零干扰 EM 与 F1 分别相差 "
                     f"{signed(hist['em_delta_pp'])} 和 {signed(hist['f1_delta_pp'])} 个百分点。")
    detail("历史对照", hist_sentence)
    detail("结论范围", "每个条件均含两个标注支持文档。增加干扰也会使输入变长，位置比较则固定内容与段数。"
           "个别原题的提问前提与支持文档不一致，详见中文分析。")
    ordinary_cases = [r for r in cases if not r.get("source_caveat")]
    if ordinary_cases:
        selected = min(ordinary_cases, key=lambda r: len(r["question"]) + len(r["base"]["answer_text"]) +
                       len(r["target"]["answer_text"]) + len(r["gold_answer"]))
        y = item_y + 17
        text(c, LEFT, y, "一题的答案如何变化", 14, INK, "BodyBold")
        text(c, RIGHT, y, selected["question_id"], 8, MUTED, "Helvetica", "right")
        y = paragraph(c, LEFT, y + 10, RIGHT - LEFT, selected["question"], 10, 15)
        line = (f"标准答案“{selected['gold_answer']}”。{label(selected['base']['condition'])}的模型回答为"
                f"“{selected['base']['answer_text']}”，{label(selected['target']['condition'])}为"
                f"“{selected['target']['answer_text']}”。")
        bottom = paragraph(c, LEFT, y + 4, RIGHT - LEFT, line, 10, 15)
        if bottom > 767:
            raise ValueError("Case exceeds the page area; select a shorter full example.")
    text(c, LEFT, 778, "数据来源    Yang 等，HotpotQA（EMNLP 2018）", 8.5, MUTED)
    c.linkURL("https://aclanthology.org/D18-1259/", (LEFT, H-783, LEFT+246, H-764), relative=0)
    c.showPage()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    parser.add_argument("--font", type=Path, default=fonts / "Deng.ttf")
    parser.add_argument("--bold-font", type=Path, default=fonts / "Dengb.ttf")
    args = parser.parse_args()
    reports = args.root / "reports"
    rows = read_csv(reports / "condition_summary.csv")
    arms = {(int(row["noise_count"]), row["position"]): row for row in rows}
    n = int(arms[0, "begin"]["n"])
    if n != 200 or len(arms) != 10 or any(int(r["n"]) != n for r in rows):
        raise ValueError("Report requires 200 matched questions in all ten conditions.")
    pairs = {(r["base"], r["target"]): r for r in read_csv(reports / "paired_contrasts.csv")}
    historic = read_csv(reports / "historical_control.csv")
    cases = json.loads((reports / "qualitative_cases.json").read_text(encoding="utf-8"))
    design = json.loads((args.root / "results/run_manifest.json").read_text(encoding="utf-8"))["design"]
    pdfmetrics.registerFont(TTFont("Body", str(args.font)))
    pdfmetrics.registerFont(TTFont("BodyBold", str(args.bold_font)))
    out = args.out or reports / "成员3实验报告.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(out), pagesize=A4, pageCompression=1, invariant=1)
    pdf.setTitle(TITLE)
    pdf.setAuthor("DASE7506 项目 · 成员 3")
    page_one(pdf, arms, pairs, n)
    page_two(pdf, arms, pairs, historic, cases, design, n)
    pdf.save()
    print(out)


if __name__ == "__main__":
    main()

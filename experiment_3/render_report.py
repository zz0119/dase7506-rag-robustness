"""Render the Chinese handoff report and its vector chart from the verified tables."""

import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, String
from reportlab.graphics import renderPDF
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
TEAL = colors.HexColor("#17756b")
INK = colors.HexColor("#142d3b")
MUTED = colors.HexColor("#486473")
GRID = colors.HexColor("#dce6e9")
PALE = colors.HexColor("#eff5f5")
PALETTE = {"concat": colors.HexColor("#657e8a"), "rank_all": TEAL, "top_k": colors.HexColor("#b35528")}
LABELS = {"concat": "直接拼接", "rank_all": "全量排序", "top_k": "Top-k 筛选"}
METHODS = tuple(LABELS)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(row, metric):
    return float(row[metric])


def chart(groups):
    figure = Drawing(495, 170)
    panels = (("f1_pct", "F1 (%)", 0, 100, (0, 25, 50, 75, 100)),
              ("complete_support_pct", "完整证据保留率 (%)", 0, 100, (0, 25, 50, 75, 100)),
              ("mean_total_tokens", "平均总 token", 0, 1300, (0, 300, 600, 900, 1200)))
    for panel, (metric, title, lower, upper, ticks) in enumerate(panels):
        start = panel * 166 + 31
        x = [start + i * 47 for i in range(3)]
        bottom, top = 45, 138

        def y(v):
            return bottom + (v - lower) / (upper - lower) * (top - bottom)

        figure.add(String(start - 24, 151, title, fontName="ZH-Bold", fontSize=9, fillColor=INK))
        for tick in ticks:
            figure.add(Line(start - 1, y(tick), x[-1] + 10, y(tick), strokeColor=GRID, strokeWidth=0.6))
            figure.add(String(start - 5, y(tick) - 2, str(tick), textAnchor="end", fontName="Helvetica",
                              fontSize=7.1, fillColor=MUTED))
        for idx, noise in enumerate(("2", "4", "6")):
            figure.add(String(x[idx], 31, noise, textAnchor="middle", fontName="Helvetica",
                              fontSize=8, fillColor=MUTED))
        for method in METHODS:
            points = [(px, y(number(groups[(str(noise), method)], metric))) for px, noise in zip(x, (2, 4, 6))]
            figure.add(PolyLine([v for point in points for v in point], strokeColor=PALETTE[method], strokeWidth=1.65))
            for idx, (px, py) in enumerate(points):
                if metric == "complete_support_pct" and method == "concat":
                    figure.add(Circle(px, py, 4, strokeColor=PALETTE[method], fillColor=None, strokeWidth=1))
                else:
                    figure.add(Circle(px, py, 2.1, strokeColor=None, fillColor=PALETTE[method]))
    for i, method in enumerate(METHODS):
        x = 98 + i * 110
        figure.add(Line(x, 10, x + 14, 10, strokeColor=PALETTE[method], strokeWidth=2))
        figure.add(String(x + 19, 7, LABELS[method], fontName="ZH", fontSize=8.3, fillColor=INK))
    return figure


def p(text, style="body"):
    return Paragraph(escape(str(text)), STYLES[style])


def matrix(header, rows, widths):
    table = Table([[p(cell, "table_head") for cell in header]]
                  + [[p(cell, "table") for cell in row] for row in rows], colWidths=widths, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, -1), (-1, -1), 0.45, GRID),
    ]))
    return table


def page_footer(canvas, doc):
    width, _ = A4
    canvas.setStrokeColor(GRID)
    canvas.line(49, 43, width - 49, 43)
    canvas.setFillColor(MUTED)
    canvas.setFont("ZH", 8)
    canvas.drawString(49, 29, "DASE7506   /   RAG 抗干扰研究   /   成员 4")
    canvas.drawRightString(width - 49, 29, str(doc.page))


def case_contents(case):
    text = p(case["question"], "case")
    details = p(f"干扰 {case['noise_count']} 段   ·   标准答案 {case['gold_answer']}   ·   "
                f"必要段落 {', '.join(case['evidence_paragraph_ids'])}", "small")
    rows = []
    for method in METHODS:
        data = case["methods"][method]
        rows.append((LABELS[method], data["answer_text"], " → ".join(data["final_paragraph_ids"]),
                     "完整" if data["complete_support_retained"] else "缺失", data["input_tokens"]))
    return [text, details, matrix(("方法", "回答", "最终段落顺序", "证据", "输入 token"),
                                  rows, [72, 147, 165, 45, 66]), Spacer(1, 12)]


def main():
    for name, file in (("ZH", "STHeiti Light.ttc"), ("ZH-Bold", "STHeiti Medium.ttc")):
        pdfmetrics.registerFont(TTFont(name, f"/System/Library/Fonts/{file}"))
    validation = read_json(ROOT / "results/validation.json")
    if validation["status"] != "PASS":
        raise ValueError("A verified test run is required")
    decision = read_json(ROOT / "results/dev/k_selection.json")
    rows = read_csv(REPORTS / "condition_summary.csv")
    groups = {(row["noise"], row["method"]): row for row in rows}
    paired = {(row["noise"], row["method"]): row for row in read_csv(REPORTS / "paired_contrasts.csv")}
    cases = read_json(REPORTS / "qualitative_cases.json")
    k = decision["k"]
    aggregate = {method: groups["all", method] for method in METHODS}
    direct, rerank, topk = (aggregate[name] for name in METHODS)
    token_saving = 100 * (1 - number(topk, "mean_total_tokens") / number(direct, "mean_total_tokens"))
    rows_all = [[LABELS[method], f"{number(row, 'em_pct'):.2f}%", f"{number(row, 'f1_pct'):.2f}%",
                 f"{number(row, 'complete_support_pct'):.2f}%", f"{number(row, 'mean_input_tokens'):.2f}",
                 f"{number(row, 'mean_output_tokens'):.2f}", f"{number(row, 'mean_total_tokens'):.2f}"]
                for method, row in aggregate.items()]
    selection_rows = [[f"k = {option}", f"{100 * values['f1']:.2f}%",
                       f"{100 * values['complete_support_rate']:.2f}%", f"{values['mean_total_tokens']:.2f}"]
                      for option, values in sorted(decision["options"].items())]
    fig = chart(groups)
    renderPDF.drawToFile(fig, str(REPORTS / "answer_quality.pdf"), "Experiment 3 comparison")
    story = [
        p("DASE7506  /  2026-12-05  /  成员 4", "eyebrow"),
        p("排序和筛选的效果与代价", "title"),
        p("实验三 · 在同一候选资料上比较直接拼接、BM25 全量排序和 Top-k 筛选", "subtitle"),
        p(f"正式实验覆盖同一批 200 道测试题、2／4／6 段干扰和三种方法，共 {validation['test_n']:,} 条记录。"
          f"开发集选定 k={k}。相对直接拼接，Top-k 平均总 token 减少 {token_saving:.2f}%，"
          f"完整证据保留率为 {number(topk, 'complete_support_pct'):.2f}%。", "lead"),
        p("实验设置", "section"),
        p("每题保留两篇必要支持文档，初始顺序把证据块置于中间。三种方法逐题、逐干扰档共享同一个起点。"
          "全量排序保持原段落集合，Top-k 仅取相关性排名前 k 段。BM25 在当前候选内计算 IDF，"
          "参数 k1=1.2、b=0.75，读取问题、标题和正文。同分时保留初始顺序。标准答案与证据 ID 用于离线评估。"),
        p("沿用成员 2 冻结的 Qwen3-4B Q4_K_M 权重、提示词、生成参数和评分代码。实验三在远程 NVIDIA V100 CUDA"
          " 后端运行 llama.cpp b12973，三种方法均在同一环境重新实测。运行配置和逐题数据见交接包。", "small"),
        p("50 道开发题共 150 个变体。以跨三档平均 F1 选择 k，若同分则先比较平均总 token，再选较小的 k。"),
        matrix(("开发候选", "平均 F1", "完整证据保留率", "平均总 token"), selection_rows, [105, 115, 145, 130]),
        p("正式测试总体结果", "section"),
        matrix(("方法", "EM", "F1", "完整证据", "输入 token", "输出 token", "总 token"),
               rows_all, [94, 54, 54, 67, 74, 74, 78]),
        p("每种方法汇总 600 条，干扰档等权。相同题目跨档重复出现。表内 token 为引擎实测均值。", "small"),
        p(f"正式阶段实测 {validation['test_unique_requests']:,} 个不同请求。另 {validation['test_exact_prompt_reuses']} 条复用完全相同的请求结果。", "small"),
        p(f"全量排序相对直接拼接的总体 F1 变化为 {number(paired['all', 'rank_all'], 'f1_delta_pp'):+.2f} 个百分点，"
          f"Top-k 为 {number(paired['all', 'top_k'], 'f1_delta_pp'):+.2f} 个百分点。全量排序的 F1 区间跨过零，Top-k 的区间低于零。"),
        PageBreak(),
        p("按干扰数量比较", "title"),
        p("横轴为干扰段落数。完整证据必须包含同一题的两篇必要支持文档。", "subtitle"),
        fig, Spacer(1, 14),
    ]
    by_noise = [
        [noise, LABELS[method], f"{number(row, 'em_pct'):.2f}%", f"{number(row, 'f1_pct'):.2f}%",
         f"{number(row, 'complete_support_pct'):.2f}%", f"{number(row, 'mean_total_tokens'):.2f}", row["errors"]]
        for noise in ("2", "4", "6") for method in METHODS for row in [groups[noise, method]]
    ]
    story.extend([
        matrix(("干扰", "方法", "EM", "F1", "完整证据", "总 token", "触顶"),
               by_noise, [41, 103, 63, 63, 86, 86, 53]),
        p(f"每行 200 条。达到 128 token 输出上限的响应保留实测 token，EM 与 F1 计零。"
          f"正式实验共 {validation['test_errors']} 条触顶。", "small"),
        p("同题配对", "section"),
        p("以直接拼接为对照，95% 区间通过 2,000 次按题号重采样得到。跨档重采样时，同一道题在三档中的变化一起抽取。"),
    ])
    for method in METHODS[1:]:
        pair = paired["all", method]
        story.append(p(
            f"{LABELS[method]}的总体 EM 变化 {number(pair, 'em_delta_pp'):+.2f} 个百分点"
            f"（95% 区间 {number(pair, 'em_ci_low_pp'):+.2f} 至 {number(pair, 'em_ci_high_pp'):+.2f}），"
            f"F1 变化 {number(pair, 'f1_delta_pp'):+.2f} 个百分点"
            f"（{number(pair, 'f1_ci_low_pp'):+.2f} 至 {number(pair, 'f1_ci_high_pp'):+.2f}）。"))
    story.extend([PageBreak(), p("逐题案例与结果边界", "title")])
    descriptions = {"rank_improves_em": "重排后由错变对",
                    "top_k_improves_em": "筛选后由错变对",
                    "top_k_drops_support_and_loses_em": "误删必要证据的失败案例"}
    for case in cases:
        story.append(p(descriptions[case["case"]], "section"))
        story.extend(case_contents(case))
    story.extend([
        p("适用范围", "section"),
        p("本实验只检查 HotpotQA 项目测试子集、证据居中起点和单个量化模型。支持文档初始均已给定，结果适用于"
          "证据已召回的受控设置。完整证据保留率衡量两篇文档的覆盖，保留两篇仍可能回答错误。成员 3 曾标注一道来源存在歧义的题，正式汇总按组内统一金标准保留该题。"),
    ])
    output = REPORTS / "成员4实验报告.pdf"
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=43, rightMargin=43,
                            topMargin=42, bottomMargin=58, title="实验三 · 排序和筛选的效果与代价",
                            author="DASE7506 成员 4")
    doc.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    print(output)


STYLES = {
    "eyebrow": ParagraphStyle("eyebrow", fontName="ZH", fontSize=9.2, leading=15, textColor=TEAL, spaceAfter=4),
    "title": ParagraphStyle("title", fontName="ZH-Bold", fontSize=23, leading=34, textColor=INK, spaceAfter=3),
    "subtitle": ParagraphStyle("subtitle", fontName="ZH", fontSize=10.5, leading=17, textColor=MUTED,
                               spaceAfter=13, wordWrap="CJK"),
    "lead": ParagraphStyle("lead", fontName="ZH-Bold", fontSize=11, leading=19, textColor=INK,
                           spaceAfter=2, wordWrap="CJK"),
    "section": ParagraphStyle("section", fontName="ZH-Bold", fontSize=12.4, leading=20, textColor=TEAL,
                              spaceBefore=11, spaceAfter=4, keepWithNext=True),
    "body": ParagraphStyle("body", fontName="ZH", fontSize=10.1, leading=16.5, textColor=INK,
                           spaceAfter=7, wordWrap="CJK"),
    "small": ParagraphStyle("small", fontName="ZH", fontSize=8.8, leading=14, textColor=MUTED,
                            spaceAfter=7, spaceBefore=4, wordWrap="CJK"),
    "case": ParagraphStyle("case", fontName="ZH-Bold", fontSize=9.8, leading=14, textColor=INK),
    "table": ParagraphStyle("table", fontName="ZH", fontSize=8.3, leading=11, textColor=INK, wordWrap="CJK"),
    "table_head": ParagraphStyle("table_head", fontName="ZH-Bold", fontSize=8.3, leading=11,
                                 textColor=colors.white, wordWrap="CJK"),
}

if __name__ == "__main__":
    main()

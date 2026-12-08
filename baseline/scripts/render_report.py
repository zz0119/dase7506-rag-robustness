"""Optional PDF handoff report; needs ReportLab, not needed for inference."""
import json, shutil, sys
from pathlib import Path
from xml.sax.saxutils import escape
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.core import ROOT
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors

def render():
    report=json.loads((ROOT/'reports/member2_results.json').read_text(encoding='utf-8'))
    frozen=json.loads((ROOT/'configs/frozen.json').read_text(encoding='utf-8'))
    dev=report['development']; test=report['test']
    pdfmetrics.registerFont(TTFont('CN',r'C:\Windows\Fonts\simsun.ttc',subfontIndex=0))
    pdfmetrics.registerFont(TTFont('Head',r'C:\Windows\Fonts\simhei.ttf'))
    pdfmetrics.registerFontFamily('CN',normal='CN',bold='Head',italic='CN',boldItalic='Head')
    navy=colors.HexColor('#173e58'); muted=colors.HexColor('#526b7c')
    styles={
      'title':ParagraphStyle('title',fontName='Head',fontSize=22,leading=30,textColor=navy,spaceAfter=11),
      'h':ParagraphStyle('h',fontName='Head',fontSize=13,leading=21,textColor=navy,spaceBefore=10,spaceAfter=8,keepWithNext=True),
      'body':ParagraphStyle('body',fontName='CN',fontSize=10.3,leading=16.5,spaceAfter=8,wordWrap='CJK'),
      'cell':ParagraphStyle('cell',fontName='CN',fontSize=9.5,leading=15,wordWrap='CJK'),
      'th':ParagraphStyle('th',fontName='Head',fontSize=9.5,leading=15,textColor=colors.white,wordWrap='CJK'),
      'small':ParagraphStyle('small',fontName='CN',fontSize=8.5,leading=13,spaceAfter=7,wordWrap='CJK')}
    story=[]
    def p(s,k='body'):return Paragraph(s,styles[k])
    def add(s,k='body'):story.append(p(s,k))
    def table(rows,widths):
        t=Table([[p(c,'th' if i==0 else 'cell') for c in row] for i,row in enumerate(rows)],colWidths=widths,hAlign='LEFT',splitByRow=0)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#edf3f6'),colors.white]),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
        story.extend([t,Spacer(1,9)])
    add('成员 2：本地基线实验交接报告','title')
    add('DASE7506 · RAG 抗干扰能力研究 | 2026 年 12 月 4 日','small')
    add('<b>已完成：</b>理解并校验成员 1 数据，搭建本地基础问答程序，完成开发验证与配置冻结，运行全部 200 道无额外干扰测试题，并输出逐题记录、评分和可复现交接包。')
    add('一、范围与固定配置','h')
    table([['项目','本次设置'],['数据','50 道开发题；200 道项目测试题；均由 HotpotQA 官方 dev 派生'],['d0 定义','两个完整支持文档，无额外非支持文档；文档内部仍有背景句'],['模型','Qwen3-4B，Q4_K_M 量化；权重固定 revision 并校验 SHA256'],['运行','llama.cpp b12973，CPU，4 线程，单请求；不训练、不微调'],['生成','关闭 thinking；temperature=0；seed=20261204；上下文 8192；最大输出 128'],['评分','HotpotQA answer EM/F1；单一原答案；不扩展别名、不人工修正']], [90,403])
    add('二、实际测量结果','h')
    rows=[['划分/题型','题数','成功','EM','F1']]
    for label,s in [('开发集',dev),('正式 d0 测试',test)]+[(f'测试：{k}',v) for k,v in test['by_type'].items()]:
        rows.append([label,str(s['expected']),str(s['successful']),f"{s['em']*100:.2f}%",f"{s['f1']*100:.2f}%"])
    table(rows,[173,65,65,95,95])
    add(f"测试平均输入/输出 token：<b>{test['mean_input_tokens_success']:.2f} / {test['mean_output_tokens_success']:.2f}</b>。平均推理请求耗时：<b>{test['mean_latency_seconds_success']:.2f} 秒</b>，不含模型加载和提示词预检。token 来自本机引擎实际计数，不是词数估算或云端账单。")
    add('全部测试题的完整证据都已保留；无缺失或失败预测。本次没有收费云端 API 调用。上述分数是实际结果，不预设无干扰时必须达到 100%。')
    story.append(PageBreak())
    add('三、代码、结果与交接方式','title')
    table([['入口/文件','用途'],['run.py','统一运行、冻结与评分入口；支持 concat / rank_all / top_k'],['configs/frozen.json','正式测试前冻结的模型、提示词、生成参数和运行引擎哈希'],['results/test_d0/predictions.jsonl','200 道测试题的真实回答与 token；成员 3 直接复用'],['results/test_d0/scored_predictions.jsonl','离线评分结果，附原标准答案、题型、EM/F1'],['results/test_d0/predictions.csv','便于查看、汇总和制作论文表格'],['reports/baseline_table.csv','整体与题型分组指标'],['docs/PAPER_MEMBER2.md','供成员 5 使用的英文方法与结果文字'],['README_成员2交接说明.md','完整命令、目录、使用边界与许可证说明']], [225,268])
    add('成员 3：干扰数量与位置实验','h')
    add('复用 d0 基线与冻结配置。用成员 1 的导出文件分别运行 2、4、6 段干扰和 begin/middle/end。相同条件不要重复调用。保持模型、提示词、生成参数和评分规则一致，只改变候选资料。')
    add('成员 4：排序与筛选实验','h')
    add('先在开发集上选相关性方法和 k。将当前候选资料排序或整段筛选后保存为同字段 JSONL，再使用 --method rank_all 或 --method top_k --k 数值。不得用 gold、provenance 或证据标签选段。')
    add('成员 5：论文整合','h')
    add('使用英文方法稿、指标表和逐题结果。准确描述“完整支持文档已提供”的受控实验；后续对照应以同一道题配对比较。最终报告需保留数据来源、模型量化、提示词选择和局限性。')
    add('运行方式','h')
    add('本包根目录执行 run_local_baseline.ps1，可验证代码并按开发验证→冻结→d0 测试顺序运行。重复执行会复用成功记录，避免重复推理。轻量 ZIP 不含约 2.5GB 权重、引擎和请求缓存；异机使用先运行 scripts/setup_local.py 下载固定版本。')
    story.append(PageBreak())
    add('四、可靠性与局限性','title')
    add('数据与答案隔离','h')
    add('提示词只包含固定指令、问题和中性段落 ID/标题/正文；不包含题号、干扰数量、证据标签或标准答案。gold 仅供离线构造校验和评分。成员 1 manifest 中全部数据文件哈希一致；其 README 的整包校验值与当前文本不一致，已记录，未修改源交接包。')
    add('开发与测试分离','h')
    add('在同一前 10 道开发题上比较两个提示词，保留 EM/F1 较高的原简短提示词，再验证全部 50 道开发题并冻结。正式测试开始于冻结之后，没有按测试答案改模型、提示词或评分。小样本提示词选择仅为项目开发决策，不代表全局最优。')
    add('评分、成本与复现','h')
    add('评分严格沿用 answer 归一化：小写、去 ASCII 标点、去英语冠词、折叠空白；F1 采用词元多重集合重叠。未采用构造数据用的 NFKC 或过滤别名。成功请求 token、原响应、输入顺序、配置标识和运行命令均保留。temperature=0 不保证跨硬件位级一致。')
    ci=report['uncertainty']
    add(f"200 道测试题的 EM Wilson 95% 区间为 {ci['em_wilson_95'][0]*100:.2f}% 至 {ci['em_wilson_95'][1]*100:.2f}%；F1 按题 bootstrap 95% 区间为 {ci['f1_question_bootstrap_95'][0]*100:.2f}% 至 {ci['f1_question_bootstrap_95'][1]*100:.2f}%。后续一题多个变体不能视作多个独立问题。")
    add('结论适用范围','h')
    add('该结果不包含真实检索召回错误，不是完整 RAG 产品评测，也不是 HotpotQA 官方 test/joint 指标。严格文本评分可能惩罚别名或多余词，需保留原答案并辅以案例解释。量化小模型、过滤子集、仅 19 道 comparison 测试题、单次输出与公开数据污染均限制泛化。')
    add('案例核查发现：C. S. Lewis 与原答案 Clive Staples Lewis 指向同一实体但 EM 为 0；另有源题将工作室与创始人的过往经历混写。两者已记录在 QUALITATIVE_REVIEW.md；原题、原答案、全部 200 题分母和主指标保持不变。')
    add('来源与许可','h')
    add('HotpotQA：Yang et al. (2018)，数据与派生记录 CC BY-SA 4.0。Qwen 权重 Apache-2.0，llama.cpp MIT。固定来源、论文引用与官方许可随交接包保存。')
    add('配置标识：'+frozen['config_id'],'small')
    dest=ROOT.parent/'output/pdf/DASE7506_成员2_本地基线实验交接报告.pdf'; dest.parent.mkdir(parents=True,exist_ok=True)
    def deco(c,d):
        c.saveState(); c.setFillColor(muted); c.setFont('Head',8)
        c.drawString(51,812,'DASE7506 · 成员 2 本地基线')
        c.drawRightString(544,812,'实际结果与复现交接 | 2026-12-04')
        c.setStrokeColor(colors.HexColor('#d1dfe7')); c.line(51,800,544,800)
        c.setFont('CN',8); c.drawRightString(544,27,f'第 {d.page} 页'); c.restoreState()
    doc=SimpleDocTemplate(str(dest),pagesize=(595.276,841.89),leftMargin=45,rightMargin=45,topMargin=56,bottomMargin=49,
                          title='DASE7506 成员2：本地基线实验交接报告',author='成员2项目资料')
    doc.build(story,onFirstPage=deco,onLaterPages=deco)
    shutil.copyfile(dest,ROOT/'docs/成员2_本地基线实验交接报告.pdf')
    print('PDF handoff report written')

if __name__=='__main__': render()

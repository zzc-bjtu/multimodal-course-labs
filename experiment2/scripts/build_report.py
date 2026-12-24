#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a clean, restrained course report for Experiment 2 (no school branding).

This is the optional report generator: it is not part of the assistant runtime.
Run after installing requirements-report.txt (ReportLab) and generating
docs/evaluation.json and the screenshots in docs/screenshots/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "REPORT.pdf"
EVAL = ROOT / "docs" / "evaluation.json"
SHOTS = ROOT / "docs" / "screenshots"
FONT_DIR = Path(os.environ.get("MMA_REPORT_FONT_DIR", "C:/Windows/Fonts"))

# ---- Palette: near-monochrome type with one restrained ink-green accent. ----
BLACK = colors.black
INK = colors.HexColor("#1F252D")
DARKGRAY = colors.HexColor("#39444C")
MIDGRAY = colors.HexColor("#66747A")
ACCENT = colors.HexColor("#23515C")
ACCENT_SOFT = colors.HexColor("#718D94")
RULE = colors.HexColor("#8A9B9F")
GRID = colors.HexColor("#A9B5B8")
LIGHT = colors.HexColor("#E8EEF0")
PALE = colors.HexColor("#F4F7F8")

# ---- Fonts: 宋体 for body, 黑体 for headings, Consolas for commands ----
pdfmetrics.registerFont(TTFont("Song", str(FONT_DIR / "simsun.ttc"), subfontIndex=0))
pdfmetrics.registerFont(TTFont("Hei", str(FONT_DIR / "simhei.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONT_DIR / "consola.ttf")))
pdfmetrics.registerFontFamily("Song", normal="Song", bold="Hei", italic="Song", boldItalic="Hei")
pdfmetrics.registerFontFamily("Hei", normal="Hei", bold="Hei", italic="Hei", boldItalic="Hei")

# ---- Page geometry ----
PAGE_W, PAGE_H = A4
LM = RM = 2.4 * cm
TM = 2.15 * cm
BM = 2.05 * cm
CONTENT_W = PAGE_W - LM - RM
HEADER_Y = PAGE_H - 1.45 * cm
RULE_Y = PAGE_H - 1.63 * cm
TOP_MARGIN = PAGE_H - TM

# ---- Styles ----
base = ParagraphStyle(
    "Body",
    fontName="Song", fontSize=10.5, leading=17.2, alignment=TA_JUSTIFY,
    firstLineIndent=21, spaceAfter=4.5, wordWrap="CJK",
)
body = base
noindent = ParagraphStyle("BodyNoIndent", parent=base, firstLineIndent=0)
small = ParagraphStyle("Small", parent=base, fontSize=9.2, leading=14.2, firstLineIndent=0, textColor=DARKGRAY, spaceAfter=4)
caption = ParagraphStyle(
    "Caption", parent=base, fontName="Song", fontSize=9.0, leading=13.2,
    alignment=TA_CENTER, firstLineIndent=0, textColor=DARKGRAY,
    spaceBefore=3.4, spaceAfter=8.5, wordWrap="CJK",
)
h1 = ParagraphStyle(
    "H1", fontName="Hei", fontSize=15.2, leading=23, textColor=ACCENT,
    spaceBefore=11, spaceAfter=7.5, keepWithNext=1, wordWrap="CJK",
)
h2 = ParagraphStyle(
    "H2", parent=h1, fontSize=12.2, leading=18.3, spaceBefore=9, spaceAfter=4.5,
)
th = ParagraphStyle("TH", fontName="Hei", fontSize=9.2, leading=13.2, alignment=TA_CENTER, textColor=BLACK, wordWrap="CJK")
td = ParagraphStyle("TD", fontName="Song", fontSize=9.2, leading=13.6, textColor=BLACK, wordWrap="CJK")
td_center = ParagraphStyle("TDC", parent=td, alignment=TA_CENTER)
code = ParagraphStyle(
    "Code", fontName="Mono", fontSize=8.0, leading=11.6, textColor=BLACK,
    backColor=PALE, borderColor=GRID, borderWidth=0.4, borderPadding=5,
    spaceBefore=2.5, spaceAfter=7.5,
)

# ---- Data sanity: fail loudly if the report is rebuilt against different numbers. ----
E = json.loads(EVAL.read_text(encoding="utf-8"))
S, P, I = E["stats"], E["papers"], E["images"]
assert S == {"papers": 50, "chunks": 10576, "images": 128, "db_bytes": 41906176}, S
assert (P["n_papers"], P["exact_title_top1"], P["exact_title_top5"]) == (50, 45, 50)
assert (P["paraphrase_hit_top1"], P["paraphrase_hit_top5"]) == (20, 20)
assert P["unknown_expected_ids"] == []
assert (I["n_images"], I["images_with_labels"]) == (128, 126)
assert (I["top1_hit"], I["top5_hit"]) == (111, 125)
assert abs(I["top1_hit_rate"] - 0.881) < 1e-9 and abs(I["top5_hit_rate"] - 0.9921) < 1e-9
assert abs(I["mean_best_true_class_cosine"] - 0.2746) < 1e-9
assert len(I["first_top1_misses"]) == 15
assert set(I["unlabeled_indexed_images"]) == {"000000000250", "000000000508"}
assert set(I["orphan_label_stems_not_used"]) == {"000000000656", "000000000659"}

SHOT_FILES = [
    "01-paper-search.png", "02-image-search.png", "03-add-paper.png",
    "04-organize-demo.png", "05-organize-full-dryrun.png", "06-index-stats.png",
]
for name in SHOT_FILES:
    assert (SHOTS / name).is_file(), SHOTS / name

# ---- Reusable flowable helpers ----
def p(text: str, style=body) -> Paragraph:
    return Paragraph(text, style)


def H1(text: str) -> Paragraph:
    return Paragraph(text, h1)


def H2(text: str) -> Paragraph:
    return Paragraph(text, h2)


def grid_table(rows: list[list[str]], widths: list[float], *, center_cols: tuple[int, ...] = (), head: bool = True,
               size: float = 9.2, leading: float = 13.5) -> Table:
    """Build a simple thin-ruled table whose cells are already-safe plain text."""
    head_style = ParagraphStyle("th_local", parent=th, fontSize=size, leading=leading)
    cell_style = ParagraphStyle("td_local", parent=td, fontSize=size, leading=leading)
    center_style = ParagraphStyle("tdc_local", parent=td_center, fontSize=size, leading=leading)
    data = []
    for ri, row in enumerate(rows):
        out_row = []
        for ci, cell in enumerate(row):
            st = head_style if (head and ri == 0) else (center_style if ci in center_cols else cell_style)
            out_row.append(Paragraph(escape(str(cell)), st))
        data.append(out_row)
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0, hAlign="LEFT")
    style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, BLACK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, BLACK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, BLACK),
        ("INNERGRID", (0, 0), (-1, -1), 0.22, GRID) if head else ("GRID", (0, 0), (-1, -1), 0.28, GRID),
    ]
    if head:
        style.append(("BACKGROUND", (0, 0), (-1, 0), LIGHT))
    t.setStyle(TableStyle(style))
    return t


def figure(filename: str, caption_text: str, width: float = CONTENT_W) -> list:
    """Embed a native window screenshot at a fixed width, with its caption kept with it."""
    path = SHOTS / filename
    with PILImage.open(path) as im:
        pw, ph = im.size
    height = width * ph / pw
    img = __import__("reportlab.platypus", fromlist=["Image"]).Image(str(path), width=width, height=height)
    img.hAlign = "CENTER"
    return [KeepTogether([Spacer(1, 2), img, p(caption_text, caption)])]


def code_block(text: str) -> Preformatted:
    return Preformatted(text.strip("\n"), code)


def _decorate(canvas, doc):
    if doc.page == 1: return
    canvas.saveState()
    canvas.setFillColor(ACCENT)
    canvas.setFont("Song", 8.6)
    canvas.drawString(LM, HEADER_Y, "本地多模态文献与图像助手")
    canvas.drawRightString(PAGE_W - RM, HEADER_Y, "实验 2　·　多模态课程")
    canvas.setStrokeColor(ACCENT_SOFT)
    canvas.setLineWidth(0.5)
    canvas.line(LM, RULE_Y, PAGE_W - RM, RULE_Y)
    canvas.setFillColor(MIDGRAY)
    canvas.setFont("Song", 8.8)
    canvas.drawCentredString(PAGE_W / 2, 1.12 * cm, f"第 {doc.page} 页")
    canvas.restoreState()


story = []

# ==== Cover: plain course report title page ====
story.append(Spacer(1, 2.55 * cm))
story.append(Paragraph("多模态课程 · 实验 2", ParagraphStyle("CoverCourse", fontName="Song", fontSize=11, leading=18, alignment=TA_CENTER, textColor=MIDGRAY)))
story.append(Spacer(1, 0.55 * cm))
story.append(Paragraph("本地多模态文献与图像助手", ParagraphStyle("CoverTitle", fontName="Hei", fontSize=27, leading=39, alignment=TA_CENTER, textColor=BLACK, wordWrap="CJK")))
story.append(Spacer(1, 0.30 * cm))
story.append(Paragraph("Local Multimodal Research Library", ParagraphStyle("CoverEnglish", fontName="Song", fontSize=12.5, leading=20, alignment=TA_CENTER, textColor=MIDGRAY)))
story.append(Spacer(1, 0.78 * cm))
rule_tbl = Table([[""]], colWidths=[2.8 * cm], rowHeights=[0.045 * cm], hAlign="CENTER")
rule_tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), ACCENT), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
story.append(rule_tbl)
story.append(Spacer(1, 1.05 * cm))
meta_label = ParagraphStyle("MetaLabel", parent=base, fontName="Song", fontSize=10, leading=19, textColor=MIDGRAY, firstLineIndent=0)
meta_value = ParagraphStyle("MetaValue", parent=base, fontName="Hei", fontSize=11.2, leading=19, textColor=INK, firstLineIndent=0)
meta_rows = [
    [Paragraph("姓　　名", meta_label), Paragraph("赵致淳", meta_value)],
    [Paragraph("学　　号", meta_label), Paragraph("26110137", meta_value)],
    [Paragraph("日　　期", meta_label), Paragraph("2026 年 12 月 24 日", meta_value)],
]
meta_tbl = Table(meta_rows, colWidths=[1.55 * cm, 5.1 * cm], hAlign="CENTER")
meta_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
story.append(meta_tbl)
story.append(Spacer(1, 0.85 * cm))
story.append(Paragraph("Windows · Python 3.12 · ONNX Runtime 1.20.1 (CPU)", ParagraphStyle("CoverEnv", fontName="Mono", fontSize=8.5, leading=14, alignment=TA_CENTER, textColor=MIDGRAY)))
story.append(PageBreak())

# ==== 1. Purpose ====
story.append(H1("一、实验目的"))
story.append(p("本实验要实现一个在本机运行的 AI 文献与图像管理助手：用户用一句自然语言就能检索本地 PDF 论文；系统能按给定的主题列表为论文自动归类并移动文件；同时可以用自然语言描述检索本地图片。实验不要求从头训练模型，重点是把预训练的文本、图像嵌入模型与向量索引、文件管理连接成一个可用的命令行工作流。"))
story.append(p("通过本实验，理解文本和图像嵌入的获取与归一化、文本分块与段落级检索、文档级结果聚合、零样本主题打分，以及文件系统与持久化索引的一致更新；同时学习用真实数据、可重复脚本和诚实的评估口径检验系统，而不是只看演示样例。"))

# ==== 2. Content and requirements ====
story.append(H1("二、实验内容与要求"))
story.append(p("（1）论文语义检索。输入自然语言查询，返回相关论文列表，并给出证据文本片段与页码；<font name='Mono' size='9'>search_paper --files-only</font> 只返回相关文件路径。"))
story.append(p("（2）论文自动归类。单篇命令 <font name='Mono' size='9'>add_paper</font> 接收一个 PDF 和候选主题，自动选择最匹配的主题并把 PDF 移动到该主题子目录；批量命令 <font name='Mono' size='9'>organize_papers</font> 扫描一个目录下全部 PDF 并逐篇归档。"))
story.append(p("（3）CLIP 以文搜图。对课程提供的 COCO128 图像建索引，输入文本查询后返回最相关图像的文件路径、相似度分数与原始宽高。"))
story.append(p("（4）交付要求。实验 2 目录提供 <font name='Mono' size='9'>main.py</font> 命令行入口；README 说明功能、安装、依赖、详细用法、技术选型及局限；提交 PDF 实验报告并包含真实运行截图。数据使用课程附录的 50 篇 arXiv 论文；图像只索引 <font name='Mono' size='8.8'>coco128/images/train2017</font> 的 128 张图，不训练模型。"))

# ==== 3. Environment and data ====
story.append(H1("三、实验环境与数据"))
story.append(p("实验在一台 Windows 笔记本上完成，推理使用 CPU，模型是固定版本的 ONNX 导出，不需要 GPU 或云端 API。软件环境见表 1，模型选型见表 2。"))
rows = [
    ["项目", "环境 / 版本"],
    ["操作系统", "Windows（NT 10.0.26300）"],
    ["Python 与虚拟环境", "Python 3.12.14；项目本地 .venv"],
    ["推理与依赖", "onnxruntime 1.20.1（CPU）；numpy 2.0.2；tokenizers 0.20.3；Pillow 11.0.0；pypdf 6.21.4"],
    ["持久化与入口", "Python sqlite3 单文件数据库 .mma/index.sqlite；argparse 命令行的 main.py"],
]
t1 = grid_table(rows, [3.1 * cm, CONTENT_W - 3.1 * cm])
story.append(t1)
story.append(Spacer(1, 1.5))
story.append(Paragraph("表 1　软件环境", caption))
rows = [
    ["用途", "固定模型（本地 ONNX）", "向量 / 说明"],
    ["论文文本与主题", "intfloat/multilingual-e5-small", "384 维；query/passage 前缀；L2 归一化"],
    ["图像编码", "Xenova/clip-vit-base-patch32\nvision_model.onnx", "512 维 image embedding；Pillow 读图、EXIF 转正、RGB"],
    ["查询文本（搜图）", "sentence-transformers/\nclip-ViT-B-32-multilingual-v1", "DistilBERT 均值池化 + Dense 投影到 512 维；与 CLIP 图像塔对齐"],
]
# Replace newlines inside table cells with allowed line breaks.
rows = [[c.replace("\n", "<br/>") if i else c for c in row] for i, row in enumerate(rows)]
# grid_table escapes <br/>, so use a local variant with explicit line break via ReportLab <br/> token.
def mktable_with_br(cells):
    out = []
    for ri, row in enumerate(cells):
        rr = []
        for ci, cell in enumerate(row):
            st = ParagraphStyle("tb", parent=th if (ri == 0) else td, fontSize=8.8, leading=12.6)
            if ci == 2 and ri > 0:
                st = ParagraphStyle("tb", parent=td, fontSize=8.8, leading=12.6)
            rr.append(Paragraph(cell.replace("\n", "<br/>"), st))
        out.append(rr)
    t = Table(out, colWidths=[2.7 * cm, 6.6 * cm, CONTENT_W - 9.3 * cm], repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 4.0), ("TOPPADDING", (0, 0), (-1, -1), 3.0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0), ("LINEABOVE", (0, 0), (-1, 0), 0.8, BLACK),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, BLACK), ("LINEBELOW", (0, -1), (-1, -1), 0.8, BLACK),
                           ("INNERGRID", (0, 0), (-1, -1), 0.22, GRID), ("BACKGROUND", (0, 0), (-1, 0), LIGHT)]))
    return t
story.append(KeepTogether([mktable_with_br(rows), Spacer(1, 1.5), Paragraph("表 2　预训练模型与向量规格", caption)]))
story.append(p("数据方面，50 篇课程附录论文从 arXiv 下载为 PDF，共约 569.3 MiB；COCO128 发布包约 6.98 MB，只抽取 <font name='Mono' size='8.8'>images/train2017</font> 的 128 张 JPG 到 <font name='Mono' size='8.8'>data/images</font>，压缩包内的同 stem 标签文件只用于第六节的检查。模型和数据集的大小及 SHA-256 分别记录在 <font name='Mono' size='8.8'>scripts/model_manifest.json</font> 与 <font name='Mono' size='8.8'>dataset_manifest.json</font>；下载脚本支持断点续传和校验。完整的真实索引含 <b>50 篇论文、10,576 个文本块、128 张图像</b>，SQLite 索引文件为 41,906,176 字节（39.96 MiB）。"))

# ==== 4. Design and implementation ====
story.append(H1("四、系统设计与实现"))
story.append(H2("4.1 总体流程"))
story.append(p("<b>论文建库。</b>pypdf 逐页抽取文本并做规范化，再按约 700 字符的窗口切块，相邻窗口重叠 120 字符。每个 chunk 记录所属论文、1-based 页码与文本，经 multilingual-e5-small 编码为 384 维 float32 向量；一篇文章可有多个 chunk。"))
story.append(p("<b>文本查询。</b>查询文本加 E5 的 query 前缀后编码，与全部 chunk 向量做余弦相似度，排序后对同一篇论文只保留其最高分 chunk，因此 Top-k 是 k 篇不同的论文；返回分数、页码、片段和路径。页面摘录来自得分最高的那块，不做生成式改写。"))
story.append(p("<b>以文搜图。</b>图像经 CLIP ViT-B/32 的 vision_model 得到 512 维 image embedding；查询文本经多语言 CLIP 文本塔得到 512 维向量，两侧做 L2 归一化后以点积排序，返回路径、相似度、宽高。图题描述可以中英文混合。"))
story.append(p("<b>主题归档。</b>主题字符串先解析为列表，可选的词表扩展把主题补充为更清楚的中英文描述，再用 E5 编码主题原型。对每篇论文计算所有 chunk 与每个主题的余弦相似度，主题分为“最强 3 个 chunk 的均值 × 0.55 + 全篇 chunk 均值 × 0.45”。最高分主题作为归档目录。该分数只是排序用的启发式分数，不是概率，也没有训练分类器。"))
story.append(H2("4.2 模块划分"))
rows = [
    ["模块 / 文件", "主要职责"],
    ["main.py；mma/cli.py", "唯一入口与 argparse 子命令；参数检查；人工/JSON 输出；退出码"],
    ["mma/pdf_utils.py", "pypdf 文本抽取、清理、标题推断；按页切块与重叠"],
    ["mma/encoders.py", "三个 ONNX 会话与 tokenizer 封装；批量编码、均值池化、L2 归一化"],
    ["mma/store.py", "SQLite 表 papers / paper_chunks / images；float32 BLOB；Top-k 检索、改名、统计"],
    ["mma/topics.py", "主题解析与去重；合法目录名；提示扩展与主题打分"],
    ["mma/organizer.py", "增量索引；index_papers/index_images；add_paper；organize_papers；dry-run 与冲突处理"],
    ["scripts/", "模型/数据下载校验、可复算评估 evaluate.py、本报告生成器 build_report.py"],
]
story.append(grid_table(rows, [3.7 * cm, CONTENT_W - 3.7 * cm], size=8.9, leading=13.2))
story.append(Spacer(1, 1.5))
story.append(Paragraph("表 3　主要模块", caption))
story.append(H2("4.3 关键实现细节"))
story.append(p("<b>增量与一致性。</b>索引比较 file_size 与 mtime_ns（论文还要求已有 chunk），未变文件跳过，<font name='Mono' size='9'>--force</font> 可强制重建。文件移动成功后用 SQLite 事务把 papers.path 改到新位置；失败时回滚移动。目标重名或索引已有同一路径时自动选“名称 (2).pdf”。索引不保存绝对路径以外的状态，整个应用不依赖数据库服务。"))
story.append(p("<b>持久化。</b>papers(id, path, title, file_size, mtime_ns, page_count, chunk_count)、paper_chunks(id, paper_id, page_number, chunk_index, text, embedding) 与 images(path, width, height, embedding 等) 三张表；外键 ON DELETE CASCADE，向量用 float32 BLOB 存储，检索在 NumPy 中做矩阵乘法。当前规模只有 10,576 个 chunk 与 128 张图，暴力精确搜索足够快，不需要额外向量库。"))
story.append(p("<b>失败可控。</b>单篇索引失败会记入 failures 而不中断其他文件；add_paper 与 organize_papers 支持 <font name='Mono' size='9'>--dry-run</font>，只输出预计分数与目标；重复运行不会重复移动。纯扫描 PDF 或没有可抽取文字的 PDF 会报错（未实现 OCR）。"))

# ==== 5. Real runs and screenshots ====
story.append(PageBreak())
story.append(H1("五、实验步骤与运行结果"))
story.append(p("下面给出本次实现的真实运行结果。六张图都是在 Windows Terminal 的 PowerShell 窗口中实际运行命令后，用 Win32 PrintWindow 从该窗口取得的原始像素截图；保留了窗口标题栏和终端自动换行，没有重绘、拼接或用示意图替代。截图里的路径、分数与数量就是命令真实 stdout。演示用的索引放在 .tmp 下，主索引 .mma 与主数据 data/papers 在演示前后保持不变。"))

story.append(H2("5.1 论文语义检索"))
story.append(p("先对 50 篇 PDF 建索引，共得到 10,576 个文本块。然后运行查询 “one pass object detector predicts bounding boxes and class labels”，取 Top-5。图 1 中第一名是 YOLO（score=0.8843，第 5/10 页），其后是 DETR 0.8827、SAM 3 0.8811、Mask R-CNN 0.8810、ResNet 0.8730；每条包含标题、PDF 路径、命中页码与正文片段。查询语句没有出现 “YOLO”，返回结果是语义匹配而非字面关键词匹配。"))
story += figure("01-paper-search.png", "图 1　search_paper 的实际 Windows Terminal 窗口：查询意图为“单阶段目标检测器预测框和类别”，Top-1 为 YOLO，含分数、页码与摘录。")
story.append(p("命令行同时支持 <font name='Mono' size='9'>--top-k N</font>、<font name='Mono' size='9'>--files-only</font>（每行一个路径）与 <font name='Mono' size='9'>--json</font>（查询、分数、路径、页码等机器可读字段）。分数是归一化向量的余弦相似度，可正可负，只用于同一个索引下排序，不是概率。"))

story.append(H2("5.2 图文跨模态检索"))
story.append(p("对 data/images 的 128 张图运行 <font name='Mono' size='9'>index_images</font>，再查询 “a photo of a dog”。图 2 是真实返回的前五名：0.2781（638×640，…400.jpg）、0.2653（500×495，…490.jpg）、0.2627（640×480，…307.jpg）、0.2625（473×500，…581.jpg）、0.2614（640×426，…074.jpg）。另打开这五张 JPG 逐张目视检查，确实都能看到狗；五张图的 COCO 标签也都包含 dog。该例是定性展示，整体表现及失败样本见第六节。"))
story += figure("02-image-search.png", "图 2　search_image \"a photo of a dog\" 的实际窗口截图：返回 5 张图的分数、尺寸与路径，查询文本来自中文用户的可译英文描述。")

story.append(H2("5.3 单篇 add_paper 自动归类"))
story.append(p("为不移动主数据，把 1406.2661.pdf（Generative Adversarial Networks）复制到独立目录 data/addshot/inbox/GAN-intro.pdf，并用独立的 .tmp/addshot2 索引真实运行 add_paper。图 3 显示：Generative Models 得分 0.8492、Natural Language Processing 0.8339、Reinforcement Learning 0.8285；系统选择 Generative Models，把 PDF 移动到该主题子目录并把索引路径同步改名。命令行中的反引号是 PowerShell 的续行符，终端因此显示为三行；标题栏、回显与输出均来自实际窗口。"))
story += figure("03-add-paper.png", "图 3　add_paper 在独立演示目录上的实际终端输出：候选主题排序、选定主题以及移动后的完整路径。")

story.append(H2("5.4 organize_papers 批量归档"))
story.append(p("在另一个独立 10 篇演示目录 data/organize_shot 上运行 organize_papers，候选主题为 Computer Vision、Natural Language Processing、Multimodal Learning、Generative Models、Reinforcement Learning。为了不重复计算相同 PDF 的嵌入，这个独立索引由先前对这 10 篇实际编码得到的索引复制而来，并把索引中的文件路径重绑到新的扁平目录；文件大小与 mtime 和索引记录一致，所以截图中 newly indexed 为 0。真实结果仍是 moved: 10、already in place: 0、failures: 0，五类各 2 篇。图 4 下方随后用 tree /F /A 列出磁盘上实际的归档目录结构（用 Select-Object -Skip 3 去掉中文卷标头）。再次运行相同命令得到 moved: 0、already in place: 10，说明重复运行是幂等的；演示篇目是为展示流程而挑的明显例子，不能用来计算分类准确率。"))
story += figure("04-organize-demo.png", "图 4　organize_papers 在 10 篇独立演示数据上的真实窗口输出，以及移动后从文件系统读取的 tree /F /A 目录树。", width=CONTENT_W * 0.985)

story.append(H2("5.5 全量 50 篇只读试运行"))
story.append(p("自动主题的零样本启发式并不稳定，因此没有整体移动主数据，而是只做 --dry-run。图 5 是全部 50 篇的真实规划结果：Computer Vision 5、Natural Language Processing 11、Multimodal Learning 16、Generative Models 13、Reinforcement Learning 5；moved=0，并明确打印 “Dry run only: no files were moved”。试跑后 data/papers 仍是原始 50 个 PDF。"))
story += figure("05-organize-full-dryrun.png", "图 5　对全量 50 篇执行 organize_papers --dry-run 的实际终端窗口：只计算主题和目录，不移动任何文件。")
story.append(p("逐项查看排名可见明显错误：DETR（2005.12872）被分到 NLP，SAM（2304.02643）与 SAM 3 被分到 Generative Models，MAE（2111.06377）被分到 Multimodal Learning，RT-2 / OpenVLA / π0 / Qwen-VLA 等具身模型也被归入 Multimodal Learning；尝试加入 Robotics 主题时得票为 0，最终未采用。这些错分来自跨学科用词、主题提示的语义近邻以及“最相近主题必须选一个”的机制。因此本实验把主题归档定位为“能用的演示与辅助流程”，不是可靠的监督分类器；真实批量使用前必须先 dry-run 并备份。"))

story.append(H2("5.6 索引统计"))
story.append(p("最后运行 stats 查看主索引状态。图 6 的实际输出为 Papers: 50，chunks: 10576，images: 128，index size: 39.96 MiB；索引路径为项目内 .mma/index.sqlite。该库只包含向量、文本、路径与元数据，不含模型权重和原始 PDF；模型和数据目录均在 .gitignore 中。"))
story += figure("06-index-stats.png", "图 6　完成全部真实运行后的 main.py stats 窗口截图：50 篇论文、10,576 个文本块、128 张图，索引 39.96 MiB。")

# ==== 6. Evaluation ====
story.append(PageBreak())
story.append(H1("六、实验评估与结果分析"))
story.append(p("评估由 <font name='Mono' size='9'>scripts/evaluate.py</font> 对最终 .mma 索引和 COCO128 标签重新计算，并写入 docs/evaluation.json。下面列出的所有数值都来自这一次真实运行，不引用文献或估计值。"))
story.append(H2("6.1 论文检索"))
rows = [
    ["查询集", "hit@1", "hit@5", "如何解读"],
    ["50 条原文标题本身", "45/50\n90.0%", "50/50\n100%", "索引保持性 sanity check：标题本来就在正文中，不是语义泛化基准"],
    ["20 条作者手写改写", "20/20\n100%", "20/20\n100%", "小型 smoke test：查询和期望 ID 都是作者自己写的，不是 held-out"],
]
# custom table with line breaks, reuse simple builder by injecting <br/>
def eval_table(rows):
    out=[]
    for ri,row in enumerate(rows):
        rr=[]
        for ci,c in enumerate(row):
            st=ParagraphStyle('ev', parent=(th if ri==0 else td), fontSize=9.0, leading=13.0)
            if ci in (1,2): st=ParagraphStyle('evc', parent=td_center, fontSize=9.0, leading=13.0)
            rr.append(Paragraph(c.replace('\n','<br/>'),st))
        out.append(rr)
    t=Table(out,colWidths=[3.3*cm,2.05*cm,2.05*cm,CONTENT_W-7.4*cm],repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),
        ('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3),('LINEABOVE',(0,0),(-1,0),0.8,BLACK),
        ('LINEBELOW',(0,0),(-1,0),0.5,BLACK),('LINEBELOW',(0,-1),(-1,-1),0.8,BLACK),('INNERGRID',(0,0),(-1,-1),0.22,GRID),('BACKGROUND',(0,0),(-1,0),LIGHT)]))
    return t
story.append(eval_table(rows))
story.append(Spacer(1, 1.5))
story.append(Paragraph("表 4　论文 E5 检索检查", caption))
story.append(p("标题查询 Top-1 未命中的 5 篇（原论文 → 实际 Top-1）是：ViT → V-JEPA 2.1；Attention Is All You Need → Sentence-BERT；Llama 3 → V-JEPA 2；Qwen3 → Qwen3-VL；RT-2 → OpenVLA。这些结果语义相邻但不是同一篇论文，说明“标题自检”不能当作推荐准确率。20 条手写改写全部命中，但样本小、由作者构造、没有留出集，不能外推为普遍效果；JSON 中 unknown_expected_ids 为空。"))
story.append(p("工程耗时（同一台 CPU 机器、50 篇 10,576 chunk 的索引）：编码 50 条标题 428.4 ms，50 次标题查询合计 6371.1 ms；20 条改写的编码加检索 2889.9 ms。这些是评测循环里的实测墙钟值（含查询编码），不是精确微基准，也不能与 GPU 或其他实现直接比较。"))

story.append(H2("6.2 图像零样本一致性"))
rows = [
    ["指标", "结果", "说明"],
    ["有可用同 stem 标签的图", "126 / 128", "两张 index 图无标签被排除：000000000250、000000000508；不替它们猜标签"],
    ["Top-1 命中", "111 / 126 = 88.10%", "按 COCO80 类别名作 80 个英文 prompt，预测类别属于该图 archive 标签集合即命中"],
    ["Top-5 命中", "125 / 126 = 99.21%", "5 个预测类别有一个在标签集合中即命中；多标签使该口径偏宽松"],
    ["最佳真实类别平均余弦", "0.2746", "对每张有标签图取所有真实类别中的最高相似度后求平均"],
]
story.append(grid_table(rows, [3.4 * cm, 3.6 * cm, CONTENT_W - 7.0 * cm], size=8.9, leading=13.2))
story.append(Spacer(1, 1.5))
story.append(Paragraph("表 5　COCO128 类别零样本一致性检查", caption))
story.append(p("检查规则是：用 COCO80 类别名生成 “a photo of a <class>” 共 80 个文本 prompt，与 128 张已索引图像的向量比较；若 Top-1 预测类别出现在该图同 stem 的 COCO 框标签中记为命中。126 张图有同 stem 标签；另有 2 个孤儿标签（000000000656、000000000659）没有对应图像，未使用。命中判定允许多标签中的任意一个，因而口径比单标签宽松。15 个 Top-1 未命中全部保留在 JSON：例如 000000000042.jpg 真实含 dog，最高 prompt 却是 tennis racket；000000000073.jpg 是 motorcycle 被判为 bicycle；000000000133.jpg 含 bed/teddy bear 却被判为 skis。可见 Top-5 的高数值很大程度来自宽松的多标签与 126 张的小样本，并不表示通用视觉能力。图像部分也同样没有人工金标、置信区间或显著性检验。"))
story.append(p("<b>小结。</b>检索主干、增量索引、CLIP 跨模态检索、单篇与批量归档都已跑通，并有 25 个单元测试和可重算的 JSON 支撑。论文检索在小规模检查上较好，以文搜图有合理效果；自动主题归档是最弱环节，只能作启发式辅助。若要得到更可信的结论，需要人工标注的独立验证集、主题分类的校准或标注训练集、OCR 以及更大规模索引。"))

# ==== 7. Limitations ====
story.append(H1("七、问题与局限"))
story.append(p("<b>1．主题归档是零样本启发式，可靠性有限。</b>跨学科论文、主题多义词与提示扩展的语义近邻都会导致错分；全量 dry-run 已有 DETR→NLP、SAM→Generative Models、MAE→Multimodal Learning 等明显错误。10 篇演示是人为选出的清晰例子，只证明“能移动、能改名、索引会更新”，不是准确率评估。严禁在未备份、未 dry-run 的真实文献库上直接批量移动。"))
story.append(p("<b>2．评估不是独立大样本。</b>原文标题本来就在被索引文本中，只能检查索引是否保持；20 条改写和 20 个期望 ID 都是作者自己写的，不是 held-out。126 张 COCO128 图只有粗类、多标签信息，可能有缺标或同 stem 缺失；没有人工金标、置信区间或显著性检验，不能外推或宣称 SOTA。"))
story.append(p("<b>3．余弦相似度不是概率。</b>0.2781 的狗图和 0.8843 的论文分数不在同一尺度，甚至同一模型的不同查询间也不能直接比较；它们只在同一索引的排序中有意义。对 dog 图 Top-5 的目视核对仅是一个定性成功例；15 个 Top-1 误判被保留。CLIP 检索是整图全局嵌入，不做目标检测、OCR 或局部定位。"))
story.append(p("<b>4．PDF 只处理有文本层的文件。</b>纯扫描件需要 OCR，本项目未实现；复杂公式、表格、双栏排版可能抽取错乱。每个 chunk 约 700 字符，长论文用“最佳 chunk”代表全篇，可能漏掉只在别的段落出现的关键证据。"))
story.append(p("<b>5．规模与可迁移性。</b>NumPy 暴力点积适合当前 10,576 个 chunk 与 128 张图；若上百万 chunk 或高并发，应改用 ANN 索引、数据库向量/FTS 扩展。上游 arXiv 镜像可能超时限流（本项目实际遇到并重试过）；模型约 1.29 GiB，数据 PDF 约 569 MiB，已从仓库排除。只在 Windows + Python 3.12 + CPU 验证；其他系统需确认字体与路径。"))

# ==== 8. Summary ====
story.append(H1("八、实验总结"))
story.append(p("本实验完成了一个本地可运行的 AI 文献与图像管理助手：50 篇论文被切成 10,576 个文本块，与 128 张图的向量一起存入 SQLite；search_paper 能返回相关论文的页码与段落，search_image 用 CLIP 文本塔实现以文搜图，add_paper 和 organize_papers 能把演示目录的 PDF 移入主题子目录，--files-only 与 --json 也可用。最终验证中 25 个 unittest 全部通过，compileall 无错误，pip check 未发现依赖冲突。"))
story.append(p("最大的体会是“跑通演示”不等于“效果可靠”：我们的 CLIP 狗查询 Top-5 目视全对，但严格的 COCO 类检查仍有 15 个 Top-1 错；论文标题检索看起来有 90%，换个说法的手写评估只有小样本且非独立；主题归档甚至会把 DETR 分进 NLP。因此报告把成功截图和失败案例一起保留，并说明指标的口径。今后可增加人工标注的独立验证集、主题校准或分类器、OCR 和跨平台测试；在系统设计上，本实验也让我理解了把文本、图像和主题放进同一套向量与持久化抽象的简洁性，以及文件系统与索引一致性、dry-run 和错误汇总对实际可用性的重要性。"))

# ==== 9. Reproduction ====
story.append(H1("九、复现与验证"))
story.append(p("在 experiment2 目录激活已安装依赖的虚拟环境后，可按下面的顺序重建模型/数据之外的索引并复算评估。模型与数据下载、每个子命令的完整参数见 README.md；所有路径为相对 experiment2 目录的路径。"))
story.append(code_block(r"""
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\download_models.py
.venv\Scripts\python.exe scripts\download_dataset.py --workers 4
.venv\Scripts\python.exe main.py index_papers data\papers
.venv\Scripts\python.exe main.py index_images data\images
.venv\Scripts\python.exe main.py stats
.venv\Scripts\python.exe main.py search_paper `
  "one pass object detector predicts bounding boxes and class labels" `
  --top-k 5
.venv\Scripts\python.exe main.py search_image "a photo of a dog" --top-k 5
.venv\Scripts\python.exe scripts\evaluate.py --out docs\evaluation.json
.venv\Scripts\python.exe -m unittest discover -s tests -v
"""))
story.append(p("最后验证结果：25 个测试通过（Ran 25 tests ... OK），python -m compileall 无错误，python -m pip check 报告 No broken requirements found。可选安装 requirements-report.txt 的 ReportLab 后运行 scripts/build_report.py 重建本报告；reportlab 仅为报告排版工具，不是运行应用依赖。六张真实截图由 docs/screenshots 保存；数据、模型和 .venv 被 .gitignore 排除。"))


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4, leftMargin=LM, rightMargin=RM, topMargin=TM, bottomMargin=BM,
        title="本地多模态文献与图像助手｜实验 2 报告",
        author="赵致淳", subject="多模态课程实验2：语义检索、主题归档与 CLIP 以文搜图",
        creator="scripts/build_report.py",
    )
    doc.build(story, onFirstPage=_decorate, onLaterPages=_decorate)
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

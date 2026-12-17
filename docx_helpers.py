"""
Word（.docx）学术排版辅助工具模块（基于 python-docx）。

【模块作用】：
负责克隆研究生课程论文模板 `template.docx` 的页面设置、页眉页脚、封面表格，
并提供统一的标题、正文（宋体 + Times New Roman，小四 12pt，固定行距 20pt，首行缩进 2 字符）、
居中高清插图与公式、标准学术三线表以及 GB/T 7714 悬挂缩进参考文献的写入函数。
"""

from __future__ import annotations

import os
from typing import List, Optional

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
import lxml.etree as ET
import latex2mathml.converter


def set_run_font(run, cn_font: str = "宋体", en_font: str = "Times New Roman", size_pt: float = 12.0, bold: bool = False, italic: bool = False, color: Optional[RGBColor] = None):
    """同时设置 Word 文本片段（Run）的中文字体（eastAsia）与西文字体（ascii/hAnsi），防止中文回退成默认字体。"""
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:cs"), en_font)
    rFonts.set(qn("w:eastAsia"), cn_font)


def init_from_template(template_path: str, paper_title: str, cover_date: str = "二○二六年 十二 月") -> Document:
    """
    加载课程论文 Word 模板，自动更新封面表格中的论文题目和日期，
    并清空封面之后的所有旧正文元素，同时完整保留页面属性 sectPr（页眉、页脚、页边距、A4 纸张）。
    """
    doc = Document(template_path)

    # Update Cover Table (Table 0)
    cover = doc.tables[0]
    # Row 1 Cell 2: Paper Title (keep underline style!)
    title_cell = cover.rows[1].cells[2]
    for p in title_cell.paragraphs:
        p.clear()
    p0 = title_cell.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p0.add_run(paper_title)
    set_run_font(r_title, cn_font="宋体", en_font="Times New Roman", size_pt=14.0, bold=True)
    r_title.underline = True

    # Row 9 Cell 0: Date
    date_cell = cover.rows[9].cells[0]
    for p in date_cell.paragraphs:
        p.clear()
    pd = date_cell.paragraphs[0]
    pd.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_date = pd.add_run(cover_date)
    set_run_font(r_date, cn_font="宋体", en_font="Times New Roman", size_pt=15.0, bold=False)

    # Remove all body elements after Table 0 except sectPr
    body = doc.element.body
    cover_el = cover._tbl
    found_cover = False
    to_remove = []
    for child in list(body):
        if child is cover_el:
            found_cover = True
            continue
        if found_cover and child.tag != qn("w:sectPr"):
            to_remove.append(child)
    for el in to_remove:
        body.remove(el)

    return doc


def add_page_break(doc: Document):
    """插入分页符（例如封面结束后另起一页开始正文）。"""
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    run.add_break(WD_BREAK.PAGE)


def add_paper_title(doc: Document, title: str):
    """插入居中加粗的论文主标题（Heading 1，黑体三号 16pt）。"""
    p = doc.add_paragraph(style=doc.styles["Heading 1"])
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run(title)
    set_run_font(r, cn_font="黑体", en_font="Times New Roman", size_pt=16.0, bold=True)
    return p


def add_h2(doc: Document, text: str):
    """插入一级章标题（Heading 2，黑体四号 14pt）。"""
    p = doc.add_paragraph(style=doc.styles["Heading 2"])
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    set_run_font(r, cn_font="黑体", en_font="Times New Roman", size_pt=14.0, bold=True)
    return p


def add_h3(doc: Document, text: str):
    """插入二级节标题（Heading 3，黑体小四 12pt）。"""
    p = doc.add_paragraph(style=doc.styles["Heading 3"])
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_run_font(r, cn_font="黑体", en_font="Times New Roman", size_pt=12.0, bold=True)
    return p


def add_body_p(doc: Document, text: str, bold_prefix: Optional[str] = None, first_indent_pt: float = 24.0):
    """插入标准正文段落（两端对齐、首行缩进 24pt 即 2 字符、行距 20pt；可选带加粗段首小标题 bold_prefix）。"""
    p = doc.add_paragraph(style=doc.styles["Normal"])
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Pt(first_indent_pt)
    p.paragraph_format.line_spacing = Pt(20.0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        set_run_font(rb, cn_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=True)
    r = p.add_run(text)
    set_run_font(r, cn_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=False)
    return p


def add_figure(doc: Document, img_path: str, caption: str, width_inches: float = 5.65):
    """居中插入高清插图及下方五号（10.5pt）图题，并设置 keep_with_next 防止图片和图题跨页分离。"""
    assert os.path.exists(img_path), f"Missing figure: {img_path}"
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Pt(0)
    p_img.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(img_path, width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.first_line_indent = Pt(0)
    p_cap.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    set_run_font(rc, cn_font="宋体", en_font="Times New Roman", size_pt=10.5, bold=False)


def add_equation(doc: Document, eq_path: str, width_inches: float = 5.45):
    """居中插入由 `render_equations.py` 渲染的高清 LaTeX 公式图片。"""
    assert os.path.exists(eq_path), f"Missing equation image: {eq_path}"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run()
    run.add_picture(eq_path, width=Inches(width_inches))


_MML2OMML_XSLT = None
_OMML_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def _get_mml2omml_xslt():
    """加载并缓存 Microsoft Office 自带的 MathML -> OMML 转换样式表。"""
    global _MML2OMML_XSLT
    if _MML2OMML_XSLT is not None:
        return _MML2OMML_XSLT
    candidates = [
        r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL",
        r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL",
        r"C:\Program Files\Microsoft Office\Office16\MML2OMML.XSL",
        r"C:\Program Files (x86)\Microsoft Office\Office16\MML2OMML.XSL",
    ]
    for path in candidates:
        if os.path.exists(path):
            _MML2OMML_XSLT = ET.XSLT(ET.parse(path))
            return _MML2OMML_XSLT
    raise FileNotFoundError("未找到 Microsoft Office 的 MML2OMML.XSL，无法转换原生公式。")


def add_omml_equation(doc: Document, latex_str: str, eq_num: str = "", content_width_in: float = 5.77):
    """将 LaTeX 公式转为 Word 原生可编辑 OMML 公式（居中显示 + 右侧编号对齐）。"""
    raw_tex = latex_str.strip().strip("$").strip()
    mml = latex2mathml.converter.convert(raw_tex)
    omath = _get_mml2omml_xslt()(ET.fromstring(mml.encode("utf-8"))).getroot()

    omath_para = ET.Element(f"{{{_OMML_NS}}}oMathPara", nsmap={"m": _OMML_NS})
    omath_para_pr = ET.SubElement(omath_para, f"{{{_OMML_NS}}}oMathParaPr")
    jc = ET.SubElement(omath_para_pr, f"{{{_OMML_NS}}}jc")
    jc.set(f"{{{_OMML_NS}}}val", "center")
    omath_para.append(omath)

    if not eq_num:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        p._p.append(omath_para)
        return

    side_w = 0.56
    mid_w = max(content_width_in - 2 * side_w, 3.5)
    col_widths = [side_w, mid_w, side_w]

    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    old_b = tblPr.find(qn("w:tblBorders"))
    if old_b is not None:
        tblPr.remove(old_b)
    tblPr.append(tblBorders)

    row = tbl.rows[0]
    for idx, w in enumerate(col_widths):
        cell = row.cells[idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell.width = Inches(w)
        set_cell_margins(cell, top=40, bottom=40, left=0, right=0)
        p = cell.paragraphs[0]
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        if idx == 1:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p._p.append(omath_para)
        elif idx == 2:
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            r = p.add_run(eq_num)
            set_run_font(r, cn_font="宋体", en_font="Times New Roman", size_pt=12.0, bold=False)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    """底层 XML 操作：精确控制 Word 表格单元格四条边框的线型、粗细与颜色（用于构造三线表）。"""
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge, spec in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        if spec is None:
            continue
        el = tcBorders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            tcBorders.append(el)
        el.set(qn("w:val"), spec[0])
        el.set(qn("w:sz"), str(spec[1]))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), spec[2])


def set_cell_shading(cell, fill_hex: str):
    """底层 XML 操作：设置单元格背景填充色（如表头淡蓝底纹）。"""
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=70, bottom=70, left=90, right=90):
    """底层 XML 操作：设置单元格上下左右内边距（单位 dxa），避免文字紧贴表格线。"""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_three_line_table(
    doc: Document,
    caption: str,
    headers: List[str],
    rows: List[List[str]],
    col_widths: Optional[List[float]] = None,
    bold_rows: Optional[List[int]] = None,
):
    """插入标准学术三线表（上方居中黑体表题 + 粗顶线/细栏目线/粗底线，无竖线；bold_rows 可高亮重点行）。"""
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.first_line_indent = Pt(0)
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.keep_with_next = True
    rc = p_cap.add_run(caption)
    set_run_font(rc, cn_font="黑体", en_font="Times New Roman", size_pt=10.5, bold=True)

    n_rows = 1 + len(rows)
    n_cols = len(headers)
    tbl = doc.add_table(rows=n_rows, cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Clear default table borders
    tblPr = tbl._tbl.tblPr
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    old_b = tblPr.find(qn("w:tblBorders"))
    if old_b is not None:
        tblPr.remove(old_b)
    tblPr.append(tblBorders)

    bold_row_set = set(bold_rows or [])

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    for c_i, text in enumerate(headers):
        cell = hdr_row.cells[c_i]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        set_cell_shading(cell, "F1F5F9")
        set_cell_borders(
            cell,
            top=("single", 12, "1E293B"),
            bottom=("single", 6, "1E293B"),
            left=("none", 0, "auto"),
            right=("none", 0, "auto"),
        )
        if col_widths:
            cell.width = Inches(col_widths[c_i])
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = Pt(15.0)
        r = p.add_run(text)
        set_run_font(r, cn_font="宋体", en_font="Times New Roman", size_pt=10.0, bold=True)

    # Data rows
    for r_i, row_vals in enumerate(rows):
        row = tbl.rows[r_i + 1]
        is_last = (r_i == len(rows) - 1)
        is_bold = (r_i in bold_row_set)
        for c_i, val in enumerate(row_vals):
            cell = row.cells[c_i]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=60, bottom=60, left=80, right=80)
            if is_bold:
                set_cell_shading(cell, "EFF6FF")
            set_cell_borders(
                cell,
                top=("none", 0, "auto"),
                bottom=("single", 12, "1E293B") if is_last else ("none", 0, "auto"),
                left=("none", 0, "auto"),
                right=("none", 0, "auto"),
            )
            if col_widths:
                cell.width = Inches(col_widths[c_i])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = Pt(15.0)
            r = p.add_run(val)
            set_run_font(r, cn_font="宋体", en_font="Times New Roman", size_pt=9.8, bold=is_bold)

    # Small spacer after table
    sp = doc.add_paragraph()
    sp.paragraph_format.first_line_indent = Pt(0)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def add_reference(doc: Document, ref_text: str):
    """插入单条参考文献段落（五号 10.5pt，左缩进 + 首行悬挂缩进，对齐编号 [1]..[32]）。"""
    p = doc.add_paragraph(style=doc.styles["Normal"])
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Pt(22)
    p.paragraph_format.first_line_indent = Pt(-22)
    p.paragraph_format.line_spacing = Pt(18.0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(ref_text)
    set_run_font(r, cn_font="宋体", en_font="Times New Roman", size_pt=10.5, bold=False)

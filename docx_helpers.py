"""
Clean python-docx helper utilities that strictly preserve the template styling of
`/home/antigravity/学号+姓名.docx` (Graduate Course Paper format):
- Cover page table (Table 0) preserved intact with title/date updated
- Headers, footers, A4 page size, margins preserved via original sectPr
- Heading styles (`2` = Paper Title, `3` = Chapter Heading, `4` = Section/Subsection Heading)
- Normal body text (`1`): 宋体 + Times New Roman, 12pt, 20pt exact line spacing, 2-char first-line indent
- Native Word academic three-line tables (三线表)
- Centered high-DPI figures & equations with proper captions
- GB/T 7714 reference paragraphs
"""

from __future__ import annotations

import os
from typing import List, Optional

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


def set_run_font(run, cn_font: str = "宋体", en_font: str = "Times New Roman", size_pt: float = 12.0, bold: bool = False, italic: bool = False, color: Optional[RGBColor] = None):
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
    Load the graduate course paper template, update the cover table title & date,
    and clear all body elements after the cover table while preserving sectPr
    (headers, footers, margins, page size).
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
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    run.add_break(WD_BREAK.PAGE)


def add_paper_title(doc: Document, title: str):
    p = doc.add_paragraph(style=doc.styles["Heading 1"])
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run(title)
    set_run_font(r, cn_font="黑体", en_font="Times New Roman", size_pt=16.0, bold=True)
    return p


def add_h2(doc: Document, text: str):
    p = doc.add_paragraph(style=doc.styles["Heading 2"])
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    set_run_font(r, cn_font="黑体", en_font="Times New Roman", size_pt=14.0, bold=True)
    return p


def add_h3(doc: Document, text: str):
    p = doc.add_paragraph(style=doc.styles["Heading 3"])
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_run_font(r, cn_font="黑体", en_font="Times New Roman", size_pt=12.0, bold=True)
    return p


def add_body_p(doc: Document, text: str, bold_prefix: Optional[str] = None, first_indent_pt: float = 24.0):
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
    assert os.path.exists(img_path), f"Missing figure: {img_path}"
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Pt(0)
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(img_path, width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.first_line_indent = Pt(0)
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    set_run_font(rc, cn_font="宋体", en_font="Times New Roman", size_pt=10.5, bold=False)


def add_equation(doc: Document, eq_path: str, width_inches: float = 5.45):
    assert os.path.exists(eq_path), f"Missing equation image: {eq_path}"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run()
    run.add_picture(eq_path, width=Inches(width_inches))


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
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
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=70, bottom=70, left=90, right=90):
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
    """Add an academic three-line table (三线表) with centered title above."""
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
    p = doc.add_paragraph(style=doc.styles["Normal"])
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Pt(22)
    p.paragraph_format.first_line_indent = Pt(-22)
    p.paragraph_format.line_spacing = Pt(18.0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(ref_text)
    set_run_font(r, cn_font="宋体", en_font="Times New Roman", size_pt=10.5, bold=False)

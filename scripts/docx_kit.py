# -*- coding: utf-8 -*-
"""DOCX 排版工具：中文字体、三线表、图表题注等。"""
from __future__ import annotations

from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


def set_run(run, size=12, bold=False, cn="宋体", en="Times New Roman", color=None):
    run.font.name = en
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cn)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    return run


def para(doc, text="", size=12, bold=False, cn="宋体", en="Times New Roman",
         indent=True, align="left", space_before=0, space_after=0, line_spacing=1.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    p.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "right": WD_ALIGN_PARAGRAPH.RIGHT}[align]
    if text:
        set_run(p.add_run(text), size=size, bold=bold, cn=cn, en=en)
    return p


def h1(doc, text):
    return para(doc, text, size=14, bold=True, cn="黑体", indent=False,
                space_before=12, space_after=6, line_spacing=1.4)


def h2(doc, text):
    return para(doc, text, size=12, bold=True, cn="黑体", indent=False,
                space_before=6, space_after=3, line_spacing=1.4)


def caption(doc, text):
    return para(doc, text, size=10.5, cn="宋体", indent=False, align="center",
                space_before=3, space_after=6, line_spacing=1.15)


def _set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        tag = f"w:{edge}"
        el = borders.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            borders.append(el)
        if spec is None:
            el.set(qn("w:val"), "nil")
        else:
            sz, color = spec
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)


def table(doc, header, rows, col_widths=None, font_size=10.5, first_col_left=False):
    """三线表：顶线与底线加粗，表头下方细线，无竖线。"""
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    hdr = t.rows[0].cells
    for i, text in enumerate(header):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        set_run(p.add_run(str(text)), size=font_size, bold=True)
        _set_cell_borders(hdr[i], top=(12, "000000"), bottom=(6, "000000"))
    for row in rows:
        cells = t.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (first_col_left and i == 0) else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            set_run(p.add_run(str(text)), size=font_size)
            _set_cell_borders(cells[i])
    for cell in t.rows[-1].cells:
        _set_cell_borders(cell, bottom=(12, "000000"))
    if col_widths:
        for row in t.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Cm(w)
    return t


def picture(doc, path, width_cm=14.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    return p


def page_break(doc):
    from docx.enum.text import WD_BREAK
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def setup_document(doc, margin_cm=2.54):
    from docx.shared import Cm as _Cm
    s = doc.sections[0]
    s.page_width = _Cm(21.0)
    s.page_height = _Cm(29.7)
    s.top_margin = _Cm(margin_cm)
    s.bottom_margin = _Cm(margin_cm)
    s.left_margin = _Cm(3.0)
    s.right_margin = _Cm(3.0)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    return doc

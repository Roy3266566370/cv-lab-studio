"""生成《CV-Lab Studio 算法讲解手册》Word 文档。

用法：python scripts/algorithm_doc/build.py
依赖：python-docx、graphviz（Python 包 + 系统 dot 命令）
输出：docs/CV-Lab算法讲解手册.docx
"""
from __future__ import annotations

import datetime as _dt
import io
import re
import sys
from pathlib import Path

import graphviz
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from content_intro import INTRO_BLOCKS, OVERVIEW_FLOW  # noqa: E402
from content_m1_m2 import MODULES as MODS_A  # noqa: E402
from content_m3_m4 import MODULES as MODS_B  # noqa: E402
from content_m5_m6 import MODULES as MODS_C  # noqa: E402

ROOT = HERE.parent.parent
OUT = ROOT / 'docs' / 'CV-Lab算法讲解手册.docx'

FONT_CN = 'Microsoft YaHei'
FONT_MATH = 'Cambria Math'
C_PRIMARY = RGBColor(0x43, 0x38, 0xCA)
C_TEXT = RGBColor(0x1F, 0x29, 0x37)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)

# ---------------------------------------------------------------- 流程图
NODE_STYLE = {
    'io': dict(shape='box', style='rounded,filled', fillcolor='#E0E7FF', color='#6366F1'),
    'op': dict(shape='box', style='rounded,filled', fillcolor='#FFFFFF', color='#94A3B8'),
    'key': dict(shape='box', style='rounded,filled,bold', fillcolor='#EDE9FE', color='#7C3AED'),
    'dec': dict(shape='diamond', style='filled', fillcolor='#FEF3C7', color='#D97706'),
    'out': dict(shape='box', style='rounded,filled', fillcolor='#D1FAE5', color='#059669'),
    'data': dict(shape='cylinder', style='filled', fillcolor='#F1F5F9', color='#64748B'),
    'bad': dict(shape='box', style='rounded,filled', fillcolor='#FFE4E6', color='#E11D48'),
}


def render_flow(flow: dict) -> bytes:
    g = graphviz.Digraph(format='png')
    g.attr(rankdir=flow.get('dir', 'TB'), dpi='200', nodesep='0.35', ranksep='0.38',
           fontname=FONT_CN, bgcolor='white', pad='0.15')
    g.attr('node', fontname=FONT_CN, fontsize='12', margin='0.18,0.08', penwidth='1.4',
           fontcolor='#1F2937')
    g.attr('edge', fontname=FONT_CN, fontsize='10', color='#64748B', fontcolor='#475569',
           arrowsize='0.75', penwidth='1.2')
    for nid, label, kind in flow['nodes']:
        g.node(nid, label, **NODE_STYLE[kind])
    for e in flow.get('edges', []):
        a, b, *rest = e
        attrs = {}
        if rest:
            attrs['label'] = ' ' + rest[0] + ' '
        if len(rest) > 1:
            attrs.update(rest[1])
        g.edge(a, b, **attrs)
    for chain in flow.get('chains', []):
        for a, b in zip(chain, chain[1:]):
            g.edge(a, b)
    for same in flow.get('same', []):
        with g.subgraph() as s:
            s.attr(rank='same')
            for n in same:
                s.node(n)
    return g.pipe()


# ---------------------------------------------------------------- 排版工具
def set_cell_shading(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tc_pr.append(shd)


def set_cell_borders(cell, color: str, left_only: bool = False) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement('w:tcBorders')
    for side in ('top', 'left', 'bottom', 'right'):
        el = OxmlElement(f'w:{side}')
        if left_only and side != 'left':
            el.set(qn('w:val'), 'nil')
        else:
            el.set(qn('w:val'), 'single')
            el.set(qn('w:sz'), '24' if left_only else '6')
            el.set(qn('w:color'), color)
        borders.append(el)
    tc_pr.append(borders)


def set_run_font(run, name: str = FONT_CN, size: float | None = None, bold: bool | None = None,
                 color: RGBColor | None = None, italic: bool | None = None) -> None:
    run.font.name = name
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.find(qn('w:rFonts'))
    if r_fonts is None:
        r_fonts = OxmlElement('w:rFonts')
        r_pr.append(r_fonts)
    for attr in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        r_fonts.set(qn(attr), name if name != FONT_MATH or attr != 'w:eastAsia' else FONT_CN)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


INLINE_RE = re.compile(r'(\*\*.+?\*\*|`.+?`)')


def add_rich_text(paragraph, text: str, size: float = 10.5, color: RGBColor = C_TEXT) -> None:
    """支持 **加粗** 与 `公式/代码` 两种行内标记。"""
    for part in INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            r = paragraph.add_run(part[2:-2])
            set_run_font(r, size=size, bold=True, color=C_PRIMARY)
        elif part.startswith('`') and part.endswith('`'):
            r = paragraph.add_run(part[1:-1])
            set_run_font(r, name=FONT_MATH, size=size, color=RGBColor(0x0F, 0x76, 0x6E))
        else:
            r = paragraph.add_run(part)
            set_run_font(r, size=size, color=color)


def para_spacing(p, before: float = 0, after: float = 6, line: float = 1.45) -> None:
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line


class Builder:
    def __init__(self) -> None:
        self.doc = Document()
        self.fig_no = 0
        self.chapter = 0
        self._setup()

    # ---------------- 基础样式
    def _setup(self) -> None:
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Cm(21), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.3)
        sec.top_margin = Cm(2.2)
        sec.bottom_margin = Cm(2.0)

        normal = self.doc.styles['Normal']
        normal.font.name = FONT_CN
        normal.font.size = Pt(10.5)
        normal.element.rPr.rFonts.set(qn('w:eastAsia'), FONT_CN)

        for lvl, size, color in ((1, 18, C_PRIMARY), (2, 14.5, C_TEXT), (3, 12, C_PRIMARY)):
            st = self.doc.styles[f'Heading {lvl}']
            st.font.name = FONT_CN
            st.font.size = Pt(size)
            st.font.bold = True
            st.font.color.rgb = color
            r_pr = st.element.get_or_add_rPr()
            r_fonts = r_pr.find(qn('w:rFonts'))
            if r_fonts is None:
                r_fonts = OxmlElement('w:rFonts')
                r_pr.append(r_fonts)
            for attr in ('w:ascii', 'w:hAnsi', 'w:eastAsia'):
                r_fonts.set(qn(attr), FONT_CN)
            pf = st.paragraph_format
            pf.space_before = Pt({1: 6, 2: 16, 3: 10}[lvl])
            pf.space_after = Pt({1: 12, 2: 8, 3: 4}[lvl])
            pf.keep_with_next = True

        # 打开文档时提示更新目录域
        settings = self.doc.settings.element
        upd = OxmlElement('w:updateFields')
        upd.set(qn('w:val'), 'true')
        settings.append(upd)

        # 页脚页码
        footer_p = sec.footer.paragraphs[0]
        footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._add_field(footer_p, 'PAGE')

    def _add_field(self, paragraph, instr: str) -> None:
        run = paragraph.add_run()
        set_run_font(run, size=9, color=C_MUTED)
        for tag, text in (('begin', None), ('instr', instr), ('separate', None), ('end', None)):
            if tag == 'instr':
                el = OxmlElement('w:instrText')
                el.set(qn('xml:space'), 'preserve')
                el.text = text
            else:
                el = OxmlElement('w:fldChar')
                el.set(qn('w:fldCharType'), tag)
            run._r.append(el)

    # ---------------- 封面与目录
    def cover(self, entry_count: int) -> None:
        for _ in range(6):
            self.doc.add_paragraph()
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run('CV-Lab Studio'), size=16, bold=True, color=C_MUTED)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para_spacing(p, after=10)
        set_run_font(p.add_run('计算机视觉算法讲解手册'), size=30, bold=True, color=C_PRIMARY)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run(f'CH1–CH8 · 课程概论与 {entry_count} 个网页实验'), size=13, color=C_TEXT)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run('按网页顺序查阅流程图、原理和实验观察指南'), size=11, color=C_MUTED)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para_spacing(p, before=96, after=0)
        set_run_font(p.add_run(_dt.date.today().strftime('%Y 年 %m 月')), size=11, color=C_MUTED)

        h = self.doc.add_paragraph()
        h.paragraph_format.page_break_before = True
        para_spacing(h, after=12)
        set_run_font(h.add_run('目  录'), size=18, bold=True, color=C_PRIMARY)
        p = self.doc.add_paragraph()
        run = p.add_run()
        for tag, text in (('begin', None), ('instr', 'TOC \\o "1-2" \\h \\z \\u'), ('separate', None)):
            if tag == 'instr':
                el = OxmlElement('w:instrText')
                el.set(qn('xml:space'), 'preserve')
                el.text = text
            else:
                el = OxmlElement('w:fldChar')
                el.set(qn('w:fldCharType'), tag)
            run._r.append(el)
        t = p.add_run('（打开文档时选择“是”即可自动生成目录；若未生成，请右键此处 → 更新域。）')
        set_run_font(t, size=10, color=C_MUTED)
        end = OxmlElement('w:fldChar')
        end.set(qn('w:fldCharType'), 'end')
        p.add_run()._r.append(end)

    # ---------------- 内容块
    def heading(self, text: str, level: int, *, start_page: bool = False) -> None:
        heading = self.doc.add_heading(text, level=level)
        if start_page:
            heading.paragraph_format.page_break_before = True

    def para(self, text: str) -> None:
        p = self.doc.add_paragraph()
        para_spacing(p)
        p.paragraph_format.first_line_indent = Pt(21)
        add_rich_text(p, text)

    def formula(self, text: str) -> None:
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = tbl.cell(0, 0)
        set_cell_shading(cell, 'F5F7FF')
        set_cell_borders(cell, 'C7D2FE')
        lines = text.split('\n')
        for i, line in enumerate(lines):
            p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para_spacing(p, before=3 if i == 0 else 0, after=3, line=1.3)
            set_run_font(p.add_run(line), name=FONT_MATH, size=11.5, color=RGBColor(0x1E, 0x1B, 0x4B))
        self._gap(4)

    def bullets(self, items, ordered: bool = False) -> None:
        for i, item in enumerate(items, 1):
            p = self.doc.add_paragraph()
            para_spacing(p, after=3)
            p.paragraph_format.left_indent = Cm(0.9)
            p.paragraph_format.first_line_indent = Cm(-0.55)
            mark = f'{i}. ' if ordered else '•  '
            set_run_font(p.add_run(mark), size=10.5, bold=ordered, color=C_PRIMARY)
            add_rich_text(p, item)
        self._gap(2)

    def note(self, title: str, text: str, color: str = '7C3AED', fill: str = 'F5F3FF') -> None:
        tbl = self.doc.add_table(rows=1, cols=1)
        cell = tbl.cell(0, 0)
        set_cell_shading(cell, fill)
        set_cell_borders(cell, color, left_only=True)
        p = cell.paragraphs[0]
        para_spacing(p, before=3, after=2, line=1.4)
        set_run_font(p.add_run(title + '  '), size=10.5, bold=True, color=RGBColor.from_string(color))
        add_rich_text(p, text, size=10)
        self._gap(6)

    def table(self, header, rows, widths=None) -> None:
        tbl = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        tbl.style = 'Table Grid'
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for row in tbl.rows:
            row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for j, h in enumerate(header):
            c = tbl.cell(0, j)
            set_cell_shading(c, 'E0E7FF')
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            set_run_font(p.add_run(h), size=10, bold=True, color=C_TEXT)
        for i, row in enumerate(rows, 1):
            for j, val in enumerate(row):
                p = tbl.cell(i, j).paragraphs[0]
                para_spacing(p, after=0, line=1.25)
                add_rich_text(p, str(val), size=9.5)
        if widths:
            for row in tbl.rows:
                for j, w in enumerate(widths):
                    row.cells[j].width = Cm(w)
        self._gap(6)

    def figure(self, flow: dict, caption: str) -> None:
        png = render_flow(flow)
        from PIL import Image  # python-docx 依赖 Pillow，可直接使用

        w, h = Image.open(io.BytesIO(png)).size
        max_w = 15.5
        # Leave room for the chapter heading and introduction above its first diagram.
        max_h = 13.5 if self.fig_no == 0 else 15.0
        width_cm = min(max_w, w / 200 * 2.54)
        if width_cm * h / w > max_h:
            width_cm = max_h * w / h
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para_spacing(p, before=6, after=2, line=1.0)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(io.BytesIO(png), width=Cm(width_cm))
        self.fig_no += 1
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para_spacing(cap, after=10)
        set_run_font(cap.add_run(f'图 {self.chapter}-{self.fig_no}  {caption}'), size=9.5, color=C_MUTED)

    def _gap(self, pt: float) -> None:
        p = self.doc.add_paragraph()
        para_spacing(p, after=0, line=1.0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run()
        r.font.size = Pt(max(1, pt))

    def blocks(self, blocks) -> None:
        for b in blocks:
            kind = b[0]
            if kind == 'h':
                self.heading(b[1], 3)
            elif kind == 'p':
                self.para(b[1])
            elif kind == 'f':
                self.formula(b[1])
            elif kind == 'ul':
                self.bullets(b[1])
            elif kind == 'ol':
                self.bullets(b[1], ordered=True)
            elif kind == 'note':
                self.note(b[1], b[2])
            elif kind == 'warn':
                self.note(b[1], b[2], color='D97706', fill='FFFBEB')
            elif kind == 'table':
                self.table(b[1], b[2], b[3] if len(b) > 3 else None)
            elif kind == 'flow':
                self.figure(b[1], b[2])
            else:
                raise ValueError(f'unknown block {kind}')

    # ---------------- 算法小节
    def algorithm(self, alg: dict, entry_number: int) -> None:
        self.heading(f'{self.chapter}.{entry_number} {alg["title"]}', 2)
        meta = self.doc.add_paragraph()
        para_spacing(meta, after=6)
        set_run_font(meta.add_run('计算引擎 '), size=9.5, bold=True, color=C_MUTED)
        set_run_font(meta.add_run(alg['engine']), size=9.5, color=C_MUTED)
        self.note('一句话理解', alg['oneline'], color='4F46E5', fill='EEF2FF')
        self.figure(alg['flow'], alg['flow_caption'])
        self.blocks(alg['blocks'])

    def module(self, mod: dict) -> None:
        self.chapter += 1
        self.fig_no = 0
        self.heading(f'第 {self.chapter} 章  {mod["title"]}', 1, start_page=True)
        self.blocks(mod.get('intro', []))
        for entry_number, alg in enumerate(mod['algorithms'], 1):
            self.algorithm(alg, entry_number)

    def save(self) -> Path:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(OUT)
        return OUT


def main() -> None:
    chapters = MODS_A + MODS_B + MODS_C
    entry_count = sum(len(chapter['algorithms']) for chapter in chapters)
    b = Builder()
    b.cover(entry_count)
    b.chapter = 1
    b.heading('第 1 章  计算机视觉概论', 1, start_page=True)
    b.blocks(INTRO_BLOCKS)
    b.figure(OVERVIEW_FLOW, 'CH1–CH8 课程与网站章节')
    for chapter in chapters:
        b.module(chapter)
    out = b.save()
    print(f'OK  {out}  chapters={1 + len(chapters)} experiments={entry_count}')


if __name__ == '__main__':
    main()

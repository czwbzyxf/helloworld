from docx import Document
from docx.shared import Cm, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
src = ROOT / '论文_合并_格式化.docx'
out = ROOT / '论文_合并_最终版.docx'
cover = ROOT / '华侨大学本科毕业论文封面-新版本.docx'

def set_margins(section):
    section.top_margin = Cm(3.8)
    section.bottom_margin = Cm(3.8)
    section.left_margin = Cm(3.2)
    section.right_margin = Cm(3.2)
    section.header_distance = Cm(2.8)
    section.footer_distance = Cm(2.8)

def set_styles(doc):
    styles = doc.styles
    # Normal -> 宋体 小四 (12pt)
    normal = styles['Normal']
    normal.font.name = '宋体'
    normal.font.size = Pt(12)
    try:
        normal._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    except Exception:
        pass

    # Heading1 -> 黑体 三号 (16pt)
    if 'Heading 1' in styles:
        h1 = styles['Heading 1']
        h1.font.name = '黑体'
        h1.font.size = Pt(16)
        try:
            h1._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
        except Exception:
            pass

    # Heading2 -> 黑体 小四 (12pt)
    if 'Heading 2' in styles:
        h2 = styles['Heading 2']
        h2.font.name = '黑体'
        h2.font.size = Pt(12)
        try:
            h2._element.rPr.rFonts.set(qn('w:eastAsia'), '黑体')
        except Exception:
            pass

def add_pgnum_xml(section, fmt='decimal', start=None):
    sectPr = section._sectPr
    pgNumType = OxmlElement('w:pgNumType')
    pgNumType.set(qn('w:fmt'), fmt)
    if start is not None:
        pgNumType.set(qn('w:start'), str(start))
    # remove existing if any
    for child in list(sectPr):
        if child.tag == qn('w:pgNumType'):
            sectPr.remove(child)
    sectPr.append(pgNumType)

def add_page_number(footer):
    p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    p.alignment = 1  # center
    run = p.add_run()
    # add PAGE field manually
    fld = OxmlElement('w:fldSimple')
    fld.set(qn('w:instr'), ' PAGE ')
    run._r.append(fld)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(10.5)
    try:
        run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    except Exception:
        pass

def add_header_fields(header, doc_title):
    # even page: doc_title; odd page: STYLEREF Heading 1
    # put doc_title first
    p = header.paragraphs[0] if header.paragraphs else header.add_paragraph()
    p.alignment = 1
    run = p.add_run(doc_title)
    run.font.name = '宋体'
    run.font.size = Pt(10.5)
    try:
        run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    except Exception:
        pass
    # add second paragraph with STYLEREF
    p2 = header.add_paragraph()
    p2.alignment = 1
    r2 = p2.add_run()
    # add STYLEREF field manually
    fld2 = OxmlElement('w:fldSimple')
    fld2.set(qn('w:instr'), ' STYLEREF "Heading 1" \\* MERGEFORMAT ')
    r2._r.append(fld2)
    r2.font.name = '宋体'
    r2.font.size = Pt(10.5)
    try:
        r2._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    except Exception:
        pass

def copy_paragraphs_until_first_chapter(src_doc, dest_doc):
    for p in src_doc.paragraphs:
        text = p.text or ''
        new_p = dest_doc.add_paragraph()
        for r in p.runs:
            nr = new_p.add_run(r.text)
            nr.bold = r.bold
            nr.italic = r.italic
        # detect first chapter heading
        if p.style.name.startswith('Heading') and re.match(r'^第\s*1\s*章|^第1章|^引言', text.strip()):
            return True
    return False

def extract_title_from_cover():
    if not cover.exists():
        return '论文题目'
    doc = Document(cover)
    for p in doc.paragraphs:
        if p.text and len(p.text) > 5:
            return p.text.strip()
    return '论文题目'

def main():
    if not src.exists():
        print('Source not found:', src)
        return
    src_doc = Document(src)
    title = extract_title_from_cover()

    new_doc = Document()
    set_styles(new_doc)

    # copy prelims until first chapter detected
    first_done = copy_paragraphs_until_first_chapter(src_doc, new_doc)

    sec1 = new_doc.sections[0]
    set_margins(sec1)
    sec1.different_first_page_header_footer = False
    add_pgnum_xml(sec1, fmt='romanLower')
    add_header_fields(sec1.header, title)
    add_page_number(sec1.footer)

    if first_done:
        new_doc.add_section()
        sec2 = new_doc.sections[-1]
        set_margins(sec2)
        add_pgnum_xml(sec2, fmt='decimal', start=1)
        add_header_fields(sec2.header, title)
        add_page_number(sec2.footer)
        # now copy remaining paragraphs starting from first chapter
        copying = False
        for p in src_doc.paragraphs:
            text = p.text or ''
            if not copying and p.style.name.startswith('Heading') and re.match(r'^第\s*1\s*章|^第1章|^引言', text.strip()):
                copying = True
            if copying:
                dp = new_doc.add_paragraph()
                for r in p.runs:
                    nr = dp.add_run(r.text)
                    nr.bold = r.bold
                    nr.italic = r.italic
        for t in src_doc.tables:
            table = new_doc.add_table(rows=len(t.rows), cols=len(t.columns))
            for i, row in enumerate(t.rows):
                for j, cell in enumerate(row.cells):
                    table.cell(i, j).text = '\n'.join([pp.text for pp in cell.paragraphs])

    new_doc.save(out)
    print('Saved final formatted document:', out)

if __name__ == '__main__':
    main()

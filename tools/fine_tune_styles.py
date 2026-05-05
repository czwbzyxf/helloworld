from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.oxml.ns import qn
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = ROOT / '论文_合并_最终版.docx'
out = ROOT / '论文_合并_最终版_v2.docx'

def set_run_font(run, name, size_pt):
    run.font.name = name
    run.font.size = Pt(size_pt)
    try:
        run._element.rPr.rFonts.set(qn('w:eastAsia'), name)
    except Exception:
        pass

def para_set_font(paragraph, name, size_pt):
    for run in paragraph.runs:
        set_run_font(run, name, size_pt)
    if not paragraph.runs:
        r = paragraph.add_run()
        set_run_font(r, name, size_pt)

def main():
    if not src.exists():
        print('Source not found:', src)
        return
    doc = Document(src)

    state = 'normal'
    # used to detect sections
    for i, p in enumerate(doc.paragraphs):
        text = p.text.strip()
        style_name = p.style.name if p.style is not None else ''

        # Titles handling
        if text == '摘要':
            p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
            para_set_font(p, '黑体', 16)
            p.paragraph_format.space_before = Pt(24)
            p.paragraph_format.space_after = Pt(18)
            p.paragraph_format.line_spacing = 1
            state = 'in_abstract'
            continue

        if text.startswith('关键词') or text.startswith('Key Words') or text.startswith('Keywords'):
            para_set_font(p, '宋体', 12)
            p.paragraph_format.first_line_indent = Pt(24)
            p.paragraph_format.alignment = WD_PARAGRAPH_ALIGNMENT.JUSTIFY
            continue

        if text == 'Abstract':
            p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
            # Arial 16 bold
            for r in p.runs:
                r.bold = True
                set_run_font(r, 'Arial', 16)
            p.paragraph_format.space_before = Pt(24)
            p.paragraph_format.space_after = Pt(18)
            state = 'in_abstract_en'
            continue

        if text == '目录':
            p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
            para_set_font(p, '黑体', 16)
            p.paragraph_format.space_before = Pt(24)
            p.paragraph_format.space_after = Pt(18)
            state = 'in_toc'
            continue

        if text == '参考文献':
            p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
            para_set_font(p, '黑体', 16)
            p.paragraph_format.space_before = Pt(24)
            p.paragraph_format.space_after = Pt(18)
            state = 'in_refs'
            continue

        if text == '致谢':
            p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
            para_set_font(p, '黑体', 16)
            p.paragraph_format.space_before = Pt(24)
            p.paragraph_format.space_after = Pt(18)
            state = 'in_ack'
            continue

        # Apply styles based on state
        if state == 'in_abstract':
            para_set_font(p, '宋体', 12)
            p.paragraph_format.alignment = WD_PARAGRAPH_ALIGNMENT.JUSTIFY
            p.paragraph_format.first_line_indent = Pt(24)
            p.paragraph_format.line_spacing = 1
            # If English abstract starts, switch
            if text == 'Abstract':
                state = 'in_abstract_en'
            continue

        if state == 'in_abstract_en':
            para_set_font(p, 'Times New Roman', 12)
            p.paragraph_format.alignment = WD_PARAGRAPH_ALIGNMENT.JUSTIFY
            p.paragraph_format.first_line_indent = Pt(12)  # 2 english chars ~12pt
            p.paragraph_format.line_spacing = 1
            # detect end if next is 目录
            if text == '目录':
                state = 'in_toc'
            continue

        if state == 'in_toc':
            # directory entries: chapter titles use 黑体小四, others 宋体小四, fixed line spacing 20pt
            if p.style.name.startswith('Heading'):
                para_set_font(p, '黑体', 12)
            else:
                para_set_font(p, '宋体', 12)
            p.paragraph_format.line_spacing = Pt(20)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(0)
            # detect start of first chapter by heading
            if p.style.name.startswith('Heading') and re.match(r'^第\s*1\s*章|^第1章|^引言', text):
                state = 'normal'
            continue

        if state == 'in_refs':
            # reference entries: 五号（10.5pt）宋体，固定行距16磅，段前3磅
            para_set_font(p, '宋体', 10.5)
            p.paragraph_format.line_spacing = Pt(16)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(0)
            continue

        if state == 'in_ack':
            # content: 仿宋 四号 (14pt), 28磅行距, first line indent 2 chars
            para_set_font(p, '仿宋', 14)
            p.paragraph_format.line_spacing = Pt(28)
            p.paragraph_format.first_line_indent = Pt(24)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            continue

        # default: body paragraphs
        if p.style.name == 'Normal' or p.style.name.startswith('Body'):
            para_set_font(p, '宋体', 12)
            p.paragraph_format.first_line_indent = Pt(24)
            p.paragraph_format.line_spacing = Pt(20)  # use 20pt as comfortable leading

    # save
    doc.save(out)
    print('Saved fine-tuned document:', out)

if __name__ == '__main__':
    main()

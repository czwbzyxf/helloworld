from docx import Document
from docx.oxml.ns import qn
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
template_path = ROOT / "附件7-华侨大学计算机科学与技术学院本科毕业设计（论文）的基本要求及撰写格式-模板范例.docx"
cover_path = ROOT / "华侨大学本科毕业论文封面-新版本.docx"
merged_path = ROOT / "论文_合并.docx"
out_path = ROOT / "论文_合并_格式化.docx"

def copy_paragraph(src_p, dest_doc):
    p = dest_doc.add_paragraph()
    # map heading styles if present
    style_name = src_p.style.name if src_p.style is not None else ''
    if style_name.startswith('Heading'):
        try:
            p.style = style_name
        except Exception:
            pass
    # copy runs
    for r in src_p.runs:
        new_r = p.add_run(r.text)
        new_r.bold = r.bold
        new_r.italic = r.italic
        new_r.underline = r.underline
        if r.font.size:
            new_r.font.size = r.font.size
        if r.font.name:
            new_r.font.name = r.font.name
            # set East Asia font if needed
            try:
                new_r._element.rPr.rFonts.set(qn('w:eastAsia'), r.font.name)
            except Exception:
                pass

def copy_table(src_table, dest_doc):
    # create a new table with same dimensions
    rows = len(src_table.rows)
    cols = len(src_table.columns)
    table = dest_doc.add_table(rows=rows, cols=cols)
    for i, row in enumerate(src_table.rows):
        for j, cell in enumerate(row.cells):
            table.cell(i, j).text = '\n'.join([p.text for p in cell.paragraphs])

def append_doc(src_path, dest_doc):
    doc = Document(src_path)
    for element in doc.element.body:
        if element.tag.endswith('p'):
            # paragraph
            # find corresponding paragraph object
            # fallback: iterate through doc.paragraphs sequentially
            pass
    # fallback simpler: iterate paragraphs and tables
    for p in doc.paragraphs:
        copy_paragraph(p, dest_doc)
    for t in doc.tables:
        copy_table(t, dest_doc)

def main():
    if not template_path.exists():
        print(f"Template not found: {template_path}")
        return
    if not cover_path.exists():
        print(f"Cover not found: {cover_path}")
        return
    if not merged_path.exists():
        print(f"Merged file not found: {merged_path}")
        return

    # start from template to inherit styles
    out_doc = Document(template_path)

    # insert cover first
    append_doc(cover_path, out_doc)

    # page break between cover and content
    out_doc.add_page_break()

    # append merged content
    append_doc(merged_path, out_doc)

    out_doc.save(out_path)
    print(f'Saved formatted document: {out_path}')

if __name__ == '__main__':
    main()

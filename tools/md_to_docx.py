from pathlib import Path
from docx import Document

ROOT = Path(__file__).resolve().parent.parent
src = ROOT / "论文_合并.md"
out = ROOT / "论文_合并.docx"

def is_heading(line):
    return line.lstrip().startswith('#')

def heading_level(line):
    return len(line) - len(line.lstrip('#'))

def is_list_item(line):
    return line.lstrip().startswith('- ')

def clean_line(line):
    return line.rstrip('\n')

def main():
    doc = Document()
    if not src.exists():
        print(f"Source not found: {src}")
        return
    with src.open('r', encoding='utf-8') as f:
        lines = f.readlines()

    buffer = []
    for raw in lines:
        line = raw.rstrip('\n')
        if line.strip() == '':
            # flush buffer as paragraph
            if buffer:
                doc.add_paragraph(' '.join(buffer))
                buffer = []
            continue

        if is_heading(line):
            if buffer:
                doc.add_paragraph(' '.join(buffer))
                buffer = []
            lvl = heading_level(line.lstrip())
            text = line.lstrip('#').strip()
            lvl = min(max(lvl,1),4)
            doc.add_heading(text, level=lvl-1)
            continue

        if is_list_item(line):
            if buffer:
                doc.add_paragraph(' '.join(buffer))
                buffer = []
            item = line.lstrip().lstrip('-').strip()
            p = doc.add_paragraph(item)
            p.style = 'List Bullet'
            continue

        # regular line: accumulate
        buffer.append(line.strip())

    if buffer:
        doc.add_paragraph(' '.join(buffer))

    doc.save(out)
    print(f'Saved: {out}')

if __name__ == '__main__':
    main()

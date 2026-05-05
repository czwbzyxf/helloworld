from docx import Document
from pathlib import Path
import sys

def extract(path):
    doc = Document(path)
    texts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return texts

def filter_texts(texts, keywords):
    res = []
    for t in texts:
        for k in keywords:
            if k in t:
                res.append(t)
                break
    return res

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python print_docx_text.py <docx_path>')
        sys.exit(1)
    path = Path(sys.argv[1])
    if not path.exists():
        print('File not found:', path)
        sys.exit(1)
    texts = extract(path)
    keywords = ['页边', '字体', '字号', '行距', '封面', '目录', '摘要', '页眉', '页脚', '参考文献', '页码']
    matched = filter_texts(texts, keywords)
    print('\n'.join(matched))

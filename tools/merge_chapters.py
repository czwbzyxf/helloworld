import io
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

chapters = [
    "论文_第 1 章_绪论.md",
    "论文_第 2 章_相关理论与技术基础.md",
    "论文_第 3 章_基于半监督学习的跨模态哈希模型.md",
    "论文_第 4 章_模型性能优化与消融实验.md",
    "论文_第 5 章_跨域泛化与鲁棒性研究.md",
    "论文_第 6 章_实验系统设计与实现.md",
    "论文_第 7 章_总结与展望.md",
]

out_path = ROOT / "论文_合并.md"

with out_path.open('w', encoding='utf-8') as fout:
    fout.write('# 论文 — 合并版\n\n')
    fout.write('合并文件，包含第1至第7章的全部内容。\n\n')
    for idx, name in enumerate(chapters, start=1):
        src = ROOT / name
        fout.write('\n---\n\n')
        fout.write(f'## 第 {idx} 章 来源文件：{name}\n\n')
        if not src.exists():
            fout.write(f'> 未找到章节文件：{name}\n')
            continue
        # read and write preserving encoding
        with src.open('r', encoding='utf-8') as fin:
            content = fin.read()
        fout.write(content)

print(f'合并完成，输出文件：{out_path}')

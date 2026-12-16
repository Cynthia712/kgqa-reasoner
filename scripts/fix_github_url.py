# -*- coding: utf-8 -*-
"""把论文封面的 GitHub 占位链接替换为真实仓库地址（覆盖正文与表格单元格）。"""
from docx import Document

PATH = r"C:\Users\谢欣妍\Doubao\chats\2026-12-16\new-chat\202425220823_谢欣妍_基于检索增强与路径校准的知识图谱多跳推理系统.docx"
OLD = "https://github.com/xxx/kgqa-reasoner"
NEW = "https://github.com/Cynthia712/kgqa-reasoner"

doc = Document(PATH)
hit = 0


def fix_paras(paras):
    global hit
    for p in paras:
        if OLD not in p.text:
            continue
        hit += 1
        done = False
        for r in p.runs:
            if OLD in r.text:
                r.text = r.text.replace(OLD, NEW)
                done = True
        if not done:
            for i, r in enumerate(p.runs):
                r.text = p.text.replace(OLD, NEW) if i == 0 else ""


fix_paras(doc.paragraphs)
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            fix_paras(cell.paragraphs)
print("replaced paragraphs:", hit)
doc.save(PATH)
print("saved")

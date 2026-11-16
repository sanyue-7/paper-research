# -*- coding: utf-8 -*-
"""E0.8 页面支持量离线统计（不依赖 GPU）。

输入：MMLongBench-Doc 固定 commit d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384 的
samples.json 快照（audit_snapshots_2026-11-06/data__samples.json）。
口径：主分析按不同页号去重（D-036），原始列表长度口径同时输出用于回归核对。
限制：evidence_pages 只给标注证据页，不含文档总页数；总页数、渲染尺寸与
视觉 token 数须待 PDF 下载/渲染阶段补测，不在本脚本声称范围内。
"""
import ast
import csv
import io
import json
import os
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
SNAP = os.path.join(BASE, "..", "02_references", "audit_snapshots_2026-11-06", "data__samples.json")
OUT_DIR = os.path.join(BASE, "e0_8_page_support")
os.makedirs(OUT_DIR, exist_ok=True)

with open(SNAP, encoding="utf-8") as f:
    samples = json.load(f)

assert len(samples) == 1082, "快照题数与登记不一致"

per_doc = defaultdict(lambda: {
    "questions": 0, "doc_type": "", "pages_union": set(),
    "multi_raw": 0, "multi_dedup": 0, "single": 0, "none": 0,
    "max_page": 0,
})

tot_multi_raw = tot_multi_dedup = tot_single = tot_none = 0
no_evidence_answer = 0
answer_format = Counter()
doc_type_q = Counter()

for s in samples:
    pages = ast.literal_eval(s["evidence_pages"]) if s["evidence_pages"] else []
    uniq = sorted({int(p) for p in pages})
    d = per_doc[s["doc_id"]]
    d["questions"] += 1
    d["doc_type"] = s["doc_type"]
    doc_type_q[s["doc_type"]] += 1
    answer_format[s["answer_format"]] += 1
    if str(s["answer"]).strip().lower() == "no evidence":
        no_evidence_answer += 1
    if len(uniq) == 0:
        d["none"] += 1
        tot_none += 1
    elif len(uniq) == 1:
        d["single"] += 1
        tot_single += 1
    else:
        d["multi_dedup"] += 1
        tot_multi_dedup += 1
    if len(pages) >= 2:
        d["multi_raw"] += 1
        tot_multi_raw += 1
    if uniq:
        d["pages_union"].update(uniq)
        d["max_page"] = max(d["max_page"], uniq[-1])

# 逐文档表
doc_rows = []
for doc_id, d in sorted(per_doc.items()):
    doc_rows.append({
        "doc_id": doc_id,
        "doc_type": d["doc_type"],
        "n_questions": d["questions"],
        "n_single_page_q": d["single"],
        "n_multipage_q_dedup": d["multi_dedup"],
        "n_no_page_q": d["none"],
        "n_evidence_pages_union": len(d["pages_union"]),
        "max_evidence_page": d["max_page"],
    })
doc_csv = os.path.join(OUT_DIR, "per_document_support.csv")
with open(doc_csv, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, list(doc_rows[0].keys()))
    w.writeheader()
    w.writerows(doc_rows)

# 题级证据页数分布
page_count_hist = Counter()
for s in samples:
    uniq = {int(p) for p in (ast.literal_eval(s["evidence_pages"]) or [])}
    page_count_hist[len(uniq)] += 1
hist_csv = os.path.join(OUT_DIR, "question_evidence_page_histogram.csv")
with open(hist_csv, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["n_distinct_evidence_pages", "n_questions"])
    for k in sorted(page_count_hist):
        w.writerow([k, page_count_hist[k]])

docs_with_multi = sum(1 for d in per_doc.values() if d["multi_dedup"] > 0)
union_sizes = sorted(len(d["pages_union"]) for d in per_doc.values())
def pct(vals, p):
    import math
    return vals[min(len(vals) - 1, math.ceil(p / 100 * len(vals)) - 1)]

summary = {
    "snapshot_commit": "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384",
    "generated_for": "E0.8 页面支持量（离线部分）",
    "n_questions": len(samples),
    "n_documents": len(per_doc),
    "regression_check_expected": {"multi_raw": 360, "multi_dedup": 358, "single": 496, "none": 228},
    "observed": {"multi_raw": tot_multi_raw, "multi_dedup": tot_multi_dedup,
                 "single": tot_single, "none": tot_none},
    "no_evidence_answer_string_count": no_evidence_answer,
    "docs_with_at_least_one_multipage_q": docs_with_multi,
    "evidence_pages_union_per_doc": {"min": union_sizes[0], "median": pct(union_sizes, 50),
                                      "p90": pct(union_sizes, 90), "max": union_sizes[-1]},
    "answer_format_counts": dict(answer_format),
    "doc_type_counts_questions": dict(doc_type_q),
    "known_gaps": [
        "文档总页数需从 PDF 渲染阶段获得，evidence_pages 不含该信息",
        "64K 完整文档准入量、视觉 token 数、峰值显存与时延为 GPU 依赖项，未测",
        "223 不可回答题的官方口径需对 answer/no evidence 字段另行核对，本脚本仅报告 'No evidence' 字符串计数",
    ],
}
sum_json = os.path.join(OUT_DIR, "summary.json")
with open(sum_json, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(json.dumps(summary, ensure_ascii=False, indent=2))
print("OK ->", OUT_DIR)

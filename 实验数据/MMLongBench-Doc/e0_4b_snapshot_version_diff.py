# -*- coding: utf-8 -*-
"""E0.4b 固定快照与上游当前版本的差异登记（CPU，不依赖 GPU）。

背景：本课题冻结的数据口径是 GitHub mayubo2333/MMLongBench-Doc commit
d73f0dc…（1,082 题 / 135 文档，见 D-036）。上游 HuggingFace 数据集在此之后
有一次 "refine page index (#5)"（2025-11-06）修订，且当前 train 分片为 1,091 题。
本脚本量化两者差异，把"我们用的快照少了什么、多了什么、哪些标注被上游改过"
变成留档事实，供 E1 预分析协议决定异常题处理方式。

输入：固定快照 data__samples.json + 本地 hf_current_train.parquet（不入库，可由
hf-mirror 重新下载）。输出：e0_4b_snapshot_diff/diff_summary.json。
"""
import ast
import json
import os
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SNAP = os.path.join(REPO, "开题准备", "Proposal_跨页连接预算分配_2026-11",
                    "02_references", "audit_snapshots_2026-11-06", "data__samples.json")
CUR_PQ = os.path.join(HERE, "hf_current_train.parquet")
OUT = os.path.join(HERE, "e0_4b_snapshot_diff")
os.makedirs(OUT, exist_ok=True)

pinned = json.load(open(SNAP, encoding="utf-8"))
cur = pd.read_parquet(CUR_PQ)

key = lambda d, q: (d, str(q).strip())
pin = {key(r["doc_id"], r["question"]): r for r in pinned}
curd = {key(r["doc_id"], r["question"]): r for _, r in cur.iterrows()}

only_cur = sorted(set(curd) - set(pin))
only_pin = sorted(set(pin) - set(curd))
ep_changed, ans_changed = [], []
for k in set(pin) & set(curd):
    p, c = pin[k], curd[k]
    pe, ce = str(p["evidence_pages"]), str(c["evidence_pages"])
    if pe != ce:
        ep_changed.append({"doc_id": k[0], "question": k[1][:70],
                           "pinned_pages": pe, "current_pages": ce})
    pa, ca = str(p["answer"]), str(c["answer"])
    if pa != ca:
        ans_changed.append({"doc_id": k[0], "question": k[1][:70],
                            "pinned_answer": pa[:60], "current_answer": ca[:60],
                            "pinned_format": p.get("answer_format"),
                            "current_format": c.get("answer_format")})


def uniq_pages(v):
    try:
        return sorted({int(x) for x in ast.literal_eval(str(v))}) if str(v) and str(v) != "[]" else []
    except Exception:
        return []


pin_multi = sum(1 for r in pinned if len(uniq_pages(r["evidence_pages"])) > 1)
cur_multi = sum(1 for _, r in cur.iterrows() if len(uniq_pages(r["evidence_pages"])) > 1)
pin_none = sum(1 for r in pinned if uniq_pages(r["evidence_pages"]) == [0])

summary = {
    "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "pinned_commit": "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384",
    "current_source": "hf-mirror datasets/yubo2333/MMLongBench-Doc train 分片（本地留档，不入库）",
    "upstream_note": "HF 提交历史含 'refine page index (#5)'（2025-11-06），"
                     "message 记录修正 Limes 的 evidence_pages 与一道 STEM 题",
    "rows_pinned": len(pinned),
    "rows_current": len(cur),
    "only_in_current": [list(k) for k in only_cur],
    "only_in_pinned": [list(k) for k in only_pin],
    "matched_questions": len(set(pin) & set(curd)),
    "evidence_pages_changed": ep_changed,
    "answer_changed": ans_changed,
    "multi_page_question_count": {"pinned_dedup": pin_multi, "current_dedup": cur_multi},
    "pinned_questions_with_page_zero": pin_none,
}
with open(os.path.join(OUT, "diff_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in summary.items()
                  if k not in ("upstream_note", "current_source")},
                 ensure_ascii=False, indent=2))

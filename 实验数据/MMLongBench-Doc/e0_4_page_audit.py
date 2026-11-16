# -*- coding: utf-8 -*-
"""E0.4 PDF 页面侧审计（CPU，不依赖 4090）。

输入：pdfs/ 下 135 份 PDF（来源=GitHub commit d73f0dc…，下载时已按 git blob SHA-1
逐文件校验，见 manifest.json）与同一 commit 的 samples.json 快照。

本脚本只回答三件事，不声称任何模型或 GPU 结论：
1. 每份文档的物理页数、页面几何（pt 与目标 dpi 下的像素）与文本层情况；
2. 页号→图像索引映射是否无损：每道题的 evidence_pages 是否落在 [1, 页数] 内，
   即标注页号与物理页序的基（1-based）是否成立；越界页号再按 PDF PageLabels
   （文档自身印刷页码）二次判定，区分"口径不同"与"标注本身无效"；
3. 全部页面在固定 dpi 下是否真的可栅格化（--mode render）。

默认 --mode meta 只做 1、2（快）；--mode render 逐页栅格化并丢弃像素，
用于证明渲染路径可用与记录单页耗时/像素尺寸，不写图像文件。
"""
import argparse
import ast
import csv
import json
import os
import statistics
import time
from collections import Counter, defaultdict

import fitz  # PyMuPDF

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PDF_DIR = os.path.join(HERE, "pdfs")
MANIFEST = os.path.join(HERE, "manifest.json")
SNAP = os.path.join(REPO, "开题准备", "Proposal_跨页连接预算分配_2026-11",
                    "02_references", "audit_snapshots_2026-11-06", "data__samples.json")
OUT = os.path.join(HERE, "e0_4_page_audit")
# 渲染口径：与 Proposal 里"固定分辨率"一致的候选档位，正式档位须在 E0.5/E0.16
# 实测后由预分析协议冻结（D-040），此处只是把可选参数落成一个可复现默认值。
CANDIDATE_DPI = (128, 150)


def load_samples():
    with open(SNAP, encoding="utf-8") as f:
        samples = json.load(f)
    assert len(samples) == 1082, "快照题数与登记不一致"
    return samples


def label_map(doc):
    """PDF PageLabels → {印刷页号: 物理页序(1-based)}，附不支持的 style/prefix。

    MMLongBench-Doc 的 evidence_pages 至少在一份文档上用的是文档自身印刷页码，
    而不是第几张图；本函数把两种口径的差别变成可检查的数据而不是隐含假设。
    """
    labels = doc.get_page_labels() or []
    mapping = {}
    odd = []
    n = doc.page_count
    for i, seg in enumerate(labels):
        start = int(seg.get("startpage", 0))
        first = int(seg.get("firstpagenum", 1))
        style = seg.get("style", "D")
        prefix = seg.get("prefix", "")
        end = int(labels[i + 1]["startpage"]) if i + 1 < len(labels) else n
        if prefix or style not in ("D",):
            odd.append({"startpage": start, "style": style, "prefix": prefix,
                        "firstpagenum": first})
            continue
        for phys in range(start, min(end, n)):
            mapping[first + (phys - start)] = phys + 1
    return mapping, odd, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["meta", "render"], default="meta")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 份（调试）")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    samples = load_samples()
    with open(MANIFEST, encoding="utf-8") as f:
        manifest = json.load(f)

    # 题面证据页 → 按文档聚合（去重口径，与 D-036 主分析一致）
    pages_by_doc = defaultdict(set)
    q_by_doc = Counter()
    multi_q_by_doc = Counter()
    for s in samples:
        pages = sorted({int(p) for p in ast.literal_eval(s["evidence_pages"])}) \
            if s["evidence_pages"] else []
        doc = s["doc_id"]
        q_by_doc[doc] += 1
        if len(pages) > 1:
            multi_q_by_doc[doc] += 1
        pages_by_doc[doc].update(pages)

    files = sorted(os.listdir(PDF_DIR))
    files = [x for x in files if x.lower().endswith(".pdf")]
    if args.limit:
        files = files[:args.limit]

    rows = []
    violations = []
    missing = []
    pdf_pages = {}
    lmaps = {}
    render_warnings = {}
    render_failures = []
    render_pages = 0
    render_seconds = []
    px_sizes = Counter()

    t0 = time.time()
    if args.mode == "render":
        # 渲染时 MuPDF 可能报非致命语法错误（颜色空间等）；逐文档记录，
        # 作为 E0.5 像素保真度抽查清单，而不是让它悄悄混在"渲染成功"里。
        fitz.TOOLS.mupdf_display_errors(False)
    for i, name in enumerate(files, 1):
        # 固定快照里 doc_id 本身就带 .pdf 后缀，等于文件名，因此不做去后缀映射
        doc_id = name
        path = os.path.join(PDF_DIR, name)
        try:
            if args.mode == "render":
                fitz.TOOLS.reset_mupdf_warnings()
            with fitz.open(path) as doc:
                n = doc.page_count
                lmap, lodds, lsegs = label_map(doc)
                sizes = []
                text_chars = 0
                for pno in range(n):
                    page = doc[pno]
                    r = page.rect
                    sizes.append((round(r.width, 1), round(r.height, 1)))
                    text_chars += len(page.get_text("text") or "")
                    if args.mode == "render":
                        ts = time.perf_counter()
                        pix = page.get_pixmap(dpi=args.dpi)
                        render_seconds.append(time.perf_counter() - ts)
                        if pix.width <= 0 or pix.height <= 0 or pix.samples is None \
                                or len(pix.samples) == 0:
                            render_failures.append({"doc_id": doc_id, "page": pno + 1,
                                                    "error": "empty pixmap"})
                        else:
                            render_pages += 1
                            px_sizes[(pix.width, pix.height)] += 1
                        pix = None
                med_size = None
                if sizes:
                    xs = sorted(x for x, _ in sizes)
                    ys = sorted(y for _, y in sizes)
                    med_size = (statistics.median(xs), statistics.median(ys))
                geo = Counter(sizes).most_common(1)[0] if sizes else (None, 0)
        except Exception as ex:  # noqa
            missing.append({"doc_id": doc_id, "error": repr(ex)})
            print("[%3d/%3d] FAIL %s :: %r" % (i, len(files), doc_id, ex), flush=True)
            continue

        want = pages_by_doc.get(doc_id, set())
        bad = sorted(p for p in want if p < 1 or p > n)
        resolved = sorted(p for p in bad if p in lmap)
        unresolved = sorted(p for p in bad if p not in lmap)
        for p in bad:
            violations.append({"doc_id": doc_id, "page": p, "page_count": n,
                               "physical_page_by_label": lmap.get(p),
                               "resolvable_by_page_label": p in lmap})
        rows.append({
            "doc_id": doc_id,
            "file": name,
            "pages": n,
            "doc_type": next((s.get("doc_type", "") for s in samples
                              if s["doc_id"] == doc_id), ""),
            "questions": q_by_doc.get(doc_id, 0),
            "multi_page_questions": multi_q_by_doc.get(doc_id, 0),
            "evidence_pages_union": len(want),
            "max_evidence_page": max(want) if want else 0,
            "evidence_page_violations": len(bad),
            "evidence_pages_resolved_by_label": ",".join(str(p) for p in resolved),
            "evidence_pages_unresolved": ",".join(str(p) for p in unresolved),
            "has_page_labels": bool(lsegs),
            "page_label_segments": json.dumps(
                [{"startpage": s.get("startpage"), "firstpagenum": s.get("firstpagenum"),
                  "style": s.get("style"), "prefix": s.get("prefix")} for s in lsegs],
                ensure_ascii=False) if lsegs else "",
            "page_label_nondecimal": json.dumps(lodds, ensure_ascii=False) if lodds else "",
            "dominant_page_pt": "%gx%g" % geo[0] if geo[0] else "",
            "dominant_page_share": geo[1],
            "median_page_pt": "%.1fx%.1f" % med_size if med_size else "",
            "median_page_px_at_dpi": "%.0fx%.0f" % tuple(
                v * args.dpi / 72.0 for v in med_size) if med_size else "",
            "text_chars_total": text_chars,
            "has_text_layer": text_chars > 0,
            "manifest_status": manifest.get("files", {}).get(name, {}).get("status", "absent"),
        })
        pdf_pages[doc_id] = n
        lmaps[doc_id] = lmap
        if args.mode == "render":
            w = fitz.TOOLS.mupdf_warnings(reset=False).strip()
            if w:
                lines = w.splitlines()
                render_warnings[doc_id] = {"lines": len(lines),
                                           "first": lines[0][:140]}
            print("[%3d/%3d] %s pages=%d" % (i, len(files), doc_id, n), flush=True)

    # 题级口径：每道题的证据页在"第 N 张图"假设下是否可寻址；再用 PageLabels 兜底
    q_ok = q_label_ok = q_unresolved = q_zero_only = 0
    unresolved_qs = []
    for s in samples:
        doc_id = s["doc_id"]
        n = pdf_pages.get(doc_id)
        pages = sorted({int(p) for p in ast.literal_eval(s["evidence_pages"])}) \
            if s["evidence_pages"] else []
        if n is None or not pages:
            continue
        bad = [p for p in pages if p < 1 or p > n]
        if not bad:
            q_ok += 1
        elif all(p in lmaps.get(doc_id, {}) for p in bad):
            q_label_ok += 1
        else:
            q_unresolved += 1
            unresolved_qs.append({"doc_id": doc_id, "question": s["question"][:70],
                                  "evidence_pages": s["evidence_pages"],
                                  "page_count": n,
                                  "out_of_range": [p for p in bad
                                                   if p not in lmaps.get(doc_id, {})]})
        if pages == [0]:
            q_zero_only += 1

    rows.sort(key=lambda r: -r["pages"])
    csv_path = os.path.join(OUT, "per_document_pages.csv")
    if not rows:
        raise SystemExit("no PDF opened: %s" % json.dumps(missing[:5]))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    pages = [r["pages"] for r in rows]
    total_pages = sum(pages)
    snap_docs = set(q_by_doc)
    file_docs = set(files)
    doc_id_gap = {
        "samples_docs": len(snap_docs),
        "pdf_docs": len(file_docs),
        "in_samples_without_pdf": sorted(snap_docs - file_docs),
        "pdf_without_samples": sorted(file_docs - snap_docs),
    }
    all_pages = sorted({p for v in pages_by_doc.values() for p in v})
    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": args.mode,
        "dpi": args.dpi if args.mode == "render" else None,
        "commit": manifest.get("commit"),
        "pdfs_expected": 135,
        "pdfs_opened": len(rows),
        "pdfs_failed_or_missing": missing,
        "total_pages": total_pages,
        "pages_min": min(pages), "pages_p50": statistics.median(pages),
        "pages_p90": sorted(pages)[int(0.9 * (len(pages) - 1))],
        "pages_max": max(pages),
        "doc_id_gap": doc_id_gap,
        "docs_gt_64k_heuristic_note": "页数不等于 token；64K 准入须由 E0.5/E0.16 实测",
        "questions_total": sum(r["questions"] for r in rows),
        "evidence_page_range": [min(all_pages), max(all_pages)],
        "evidence_page_nonpositive": sum(1 for p in all_pages if p <= 0),
        "docs_max_evidence_equals_pagecount": sum(
            1 for r in rows if r["max_evidence_page"] and
            r["max_evidence_page"] == r["pages"]),
        "docs_max_evidence_exceeds_pagecount": sum(
            1 for r in rows if r["max_evidence_page"] > r["pages"]),
        "evidence_page_out_of_range_entries": len(violations),
        "docs_with_out_of_range_evidence": len({v["doc_id"] for v in violations}),
        "evidence_page_violations_sample": violations[:20],
        "docs_with_text_layer": sum(1 for r in rows if r["has_text_layer"]),
        "docs_with_page_labels": sum(1 for r in rows if r["has_page_labels"]),
        "question_page_addressability": {
            "checked": q_ok + q_label_ok + q_unresolved,
            "ok_under_identity_mapping": q_ok,
            "needs_page_label_mapping": q_label_ok,
            "unresolvable": q_unresolved,
            "evidence_pages_equal_zero_only": q_zero_only,
            "unresolvable_list": unresolved_qs,
        },
    }
    if args.mode == "render":
        summary["render"] = {
            "pages_rendered_ok": render_pages,
            "pages_render_failed": len(render_failures),
            "render_failures_sample": render_failures[:20],
            "docs_with_mupdf_warnings": len(render_warnings),
            "mupdf_warning_scope": "get_text + get_pixmap 全过程，非致命；逐文档首条见 render_warnings.json",
            "pixel_size_histogram_top": px_sizes.most_common(8),
            "page_render_seconds": {
                "p50": round(statistics.median(render_seconds), 3),
                "p90": round(sorted(render_seconds)[int(0.9 * (len(render_seconds) - 1))], 3),
                "max": round(max(render_seconds), 3),
                "total": round(sum(render_seconds), 1),
            },
            "candidate_dpi_recorded": list(CANDIDATE_DPI),
        }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "evidence_page_violations.json"), "w", encoding="utf-8") as f:
        json.dump(violations, f, ensure_ascii=False, indent=2)
    if args.mode == "render":
        with open(os.path.join(OUT, "render_warnings.json"), "w", encoding="utf-8") as f:
            json.dump(render_warnings, f, ensure_ascii=False, indent=2)

    light = {k: (v if not isinstance(v, list) or len(v) <= 5 else
                 "%d items" % len(v)) for k, v in summary.items()
             if k not in ("evidence_page_violations_sample", "pdfs_failed_or_missing")}
    pa = summary["question_page_addressability"]
    light["question_page_addressability"] = {k: v for k, v in pa.items()
                                             if k != "unresolvable_list"}
    print(json.dumps(light, ensure_ascii=False, indent=2))
    print("elapsed %.1fs | violations=%d | failures=%d"
          % (time.time() - t0, len(violations), len(missing)), flush=True)
    return 0 if not missing and len(rows) == 135 else 1


if __name__ == "__main__":
    raise SystemExit(main())

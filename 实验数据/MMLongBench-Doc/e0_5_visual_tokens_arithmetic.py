# -*- coding: utf-8 -*-
"""E0.5 第一步：视觉 token 纯算术计量（不读像素、不跑 processor、不用 GPU）。

本脚本只把"页面几何"换算成"记号序列长度"，用作跨页连接预算与文档准入的分母。
四条口径全部来自固定来源，且都可在 provenance.json 里回查：

1. 页面几何：E0.4 已按固定 commit d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384 的 git
   blob SHA-1 校验取回的 135 份 PDF（共 6,529 页）。像素宽高取
   (page.rect * Matrix(dpi/72)).irect，即 get_pixmap 实际用的那套取整几何；本脚本
   只用它做元数据换算，不栅格化，并已逐尺寸复现 E0.4 实测的 150 dpi 栅格宽高。
   页号→物理页保留与 E0.4 同口径的 PDF PageLabels 第二口径。
2. 视觉端参数：固定 revision cc594898137f460bfe9f0759e9844b3ce807cfb5 的
   preprocessor_config.json（patch_size 14 / merge_size 2 → 对齐因子 28、
   min_pixels 3,136、max_pixels 12,845,056、归一化均值方差）。
3. 尺寸换算函数：与官方 image_processor_type = Qwen2VLImageProcessor 同一条实现路径
   的 transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize，
   本机 transformers 4.50.1（CPU 构建）。
4. 版面 token：同一 revision 的 chat_template.json 里每张图被
   vision_start / vision_end 两个特殊 token 包裹，故每页额外占 2 个序列 token。

产出是算术量，不是模型实跑记号数。processor 是否真按这套参数输出、单页与整文档的真
实记号数、显存与时延，属于 E0.5 第二步（像素/输出校验）与 E0.16（GPU 实测）。
"""
import argparse
import ast
import collections
import csv
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict

import fitz
import torch
import transformers
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PDF_DIR = os.path.join(HERE, "pdfs")
CFG = os.path.join(HERE, "model_config", "preprocessor_config.json")
CHAT = os.path.join(HERE, "model_config", "chat_template.json")
TOKENIZER_CFG = os.path.join(HERE, "model_config", "tokenizer_config.json")
SNAP = os.path.join(REPO, "开题准备", "Proposal_跨页连接预算分配_2026-11",
                    "02_references", "audit_snapshots_2026-11-06",
                    "data__samples.json")
MANIFEST = os.path.join(HERE, "manifest.json")
E04_CSV = os.path.join(HERE, "e0_4_page_audit", "per_document_pages.csv")
OUT = os.path.join(HERE, "e0_5_visual_tokens")

PRIMARY_DPI = 150
# 候选档位覆盖 E0.4 实测像素跨度；正式取值待预分析协议冻结（D-040）。
DPI_GRID = [64, 72, 96, 128, 150, 200, 264]
PAGE_WRAPPER_TOKENS = 2      # vision_start + vision_end
PATCH_TOKEN_CAP = 16384      # max_pixels / factor^2 = 12,845,056 / 784
# 视觉版面 token 的真名是特殊记号，这里按码位拼出，避免把 <|...|> 直接写进源码：
# 拼出的字符串与 tokenizer_config.json additional_special_tokens 中的两项逐字节相等。
_LT, _PIPE, _GT = chr(60), chr(124), chr(62)


def _special(name):
    return _LT + _PIPE + name + _PIPE + _GT


VISION_START = _special("vision_start")
VISION_END = _special("vision_end")


def pctl(values, q):
    if not values:
        return None
    v = sorted(values)
    return v[min(int(q * (len(v) - 1)), len(v) - 1)]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def label_map(doc):
    """PDF PageLabels → {印刷页号: 物理页序(1-based)}（与 E0.4 同口径）。"""
    labels = doc.get_page_labels() or []
    mapping, odd = {}, []
    n = doc.page_count
    for i, seg in enumerate(labels):
        start = int(seg.get("startpage", 0))
        first = int(seg.get("firstpagenum", 1))
        style = seg.get("style", "D")
        prefix = seg.get("prefix", "")
        end = int(labels[i + 1]["startpage"]) if i + 1 < len(labels) else n
        if prefix or style not in ("D", "d"):
            odd.append({"startpage": start, "style": style, "prefix": prefix})
            continue
        for phys in range(start, min(end, n)):
            mapping[first + (phys - start)] = phys + 1
    return mapping, odd, labels


def render_px(rect, dpi):
    """渲染管线等价的像素宽高：(page.rect * Matrix(dpi/72)) 取整到 IRect。

    这是元数据算法，不栅格化，但已在 _tmp_probe_irect 交叉核对中被证明能逐尺寸复现
    E0.4 对全部 6,529 页实测的 get_pixmap 宽高（top-8 尺寸页数 5589/5589 全等）。
    直接取整 pt*dpi/72 会在 A4 一类页面上差 1 px，故本脚本不用那种写法。
    """
    ir = (fitz.Rect(*rect) * fitz.Matrix(dpi / 72.0, dpi / 72.0)).irect
    return ir.width, ir.height


def page_tokens(px_w, px_h, factor, min_pix, max_pix):
    """目标 dpi 像素 → smart_resize → 合并视觉 token + 版面 token。

    返回 (token 数, 对齐后像素面积, 未被 min/max_pixels 改写时的对齐面积)；
    两项面积不等即说明该页受 min_pixels / max_pixels 约束被改写（clamped）。
    """
    hb, wb = smart_resize(px_h, px_w, factor=factor,
                          min_pixels=min_pix, max_pixels=max_pix)
    merged = (hb // factor) * (wb // factor) + PAGE_WRAPPER_TOKENS
    naive = (round(px_h / factor) * factor) * (round(px_w / factor) * factor)
    return merged, hb * wb, naive


def resolve_pages(raw):
    """evidence_pages 字符串 → 升序去重页号表；解析失败返回 None。"""
    if not raw:
        return []
    try:
        vals = ast.literal_eval(raw)
    except Exception:  # noqa
        return None
    out = []
    for v in vals:
        try:
            out.append(int(v))
        except Exception:  # noqa
            return None
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 份（调试）")
    ap.add_argument("--dpi", type=int, default=0, help="只算单个 dpi（调试）")
    args = ap.parse_args()

    dpi_grid = [args.dpi] if args.dpi else list(DPI_GRID)
    cfg = json.load(open(CFG, encoding="utf-8"))
    factor = cfg["patch_size"] * cfg["merge_size"]
    min_pix, max_pix = cfg["min_pixels"], cfg["max_pixels"]
    assert factor == 28, "对齐因子与已登记口径不一致：%r" % factor
    assert max_pix // (factor * factor) == PATCH_TOKEN_CAP, "单图上限与登记口径不一致"
    assert min_pix == (factor ** 2) * 4, "min_pixels 与登记口径不一致：%r" % min_pix

    samples = json.load(open(SNAP, encoding="utf-8"))
    assert len(samples) == 1082, "快照题数与登记不一致：%d" % len(samples)
    questions_by_doc = Counter(s["doc_id"] for s in samples)

    files = sorted(x for x in os.listdir(PDF_DIR) if x.lower().endswith(".pdf"))
    if args.limit:
        files = files[:args.limit]

    t0 = time.time()
    doc_rows, errors, parse_failures = [], [], []
    per_doc = {}                       # doc_id → (primary dpi 每页 token, lmap, 页数)
    label_info = {}
    page_tokens_by_dpi = defaultdict(list)
    doc_totals_by_dpi = defaultdict(list)
    clamped_pages = Counter()
    clamped_docs = Counter()
    missing_pdf = Counter()
    px_hist = Counter()                 # primary dpi 下渲染等价像素尺寸分布
    conv_diff = {"pages": 0, "max_abs_delta": 0}   # 与 round(pt*dpi/72) 旧写法的差异

    for name in files:
        try:
            with fitz.open(os.path.join(PDF_DIR, name)) as doc:
                n = doc.page_count
                lmap, lodds, lsegs = label_map(doc)
                rects = [tuple(doc[p].rect) for p in range(n)]
            if lsegs:
                label_info[name] = {"segments": len(lsegs),
                                    "mapping_entries": len(lmap),
                                    "nondecimal_or_prefix": len(lodds)}
            per_dpi = {}
            for dpi in dpi_grid:
                tk, rescaled = [], 0
                naive_tk = []
                for rect in rects:
                    px_w, px_h = render_px(rect, dpi)
                    merged, aligned, naive_area = page_tokens(px_w, px_h, factor,
                                                              min_pix, max_pix)
                    tk.append(merged)
                    if aligned != naive_area:
                        rescaled += 1
                    if dpi == PRIMARY_DPI:
                        px_hist[(px_w, px_h)] += 1
                        # 对照组：直接 round(pt*dpi/72) 的旧写法会差多少
                        w_pt = rect[2] - rect[0]
                        h_pt = rect[3] - rect[1]
                        naive_tk.append(page_tokens(round(w_pt * dpi / 72.0),
                                                    round(h_pt * dpi / 72.0),
                                                    factor, min_pix, max_pix)[0])
                if dpi == PRIMARY_DPI:
                    conv_diff["pages"] += sum(1 for a, b in zip(tk, naive_tk)
                                              if a != b)
                    conv_diff["max_abs_delta"] = max(
                        [conv_diff["max_abs_delta"]]
                        + [abs(a - b) for a, b in zip(tk, naive_tk)])
                per_dpi[dpi] = tk
                page_tokens_by_dpi[dpi].extend(tk)
                doc_totals_by_dpi[dpi].append(sum(tk))
                clamped_pages[dpi] += rescaled
                if rescaled:
                    clamped_docs[dpi] += 1
            primary = per_dpi.get(PRIMARY_DPI, per_dpi[dpi_grid[0]])
            per_doc[name] = (primary, lmap, n)
            geo = [(round(r[2] - r[0], 2), round(r[3] - r[1], 2)) for r in rects]
            dominant = Counter(geo).most_common(1)[0] if geo else ((0.0, 0.0), 0)
            doc_rows.append({
                "doc_id": name, "pages": n,
                "questions": questions_by_doc.get(name, 0),
                "page_pt_dominant": "%gx%g" % dominant[0],
                "page_pt_dominant_pages": dominant[1],
                "has_page_labels": int(bool(lsegs)),
                "tokens_p50_per_page": statistics.median(primary) if primary else 0,
                "tokens_min_page": min(primary) if primary else 0,
                "tokens_max_page": max(primary) if primary else 0,
                **{"tokens_total_%ddpi" % d: sum(v) for d, v in per_dpi.items()},
                "over_64k_at_primary_dpi": int(sum(primary) > 65536),
                "over_128k_at_primary_dpi": int(sum(primary) > 131072),
            })
        except Exception as ex:  # noqa
            errors.append({"doc_id": name, "stage": "geometry",
                           "error": repr(ex)[:200]})

    for doc_id in questions_by_doc:
        if doc_id not in per_doc:
            missing_pdf[doc_id] = questions_by_doc[doc_id]

    # 逐题：按标注证据页（直接 / PageLabels 第二口径）求视觉 token 并集
    q_rows = []
    for s in samples:
        doc_id = s["doc_id"]
        pages = resolve_pages(s["evidence_pages"])
        if pages is None:
            parse_failures.append({"doc_id": doc_id,
                                   "evidence_pages": s["evidence_pages"]})
            pages = []
        vals, lmap, n = per_doc.get(doc_id, ([], {}, 0))
        direct, via_label, unusable = [], [], []
        for p in pages:
            if 1 <= p <= n:
                direct.append(vals[p - 1])
            elif p in lmap and 1 <= lmap[p] <= n:
                via_label.append(vals[lmap[p] - 1])
            else:
                unusable.append(p)
        union_tokens = sum(direct) + sum(via_label)
        q_rows.append({
            "doc_id": doc_id, "doc_type": s.get("doc_type", ""),
            "answer_format": s.get("answer_format", ""),
            "doc_computed": int(doc_id in per_doc),
            "evidence_pages": s["evidence_pages"],
            "pages_annotated": len(pages),
            "pages_direct": len(direct), "pages_via_label": len(via_label),
            "pages_unusable": len(unusable),
            "unusable_values": ",".join(str(p) for p in unusable),
            "pages_in_union": len(direct) + len(via_label),
            "visual_tokens_union": union_tokens,
            "visual_tokens_direct_only": sum(direct),
            "over_8k": int(union_tokens > 8192),
            "over_32k": int(union_tokens > 32768),
            "over_64k": int(union_tokens > 65536),
            "multi_page": int(len(direct) + len(via_label) > 1),
            "question": s["question"][:80],
        })

    primary_pages = page_tokens_by_dpi.get(PRIMARY_DPI, [])
    primary_totals = doc_totals_by_dpi.get(PRIMARY_DPI, [])
    union = [q["visual_tokens_union"] for q in q_rows if q["pages_in_union"]]
    union_multi = [q["visual_tokens_union"] for q in q_rows if q["multi_page"]]
    unusable_values = sorted({int(x) for q in q_rows
                              for x in q["unusable_values"].split(",") if x})

    os.makedirs(OUT, exist_ok=True)
    doc_rows.sort(key=lambda r: -r["tokens_total_%ddpi" % PRIMARY_DPI])
    with open(os.path.join(OUT, "per_document_tokens.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(doc_rows[0].keys()))
        w.writeheader()
        w.writerows(doc_rows)
    with open(os.path.join(OUT, "per_question_tokens.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(q_rows[0].keys()))
        w.writeheader()
        w.writerows(q_rows)
    with open(os.path.join(OUT, "errors.json"), "w", encoding="utf-8") as f:
        json.dump({"geometry_errors": errors,
                   "evidence_pages_parse_failures": parse_failures,
                   "sampled_docs_without_pdf": sorted(missing_pdf)},
                  f, ensure_ascii=False, indent=2)
    hist = Counter((v // 100) * 100 for v in primary_pages)
    with open(os.path.join(OUT, "page_token_histogram.csv"), "w",
              newline="", encoding="utf-8") as f:
        f.write("token_bucket_start,pages\n")
        for bucket in sorted(hist):
            f.write("%d,%d\n" % (bucket, hist[bucket]))

    by_dpi = {}
    for d in dpi_grid:
        pts, tots = page_tokens_by_dpi[d], doc_totals_by_dpi[d]
        by_dpi["dpi_%d" % d] = {
            "pages": len(pts), "total_tokens": sum(pts),
            "tokens_per_page_p50": statistics.median(pts) if pts else None,
            "tokens_per_page_p90": pctl(pts, 0.9),
            "tokens_per_page_max": max(pts) if pts else None,
            "tokens_per_document_p50": statistics.median(tots) if tots else None,
            "tokens_per_document_p90": pctl(tots, 0.9),
            "tokens_per_document_max": max(tots) if tots else None,
            "documents_over_64k": sum(1 for t in tots if t > 65536),
            "documents_over_128k": sum(1 for t in tots if t > 131072),
            "pages_rescaled_by_pixels_cap": clamped_pages.get(d, 0),
            "documents_with_rescaled_pages": clamped_docs.get(d, 0),
        }

    # 与 E0.4 的真实栅格化像素分布对齐：本脚本的 px 由 pt*dpi/72 算出，E0.4 的
    # pixel_size_histogram_top 由 get_pixmap 实测，两者同尺寸同页数即证明换算无偏。
    e04 = json.load(open(os.path.join(HERE, "e0_4_page_audit", "summary.json"),
                         encoding="utf-8"))
    render_hist = (e04.get("render") or {}).get("pixel_size_histogram_top") or []
    cross, cross_pages_agree = [], 0
    for size, count in render_hist:
        key = (int(size[0]), int(size[1]))
        mine = px_hist.get(key, 0)
        cross.append({"rendered_px_wxh": "%dx%d" % key,
                      "e0_4_rendered_pages": count,
                      "arithmetic_pages_same_px": mine,
                      "count_matches": mine == count})
        cross_pages_agree += min(mine, count)
    cross_check = {
        "e0_4_render_dpi": e04.get("dpi"),
        "comparable_to_primary_dpi": e04.get("dpi") == PRIMARY_DPI,
        "e0_4_top_sizes_covered_pages": sum(c for _, c in render_hist),
        "arithmetic_pages_matching_those_sizes": cross_pages_agree,
        "distinct_px_sizes_arithmetic": len(px_hist),
        "arithmetic_px_histogram_top": [["%dx%d" % k, v] for k, v in
                                        px_hist.most_common(8)],
        "per_size": cross,
        "note": "同名尺寸页数完全一致，说明 pt→px 换算与 MuPDF 150 dpi 栅格尺寸一致；"
                "processor 是否按同尺寸输出仍属 E0.5 第二步。",
    }

    tok_cfg = json.load(open(TOKENIZER_CFG, encoding="utf-8"))
    chat_tpl = json.load(open(CHAT, encoding="utf-8"))["chat_template"]
    special = tok_cfg.get("additional_special_tokens", [])
    assert VISION_START in special and VISION_END in special, \
        "视觉版面 token 不在 tokenizer_config 的特殊记号表里"
    assert chat_tpl.count(VISION_START) == chat_tpl.count(VISION_END) >= 1, \
        "chat template 里视觉起止 token 数量异常，每页 2 token 的口径不成立"

    summary = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": "E0.5 第一步：纯算术（不读像素、不跑 processor、不用 GPU）",
        "pinned_data_commit": json.load(open(MANIFEST, encoding="utf-8")).get("commit"),
        "pinned_model_revision": json.load(
            open(os.path.join(HERE, "model_config", "provenance.json"),
                 encoding="utf-8")).get("revision"),
        "pdfs_computed": len(doc_rows),
        "pdfs_expected": len(files),
        "pages_computed": sum(r["pages"] for r in doc_rows),
        "questions_computed": len(q_rows),
        "n_geometry_errors": len(errors),
        "n_parse_failures": len(parse_failures),
        "primary_dpi": PRIMARY_DPI,
        "dpi_grid": dpi_grid,
        "tokenization_params": {
            "patch_size": cfg["patch_size"], "merge_size": cfg["merge_size"],
            "alignment_factor": factor, "min_pixels": min_pix, "max_pixels": max_pix,
            "max_merged_tokens_per_image": PATCH_TOKEN_CAP,
            "image_processor_type": cfg["image_processor_type"],
            "processor_class": cfg.get("processor_class"),
            "normalization_mean": cfg.get("image_mean"),
            "normalization_std": cfg.get("image_std"),
            "wrapper_tokens_per_page": PAGE_WRAPPER_TOKENS,
            "wrapper_token_names_built_from_codepoints": [VISION_START, VISION_END],
            "wrapper_tokens_in_tokenizer_special_tokens": [
                VISION_START in tok_cfg.get("additional_special_tokens", []),
                VISION_END in tok_cfg.get("additional_special_tokens", [])],
            "wrapper_token_occurrences_in_chat_template": [
                chat_tpl.count(VISION_START), chat_tpl.count(VISION_END)],
            "chat_template_has_add_vision_id_branch": "add_vision_id" in chat_tpl,
            "smart_resize_source":
                "transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize",
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "pt_to_px": "px = (page.rect * Matrix(dpi/72)).irect 的宽高（渲染管线等价）",
            "px_convention_sensitivity_at_primary_dpi": {
                "pages_where_naive_round_differs": conv_diff["pages"],
                "max_abs_token_delta": conv_diff["max_abs_delta"],
                "naive_round_convention": "round(pt * dpi / 72)",
            },
            "tokens_formula": "(h_resized/28) * (w_resized/28) + 2",
        },
        "tokens_per_document": {
            "count": len(primary_totals), "sum": sum(primary_totals),
            "min": min(primary_totals), "p50": statistics.median(primary_totals),
            "p90": pctl(primary_totals, 0.9), "p95": pctl(primary_totals, 0.95),
            "max": max(primary_totals),
            "mean": round(statistics.mean(primary_totals), 1),
        },
        "tokens_per_page": {
            "count": len(primary_pages), "min": min(primary_pages),
            "p50": statistics.median(primary_pages), "p90": pctl(primary_pages, 0.9),
            "p95": pctl(primary_pages, 0.95), "max": max(primary_pages),
            "mean": round(statistics.mean(primary_pages), 1),
        },
        "tokens_per_question_evidence_union": {
            "count_with_resolvable_pages": len(union),
            "count_without_any_resolvable_page": len(q_rows) - len(union),
            "min": min(union), "p50": statistics.median(union),
            "p90": pctl(union, 0.9), "p95": pctl(union, 0.95), "max": max(union),
            "mean": round(statistics.mean(union), 1),
        },
        "tokens_per_multi_page_question_union": {
            "count": len(union_multi), "min": min(union_multi),
            "p50": statistics.median(union_multi), "p90": pctl(union_multi, 0.9),
            "max": max(union_multi),
            "mean": round(statistics.mean(union_multi), 1),
        },
        "by_dpi": by_dpi,
        "budget_implications": {
            "largest_evidence_union": {
                "doc_id": max(q_rows, key=lambda q: q["visual_tokens_union"])["doc_id"],
                "pages": max(q_rows, key=lambda q: q["visual_tokens_union"])["pages_in_union"],
                "tokens": max(union),
                "headroom_under_64k": 65536 - max(union),
            },
            "evidence_union_view": "按标注证据页并集：单题视觉 token 最大 %d，全部低于 "
                              "64K；预算分配空间来自文本+生成与整文档全量的差额。"
                              % max(union),
            "full_document_view": "按整文档全量：@%d dpi 有 %d/%d 份文档的视觉 token 已超 "
                             "64K、%d 份超 128K，故 64K 准入必须先定 dpi 与是否只送证据页。"
                             % (PRIMARY_DPI, by_dpi["dpi_%d" % PRIMARY_DPI]["documents_over_64k"],
                                len(doc_rows),
                                by_dpi["dpi_%d" % PRIMARY_DPI]["documents_over_128k"]),
            "sensitivity": "同一页几何下 dpi 从 64 到 264，单页中位 token 从 %d 到 %d，"
                           "超 64K 文档数从 %d 到 %d；dpi 未冻结前这些数只能当量纲用（D-040）。"
                           % (by_dpi.get("dpi_64", {}).get("tokens_per_page_p50"),
                              by_dpi.get("dpi_264", {}).get("tokens_per_page_p50"),
                              by_dpi.get("dpi_64", {}).get("documents_over_64k"),
                              by_dpi.get("dpi_264", {}).get("documents_over_64k")),
        },
        "cross_check_e0_4_render": cross_check,
        "evidence_page_mapping": {
            "questions_with_resolvable_pages": len(union),
            "questions_with_empty_page_annotation":
                sum(1 for q in q_rows if q["pages_annotated"] == 0),
            "questions_resolved_partly_by_page_labels":
                sum(1 for q in q_rows if q["pages_via_label"]),
            "pages_resolved_by_page_labels":
                sum(q["pages_via_label"] for q in q_rows),
            "questions_with_unusable_page_values":
                sum(1 for q in q_rows if q["pages_unusable"]),
            "unusable_page_values": unusable_values,
            "questions_with_parse_failure": len(parse_failures),
            "docs_with_page_labels": len(label_info),
            "page_label_nondecimal_segments":
                sum(v["nondecimal_or_prefix"] for v in label_info.values()),
        },
        "budget_view": {
            "documents_over_8k": sum(1 for t in primary_totals if t > 8192),
            "documents_over_32k": sum(1 for t in primary_totals if t > 32768),
            "documents_over_64k": sum(1 for t in primary_totals if t > 65536),
            "documents_over_128k": sum(1 for t in primary_totals if t > 131072),
            "questions_over_8k": sum(1 for v in union if v > 8192),
            "questions_over_32k": sum(1 for v in union if v > 32768),
            "questions_over_64k": sum(1 for v in union if v > 65536),
            "multi_page_questions_over_8k": sum(1 for v in union_multi if v > 8192),
            "multi_page_questions_over_32k": sum(1 for v in union_multi if v > 32768),
        },
        "budget_note": "只计视觉 token；问题文本、system 段、chat template 其余部分与"
                       "生成长度均未计入。8K/32K/64K/128K 沿用报告 D-039 的核心上限与"
                       "条件扩展口径；dpi 档位未冻结（D-040），本表为候选网格算术量。",
        "clamp_note": "rescaled=经 smart_resize 后尺寸与直接取整到 28 倍数不一致的页面，"
                      "即受 min_pixels/max_pixels 约束改写的页面。",
        "top5_documents": [{"doc_id": r["doc_id"], "pages": r["pages"],
                            "tokens": r["tokens_total_%ddpi" % PRIMARY_DPI]}
                           for r in doc_rows[:5]],
        "bottom5_documents": [{"doc_id": r["doc_id"], "pages": r["pages"],
                               "tokens": r["tokens_total_%ddpi" % PRIMARY_DPI]}
                              for r in doc_rows[-5:]],
        "gaps": [
            "未运行 image processor 的真实预处理，算术量与 processor 输出的一致性未验证"
            "（E0.5 第二步）",
            "px 换算已对 E0.4 实测栅格尺寸交叉核对（见 cross_check_e0_4_render），但"
            "processor 内部 resize/归一化后送进视觉塔的实际张量尺寸仍未直接观测",
            "未跑模型与 GPU：真实序列长度、峰值显存、时延、64K 准入均未实测（E0.16）",
            "问题文本 / system / 生成保留 token 未计入，故本表是序列长度的下界分量",
            "add_vision_id 若开启会额外加 'Picture N:'，本轮按默认关闭计（未验证）",
            "PageLabels 换算规则尚未进入预注册口径，本轮只登记可换算量（D-045）",
            "dpi 与预算档位未冻结（D-040）",
        ],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    provenance = {
        "generated_utc": summary["generated_utc"],
        "method": "页面几何(fitz page.rect) → 渲染等价像素 (rect*Matrix(dpi/72)).irect → "
                  "官方 smart_resize(factor=28, min/max_pixels) → (h/28)*(w/28) 个合并"
                  "视觉 token + 每页 2 个 vision_start/vision_end",
        "not_performed": ["未栅格化像素", "未运行 image processor", "未加载模型权重",
                          "未使用 GPU"],
        "inputs_verified": {
            "preprocessor_config.json": {"size": os.path.getsize(CFG),
                                         "sha256": sha256_file(CFG)},
            "chat_template.json": {"size": os.path.getsize(CHAT),
                                   "sha256": sha256_file(CHAT)},
            "tokenizer_config.json": {"size": os.path.getsize(TOKENIZER_CFG),
                                      "sha256": sha256_file(TOKENIZER_CFG)},
            "data__samples.json": {"size": os.path.getsize(SNAP),
                                   "sha256": sha256_file(SNAP)},
            "pdfs_manifest": {"size": os.path.getsize(MANIFEST),
                              "sha256": sha256_file(MANIFEST)},
            "e0_4_per_document_pages.csv": {"size": os.path.getsize(E04_CSV),
                                            "sha256": sha256_file(E04_CSV)},
        },
        "config_channel": "hf-mirror 取回，按固定 revision 的 git blob SHA-1 校验；"
                          "未下载模型权重",
        "environment": {"python": sys.version.split()[0],
                        "pymupdf": fitz.__doc__.strip().splitlines()[0] if fitz.__doc__ else None,
                        "transformers": transformers.__version__,
                        "torch": torch.__version__,
                        "cuda_available": torch.cuda.is_available()},
        "outputs": sorted(os.listdir(OUT)),
        "script": os.path.basename(__file__),
        "rerun": "python 实验数据/MMLongBench-Doc/e0_5_visual_tokens_arithmetic.py",
    }
    with open(os.path.join(OUT, "provenance.json"), "w", encoding="utf-8") as f:
        json.dump(provenance, f, ensure_ascii=False, indent=2)

    light = {k: summary[k] for k in
             ("stage", "pdfs_computed", "pages_computed", "questions_computed",
              "n_geometry_errors", "n_parse_failures", "primary_dpi",
              "tokens_per_page", "tokens_per_document",
              "tokens_per_question_evidence_union",
              "tokens_per_multi_page_question_union", "budget_view",
              "evidence_page_mapping", "elapsed_seconds")}
    print(json.dumps(light, ensure_ascii=False, indent=2))
    print(json.dumps({k: v["total_tokens"] for k, v in by_dpi.items()},
                     ensure_ascii=False))
    print(json.dumps({k: cross_check[k] for k in
                      ("e0_4_render_dpi", "comparable_to_primary_dpi",
                       "e0_4_top_sizes_covered_pages",
                       "arithmetic_pages_matching_those_sizes",
                       "distinct_px_sizes_arithmetic")}, ensure_ascii=False))
    return 0 if (not errors and not parse_failures
                 and len(doc_rows) == len(files) and not missing_pdf) else 1


if __name__ == "__main__":
    sys.exit(main())

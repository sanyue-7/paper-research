"""Experiment 10 (Stage 2 Full 28-Question 7-Domain Budget Curve) on Colab L4 (22.03 GiB):
Strict matched-budget comparison across all 7 MMLongBench-Doc domains (28 questions: 14 multi + 14 single),
exact same PDFs, DPI cap, PreallocatedKVCache, prompt, and auto-scorer as Experiment 6 & Experiment 8.

Supports configurable `--keep` (e.g. 0.20 or 0.30), `--arms` (comma-separated from:
g_pool, uniform, v3, v3_plocal), and `--out` filename so we can build the complete
Accuracy-vs-Sparsity Pareto Curve (10% / 20% / 30% / 100% Dense) cleanly with resume support!

Incremental JSON saved after EVERY PDF; supports automatic resume if output file already exists.
"""
import argparse
import gc
import json
import math
import re
import sys
import time
import types
import urllib.parse
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

QWEN_REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
QWEN_REV = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
MMLONGBENCH_COMMIT = "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384"
SAMPLES_URL = f"https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/{MMLONGBENCH_COMMIT}/data/samples.json"
PDF_RAW_BASE = f"https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/{MMLONGBENCH_COMMIT}/data/documents"
PDF_HF_BASE = "https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/resolve/main/documents"

WORK_DIR = Path("/content/pdf_sparse_exp")
PDF_DIR = WORK_DIR / "pdfs"

# Exact same 7 PDFs & 28 questions as Experiment 6 & Experiment 8
TARGET_DOCS = [
    ("germanwingsdigitalcrisisanalysis-150403064828-conversion-gate01_95.pdf", [730, 731, 726, 728]),
    ("q1-2023-bilibili-inc-investor-presentation.pdf", [494, 495, 488, 490]),
    ("camry_ebrochure.pdf", [485, 487, 480, 482]),
    ("8dfc21ec151fb9d3578fc32d5c4e5df9.pdf", [515, 516, 507, 509]),
    ("c31e6580d0175ab3f9d99d1ff0bfa000.pdf", [823, 824, 825, 929]),
    ("f8d3a162ab9507e021d83dd109118b60.pdf", [381, 382, 826, 828]),
    ("STEPBACK.pdf", [457, 459, 453, 454]),
]


def make_v3_cfg(keep_ratio: float, visual_mode: str = "plocal") -> dict:
    return {
        "beta": 0.60,
        "lam_pg": 0.35,
        "vis_lam": 0.50,
        "eta": 0.50,
        "top_m_frac": 0.28,
        "floor_cov": round(0.30 * keep_ratio, 4),
        "cap_cov": round(min(0.85, 2.50 * keep_ratio), 4),
        "temp": 1.0,
        "visual_mode": visual_mode,
        "local_cap_frac": 0.75,
    }


def download_file(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        dst.write_bytes(resp.read())
    return dst


def download_pdf(doc_id: str) -> Path:
    dst = PDF_DIR / doc_id
    if dst.exists() and dst.stat().st_size > 100 and dst.read_bytes()[:4] == b"%PDF":
        return dst
    for base in [PDF_RAW_BASE, PDF_HF_BASE]:
        try:
            download_file(f"{base}/{urllib.parse.quote(doc_id)}", dst)
            if dst.read_bytes()[:4] == b"%PDF":
                return dst
            dst.unlink(missing_ok=True)
        except Exception as e:
            print(f"  [warn] {doc_id} from {base}: {e}", flush=True)
    raise RuntimeError(f"Failed to download {doc_id}")


# ---------- Exact Exp-6/8 Auto Scorer ----------
def _norm_text(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[\"'`]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,;:")


def _is_abstention(pred: str) -> bool:
    p = _norm_text(pred)
    return any(
        kw in p
        for kw in [
            "not answerable",
            "cannot be determined",
            "not provided",
            "not mentioned",
            "not specified",
            "no information",
            "does not contain",
            "does not provide",
            "unanswerable",
        ]
    )


def _extract_floats(s: str):
    cleaned = str(s).replace(",", "")
    return [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", cleaned)]


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def _anls(pred: str, gold: str, thresh: float = 0.5) -> float:
    a, b = _norm_text(pred), _norm_text(gold)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if b in a and len(b) >= 3:
        return 1.0
    sim = 1.0 - _levenshtein(a, b) / max(len(a), len(b))
    return sim if sim >= thresh else 0.0


def score_prediction(pred: str, gold: str, fmt: str) -> float:
    g_raw = str(gold).strip()
    if g_raw.lower() == "not answerable":
        return 1.0 if _is_abstention(pred) else 0.0
    if _is_abstention(pred):
        return 0.0
    fmt_l = (fmt or "").strip().lower()
    if fmt_l in ("int", "float"):
        g_nums = _extract_floats(g_raw)
        p_nums = _extract_floats(pred)
        if not g_nums or not p_nums:
            return 0.0
        g_val = g_nums[0]
        tol = 0.01 * max(abs(g_val), 1e-6) if fmt_l == "float" else 1e-6
        for pv in p_nums:
            if abs(pv - g_val) <= tol:
                return 1.0
            if "%" in g_raw and abs(pv * 100.0 - g_val) <= tol:
                return 1.0
        return 0.0
    if fmt_l == "list":
        try:
            items = eval(g_raw)
            if not isinstance(items, list):
                items = [g_raw]
        except Exception:
            items = [x.strip() for x in g_raw.strip("[]").split(",") if x.strip()]
        if not items:
            return 0.0
        p_norm = _norm_text(pred)
        hits = 0
        for it in items:
            it_s = str(it).strip()
            it_n = _norm_text(it_s)
            if not it_n:
                continue
            if it_n in p_norm:
                hits += 1
            else:
                it_nums = _extract_floats(it_s)
                p_nums = _extract_floats(pred)
                if it_nums and any(abs(pn - it_nums[0]) <= 0.01 * max(abs(it_nums[0]), 1e-6) for pn in p_nums):
                    hits += 1
        return hits / len(items)
    return 1.0 if _anls(pred, g_raw, thresh=0.5) >= 0.8 else 0.0


def extract_page_spans(input_ids_list: list[int], vs_id: int, ve_id: int) -> list[tuple[int, int]]:
    spans = []
    cur = None
    for i, tid in enumerate(input_ids_list):
        if tid == vs_id:
            cur = i
        elif tid == ve_id and cur is not None:
            spans.append((cur, i))
            cur = None
    return spans


# ---------- Selection Algorithms ----------
def select_floor_guarded_mask(
    scores: torch.Tensor,
    q_offset: int,
    q_pooling_size: int,
    keep_ratio: float,
    alpha: float,
    page_spans: list[tuple[int, int]],
) -> torch.Tensor:
    """Exact Exp 6 G-pool (alpha=0.0) & Uniform (alpha=1.0)."""
    H, n_qb, k_len = scores.shape
    blk_mask = torch.zeros((H, n_qb, k_len), dtype=torch.bool, device=scores.device)
    sink_end = min(q_pooling_size, k_len)
    blk_mask[:, :, :sink_end] = True
    for local_qb in range(n_qb):
        s_q = q_offset + local_qb * q_pooling_size
        e_q = min(k_len, s_q + q_pooling_size)
        blk_mask[:, local_qb, s_q:e_q] = True
        disc_len = s_q - sink_end
        if disc_len <= 0:
            continue
        budget = max(1, min(disc_len, int(round(disc_len * keep_ratio))))
        if budget >= disc_len:
            blk_mask[:, local_qb, sink_end:s_q] = True
            continue
        sc = scores[:, local_qb, sink_end:s_q]
        if alpha <= 0.0 or not page_spans:
            topk_idx = torch.topk(sc, k=budget, dim=-1, largest=True, sorted=False).indices
            blk_mask[:, local_qb, sink_end:s_q].scatter_(1, topk_idx, True)
            continue

        active_pages = []
        for ps, pe in page_spans:
            a = max(ps, sink_end) - sink_end
            b = min(pe + 1, s_q) - sink_end
            if b > a:
                active_pages.append((a, b))
        if len(active_pages) <= 1:
            topk_idx = torch.topk(sc, k=budget, dim=-1, largest=True, sorted=False).indices
            blk_mask[:, local_qb, sink_end:s_q].scatter_(1, topk_idx, True)
            continue

        sel_mask = torch.zeros((H, disc_len), dtype=torch.bool, device=scores.device)
        floor_total = int(round(budget * alpha))
        pg_lens = [b - a for a, b in active_pages]
        sum_pg = sum(pg_lens)
        if floor_total > 0 and sum_pg > 0:
            raw_q = [floor_total * (L / sum_pg) for L in pg_lens]
            quotas = [min(L, int(math.floor(q))) for q, L in zip(raw_q, pg_lens)]
            rem_f = floor_total - sum(quotas)
            order = sorted(range(len(active_pages)), key=lambda i: raw_q[i] - quotas[i], reverse=True)
            for idx in order:
                if rem_f <= 0:
                    break
                if quotas[idx] < pg_lens[idx]:
                    quotas[idx] += 1
                    rem_f -= 1
            for (a, b), qk in zip(active_pages, quotas):
                if qk <= 0:
                    continue
                if qk >= b - a:
                    sel_mask[:, a:b] = True
                else:
                    idx_p = torch.topk(sc[:, a:b], k=qk, dim=-1, largest=True, sorted=False).indices + a
                    sel_mask.scatter_(1, idx_p, True)

        kept_now = int(sel_mask[0].sum().item())
        rem = budget - kept_now
        if rem > 0:
            sc_rem = sc.masked_fill(sel_mask, float("-inf"))
            rem_idx = torch.topk(sc_rem, k=rem, dim=-1, largest=True, sorted=False).indices
            sel_mask.scatter_(1, rem_idx, True)
        blk_mask[:, local_qb, sink_end:s_q] = sel_mask
    return blk_mask


def build_clean_q_blocks(
    q: torch.Tensor,
    q_offset: int,
    q_pooling_size: int,
    q_text_start: int,
    q_content_start: int | None = None,
):
    B, H, L, D = q.shape
    g_start = q_offset
    loc_txt = max(0, min(L, q_text_start - g_start))
    spans = []
    pos = 0
    while pos < loc_txt:
        nxt = min(loc_txt, pos + q_pooling_size)
        spans.append((pos, nxt))
        pos = nxt

    boiler_qb_idx = None
    quest_qb_indices = []
    if loc_txt < L:
        loc_cnt = max(loc_txt, min(L, q_content_start - g_start)) if q_content_start is not None else loc_txt
        if loc_cnt > loc_txt:
            p = loc_txt
            while p < loc_cnt:
                nxt = min(loc_cnt, p + q_pooling_size)
                boiler_qb_idx = len(spans)
                spans.append((p, nxt))
                p = nxt
        p = loc_cnt
        while p < L:
            nxt = min(L, p + q_pooling_size)
            quest_qb_indices.append(len(spans))
            spans.append((p, nxt))
            p = nxt

    avg_q = torch.cat([q[:, :, s:e, :].mean(dim=2, keepdim=True) for s, e in spans], dim=2)
    return avg_q, spans, boiler_qb_idx, quest_qb_indices


def allocate_page_budgets(
    rel_h: torch.Tensor,
    pg_lens: list[int],
    budget: int,
    eta: float,
    top_m_frac: float,
    floor_cov: float,
    cap_cov: float,
    temp: float,
):
    H, n_pg = rel_h.shape
    device = rel_h.device
    lens_t = torch.tensor(pg_lens, dtype=torch.long, device=device)

    r_mean = rel_h.mean(dim=-1, keepdim=True)
    r_std = rel_h.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)
    rel_z = (rel_h - r_mean) / r_std
    rel_eff = (1.0 - eta) * rel_z + eta * rel_z.mean(dim=0, keepdim=True) if eta > 0.0 else rel_z

    floor_k = torch.minimum(lens_t, torch.round(lens_t.float() * floor_cov).long())
    if int(floor_k.sum().item()) > int(budget * 0.6):
        scale = (budget * 0.5) / max(1, int(floor_k.sum().item()))
        floor_k = torch.floor(floor_k.float() * scale).long()

    min_feasible_cap = int(math.ceil(budget / n_pg)) + 1
    cap_k = torch.minimum(
        lens_t,
        torch.maximum(
            torch.round(lens_t.float() * cap_cov).long(),
            torch.tensor(min_feasible_cap, dtype=torch.long, device=device),
        ),
    )
    cap_k = torch.maximum(cap_k, floor_k)

    k_alloc = floor_k.unsqueeze(0).expand(H, n_pg).clone()
    rem_budget = budget - int(floor_k.sum().item())
    if rem_budget <= 0:
        return k_alloc, k_alloc.cpu().tolist()

    top_m = min(n_pg, max(4, int(math.ceil(n_pg * top_m_frac))))
    top_vals, top_idx = torch.topk(rel_eff, k=top_m, dim=-1, largest=True)
    w = torch.softmax((top_vals - top_vals.mean(dim=-1, keepdim=True)) / max(temp, 1e-3), dim=-1)

    add_top = torch.zeros((H, n_pg), dtype=torch.long, device=device)
    add_top.scatter_(1, top_idx, torch.round(w * rem_budget).long())
    k_alloc = torch.minimum(cap_k.unsqueeze(0), k_alloc + add_top)

    k_list = k_alloc.cpu().tolist()
    cap_list = cap_k.cpu().tolist()
    len_list = lens_t.cpu().tolist()
    floor_list = floor_k.cpu().tolist()
    order_list = torch.argsort(rel_eff, dim=-1, descending=True).cpu().tolist()
    for h in range(H):
        row = k_list[h]
        ord_h = order_list[h]
        diff = budget - sum(row)
        if diff > 0:
            for limit_list in (cap_list, len_list):
                if diff <= 0:
                    break
                for pi in ord_h:
                    room = limit_list[pi] - row[pi]
                    if room > 0:
                        give = min(diff, room)
                        row[pi] += give
                        diff -= give
                        if diff <= 0:
                            break
        elif diff < 0:
            over = -diff
            for pi in reversed(ord_h):
                slack = row[pi] - floor_list[pi]
                if slack > 0:
                    take = min(over, slack)
                    row[pi] -= take
                    over -= take
                    if over <= 0:
                        break
    return torch.tensor(k_list, dtype=torch.long, device=device), k_list


def _find_current_page_start(pos: int, page_spans: list[tuple[int, int]]) -> int | None:
    for ps, pe in page_spans:
        if ps <= pos <= pe:
            return ps
    return None


def select_pquest_v3_mask(
    scores: torch.Tensor,
    qb_local_spans: list[tuple[int, int]],
    q_offset: int,
    q_pooling_size: int,
    keep_ratio: float,
    page_spans: list[tuple[int, int]],
    q_text_start: int,
    v3_cfg: dict,
    boiler_qb_idx: int | None = None,
    quest_qb_indices: list[int] | None = None,
) -> torch.Tensor:
    H, n_qb, k_len = scores.shape
    device = scores.device
    blk_mask = torch.zeros((H, n_qb, k_len), dtype=torch.bool, device=device)

    sink_end = min(q_pooling_size, k_len)
    blk_mask[:, :, :sink_end] = True

    quest_set = set(quest_qb_indices or [])
    sc_boiler_full = scores[:, boiler_qb_idx, :] if boiler_qb_idx is not None else None
    vis_lam = v3_cfg["vis_lam"]
    vis_mode = v3_cfg.get("visual_mode", "fast_z")
    local_cap_frac = v3_cfg.get("local_cap_frac", 0.75)

    for local_qb in range(n_qb):
        ls_q, le_q = qb_local_spans[local_qb]
        s_q = q_offset + ls_q
        e_q = q_offset + le_q
        blk_mask[:, local_qb, s_q:e_q] = True

        disc_len = s_q - sink_end
        if disc_len <= 0:
            continue
        total_budget = max(1, min(disc_len, int(round(disc_len * keep_ratio))))
        if total_budget >= disc_len:
            blk_mask[:, local_qb, sink_end:s_q] = True
            continue

        is_text_qb = s_q >= q_text_start
        txt_prefix_len = max(0, s_q - q_text_start) if is_text_qb else 0
        if txt_prefix_len > 0 and txt_prefix_len < total_budget:
            blk_mask[:, local_qb, q_text_start:s_q] = True
            vis_end = q_text_start
            vis_budget = total_budget - txt_prefix_len
        else:
            vis_end = s_q
            vis_budget = total_budget

        vis_len = vis_end - sink_end
        sc = scores[:, local_qb, sink_end:vis_end]

        if not (local_qb in quest_set):
            if vis_budget >= vis_len:
                blk_mask[:, local_qb, sink_end:vis_end] = True
                continue
            if vis_mode == "plocal" and not is_text_qb:
                cur_ps = _find_current_page_start(e_q - 1, page_spans)
                local_a = max(sink_end, cur_ps) if cur_ps is not None else vis_end
                raw_local_len = max(0, vis_end - local_a)
                max_local = int(round(vis_budget * local_cap_frac))
                hist_avail = max(0, local_a - sink_end)
                keep_local = min(raw_local_len, max(max_local, vis_budget - hist_avail))
                keep_local = min(keep_local, vis_budget)
                local_start = vis_end - keep_local
                if keep_local > 0:
                    blk_mask[:, local_qb, local_start:vis_end] = True
                hist_budget = vis_budget - keep_local
                if hist_budget > 0:
                    hist_len = local_start - sink_end
                    if hist_budget >= hist_len:
                        blk_mask[:, local_qb, sink_end:local_start] = True
                    else:
                        hist_sc = scores[:, local_qb, sink_end:local_start]
                        topk_idx = torch.topk(hist_sc, k=hist_budget, dim=-1, largest=True, sorted=False).indices
                        blk_mask[:, local_qb, sink_end:local_start].scatter_(1, topk_idx, True)
                continue

            active_pages = []
            for ps, pe in page_spans:
                a = max(ps, sink_end) - sink_end
                b = min(pe + 1, vis_end) - sink_end
                if b > a:
                    active_pages.append((a, b))
            if len(active_pages) <= 1:
                topk_idx = torch.topk(sc, k=vis_budget, dim=-1, largest=True, sorted=False).indices
                blk_mask[:, local_qb, sink_end:vis_end].scatter_(1, topk_idx, True)
            else:
                z_doc = (sc - sc.mean(dim=-1, keepdim=True)) / sc.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)
                z_pg = torch.zeros_like(sc)
                for a, b in active_pages:
                    seg = sc[:, a:b]
                    m = seg.mean(dim=-1, keepdim=True)
                    sd = seg.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)
                    z_pg[:, a:b] = (seg - m) / sd
                s_fast = (1.0 - vis_lam) * z_doc + vis_lam * z_pg
                topk_idx = torch.topk(s_fast, k=vis_budget, dim=-1, largest=True, sorted=False).indices
                blk_mask[:, local_qb, sink_end:vis_end].scatter_(1, topk_idx, True)
            continue

        active_pages = []
        for ps, pe in page_spans:
            a = max(ps, sink_end) - sink_end
            b = min(pe + 1, vis_end) - sink_end
            if b > a:
                active_pages.append((a, b))
        if len(active_pages) <= 1 or vis_budget >= vis_len:
            if vis_budget >= vis_len:
                blk_mask[:, local_qb, sink_end:vis_end] = True
            else:
                topk_idx = torch.topk(sc, k=vis_budget, dim=-1, largest=True, sorted=False).indices
                blk_mask[:, local_qb, sink_end:vis_end].scatter_(1, topk_idx, True)
            continue

        z_doc = (sc - sc.mean(dim=-1, keepdim=True)) / sc.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)
        z_pg = torch.zeros_like(sc)
        pg_lens = []
        for a, b in active_pages:
            seg = sc[:, a:b]
            med = seg.median(dim=-1, keepdim=True).values
            sd = seg.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)
            z_pg[:, a:b] = (seg - med) / sd
            pg_lens.append(b - a)

        if sc_boiler_full is not None:
            sc_b = sc_boiler_full[:, sink_end:vis_end]
            zb_doc = (sc_b - sc_b.mean(dim=-1, keepdim=True)) / sc_b.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-5)
            s_cal = (z_doc - v3_cfg["beta"] * zb_doc) + v3_cfg["lam_pg"] * z_pg
        else:
            s_cal = (1.0 - vis_lam) * z_doc + vis_lam * z_pg

        page_rel = []
        for a, b in active_pages:
            plen = b - a
            r_top = min(plen, max(16, plen // 20))
            page_rel.append(torch.topk(s_cal[:, a:b], k=r_top, dim=-1, largest=True, sorted=False).values.mean(dim=-1))
        rel_h = torch.stack(page_rel, dim=-1)

        sum_pg_len = sum(pg_lens)
        pg_budget = max(1, min(sum_pg_len, int(round(vis_budget * (sum_pg_len / vis_len))))) if sum_pg_len < vis_len else vis_budget
        k_alloc, k_list = allocate_page_budgets(
            rel_h, pg_lens=pg_lens, budget=pg_budget,
            eta=v3_cfg["eta"], top_m_frac=v3_cfg["top_m_frac"],
            floor_cov=v3_cfg["floor_cov"], cap_cov=v3_cfg["cap_cov"], temp=v3_cfg["temp"],
        )

        sel_mask = torch.zeros((H, vis_len), dtype=torch.bool, device=device)
        for pi, (a, b) in enumerate(active_pages):
            col_vals = [k_list[h][pi] for h in range(H)]
            max_k = max(col_vals)
            if max_k <= 0:
                continue
            top_idx = torch.topk(s_cal[:, a:b], k=max_k, dim=-1, largest=True, sorted=True).indices + a
            if min(col_vals) == max_k:
                sel_mask.scatter_(1, top_idx, True)
            elif min(col_vals) > 0:
                k_col = k_alloc[:, pi]
                rank_grid = torch.arange(max_k, device=device).unsqueeze(0)
                valid = rank_grid < k_col.unsqueeze(1)
                sel_mask.scatter_(1, torch.where(valid, top_idx, top_idx[:, :1]), True)
            else:
                for h in range(H):
                    kh = col_vals[h]
                    if kh > 0:
                        sel_mask[h, top_idx[h, :kh]] = True

        rem = vis_budget - pg_budget
        if rem > 0:
            sc_rem = s_cal.masked_fill(sel_mask, float("-inf"))
            rem_idx = torch.topk(sc_rem, k=rem, dim=-1, largest=True, sorted=False).indices
            sel_mask.scatter_(1, rem_idx, True)

        blk_mask[:, local_qb, sink_end:vis_end] = sel_mask

    return blk_mask


def get_lm_layers(model):
    if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    return model.model.layers


def make_arm_forward(orig_forward, PreallocatedKVCacheCls, apply_rotary_pos_emb, repeat_kv):
    @torch.no_grad()
    def arm_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        position_embeddings=None,
        cache=None,
        **kwargs,
    ):
        if past_key_values is None:
            past_key_values = cache
        bsz, q_len, _ = hidden_states.size()
        mode = getattr(self, "_exp_mode", "dense")
        cache_pos = kwargs.get("cache_position")

        if q_len == 1 or mode == "dense":
            if isinstance(past_key_values, PreallocatedKVCacheCls):
                query_states = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
                key_states = self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
                value_states = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
                cos, sin = position_embeddings
                query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx, {"cache_position": cache_pos}
                )
                key_states = repeat_kv(key_states, self.num_key_value_groups)
                value_states = repeat_kv(value_states, self.num_key_value_groups)
                if q_len == 1:
                    attn_out = F.scaled_dot_product_attention(query_states, key_states, value_states, is_causal=False)
                else:
                    k_total = key_states.shape[2]
                    q_offset = k_total - q_len
                    if q_offset == 0:
                        attn_out = F.scaled_dot_product_attention(query_states, key_states, value_states, is_causal=True)
                    else:
                        q_pos = torch.arange(q_offset, k_total, device=query_states.device)
                        k_pos = torch.arange(k_total, device=query_states.device)
                        cmask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
                        attn_out = F.scaled_dot_product_attention(query_states, key_states, value_states, attn_mask=cmask)
                attn_out = attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
                return self.o_proj(attn_out), None
            return orig_forward(
                hidden_states=hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                past_key_values=past_key_values, position_embeddings=position_embeddings, **kwargs,
            )

        query_states = self.q_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        key_states, value_states = past_key_values.update(
            key_states, value_states, self.layer_idx, {"cache_position": cache_pos}
        )
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        k_total = key_states.shape[2]
        q_offset = k_total - q_len
        q_pooling_size = 64
        num_heads = query_states.shape[1]
        head_dim = query_states.shape[3]
        device = query_states.device

        if mode in ("g_pool", "uniform"):
            alpha = 0.0 if mode == "g_pool" else 1.0
            n_qb = (q_len + q_pooling_size - 1) // q_pooling_size
            qb_local_spans = [(b * q_pooling_size, min(q_len, (b + 1) * q_pooling_size)) for b in range(n_qb)]
            avg_q = torch.cat([query_states[:, :, s:e, :].mean(dim=2, keepdim=True) for s, e in qb_local_spans], dim=2)
            scores = torch.bmm(avg_q[0].float() * (1.0 / math.sqrt(head_dim)), key_states[0].float().transpose(1, 2))
            blk_mask = select_floor_guarded_mask(
                scores, q_offset=q_offset, q_pooling_size=q_pooling_size,
                keep_ratio=self._exp_keep_ratio, alpha=alpha, page_spans=self._exp_page_spans,
            )
        else:
            avg_q, qb_local_spans, b_idx, q_idxs = build_clean_q_blocks(
                query_states, q_offset=q_offset, q_pooling_size=q_pooling_size,
                q_text_start=self._exp_q_text_start, q_content_start=self._exp_q_content_start,
            )
            n_qb = avg_q.shape[2]
            scores = torch.bmm(avg_q[0].float() * (1.0 / math.sqrt(head_dim)), key_states[0].float().transpose(1, 2))
            blk_mask = select_pquest_v3_mask(
                scores, qb_local_spans=qb_local_spans, q_offset=q_offset, q_pooling_size=q_pooling_size,
                keep_ratio=self._exp_keep_ratio, page_spans=self._exp_page_spans,
                q_text_start=self._exp_q_text_start, v3_cfg=self._exp_v3_cfg,
                boiler_qb_idx=b_idx, quest_qb_indices=q_idxs,
            )
        del scores, avg_q

        stats = self._exp_stats
        if stats is not None:
            kept_p = 0
            causal_p = 0
            for b, (ls_q, le_q) in enumerate(qb_local_spans):
                s_q = q_offset + ls_q
                rows = le_q - ls_q
                kept_p += int(blk_mask[:, b, :s_q].sum().item()) * rows + (rows * (rows + 1) // 2) * num_heads
                causal_p += (s_q * rows + rows * (rows + 1) // 2) * num_heads
            stats["kept_pairs"] += kept_p
            stats["causal_pairs"] += causal_p

            if k_total == self._exp_total_seq_len and self._exp_page_spans:
                last_m = blk_mask[:, -1, :]
                ev_pg_cov, non_ev_pg_cov, all_pg_cov = [], [], []
                ev_set = set(self._exp_ev_pages or [])
                for idx1, (ps, pe) in enumerate(self._exp_page_spans, start=1):
                    if pe < k_total:
                        cov = float(last_m[:, ps : pe + 1].sum().item()) / (num_heads * (pe - ps + 1))
                        all_pg_cov.append(cov)
                        if idx1 in ev_set:
                            ev_pg_cov.append(cov)
                        else:
                            non_ev_pg_cov.append(cov)
                stats["per_page_cov_layers"].append(all_pg_cov)
                if ev_pg_cov:
                    stats["ev_min_pg"].append(min(ev_pg_cov))
                    stats["ev_mean_pg"].append(sum(ev_pg_cov) / len(ev_pg_cov))
                if non_ev_pg_cov:
                    stats["non_ev_mean_pg"].append(sum(non_ev_pg_cov) / len(non_ev_pg_cov))

        attn_output = torch.empty_like(query_states)
        head_step = 7 if k_total <= 30000 else 4
        qblk_step = 8
        for qb0 in range(0, n_qb, qblk_step):
            qb1 = min(n_qb, qb0 + qblk_step)
            qs_l = qb_local_spans[qb0][0]
            qe_l = qb_local_spans[qb1 - 1][1]
            qs_g = q_offset + qs_l
            qe_g = q_offset + qe_l
            q_pos = torch.arange(qs_g, qe_g, device=device)
            k_pos = torch.arange(qe_g, device=device)
            causal_sub = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
            row_to_qb = torch.empty(qe_l - qs_l, dtype=torch.long, device=device)
            for idx_b, (ls_b, le_b) in enumerate(qb_local_spans[qb0:qb1]):
                row_to_qb[ls_b - qs_l : le_b - qs_l] = idx_b

            for h0 in range(0, num_heads, head_step):
                h1 = min(num_heads, h0 + head_step)
                sub_bm = blk_mask[h0:h1, qb0:qb1, :qe_g]
                tok_m = sub_bm[:, row_to_qb, :] & causal_sub.unsqueeze(0)
                out_sub = F.scaled_dot_product_attention(
                    query_states[:, h0:h1, qs_l:qe_l, :],
                    key_states[:, h0:h1, :qe_g, :],
                    value_states[:, h0:h1, :qe_g, :],
                    attn_mask=tok_m.unsqueeze(0),
                )
                attn_output[:, h0:h1, qs_l:qe_l, :] = out_sub

        del blk_mask
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
        return self.o_proj(attn_output), None

    return arm_forward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", type=float, default=0.20)
    parser.add_argument("--arms", type=str, default="g_pool,uniform,v3_plocal")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    keep_ratio = args.keep
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_specs = []
    for name in arm_names:
        if name == "g_pool":
            arm_specs.append(("g_pool", "g_pool", None))
        elif name == "dense":
            arm_specs.append(("dense", "dense", None))
        elif name == "uniform":
            arm_specs.append(("uniform", "uniform", None))
        elif name == "v3":
            arm_specs.append(("pquest_v3", "v3", make_v3_cfg(keep_ratio, visual_mode="fast_z")))
        elif name == "v3_plocal":
            arm_specs.append(("pquest_v3_plocal", "v3", make_v3_cfg(keep_ratio, visual_mode="plocal")))
        else:
            raise ValueError(f"Unknown arm: {name}")

    k_tag = int(round(keep_ratio * 100))
    out_name = args.out if args.out else f"l4_exp10_full28_k{k_tag}.json"
    out_path = WORK_DIR / out_name

    import fitz
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from transformers.cache_utils import Cache
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        apply_rotary_pos_emb,
        repeat_kv,
    )

    class PreallocatedKVCache(Cache):
        def __init__(self, num_layers: int, num_kv_heads: int, max_len: int, head_dim: int, dtype=torch.bfloat16, device="cuda"):
            try:
                super().__init__(layers=[])
            except TypeError:
                super().__init__()
            self.num_layers = num_layers
            self.max_len = max_len
            self.cur_len = 0
            self.k_cache = [torch.empty((1, num_kv_heads, max_len, head_dim), dtype=dtype, device=device) for _ in range(num_layers)]
            self.v_cache = [torch.empty((1, num_kv_heads, max_len, head_dim), dtype=dtype, device=device) for _ in range(num_layers)]

        def reset(self):
            self.cur_len = 0

        def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None):
            seq_in = key_states.shape[2]
            cache_pos = None if cache_kwargs is None else cache_kwargs.get("cache_position")
            if cache_pos is not None:
                start = int(cache_pos[0].item())
                end = start + seq_in
            else:
                start = self.cur_len if layer_idx == 0 else self.cur_len - seq_in
                end = start + seq_in
            self.k_cache[layer_idx][:, :, start:end, :] = key_states
            self.v_cache[layer_idx][:, :, start:end, :] = value_states
            if layer_idx == 0:
                self.cur_len = max(self.cur_len, end)
            return self.k_cache[layer_idx][:, :, :end, :], self.v_cache[layer_idx][:, :, :end, :]

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self.cur_len

        def get_max_cache_shape(self, layer_idx: int = 0) -> int:
            return self.max_len

        def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
            return self.cur_len

        def __len__(self) -> int:
            return self.num_layers

    def render_pdf_pages(pdf_path: Path, dpi: int):
        doc = fitz.open(pdf_path)
        mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        imgs = []
        for page in doc:
            pix = page.get_pixmap(matrix=mat, alpha=False)
            imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
        doc.close()
        return imgs

    @torch.inference_mode()
    def render_and_encode_pdf(model, processor, pdf_path: Path, vit_batch: int = 2, max_vis_tokens: int = 36000):
        chosen_dpi, imgs, inp = None, None, None
        for dpi in (120, 96, 72):
            imgs = render_pdf_pages(pdf_path, dpi)
            msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": "x"}]}]
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = processor(text=[text], images=imgs, return_tensors="pt")
            if int((inp["input_ids"] == model.config.image_token_id).sum().item()) <= max_vis_tokens or dpi == 72:
                chosen_dpi = dpi
                break

        pixel_values = inp["pixel_values"]
        image_grid_thw = inp["image_grid_thw"]
        n_imgs = image_grid_thw.shape[0]
        patch_counts = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).tolist()
        vis_list_cpu = []
        p_off = 0
        for b0 in range(0, n_imgs, vit_batch):
            b1 = min(n_imgs, b0 + vit_batch)
            n_p = sum(patch_counts[b0:b1])
            pv_b = pixel_values[p_off : p_off + n_p].to("cuda", dtype=model.dtype)
            thw_b = image_grid_thw[b0:b1].to("cuda")
            p_off += n_p
            v_out = model.model.get_image_features(pv_b, thw_b)
            if hasattr(v_out, "pooler_output") and v_out.pooler_output is not None:
                v_out = v_out.pooler_output
            if isinstance(v_out, (list, tuple)):
                v_out = torch.cat(v_out, dim=0)
            vis_list_cpu.append(v_out.cpu())
            del pv_b, thw_b, v_out
            torch.cuda.empty_cache()
        image_embeds_cpu = torch.cat(vis_list_cpu, dim=0)
        del vis_list_cpu, pixel_values, inp
        return chosen_dpi, imgs, image_embeds_cpu, image_grid_thw

    @torch.inference_mode()
    def prepare_question_inputs(model, processor, imgs, question_text, image_embeds_cpu, image_grid_thw, vs_id, ve_id):
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": question_text}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=imgs, return_tensors="pt")
        input_ids_cpu = inputs["input_ids"]
        ids_list = input_ids_cpu[0].tolist()
        seq_len = len(ids_list)
        page_spans = extract_page_spans(ids_list, vs_id, ve_id)
        q_text_start = page_spans[-1][1] + 1

        prefix_str = (
            "Answer the question concisely based ONLY on the provided document pages. "
            "Give only the direct final answer (exact number, name, or short list). "
            "If the document does not contain enough information, reply 'Not answerable'.\nQuestion:"
        )
        prefix_toks = processor.tokenizer.encode(prefix_str, add_special_tokens=False)
        suffix_len = seq_len - q_text_start
        q_content_start = q_text_start + min(len(prefix_toks), max(1, suffix_len - 5))

        lm = getattr(model.model, "language_model", model.model)
        embed_tokens = lm.embed_tokens if hasattr(lm, "embed_tokens") else model.get_input_embeddings()
        inputs_embeds_cpu = embed_tokens(input_ids_cpu.to("cuda")).cpu()
        img_mask_cpu = (input_ids_cpu == model.config.image_token_id)
        assert int(img_mask_cpu.sum().item()) == image_embeds_cpu.shape[0]
        inputs_embeds_cpu = inputs_embeds_cpu.masked_scatter(
            img_mask_cpu.unsqueeze(-1).expand_as(inputs_embeds_cpu), image_embeds_cpu
        )

        mm_tti = inputs.get("mm_token_type_ids")
        if mm_tti is None:
            mm_tti = (input_ids_cpu == model.config.image_token_id).to(torch.int32)
        pos_ids_gpu, rope_deltas = model.model.get_rope_index(
            input_ids_cpu.to("cuda"), mm_token_type_ids=mm_tti.to("cuda"), image_grid_thw=image_grid_thw.to("cuda")
        )
        pos_ids_cpu = pos_ids_gpu.cpu()
        rdelta_val = rope_deltas.to("cuda").view(1, 1, 1)
        del pos_ids_gpu, rope_deltas, inputs
        torch.cuda.empty_cache()

        return {
            "inputs_embeds_cpu": inputs_embeds_cpu,
            "pos_ids_cpu": pos_ids_cpu,
            "rdelta_val": rdelta_val,
            "seq_len": seq_len,
            "page_spans": page_spans,
            "q_text_start": q_text_start,
            "q_content_start": q_content_start,
        }

    @torch.inference_mode()
    def run_arm(model, processor, prep, pkv, mode, keep_ratio, v3_cfg=None, ev_pages=None, llm_chunk=2048, max_new_tokens=64):
        seq_len = prep["seq_len"]
        stats = {
            "kept_pairs": 0, "causal_pairs": 0, "ev_min_pg": [], "ev_mean_pg": [],
            "non_ev_mean_pg": [], "per_page_cov_layers": [],
        }
        for layer in get_lm_layers(model):
            a = layer.self_attn
            a._exp_mode = mode
            a._exp_keep_ratio = keep_ratio
            a._exp_page_spans = prep["page_spans"]
            a._exp_ev_pages = ev_pages or []
            a._exp_total_seq_len = seq_len
            a._exp_q_text_start = prep["q_text_start"]
            a._exp_q_content_start = prep["q_content_start"]
            a._exp_v3_cfg = v3_cfg
            a._exp_stats = stats

        pkv.reset()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()

        lm = getattr(model.model, "language_model", model.model)
        embed_tokens = lm.embed_tokens if hasattr(lm, "embed_tokens") else model.get_input_embeddings()
        last_hidden = None
        for s in range(0, seq_len, llm_chunk):
            e = min(seq_len, s + llm_chunk)
            emb_g = prep["inputs_embeds_cpu"][:, s:e, :].to("cuda", non_blocking=True)
            pos_g = prep["pos_ids_cpu"][:, :, s:e].to("cuda", non_blocking=True)
            cpos_g = torch.arange(s, e, device="cuda")
            o = lm(inputs_embeds=emb_g, position_ids=pos_g, past_key_values=pkv, use_cache=True, cache_position=cpos_g)
            if e == seq_len:
                last_hidden = o.last_hidden_state[:, -1:, :].clone()
            del o, emb_g, pos_g, cpos_g

        torch.cuda.synchronize()
        prefill_s = time.time() - t0
        t_dec = time.time()
        cur_tok = model.lm_head(last_hidden)[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_toks = [int(cur_tok.item())]
        eos_ids = {processor.tokenizer.eos_token_id}
        if isinstance(model.generation_config.eos_token_id, list):
            eos_ids.update(model.generation_config.eos_token_id)
        cur_pos = seq_len
        for _ in range(max_new_tokens - 1):
            if gen_toks[-1] in eos_ids:
                break
            o = lm(
                inputs_embeds=embed_tokens(cur_tok),
                position_ids=torch.full((3, 1, 1), cur_pos, device="cuda", dtype=torch.long) + prep["rdelta_val"],
                past_key_values=pkv, use_cache=True,
                cache_position=torch.tensor([cur_pos], device="cuda", dtype=torch.long),
            )
            cur_tok = model.lm_head(o.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_toks.append(int(cur_tok.item()))
            cur_pos += 1
            del o

        torch.cuda.synchronize()
        dec_s = time.time() - t_dec
        peak_gib = torch.cuda.max_memory_allocated() / 1024**3
        pred = processor.tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
        del last_hidden

        sparsity = 0.0 if mode == "dense" else 1.0 - (stats["kept_pairs"] / max(stats["causal_pairs"], 1))
        ev_min = sum(stats["ev_min_pg"]) / len(stats["ev_min_pg"]) if stats["ev_min_pg"] else None
        ev_mean = sum(stats["ev_mean_pg"]) / len(stats["ev_mean_pg"]) if stats["ev_mean_pg"] else None
        non_ev = sum(stats["non_ev_mean_pg"]) / len(stats["non_ev_mean_pg"]) if stats["non_ev_mean_pg"] else None
        snr = (ev_mean / non_ev) if (ev_mean is not None and non_ev and non_ev > 0) else None
        per_page_cov = None
        if stats["per_page_cov_layers"]:
            nl = len(stats["per_page_cov_layers"])
            np_ = len(stats["per_page_cov_layers"][0])
            per_page_cov = [round(sum(row[p] for row in stats["per_page_cov_layers"]) / nl, 4) for p in range(np_)]

        return {
            "pred": pred, "seq_len": seq_len, "keep_ratio": keep_ratio,
            "prefill_sec": round(prefill_s, 2), "decode_sec": round(dec_s, 2),
            "peak_gib": round(peak_gib, 2), "sparsity": round(sparsity, 4),
            "ev_min_pg_cov": round(ev_min, 4) if ev_min is not None else None,
            "ev_mean_pg_cov": round(ev_mean, 4) if ev_mean is not None else None,
            "non_ev_mean_pg_cov": round(non_ev, 4) if non_ev is not None else None,
            "ev_to_nonev_ratio": round(snr, 4) if snr is not None else None,
            "per_page_cov": per_page_cov,
        }

    t_start = time.time()
    print("=" * 84, flush=True)
    print(f"Experiment 10: Full 28-Question 7-Domain Budget Curve (keep={keep_ratio:.2f})", flush=True)
    print("=" * 84, flush=True)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {gpu_name} ({gpu_gb:.2f} GiB) | Arms: {[a[0] for a in arm_specs]} | out={out_path}", flush=True)

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    samples_path = download_file(SAMPLES_URL, WORK_DIR / "samples.json")
    samples = json.loads(samples_path.read_text(encoding="utf-8"))

    # Resume support
    existing_by_id = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for r in prev.get("records", []):
                existing_by_id[r["record_idx"]] = r
            print(f"  Resuming from existing {len(existing_by_id)} records in {out_path.name}", flush=True)
        except Exception as e:
            print(f"  [warn] Could not resume {out_path}: {e}", flush=True)

    processor = AutoProcessor.from_pretrained(QWEN_REPO, revision=QWEN_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_REPO, revision=QWEN_REV, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()

    for layer in get_lm_layers(model):
        a = layer.self_attn
        a._exp_mode = "dense"
        a.forward = types.MethodType(make_arm_forward(a.forward, PreallocatedKVCache, apply_rotary_pos_emb, repeat_kv), a)

    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config

    for doc_idx, (doc_id, rec_ids) in enumerate(TARGET_DOCS, start=1):
        need_any = any(
            (rid not in existing_by_id) or any(tag not in existing_by_id[rid].get("arms", {}) for tag, _, _ in arm_specs)
            for rid in rec_ids
        )
        if not need_any:
            print(f"\n================ [{doc_idx}/{len(TARGET_DOCS)}] {doc_id} (ALREADY DONE, SKIP) ================", flush=True)
            continue

        print(f"\n================ [{doc_idx}/{len(TARGET_DOCS)}] {doc_id} ================", flush=True)
        pdf_path = download_pdf(doc_id)
        t_vit = time.time()
        dpi, imgs, image_embeds_cpu, image_grid_thw = render_and_encode_pdf(model, processor, pdf_path, vit_batch=2)
        print(f"  Rendered {len(imgs)}p @{dpi}dpi | ViT cached {tuple(image_embeds_cpu.shape)} in {time.time()-t_vit:.1f}s", flush=True)

        pkv = PreallocatedKVCache(
            num_layers=cfg.num_hidden_layers, num_kv_heads=cfg.num_key_value_heads,
            max_len=int(image_embeds_cpu.shape[0]) + 1024,
            head_dim=cfg.hidden_size // cfg.num_attention_heads, dtype=torch.bfloat16, device="cuda",
        )

        for rec_idx in rec_ids:
            rec = existing_by_id.get(rec_idx)
            missing_arms = [sp for sp in arm_specs if rec is None or sp[0] not in rec.get("arms", {})]
            if not missing_arms:
                continue

            s = samples[rec_idx]
            ep = s.get("evidence_pages", "[]")
            ev_pages = sorted(set(json.loads(ep) if isinstance(ep, str) else list(ep)))
            kind = "multi" if len(ev_pages) >= 2 else ("single" if len(ev_pages) == 1 else "unans")
            fmt = s.get("answer_format", "Str")
            gold = str(s.get("answer", ""))
            q_txt = (
                "Answer the question concisely based ONLY on the provided document pages. "
                "Give only the direct final answer (exact number, name, or short list). "
                "If the document does not contain enough information, reply 'Not answerable'.\n"
                f"Question: {s['question']}"
            )
            prep = prepare_question_inputs(model, processor, imgs, q_txt, image_embeds_cpu, image_grid_thw, vs_id, ve_id)
            if rec is None:
                rec = {
                    "record_idx": rec_idx, "doc_id": doc_id, "doc_type": s.get("doc_type", ""),
                    "n_pages": len(imgs), "dpi": dpi, "seq_len": prep["seq_len"],
                    "kind": kind, "evidence_pages": ev_pages, "answer_format": fmt,
                    "question": s["question"], "gold": gold, "arms": {},
                }
            for tag, mode, v3_cfg in missing_arms:
                res = run_arm(
                    model, processor, prep, pkv, mode=mode, keep_ratio=keep_ratio, v3_cfg=v3_cfg,
                    ev_pages=ev_pages, llm_chunk=2048, max_new_tokens=64,
                )
                sc = score_prediction(res["pred"], gold, fmt)
                res["auto_score"] = round(sc, 4)
                rec["arms"][tag] = res
                _evm = res['ev_min_pg_cov'] if res['ev_min_pg_cov'] is not None else float('nan')
                _snr = res['ev_to_nonev_ratio'] if res['ev_to_nonev_ratio'] is not None else float('nan')
                print(
                    f"  rec={rec_idx:3d} ({kind:6s}) [{tag:16s}] sc={sc:.2f} | min={_evm*100:5.2f}% "
                    f"| SNR={_snr:.2f}x | sp={res['sparsity']*100:5.2f}% "
                    f"| t={res['prefill_sec']:4.1f}+{res['decode_sec']:.1f}s | pred={res['pred'][:45]!r}",
                    flush=True,
                )
            existing_by_id[rec_idx] = rec
            del prep
            torch.cuda.empty_cache()

        del pkv, image_embeds_cpu, image_grid_thw, imgs
        gc.collect()
        torch.cuda.empty_cache()

        ordered_records = [existing_by_id[rid] for _, rids in TARGET_DOCS for rid in rids if rid in existing_by_id]
        out_path.write_text(
            json.dumps({
                "meta": {
                    "gpu": gpu_name, "gpu_gib": round(gpu_gb, 2),
                    "keep_ratio": keep_ratio,
                    "arms": {a[0]: {"mode": a[1], "cfg": a[2]} for a in arm_specs},
                    "n_records_done": len(ordered_records),
                    "elapsed_sec": round(time.time() - t_start, 1),
                },
                "records": ordered_records,
            }, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    ordered_records = [existing_by_id[rid] for _, rids in TARGET_DOCS for rid in rids if rid in existing_by_id]
    print("\n" + "=" * 84, flush=True)
    print(f"ALL {len(ordered_records)} DONE (keep={keep_ratio:.2f}) in {(time.time()-t_start)/60:.1f} min!", flush=True)
    for tag, _, _ in arm_specs:
        all_s = [r["arms"][tag]["auto_score"] for r in ordered_records]
        m_s = [r["arms"][tag]["auto_score"] for r in ordered_records if r["kind"] == "multi"]
        s_s = [r["arms"][tag]["auto_score"] for r in ordered_records if r["kind"] == "single"]
        m_ev = [r["arms"][tag]["ev_min_pg_cov"] for r in ordered_records if r["kind"] == "multi" and r["arms"][tag]["ev_min_pg_cov"] is not None]
        m_snr = [r["arms"][tag]["ev_to_nonev_ratio"] for r in ordered_records if r["kind"] == "multi" and r["arms"][tag]["ev_to_nonev_ratio"] is not None]
        sp_m = [r["arms"][tag]["sparsity"] for r in ordered_records]
        pre_m = [r["arms"][tag]["prefill_sec"] for r in ordered_records]
        print(
            f"  {tag:16s} | ALL={sum(all_s)/len(all_s)*100:5.1f}% ({sum(all_s):5.2f}/28) "
            f"| MULTI={sum(m_s)/len(m_s)*100:5.1f}% | SINGLE={sum(s_s)/len(s_s)*100:5.1f}% "
            f"| evM={(sum(m_ev)/len(m_ev)*100 if m_ev else float('nan')):5.2f}% | SNR_M={(sum(m_snr)/len(m_snr) if m_snr else float('nan')):.2f}x "
            f"| sp={sum(sp_m)/len(sp_m)*100:5.2f}% | pre={sum(pre_m)/len(pre_m):.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

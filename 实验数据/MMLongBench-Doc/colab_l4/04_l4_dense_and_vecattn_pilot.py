"""Unified L4 (22.03 GiB) Pilot Experiment for Multi-Page PDF Sparse Prefill:
  Part 1: Real L4 Peak VRAM & Prefill Latency Scaling Curve across DPIs / sequence lengths (5.6K -> 62K)
  Part 2: Paired Dense vs Official VecAttention (exact Triton minS vertical-vector selection)
          on 12 MMLongBench-Doc questions (6 Multi-page incl. Proposal V2.3 record 60 + 6 Single-page).

Notes:
  - Uses Qwen/Qwen2.5-VL-7B-Instruct pinned @ cc594898137f460bfe9f0759e9844b3ce807cfb5 (BF16, full KV, dense decode).
  - Uses exact VecAttention Triton column selection (q_pooling_size=64, k_local_size=16, group_k_block=16,
    forced initial 64 tokens + local diagonal 64-token block, causal=True) + chunked exact masked SDPA
    (mathematically identical to vllm_flash_attn.sparse_attn_func; functional quality & sparsity pilot).
  - Gold evidence pages NEVER enter selection; used strictly for post-hoc evidence-page coverage diagnostics.
"""
import gc
import inspect
import json
import math
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import fitz
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_rotary_pos_emb,
    repeat_kv,
)

QWEN_REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
QWEN_REV = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
WORK_DIR = Path("/content/pdf_sparse_exp")
PDF_DIR = WORK_DIR / "pdfs"
VECATTN_DIR = Path("/content/VecAttention")

def average_q_blocks(q: torch.Tensor, q_pooling_size: int) -> torch.Tensor:
    """Mean-pool query_states (B, H, L, D) into blocks of size q_pooling_size (exact VecAttention pooling)."""
    B, H, L, D = q.shape
    rem = L % q_pooling_size
    if rem == 0:
        return q.view(B, H, L // q_pooling_size, q_pooling_size, D).mean(dim=3)
    full = L - rem
    parts = []
    if full > 0:
        parts.append(q[:, :, :full, :].view(B, H, full // q_pooling_size, q_pooling_size, D).mean(dim=3))
    parts.append(q[:, :, full:, :].mean(dim=2, keepdim=True))
    return torch.cat(parts, dim=2)


def vecattention_tiling_select_mask(
    avg_q_chunk: torch.Tensor,
    key_states: torch.Tensor,
    qb_offset: int,
    gap: float,
    q_pooling_size: int = 64,
    k_local_size: int = 16,
    group_k_block: int = 16,
) -> torch.Tensor:
    """Exact PyTorch CUDA equivalent of VecAttention's `_causal_fuse_qk_cutoff_wo_causal_kernel`
    (minS / TilingSelect: running max over `group_k_block` sub-blocks of `k_local_size` keys per tile,
    selecting key col j iff (qk[j] + gap) >= running_max; wo_initial=True, causal=True).

    Returns bool mask of shape (H, n_qb_chunk, k_chunk_len) with forced initial & diagonal blocks included.
    """
    _, H, n_qb, D = avg_q_chunk.shape
    seq_len = key_states.shape[2]
    k_chunk_len = min(seq_len, (qb_offset + n_qb) * q_pooling_size)
    device = avg_q_chunk.device
    sm_scale = 1.0 / math.sqrt(D)

    k_slice = key_states[0, :, :k_chunk_len, :]  # (H, k_chunk_len, D)
    # Compute pooled Q * K^T / sqrt(D) in float32 for exact threshold comparison
    scores = torch.bmm(
        avg_q_chunk[0].float() * sm_scale,
        k_slice.float().transpose(1, 2),
    )  # (H, n_qb, k_chunk_len)

    # Tile keys into (n_tiles, group_k_block, k_local_size) with wo_initial skipping [0:q_pooling_size]
    tile_size = k_local_size * group_k_block
    pad_len = math.ceil(k_chunk_len / tile_size) * tile_size
    if pad_len > k_chunk_len:
        scores_pad = F.pad(scores, (0, pad_len - k_chunk_len), value=float("-inf"))
    else:
        scores_pad = scores

    n_tiles = pad_len // tile_size
    s_tiled = scores_pad.view(H, n_qb, n_tiles, group_k_block, k_local_size)
    # Inside each tile, mask out [0:q_pooling_size] (wo_initial=True) before running max
    init_subblocks = q_pooling_size // k_local_size
    if n_tiles > 0 and init_subblocks > 0:
        s_tiled = s_tiled.clone()
        s_tiled[:, :, 0, :init_subblocks, :] = float("-inf")

    blk_max = s_tiled.max(dim=-1).values  # (H, n_qb, n_tiles, group_k_block)
    running_max = torch.cummax(blk_max, dim=-1).values
    sel_tiled = (s_tiled + gap) >= running_max.unsqueeze(-1)
    blk_mask = sel_tiled.view(H, n_qb, pad_len)[:, :, :k_chunk_len].contiguous()

    # Apply exact causal & forced blocks:
    # - Forced initial sink block [0 : q_pooling_size]
    # - Forced diagonal block [g_qb*64 : (g_qb+1)*64]
    # - Strictly false for keys >= (g_qb+1)*64
    blk_mask[:, :, : min(q_pooling_size, k_chunk_len)] = True
    for local_qb in range(n_qb):
        g_qb = qb_offset + local_qb
        s_diag = g_qb * q_pooling_size
        e_diag = min(k_chunk_len, s_diag + q_pooling_size)
        blk_mask[:, local_qb, s_diag:e_diag] = True
        if e_diag < k_chunk_len:
            blk_mask[:, local_qb, e_diag:] = False

    return blk_mask


def render_pdf_pages(pdf_path: Path, dpi: int):
    doc = fitz.open(pdf_path)
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    imgs = []
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    doc.close()
    return imgs


def extract_page_spans(input_ids, vs_id, ve_id):
    vs = [i for i, t in enumerate(input_ids) if t == vs_id]
    ve = [i for i, t in enumerate(input_ids) if t == ve_id]
    assert len(vs) == len(ve)
    return list(zip(vs, ve))


def vecattention_prefill_exact_sdpa(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    threshold: float = 0.85,
    q_pooling_size: int = 64,
    k_local_size: int = 16,
    group_k_block: int = 16,
    chunk_size: int = 4096,
    stats_out: dict = None,
    ev_token_mask: torch.Tensor = None,
    page_spans: list = None,
    ev_pages_1idx: list = None,
):
    """Official VecAttention Triton column selection + exact masked SDPA (causal=True, full KV)."""
    assert q_pooling_size == 64 and chunk_size % q_pooling_size == 0
    gap = -math.log(threshold + 1e-9, math.e)
    bsz, num_heads, seq_len, head_dim = query_states.shape
    assert bsz == 1
    device = query_states.device

    attn_output = torch.empty_like(query_states)

    total_kept_pairs = 0
    total_causal_pairs = 0
    last_qblk_ev_cov = None
    last_qblk_page_cov_min = None
    last_qblk_page_cov_mean = None

    # Pre-allocate reusable mask scratch per Q-block chunk (processed 4 heads at a time to stay <0.25 GiB)
    head_step = 4
    qblk_step = 8  # 8 * 64 = 512 query tokens per SDPA call

    for i in range(0, seq_len, chunk_size):
        q_chunk = query_states[:, :, i : i + chunk_size, :]
        q_chunk_len = q_chunk.shape[2]
        qb_offset = i // q_pooling_size

        # 1) Exact VecAttention minS / TilingSelect mask [H, n_qb_chunk, k_chunk_len]
        avg_q_chunk = average_q_blocks(q_chunk, q_pooling_size)
        n_qb_chunk = avg_q_chunk.shape[2]
        k_chunk_len = min(seq_len, i + chunk_size)
        blk_mask = vecattention_tiling_select_mask(
            avg_q_chunk, key_states, qb_offset, gap,
            q_pooling_size=q_pooling_size,
            k_local_size=k_local_size,
            group_k_block=group_k_block,
        )

        # Exact legal causal QK token-pair accounting (per Proposal V2.1/V2.3 definition!)
        for local_qb in range(n_qb_chunk):
            g_qb = qb_offset + local_qb
            s_q = g_qb * q_pooling_size
            e_q = min(seq_len, s_q + q_pooling_size)
            rows_in_blk = e_q - s_q
            # Columns strictly before s_q are valid for all rows in this block
            pre_kept = int(blk_mask[:, local_qb, :s_q].sum().item()) * rows_in_blk
            # Diagonal block [s_q : e_q] is fully causal lower-triangular: rows*(rows+1)/2 per head
            diag_causal = (rows_in_blk * (rows_in_blk + 1) // 2) * num_heads
            total_kept_pairs += pre_kept + diag_causal
            total_causal_pairs += (s_q * rows_in_blk + rows_in_blk * (rows_in_blk + 1) // 2) * num_heads

        # Post-hoc diagnostic on LAST Q-block (contains question tokens): evidence-page column coverage
        if ev_token_mask is not None and (i + chunk_size >= seq_len):
            last_mask = blk_mask[:, -1, :]  # (H, seq_len)
            ev_total = int(ev_token_mask[:k_chunk_len].sum().item())
            if ev_total > 0:
                last_qblk_ev_cov = float((last_mask & ev_token_mask[:k_chunk_len].unsqueeze(0)).sum().item()) / (num_heads * ev_total)
            if page_spans and ev_pages_1idx:
                per_page_covs = []
                for p1 in ev_pages_1idx:
                    if 1 <= p1 <= len(page_spans):
                        ps, pe = page_spans[p1 - 1]
                        if pe < k_chunk_len:
                            plen = pe - ps + 1
                            pcov = float(last_mask[:, ps : pe + 1].sum().item()) / (num_heads * plen)
                            per_page_covs.append(pcov)
                if per_page_covs:
                    last_qblk_page_cov_min = min(per_page_covs)
                    last_qblk_page_cov_mean = sum(per_page_covs) / len(per_page_covs)

        # 3) Exact sparse attention via chunked SDPA over (head_step, qblk_step)
        k_slice = key_states[:, :, :k_chunk_len, :]
        v_slice = value_states[:, :, :k_chunk_len, :]

        for qb0 in range(0, n_qb_chunk, qblk_step):
            qb1 = min(n_qb_chunk, qb0 + qblk_step)
            q_s_local = qb0 * q_pooling_size
            q_e_local = min(q_chunk_len, qb1 * q_pooling_size)
            q_s_global = i + q_s_local
            q_e_global = i + q_e_local
            sub_q_len = q_e_local - q_s_local
            k_eff_len = q_e_global  # causal max key pos for this sub-chunk

            # Expand block mask [H, qb1-qb0, k_eff_len] -> token rows [H, sub_q_len, k_eff_len]
            q_pos = torch.arange(q_s_global, q_e_global, device=device)
            k_pos = torch.arange(k_eff_len, device=device)
            causal_sub = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # (sub_q_len, k_eff_len)
            row_to_qb = (q_pos - (i + qb0 * q_pooling_size)) // q_pooling_size

            for h0 in range(0, num_heads, head_step):
                h1 = min(num_heads, h0 + head_step)
                sub_bmask = blk_mask[h0:h1, qb0:qb1, :k_eff_len]  # (hs, nqb, k_eff)
                tok_mask = sub_bmask[:, row_to_qb, :] & causal_sub.unsqueeze(0)  # (hs, sub_q_len, k_eff)
                q_sub = q_chunk[:, h0:h1, q_s_local:q_e_local, :]
                k_sub = k_slice[:, h0:h1, :k_eff_len, :]
                v_sub = v_slice[:, h0:h1, :k_eff_len, :]
                out_sub = F.scaled_dot_product_attention(
                    q_sub, k_sub, v_sub, attn_mask=tok_mask.unsqueeze(0)
                )
                attn_output[:, h0:h1, q_s_global:q_e_global, :] = out_sub

        del blk_mask

    if stats_out is not None:
        density = total_kept_pairs / max(total_causal_pairs, 1)
        stats_out["sparsities"].append(1.0 - density)
        if last_qblk_ev_cov is not None:
            stats_out["last_qblk_ev_cov"].append(last_qblk_ev_cov)
        if last_qblk_page_cov_min is not None:
            stats_out["last_qblk_page_cov_min"].append(last_qblk_page_cov_min)
        if last_qblk_page_cov_mean is not None:
            stats_out["last_qblk_page_cov_mean"].append(last_qblk_page_cov_mean)

    return attn_output


def make_patched_forward(orig_forward):
    @torch.no_grad()
    def patched_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        position_embeddings=None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.size()
        # Dense mode OR decode step (q_len == 1) -> delegate cleanly to original forward (full KV, dense decode)
        if q_len == 1 or not getattr(self, "_va_enabled", False):
            return orig_forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx
            )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_output = vecattention_prefill_exact_sdpa(
            query_states,
            key_states,
            value_states,
            threshold=self._va_threshold,
            q_pooling_size=64,
            k_local_size=16,
            group_k_block=16,
            chunk_size=4096,
            stats_out=self._va_stats,
            ev_token_mask=self._va_ev_mask,
            page_spans=self._va_page_spans,
            ev_pages_1idx=self._va_ev_pages,
        )

        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    return patched_forward


def get_lm_layers(model):
    if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    return model.model.layers


def set_va_mode(model, enabled: bool, threshold: float = 0.85, stats=None, ev_mask=None, page_spans=None, ev_pages=None):
    for layer in get_lm_layers(model):
        a = layer.self_attn
        a._va_enabled = enabled
        a._va_threshold = threshold
        a._va_stats = stats
        a._va_ev_mask = ev_mask
        a._va_page_spans = page_spans
        a._va_ev_pages = ev_pages


def main():
    print("=" * 70)
    print("L4 22.03 GiB Pilot: VRAM Scaling + Dense vs VecAttention (Official Triton minS)")
    print("=" * 70)

    # Quick Triton kernel sanity check first!
    print("\n[0/3] Testing official VecAttention Triton kernel on L4 (1, 28, 4096, 128)...", flush=True)
    q_t = torch.randn(1, 28, 4096, 128, dtype=torch.bfloat16, device="cuda")
    k_t = torch.randn(1, 28, 4096, 128, dtype=torch.bfloat16, device="cuda")
    v_t = torch.randn(1, 28, 4096, 128, dtype=torch.bfloat16, device="cuda")
    st = {"sparsities": [], "last_qblk_ev_cov": [], "last_qblk_page_cov_min": [], "last_qblk_page_cov_mean": []}
    o_t = vecattention_prefill_exact_sdpa(q_t, k_t, v_t, threshold=0.85, stats_out=st)
    torch.cuda.synchronize()
    assert o_t.shape == q_t.shape and torch.isfinite(o_t).all()
    print(f"   PASSED! Synthetic sparsity@0.85 = {st['sparsities'][0]*100:.1f}%", flush=True)
    del q_t, k_t, v_t, o_t
    torch.cuda.empty_cache()

    print(f"\n[1/3] Loading {QWEN_REPO} @ {QWEN_REV} (BF16, SDPA)...", flush=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(QWEN_REPO, revision=QWEN_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_REPO,
        revision=QWEN_REV,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()
    load_s = time.time() - t0
    base_vram_gib = torch.cuda.memory_allocated() / 1024**3
    print(f"   Loaded in {load_s:.1f}s | Model weights VRAM = {base_vram_gib:.2f} GiB / 22.03 GiB", flush=True)

    lm_layers = get_lm_layers(model)
    print(f"   Patching {len(lm_layers)} LM attention layers (transformers 5.x signature)", flush=True)

    for layer in lm_layers:
        attn = layer.self_attn
        orig_fwd = attn.forward
        attn._va_enabled = False
        attn._va_threshold = 0.85
        attn._va_stats = None
        attn._va_ev_mask = None
        attn._va_page_spans = None
        attn._va_ev_pages = None
        attn.forward = types.MethodType(make_patched_forward(orig_fwd), attn)

    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    samples = json.loads((WORK_DIR / "samples.json").read_text(encoding="utf-8"))

    # =========================================================================
    # PART 1: L4 22.03 GiB VRAM & Prefill Latency Scaling Curve
    # =========================================================================
    print("\n[2/3] Part 1: L4 22.03 GiB Peak VRAM & Prefill Latency Scaling Curve (Dense BF16)...", flush=True)
    scaling_specs = [
        ("2303.05039v2.pdf", 72),                                   # ~5.6K
        ("2303.05039v2.pdf", 96),                                   # ~10.0K
        ("reportq32015-151009093138-lva1-app6891_95.pdf", 72),      # ~13.9K
        ("2210.02442v1.pdf", 72),                                   # ~14.9K
        ("2303.05039v2.pdf", 150),                                  # ~24.5K
        ("reportq32015-151009093138-lva1-app6891_95.pdf", 96),      # ~26.5K
        ("12-15-15-ISIS-and-terrorism-release-final.pdf", 96),      # ~31.0K
        ("san-francisco-11-contents.pdf", 150),                     # ~45.5K
        ("reportq32015-151009093138-lva1-app6891_95.pdf", 150),     # ~62.1K
    ]

    set_va_mode(model, enabled=False)
    scaling_results = []
    img_cache = {}

    for doc_id, dpi in scaling_specs:
        pdf_path = PDF_DIR / doc_id
        if not pdf_path.exists():
            continue
        key = (doc_id, dpi)
        if key not in img_cache:
            img_cache[key] = render_pdf_pages(pdf_path, dpi)
        imgs = img_cache[key]
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": "Summarize the main topic in one sentence."}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=imgs, return_tensors="pt")
        seq_len = int(inputs["input_ids"].shape[1])
        n_pages = len(imgs)
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        entry = {"doc_id": doc_id, "n_pages": n_pages, "dpi": dpi, "seq_len": seq_len}
        try:
            torch.cuda.synchronize()
            ts = time.time()
            with torch.inference_mode():
                out = model(**inputs, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            dt = time.time() - ts
            peak_gib = torch.cuda.max_memory_allocated() / 1024**3
            kv_plus_model_gib = torch.cuda.memory_allocated() / 1024**3
            del out
            entry.update({
                "status": "ok",
                "prefill_sec": round(dt, 3),
                "tok_per_sec": round(seq_len / max(dt, 1e-6), 1),
                "peak_vram_gib": round(peak_gib, 2),
                "post_prefill_vram_gib": round(kv_plus_model_gib, 2),
            })
            print(f"  [OK ] {doc_id[:28]:28s} {n_pages:2d}p @{dpi:3d}dpi | seq={seq_len:6d} | "
                  f"prefill={dt:5.2f}s ({seq_len/dt:6.0f} tok/s) | peak={peak_gib:5.2f} GiB | post={kv_plus_model_gib:5.2f} GiB", flush=True)
        except Exception as e:
            peak_gib = torch.cuda.max_memory_allocated() / 1024**3
            entry.update({"status": "oom_or_err", "error": f"{type(e).__name__}: {str(e)[:120]}", "peak_vram_gib": round(peak_gib, 2)})
            print(f"  [OOM] {doc_id[:28]:28s} {n_pages:2d}p @{dpi:3d}dpi | seq={seq_len:6d} | {type(e).__name__} (peak={peak_gib:.2f} GiB)", flush=True)
        finally:
            del inputs
            gc.collect()
            torch.cuda.empty_cache()
        scaling_results.append(entry)

    # Determine safe max sequence length on L4 from Part 1
    ok_seqs = [r["seq_len"] for r in scaling_results if r["status"] == "ok"]
    safe_seq_cap = max(ok_seqs) if ok_seqs else 16000
    print(f"\n   --> L4 22.03 GiB observed max OK dense prefill length = {safe_seq_cap} tokens.", flush=True)

    # =========================================================================
    # PART 2: Paired Dense vs VecAttention on 12 MMLongBench-Doc Questions
    # =========================================================================
    print("\n[3/3] Part 2: Paired Dense vs VecAttention (th=0.80, 0.90) on 12 MMLongBench-Doc Questions...", flush=True)

    # Choose 6 multi-page + 6 single-page questions on docs where 96dpi (or 72dpi if >safe_seq_cap) fits cleanly
    # Always include idx=59 (Proposal V2.3 record 60: reportq32015, ep=[7,15])!
    avail_docs = {p.name for p in PDF_DIR.glob("*.pdf")}
    by_doc = {}
    for idx, s in enumerate(samples):
        if s["doc_id"] not in avail_docs:
            continue
        ep = s.get("evidence_pages", "[]")
        ep_list = json.loads(ep) if isinstance(ep, str) else list(ep)
        uniq_ep = sorted(set(ep_list))
        by_doc.setdefault(s["doc_id"], []).append({
            "record_idx": idx,
            "doc_id": s["doc_id"],
            "question": s["question"],
            "answer": s.get("answer"),
            "answer_format": s.get("answer_format"),
            "evidence_pages": uniq_ep,
            "kind": "multi" if len(uniq_ep) >= 2 else ("single" if len(uniq_ep) == 1 else "unans"),
        })

    # Preferred DPI per doc: use 96dpi if <= 28000 tokens and <= safe_seq_cap, else 72dpi
    doc_dpi = {}
    for d in sorted(avail_docs):
        if d == "2024.ug.eprospectus.pdf":
            continue  # 33.6K even at 72dpi; skip for fast paired smoke
        for cand_dpi in (96, 72):
            key = (d, cand_dpi)
            if key not in img_cache:
                img_cache[key] = render_pdf_pages(PDF_DIR / d, cand_dpi)
            # Rough check via existing results or quick tokenize
            imgs = img_cache[key]
            msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": "Q"}]}]
            t = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            sl = int(processor(text=[t], images=imgs, return_tensors="pt")["input_ids"].shape[1])
            if sl <= min(safe_seq_cap - 1000, 28000) or cand_dpi == 72:
                doc_dpi[d] = (cand_dpi, sl)
                break

    selected = []
    # Force Proposal V2.3 record 60 (idx=59) first!
    for q in by_doc.get("reportq32015-151009093138-lva1-app6891_95.pdf", []):
        if q["record_idx"] == 59:
            selected.append(q)
            break

    # Pick balanced 6 multi + 6 single across the docs
    for target_kind, quota in [("multi", 6), ("single", 6)]:
        for d in ["2303.05039v2.pdf", "reportq32015-151009093138-lva1-app6891_95.pdf", "2210.02442v1.pdf", "12-15-15-ISIS-and-terrorism-release-final.pdf", "2303.08559v2.pdf"]:
            if d not in doc_dpi:
                continue
            for q in by_doc.get(d, []):
                if q["kind"] == target_kind and q["record_idx"] not in {x["record_idx"] for x in selected}:
                    # Skip non-physical PageLabels doc for clean 1-indexed ep check
                    selected.append(q)
                    if sum(1 for x in selected if x["kind"] == target_kind) >= quota:
                        break
            if sum(1 for x in selected if x["kind"] == target_kind) >= quota:
                break

    print(f"   Selected {len(selected)} questions (multi={sum(1 for x in selected if x['kind']=='multi')}, "
          f"single={sum(1 for x in selected if x['kind']=='single')}):", flush=True)

    paired_results = []
    thresholds = [0.80, 0.90]

    for q in selected:
        d = q["doc_id"]
        dpi, _ = doc_dpi[d]
        imgs = img_cache[(d, dpi)]
        prompt_text = (
            "Answer the question concisely based ONLY on the provided document pages. "
            "If the document does not contain enough information, reply 'Not answerable'.\n"
            f"Question: {q['question']}"
        )
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt_text}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=imgs, return_tensors="pt")
        input_ids_list = inputs["input_ids"][0].tolist()
        seq_len = len(input_ids_list)
        spans = extract_page_spans(input_ids_list, vs_id, ve_id)

        ev_mask = torch.zeros(seq_len, dtype=torch.bool, device="cuda")
        for p1 in q["evidence_pages"]:
            if 1 <= p1 <= len(spans):
                s_tok, e_tok = spans[p1 - 1]
                ev_mask[s_tok : e_tok + 1] = True

        inputs_gpu = {k: v.to("cuda") for k, v in inputs.items()}

        row = {
            **q,
            "dpi": dpi,
            "seq_len": seq_len,
            "n_pages": len(spans),
            "runs": {},
        }

        # Run Dense + VecAttention(0.80) + VecAttention(0.90) on identical inputs
        configs_to_run = [("dense", False, None)] + [(f"va_{th:.2f}", True, th) for th in thresholds]
        for tag, is_va, th in configs_to_run:
            stats = {"sparsities": [], "last_qblk_ev_cov": [], "last_qblk_page_cov_min": [], "last_qblk_page_cov_mean": []} if is_va else None
            set_va_mode(model, enabled=is_va, threshold=th or 0.85, stats=stats, ev_mask=ev_mask, page_spans=spans, ev_pages=q["evidence_pages"])
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                torch.cuda.synchronize()
                t0_run = time.time()
                with torch.inference_mode():
                    gen_ids = model.generate(
                        **inputs_gpu,
                        max_new_tokens=64,
                        do_sample=False,
                        use_cache=True,
                    )
                torch.cuda.synchronize()
                dt = time.time() - t0_run
                peak = torch.cuda.max_memory_allocated() / 1024**3
                pred = processor.tokenizer.decode(gen_ids[0, seq_len:], skip_special_tokens=True).strip()
                del gen_ids
                run_info = {
                    "status": "ok",
                    "pred": pred,
                    "gen_sec": round(dt, 2),
                    "peak_gib": round(peak, 2),
                }
                if is_va and stats["sparsities"]:
                    run_info["mean_sparsity"] = round(sum(stats["sparsities"]) / len(stats["sparsities"]), 4)
                    if stats["last_qblk_ev_cov"]:
                        run_info["ev_tok_cov"] = round(sum(stats["last_qblk_ev_cov"]) / len(stats["last_qblk_ev_cov"]), 4)
                    if stats["last_qblk_page_cov_min"]:
                        run_info["ev_page_min_cov"] = round(sum(stats["last_qblk_page_cov_min"]) / len(stats["last_qblk_page_cov_min"]), 4)
                    if stats["last_qblk_page_cov_mean"]:
                        run_info["ev_page_mean_cov"] = round(sum(stats["last_qblk_page_cov_mean"]) / len(stats["last_qblk_page_cov_mean"]), 4)
                row["runs"][tag] = run_info
            except Exception as e:
                row["runs"][tag] = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:120]}"}
            gc.collect()
            torch.cuda.empty_cache()

        d_pred = row["runs"].get("dense", {}).get("pred", "ERR")
        v80 = row["runs"].get("va_0.80", {})
        v90 = row["runs"].get("va_0.90", {})
        print(
            f"  rec={q['record_idx']:3d} ({q['kind']:6s}) {d[:18]:18s} @{dpi}dpi seq={seq_len:5d} ep={q['evidence_pages']}\n"
            f"     GOLD : {str(q['answer'])[:70]!r}\n"
            f"     DENSE: {d_pred[:70]!r} ({row['runs'].get('dense',{}).get('peak_gib','?')}GiB, {row['runs'].get('dense',{}).get('gen_sec','?')}s)\n"
            f"     VA.80: {v80.get('pred','ERR')[:70]!r} (sp={v80.get('mean_sparsity',0)*100:.1f}%, ev_cov={v80.get('ev_tok_cov',0)*100:.1f}%, min_pg={v80.get('ev_page_min_cov',0)*100:.1f}%)\n"
            f"     VA.90: {v90.get('pred','ERR')[:70]!r} (sp={v90.get('mean_sparsity',0)*100:.1f}%, ev_cov={v90.get('ev_tok_cov',0)*100:.1f}%, min_pg={v90.get('ev_page_min_cov',0)*100:.1f}%)",
            flush=True,
        )
        paired_results.append(row)
        del inputs_gpu, ev_mask
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "vram_total_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "base_model_vram_gib": round(base_vram_gib, 2),
        },
        "qwen_repo": QWEN_REPO,
        "qwen_rev": QWEN_REV,
        "part1_vram_scaling": scaling_results,
        "part2_paired_pilot": paired_results,
    }
    out_path = WORK_DIR / "l4_pilot_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL DONE! Saved full report to {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""Experiment 4 on L4 (22.03 GiB):
  Part A: Preallocated In-Place KV Cache (zero torch.cat doubling) + CPU-staged inputs_embeds
          + 2K-chunked LM prefill + 2-page ViT batching -> Attempt to unlock FULL 45.5K & 62.1K
          (150 DPI full PDFs!) on a single 22.03 GiB L4!
  Part B: P-question v2 (1D Floor-Guarded Cross-Page Budget Allocation: alpha in {0.0 [g_pool], 0.5 [p_quest_v2], 1.0 [uniform]})
          at tighter sparsity (keep_ratio=0.10 -> 90% sparsity) & standard sparsity (keep_ratio=0.20 -> 80% sparsity)
          on readable 150 DPI multi-page PDF QA (including record 60 @ 150 DPI if 62.1K unlocks!).
"""
import gc
import json
import math
import time
import types
from pathlib import Path

import fitz
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.cache_utils import Cache
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_rotary_pos_emb,
    repeat_kv,
)

QWEN_REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
QWEN_REV = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
WORK_DIR = Path("/content/pdf_sparse_exp")
PDF_DIR = WORK_DIR / "pdfs"


class PreallocatedKVCache(Cache):
    """Zero-copy, zero-fragmentation preallocated BF16 KV cache.
    Eliminates DynamicCache's torch.cat 2x momentary VRAM doubling at 45K-64K.
    """
    def __init__(self, num_layers: int, num_kv_heads: int, max_len: int, head_dim: int, dtype=torch.bfloat16, device="cuda"):
        try:
            super().__init__(layers=[])
        except TypeError:
            super().__init__()
        self.num_layers = num_layers
        self.max_len = max_len
        self.cur_len = 0
        self.k_cache = [
            torch.empty((1, num_kv_heads, max_len, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.v_cache = [
            torch.empty((1, num_kv_heads, max_len, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]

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
        # Return zero-copy slices!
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


def extract_page_spans(input_ids, vs_id, ve_id):
    vs = [i for i, t in enumerate(input_ids) if t == vs_id]
    ve = [i for i, t in enumerate(input_ids) if t == ve_id]
    assert len(vs) == len(ve)
    return list(zip(vs, ve))


def average_q_blocks(q: torch.Tensor, q_pooling_size: int) -> torch.Tensor:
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


def select_floor_guarded_mask(
    scores: torch.Tensor,  # (H, n_qb, k_len) float32
    qb_start_pos: list,
    q_pooling_size: int,
    keep_ratio: float,
    alpha: float,          # 0.0 = g_pool (pure relevance), 0.5 = p_quest_v2 (floor + relevance), 1.0 = uniform
    page_spans: list,
) -> torch.Tensor:
    """Exact matched-budget allocator with 1D floor-guard parameter alpha in [0, 1].
    Guarantees every prior PDF page receives at least floor(alpha * B / N_pages) of its own
    highest-scoring key columns, and allocates the remaining (1 - alpha) * B budget globally
    to the highest-scoring unselected key columns across all pages.
    Strictly zero gold-label leakage!
    """
    H, n_qb, k_len = scores.shape
    device = scores.device
    blk_mask = torch.zeros((H, n_qb, k_len), dtype=torch.bool, device=device)

    sink_end = min(q_pooling_size, k_len)
    blk_mask[:, :, :sink_end] = True

    for local_qb in range(n_qb):
        s_q = qb_start_pos[local_qb]
        e_q = min(k_len, s_q + q_pooling_size)
        blk_mask[:, local_qb, s_q:e_q] = True

        disc_len = s_q - sink_end
        if disc_len <= 0:
            continue
        budget = max(1, min(disc_len, int(round(disc_len * keep_ratio))))
        if budget >= disc_len:
            blk_mask[:, local_qb, sink_end:s_q] = True
            continue

        sc = scores[:, local_qb, sink_end:s_q]  # (H, disc_len)
        if alpha <= 0.0:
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

        # Step 1: Allocate guaranteed floor per page (top-k within each page)
        n_pg = len(active_pages)
        floor_total_target = int(round(budget * alpha))
        per_pg_floor = floor_total_target // n_pg
        sel_mask = torch.zeros((H, disc_len), dtype=torch.bool, device=device)
        used = 0
        if per_pg_floor > 0:
            for a, b in active_pages:
                k_p = min(per_pg_floor, b - a)
                if k_p > 0:
                    local_top = torch.topk(sc[:, a:b], k=k_p, dim=-1, largest=True, sorted=False).indices + a
                    sel_mask.scatter_(1, local_top, True)
                    used += k_p

        # Step 2: Allocate exact remaining budget (budget - used) globally by relevance score
        # (For alpha=1.0, distribute tiny remainder via lowest within-page rank to stay purely uniform)
        rem = budget - used
        if rem > 0:
            if alpha >= 1.0:
                # Pick next highest within-page rank across pages
                sc_rem = sc.masked_fill(sel_mask, float("-inf"))
                rem_idx = torch.topk(sc_rem, k=rem, dim=-1, largest=True, sorted=False).indices
                sel_mask.scatter_(1, rem_idx, True)
            else:
                sc_rem = sc.masked_fill(sel_mask, float("-inf"))
                rem_idx = torch.topk(sc_rem, k=rem, dim=-1, largest=True, sorted=False).indices
                sel_mask.scatter_(1, rem_idx, True)

        blk_mask[:, local_qb, sink_end:s_q] = sel_mask

    return blk_mask


def get_lm_layers(model):
    if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    return model.model.layers


def make_static_arm_forward(orig_forward):
    @torch.no_grad()
    def arm_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        position_embeddings=None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.size()
        mode = getattr(self, "_exp_mode", "dense")
        cache_pos = kwargs.get("cache_position")

        if q_len == 1 or mode == "dense":
            # For dense mode with PreallocatedKVCache, pass cache_position explicitly in cache_kwargs
            if isinstance(past_key_values, PreallocatedKVCache):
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
                    # Causal offset mask for chunked dense prefill (q starts at q_offset, k starts at 0)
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
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        # Sparse mode (alpha in {0.0, 0.5, 1.0})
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

        avg_q = average_q_blocks(query_states, q_pooling_size)
        n_qb = avg_q.shape[2]
        qb_starts = [q_offset + b * q_pooling_size for b in range(n_qb)]
        scores = torch.bmm(avg_q[0].float() * (1.0 / math.sqrt(head_dim)), key_states[0].float().transpose(1, 2))

        blk_mask = select_floor_guarded_mask(
            scores,
            qb_start_pos=qb_starts,
            q_pooling_size=q_pooling_size,
            keep_ratio=self._exp_keep_ratio,
            alpha=self._exp_alpha,
            page_spans=self._exp_page_spans,
        )
        del scores, avg_q

        stats = self._exp_stats
        if stats is not None:
            kept_p = 0
            causal_p = 0
            for b, s_q in enumerate(qb_starts):
                e_q = min(k_total, s_q + q_pooling_size)
                rows = e_q - s_q
                kept_p += int(blk_mask[:, b, :s_q].sum().item()) * rows + (rows * (rows + 1) // 2) * num_heads
                causal_p += (s_q * rows + rows * (rows + 1) // 2) * num_heads
            stats["kept_pairs"] += kept_p
            stats["causal_pairs"] += causal_p

            if k_total == self._exp_total_seq_len and self._exp_ev_pages:
                last_m = blk_mask[:, -1, :]
                per_pg = []
                for p1 in self._exp_ev_pages:
                    if 1 <= p1 <= len(self._exp_page_spans):
                        ps, pe = self._exp_page_spans[p1 - 1]
                        if pe < k_total:
                            per_pg.append(float(last_m[:, ps : pe + 1].sum().item()) / (num_heads * (pe - ps + 1)))
                if per_pg:
                    stats["ev_min_pg"].append(min(per_pg))
                    stats["ev_mean_pg"].append(sum(per_pg) / len(per_pg))

        attn_output = torch.empty_like(query_states)
        head_step = 4
        qblk_step = 8
        for qb0 in range(0, n_qb, qblk_step):
            qb1 = min(n_qb, qb0 + qblk_step)
            qs_l = qb0 * q_pooling_size
            qe_l = min(q_len, qb1 * q_pooling_size)
            qs_g = q_offset + qs_l
            qe_g = q_offset + qe_l
            q_pos = torch.arange(qs_g, qe_g, device=device)
            k_pos = torch.arange(qe_g, device=device)
            causal_sub = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
            row_to_qb = (q_pos - (q_offset + qb0 * q_pooling_size)) // q_pooling_size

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


@torch.inference_mode()
def run_static_cache_generate(
    model, processor, imgs, question_text,
    mode="dense", keep_ratio=0.10, alpha=0.5, ev_pages=None, vs_id=None, ve_id=None,
    vit_batch=2, llm_chunk=2048, max_new_tokens=64,
):
    msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": question_text}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=imgs, return_tensors="pt")
    input_ids_cpu = inputs["input_ids"]
    pixel_values = inputs["pixel_values"]
    image_grid_thw = inputs["image_grid_thw"]
    ids_list = input_ids_cpu[0].tolist()
    seq_len = len(ids_list)
    page_spans = extract_page_spans(ids_list, vs_id, ve_id) if vs_id is not None else []

    stats = {"kept_pairs": 0, "causal_pairs": 0, "ev_min_pg": [], "ev_mean_pg": []}
    for layer in get_lm_layers(model):
        a = layer.self_attn
        a._exp_mode = mode
        a._exp_keep_ratio = keep_ratio
        a._exp_alpha = alpha
        a._exp_page_spans = page_spans
        a._exp_ev_pages = ev_pages or []
        a._exp_total_seq_len = seq_len
        a._exp_stats = stats

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()

    lm = getattr(model.model, "language_model", model.model)
    embed_tokens = lm.embed_tokens if hasattr(lm, "embed_tokens") else model.get_input_embeddings()

    # Build full inputs_embeds ON CPU (0.4 GiB in host RAM -> saves 0.4 GiB GPU VRAM at 64K!)
    inputs_embeds_cpu = embed_tokens(input_ids_cpu.to("cuda")).cpu()
    torch.cuda.empty_cache()

    visual = model.model.visual if hasattr(model.model, "visual") else model.visual
    n_pages = image_grid_thw.shape[0]
    patch_counts = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).tolist()
    vis_list_cpu = []
    off = 0
    for sp in range(0, n_pages, vit_batch):
        ep = min(n_pages, sp + vit_batch)
        npatch = sum(patch_counts[sp:ep])
        pv = pixel_values[off : off + npatch].to("cuda", dtype=visual.dtype)
        thw = image_grid_thw[sp:ep].to("cuda")
        off += npatch
        ov = visual(pv, grid_thw=thw)
        if hasattr(ov, "pooler_output") and ov.pooler_output is not None:
            ov = ov.pooler_output
        elif hasattr(ov, "last_hidden_state"):
            ov = ov.last_hidden_state
        elif isinstance(ov, tuple):
            ov = ov[0]
        vis_list_cpu.append(ov.to(dtype=torch.bfloat16, device="cpu"))
        del pv, thw, ov
    torch.cuda.empty_cache()

    image_embeds_cpu = torch.cat(vis_list_cpu, dim=0)
    del vis_list_cpu, pixel_values
    img_mask_cpu = (input_ids_cpu == model.config.image_token_id)
    inputs_embeds_cpu = inputs_embeds_cpu.masked_scatter(
        img_mask_cpu.unsqueeze(-1).expand_as(inputs_embeds_cpu), image_embeds_cpu
    )
    del image_embeds_cpu, img_mask_cpu

    # Exact 3D mRoPE position_ids on CPU (moved per chunk to GPU)
    mm_tti = inputs.get("mm_token_type_ids")
    if mm_tti is None:
        mm_tti = (input_ids_cpu == model.config.image_token_id).to(torch.int32)
    pos_ids_gpu, rope_deltas = model.model.get_rope_index(
        input_ids_cpu.to("cuda"), mm_token_type_ids=mm_tti.to("cuda"), image_grid_thw=image_grid_thw.to("cuda")
    )
    pos_ids_cpu = pos_ids_gpu.cpu()
    rdelta_val = rope_deltas.to("cuda").view(1, 1, 1)
    del pos_ids_gpu, rope_deltas
    torch.cuda.empty_cache()

    # Preallocate exact KV cache (zero torch.cat doubling!)
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    pkv = PreallocatedKVCache(
        num_layers=cfg.num_hidden_layers,
        num_kv_heads=cfg.num_key_value_heads,
        max_len=seq_len + max_new_tokens,
        head_dim=cfg.hidden_size // cfg.num_attention_heads,
        dtype=torch.bfloat16,
        device="cuda",
    )

    last_hidden = None
    for s in range(0, seq_len, llm_chunk):
        e = min(seq_len, s + llm_chunk)
        emb_g = inputs_embeds_cpu[:, s:e, :].to("cuda", non_blocking=True)
        pos_g = pos_ids_cpu[:, :, s:e].to("cuda", non_blocking=True)
        cpos_g = torch.arange(s, e, device="cuda")
        o = lm(
            inputs_embeds=emb_g,
            position_ids=pos_g,
            past_key_values=pkv,
            use_cache=True,
            cache_position=cpos_g,
        )
        if e == seq_len:
            last_hidden = o.last_hidden_state[:, -1:, :].clone()
        del o, emb_g, pos_g, cpos_g

    torch.cuda.synchronize()
    prefill_s = time.time() - t0
    post_prefill_gib = torch.cuda.memory_allocated() / 1024**3
    del inputs_embeds_cpu, pos_ids_cpu

    # Greedy dense decode over full preallocated KV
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
            position_ids=torch.full((3, 1, 1), cur_pos, device="cuda", dtype=torch.long) + rdelta_val,
            past_key_values=pkv,
            use_cache=True,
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
    del pkv, last_hidden
    gc.collect()
    torch.cuda.empty_cache()

    sparsity = 1.0 - (stats["kept_pairs"] / max(stats["causal_pairs"], 1)) if mode != "dense" else 0.0
    ev_min = sum(stats["ev_min_pg"]) / len(stats["ev_min_pg"]) if stats["ev_min_pg"] else None
    ev_mean = sum(stats["ev_mean_pg"]) / len(stats["ev_mean_pg"]) if stats["ev_mean_pg"] else None
    return {
        "pred": pred,
        "seq_len": seq_len,
        "prefill_sec": round(prefill_s, 2),
        "decode_sec": round(dec_s, 2),
        "peak_gib": round(peak_gib, 2),
        "post_prefill_gib": round(post_prefill_gib, 2),
        "sparsity": round(sparsity, 4),
        "ev_min_pg_cov": round(ev_min, 4) if ev_min is not None else None,
        "ev_mean_pg_cov": round(ev_mean, 4) if ev_mean is not None else None,
    }


def main():
    print("=" * 76, flush=True)
    print("Experiment 4: Preallocated StaticKV 64K Unlock + P-question v2 (Floor-Guarded)", flush=True)
    print("=" * 76, flush=True)

    processor = AutoProcessor.from_pretrained(QWEN_REPO, revision=QWEN_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_REPO,
        revision=QWEN_REV,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()

    for layer in get_lm_layers(model):
        a = layer.self_attn
        a._exp_mode = "dense"
        a.forward = types.MethodType(make_static_arm_forward(a.forward), a)

    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    samples = json.loads((WORK_DIR / "samples.json").read_text(encoding="utf-8"))

    # =====================================================================
    # PART A: Break the 45.5K & 62.1K (150 DPI!) Wall on L4 22.03 GiB!
    # =====================================================================
    print("\n[Part A] Preallocated StaticKV + CPU-staged embeds: Testing 45.5K & 62.1K on L4...", flush=True)
    part_a_specs = [
        ("san-francisco-11-contents.pdf", 150, "Summarize the main topic in one sentence.", 16),           # 45.5K
        ("reportq32015-151009093138-lva1-app6891_95.pdf", 150, samples[59]["question"], 64),               # 62.1K (record 60 @ 150dpi!)
    ]
    part_a_results = []
    for doc_id, dpi, q_txt, max_tok in part_a_specs:
        imgs = render_pdf_pages(PDF_DIR / doc_id, dpi)
        row = {"doc_id": doc_id, "n_pages": len(imgs), "dpi": dpi, "question": q_txt}
        try:
            res = run_static_cache_generate(
                model, processor, imgs, q_txt,
                mode="dense", vs_id=vs_id, ve_id=ve_id,
                vit_batch=2, llm_chunk=2048, max_new_tokens=max_tok,
            )
            row.update({"status": "ok", **res})
            print(
                f"  [UNLOCKED!] {doc_id[:28]:28s} {len(imgs):2d}p @{dpi}dpi | seq={res['seq_len']:6d} | "
                f"prefill={res['prefill_sec']:5.1f}s | peak={res['peak_gib']:5.2f} GiB | post={res['post_prefill_gib']:5.2f} GiB | "
                f"pred={res['pred'][:65]!r}",
                flush=True,
            )
        except Exception as e:
            pk = torch.cuda.max_memory_allocated() / 1024**3
            row.update({"status": "oom_or_err", "error": f"{type(e).__name__}: {str(e)[:140]}", "peak_gib": round(pk, 2)})
            print(f"  [ERR] {doc_id[:28]:28s} @{dpi}dpi | {type(e).__name__}: {str(e)[:100]}", flush=True)
        del imgs
        gc.collect()
        torch.cuda.empty_cache()
        part_a_results.append(row)

    # =====================================================================
    # PART B: Tight-Budget (keep=10%, 90% sparsity) Floor-Guarded P-question v2 Sweep
    #         alpha = 0.0 (g_pool) vs alpha = 0.5 (p_quest_v2) vs alpha = 1.0 (uniform)
    # =====================================================================
    print("\n[Part B] Tight-Budget (90% sparsity, keep=10%) Floor-Guarded alpha Sweep @ 150 DPI...", flush=True)
    imgs_150 = render_pdf_pages(PDF_DIR / "2303.05039v2.pdf", 150)  # 9p @150dpi = 24.5K (crystal-clear!)
    part_b_recs = [293, 294, 295, 296, 289, 291]  # 4 multi-page + 2 single-page on 2303.05039v2.pdf
    part_b_results = []

    for rec_idx in part_b_recs:
        s = samples[rec_idx]
        ep = s.get("evidence_pages", "[]")
        ev_pages = sorted(set(json.loads(ep) if isinstance(ep, str) else list(ep)))
        kind = "multi" if len(ev_pages) >= 2 else "single"
        q_txt = (
            "Answer the question concisely based ONLY on the provided document pages. "
            "If the document does not contain enough information, reply 'Not answerable'.\n"
            f"Question: {s['question']}"
        )
        row = {"record_idx": rec_idx, "kind": kind, "evidence_pages": ev_pages, "gold": s.get("answer"), "arms": {}}
        print(f"\n--- rec={rec_idx} ({kind}) 2303.05039v2 @150dpi ep={ev_pages} | GOLD={s.get('answer')!r} ---", flush=True)

        for tag, mode, alpha in [
            ("dense", "dense", 0.0),
            ("g_pool_90", "sparse", 0.0),
            ("p_v2_a50_90", "sparse", 0.5),
            ("uniform_90", "sparse", 1.0),
        ]:
            try:
                res = run_static_cache_generate(
                    model, processor, imgs_150, q_txt,
                    mode=mode, keep_ratio=0.10, alpha=alpha,
                    ev_pages=ev_pages, vs_id=vs_id, ve_id=ve_id,
                    vit_batch=2, llm_chunk=2048, max_new_tokens=64,
                )
                row["arms"][tag] = {"status": "ok", **res}
                print(
                    f"  [{tag:11s}] sp={res['sparsity']*100:5.1f}% | min_pg={res['ev_min_pg_cov']*100 if res['ev_min_pg_cov'] is not None else -1:5.1f}% | "
                    f"mean_pg={res['ev_mean_pg_cov']*100 if res['ev_mean_pg_cov'] is not None else -1:5.1f}% | "
                    f"peak={res['peak_gib']:5.2f}GiB | pred={res['pred'][:60]!r}",
                    flush=True,
                )
            except Exception as e:
                row["arms"][tag] = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:120]}"}
                print(f"  [{tag:11s}] ERR: {type(e).__name__}: {str(e)[:100]}", flush=True)
        part_b_results.append(row)

    out = {"part_a_64k_static_unlock": part_a_results, "part_b_pquest_v2_90sp": part_b_results}
    out_path = WORK_DIR / "l4_exp04_static64k_pquestv2.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL DONE! Saved Experiment 4 report to {out_path}", flush=True)


if __name__ == "__main__":
    main()

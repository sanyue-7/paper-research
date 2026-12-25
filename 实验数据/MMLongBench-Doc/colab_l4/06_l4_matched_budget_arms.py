"""L4 (22.03 GiB) Matched-Budget 4-Arm Prototype Pilot (Direct Test of Proposal V2.3):
Compares 4 strictly budget-matched prefill arms on identical inputs, full KV, dense decode:
  1. dense    : Full causal prefill (0% sparsity)
  2. g_pool   : Global query-relevance Top-K columns (lambda=0 baseline; no cross-page constraint)
  3. uniform  : Uniform page quota (splits discretionary column budget equally across prior PDF pages)
  4. p_quest  : Query-Aware Cross-Page Diminishing-Return Greedy Allocator (Proposal V2.3):
                - Computes query-relevance score s(c) for each key column c (identical to g_pool!)
                - Computes query-conditioned page weight w_p = softmax(mean_top_scores(page p) / temp)
                - Allocates exact budget B across prior pages via diminishing-return priority:
                  priority(p, r) = z_score(p, r) + lambda * w_p / (1 + r / scale)
                  where r is the 0-based rank within page p (encouraging covering all query-relevant
                  pages before over-allocating redundant tokens to a single page!).
                - STRICTLY ZERO gold evidence-page leakage: only PDF page boundaries & QK scores enter!

Uses Page-Batched ViT + Chunked LLM Prefill so readable 150 DPI (24.5K tokens) fits comfortably on L4!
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
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_rotary_pos_emb,
    repeat_kv,
)

QWEN_REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
QWEN_REV = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
WORK_DIR = Path("/content/pdf_sparse_exp")
PDF_DIR = WORK_DIR / "pdfs"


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


def select_matched_budget_mask(
    scores: torch.Tensor,  # (H, n_qb, k_len) float32
    qb_start_pos: list,    # global start token position of each query block in this chunk
    q_pooling_size: int,
    keep_ratio: float,     # target discretionary retention ratio in (0, 1), e.g., 0.20 -> ~80% sparsity
    arm: str,              # "g_pool", "uniform", "p_quest"
    page_spans: list,      # list of (start_tok, end_tok_incl) for all PDF pages
    lam: float = 1.5,
) -> torch.Tensor:
    """Build exact boolean mask (H, n_qb, k_len) with IDENTICAL discretionary column budget per (h, qb)
    across g_pool, uniform, and p_quest."""
    H, n_qb, k_len = scores.shape
    device = scores.device
    blk_mask = torch.zeros((H, n_qb, k_len), dtype=torch.bool, device=device)

    # Forced initial sink [0:64]
    sink_end = min(q_pooling_size, k_len)
    blk_mask[:, :, :sink_end] = True

    # Pre-build page token slices (within discretionary key range)
    for local_qb in range(n_qb):
        s_q = qb_start_pos[local_qb]
        e_q = min(k_len, s_q + q_pooling_size)
        # Forced local diagonal [s_q : e_q]
        blk_mask[:, local_qb, s_q:e_q] = True

        # Discretionary pool = [sink_end : s_q]
        disc_len = s_q - sink_end
        if disc_len <= 0:
            continue
        budget = max(1, min(disc_len, int(round(disc_len * keep_ratio))))
        if budget >= disc_len:
            blk_mask[:, local_qb, sink_end:s_q] = True
            continue

        sc = scores[:, local_qb, sink_end:s_q]  # (H, disc_len)

        if arm == "g_pool":
            topk_idx = torch.topk(sc, k=budget, dim=-1, largest=True, sorted=False).indices
            blk_mask[:, local_qb, sink_end:s_q].scatter_(1, topk_idx, True)
            continue

        # Identify PDF pages that intersect [sink_end, s_q)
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

        # Standardize scores per head across discretionary range for scale-invariant bonus
        sc_mean = sc.mean(dim=-1, keepdim=True)
        sc_std = sc.std(dim=-1, keepdim=True).clamp(min=1e-5)
        z = (sc - sc_mean) / sc_std  # (H, disc_len)

        if arm == "uniform":
            # Assign each column a within-page rank r_p = 0, 1, 2, ...
            # Picking smallest (r_p / page_len) or smallest r_p gives EXACT uniform quota across pages
            # while choosing Top-K by score within each page!
            prio = torch.full_like(z, -1e9)
            for a, b in active_pages:
                plen = b - a
                seg = z[:, a:b]
                order = torch.argsort(seg, dim=-1, descending=True)
                ranks = torch.empty_like(order, dtype=torch.float32)
                ranks.scatter_(1, order, torch.arange(plen, device=device, dtype=torch.float32).unsqueeze(0).expand(H, -1))
                # Smaller rank -> higher priority; tie-break by z score
                prio[:, a:b] = -ranks * 100.0 + seg
            topk_idx = torch.topk(prio, k=budget, dim=-1, largest=True, sorted=False).indices
            blk_mask[:, local_qb, sink_end:s_q].scatter_(1, topk_idx, True)

        elif arm == "p_quest":
            # Query-Aware Cross-Page Diminishing-Return Greedy:
            # 1) Page query-relevance weight w_p = softmax(top-16 mean z-score of page p)
            # 2) Within each page p, tokens sorted descending by z_score have rank r = 0, 1, ...
            # 3) Adjusted marginal gain: z(c) + lam * (N_pages * w_p) / (1 + r / scale)
            #    Global top-B of adjusted marginal gain is EXACTLY equivalent to greedy selection
            #    because the diminishing-return sequence within every page is strictly decreasing in r!
            n_pg = len(active_pages)
            page_top_means = []
            page_ranks = []
            for a, b in active_pages:
                plen = b - a
                seg = z[:, a:b]
                k_top = min(16, plen)
                top_m = torch.topk(seg, k=k_top, dim=-1, largest=True).values.mean(dim=-1)  # (H,)
                page_top_means.append(top_m)
                order = torch.argsort(seg, dim=-1, descending=True)
                ranks = torch.empty_like(order, dtype=torch.float32)
                ranks.scatter_(1, order, torch.arange(plen, device=device, dtype=torch.float32).unsqueeze(0).expand(H, -1))
                page_ranks.append((a, b, ranks))

            page_scores = torch.stack(page_top_means, dim=-1)  # (H, n_pg)
            page_weights = torch.softmax(page_scores, dim=-1) * n_pg  # mean weight = 1.0

            # Scale factor = expected tokens per page under budget (diminishing return spreads across relevant pages)
            scale = max(8.0, (budget / n_pg) * 0.5)
            prio = z.clone()
            for idx_p, (a, b, ranks) in enumerate(page_ranks):
                wp = page_weights[:, idx_p : idx_p + 1]  # (H, 1)
                bonus = lam * wp / (1.0 + ranks / scale)
                prio[:, a:b] = z[:, a:b] + bonus

            topk_idx = torch.topk(prio, k=budget, dim=-1, largest=True, sorted=False).indices
            blk_mask[:, local_qb, sink_end:s_q].scatter_(1, topk_idx, True)
        else:
            raise ValueError(f"Unknown arm: {arm}")

    return blk_mask


def make_arm_forward(orig_forward):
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
        arm = getattr(self, "_exp_arm", "dense")
        # Dense mode OR decode step (q_len == 1) -> exact original dense attention over full KV!
        if q_len == 1 or arm == "dense":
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

        # Current chunk covers global query positions [q_offset : q_offset + q_len], keys cover [0 : k_total]
        k_total = key_states.shape[2]
        q_offset = k_total - q_len
        q_pooling_size = 64
        num_heads = query_states.shape[1]
        head_dim = query_states.shape[3]
        device = query_states.device

        avg_q = average_q_blocks(query_states, q_pooling_size)
        n_qb = avg_q.shape[2]
        qb_starts = [q_offset + b * q_pooling_size for b in range(n_qb)]

        sm_scale = 1.0 / math.sqrt(head_dim)
        scores = torch.bmm(
            avg_q[0].float() * sm_scale,
            key_states[0].float().transpose(1, 2),
        )  # (H, n_qb, k_total)

        blk_mask = select_matched_budget_mask(
            scores,
            qb_start_pos=qb_starts,
            q_pooling_size=q_pooling_size,
            keep_ratio=self._exp_keep_ratio,
            arm=arm,
            page_spans=self._exp_page_spans,
            lam=self._exp_lambda,
        )
        del scores, avg_q

        # Accounting + post-hoc evidence-page coverage (only on final chunk containing question)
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
                last_m = blk_mask[:, -1, :]  # (H, k_total)
                per_pg = []
                for p1 in self._exp_ev_pages:
                    if 1 <= p1 <= len(self._exp_page_spans):
                        ps, pe = self._exp_page_spans[p1 - 1]
                        if pe < k_total:
                            per_pg.append(float(last_m[:, ps : pe + 1].sum().item()) / (num_heads * (pe - ps + 1)))
                if per_pg:
                    stats["ev_min_pg"].append(min(per_pg))
                    stats["ev_mean_pg"].append(sum(per_pg) / len(per_pg))

        # Exact masked SDPA in memory-bounded sub-chunks (4 heads x 512 q-rows -> <0.25 GiB)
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
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    return arm_forward


def get_lm_layers(model):
    if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    return model.model.layers


@torch.inference_mode()
def run_chunked_generate(model, processor, imgs, question_text, arm, keep_ratio, lam, ev_pages, vs_id, ve_id, vit_batch=4, llm_chunk=4096, max_new_tokens=64):
    msgs = [{
        "role": "user",
        "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": question_text}],
    }]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=imgs, return_tensors="pt")
    input_ids = inputs["input_ids"].to("cuda")
    pixel_values = inputs["pixel_values"]
    image_grid_thw = inputs["image_grid_thw"]
    ids_list = input_ids[0].tolist()
    seq_len = len(ids_list)
    page_spans = extract_page_spans(ids_list, vs_id, ve_id)

    stats = {"kept_pairs": 0, "causal_pairs": 0, "ev_min_pg": [], "ev_mean_pg": []}
    for layer in get_lm_layers(model):
        a = layer.self_attn
        a._exp_arm = arm
        a._exp_keep_ratio = keep_ratio
        a._exp_lambda = lam
        a._exp_page_spans = page_spans
        a._exp_ev_pages = ev_pages
        a._exp_total_seq_len = seq_len
        a._exp_stats = stats

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()

    lm = getattr(model.model, "language_model", model.model)
    embed_tokens = lm.embed_tokens if hasattr(lm, "embed_tokens") else model.get_input_embeddings()
    inputs_embeds = embed_tokens(input_ids)

    visual = model.model.visual if hasattr(model.model, "visual") else model.visual
    n_pages = image_grid_thw.shape[0]
    patch_counts = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).tolist()
    vis_list = []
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
        vis_list.append(ov)
        del pv, thw
    image_embeds = torch.cat(vis_list, dim=0).to(inputs_embeds.dtype)
    del vis_list, pixel_values

    mask = (input_ids == model.config.image_token_id)
    inputs_embeds = inputs_embeds.masked_scatter(mask.unsqueeze(-1).expand_as(inputs_embeds), image_embeds)
    del image_embeds, mask

    thw_gpu = image_grid_thw.to("cuda")
    mm_tti = inputs.get("mm_token_type_ids")
    if mm_tti is not None:
        mm_tti = mm_tti.to("cuda")
    else:
        mm_tti = (input_ids == model.config.image_token_id).to(torch.int32)
    position_ids, rope_deltas = model.model.get_rope_index(
        input_ids, mm_token_type_ids=mm_tti, image_grid_thw=thw_gpu
    )
    del thw_gpu, mm_tti

    pkv = DynamicCache()
    last_hidden = None
    for s in range(0, seq_len, llm_chunk):
        e = min(seq_len, s + llm_chunk)
        o = lm(
            inputs_embeds=inputs_embeds[:, s:e, :],
            position_ids=position_ids[:, :, s:e],
            past_key_values=pkv,
            use_cache=True,
            cache_position=torch.arange(s, e, device="cuda"),
        )
        if e == seq_len:
            last_hidden = o.last_hidden_state[:, -1:, :]
        del o
    del inputs_embeds, position_ids

    # Greedy dense decode over full KV
    cur_tok = model.lm_head(last_hidden)[:, -1, :].argmax(dim=-1, keepdim=True)
    gen_toks = [int(cur_tok.item())]
    eos_ids = {processor.tokenizer.eos_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    cur_pos = seq_len
    rdelta_val = rope_deltas.to("cuda").view(1, 1, 1)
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
    elapsed = time.time() - t0
    peak_gib = torch.cuda.max_memory_allocated() / 1024**3
    pred = processor.tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
    del pkv, input_ids
    gc.collect()
    torch.cuda.empty_cache()

    sparsity = 1.0 - (stats["kept_pairs"] / max(stats["causal_pairs"], 1)) if arm != "dense" else 0.0
    ev_min = sum(stats["ev_min_pg"]) / len(stats["ev_min_pg"]) if stats["ev_min_pg"] else None
    ev_mean = sum(stats["ev_mean_pg"]) / len(stats["ev_mean_pg"]) if stats["ev_mean_pg"] else None
    return {
        "pred": pred,
        "seq_len": seq_len,
        "elapsed_sec": round(elapsed, 2),
        "peak_gib": round(peak_gib, 2),
        "sparsity": round(sparsity, 4),
        "kept_pairs": stats["kept_pairs"],
        "ev_min_pg_cov": round(ev_min, 4) if ev_min is not None else None,
        "ev_mean_pg_cov": round(ev_mean, 4) if ev_mean is not None else None,
    }


def main():
    print("=" * 72, flush=True)
    print("L4 Matched-Budget 4-Arm Prototype: Dense vs G-pool vs Uniform vs P-question", flush=True)
    print("Readable 150 DPI / 96 DPI via Page-Batched ViT + 4K Chunked Prefill", flush=True)
    print("=" * 72, flush=True)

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
        a._exp_arm = "dense"
        a.forward = types.MethodType(make_arm_forward(a.forward), a)

    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    samples = json.loads((WORK_DIR / "samples.json").read_text(encoding="utf-8"))

    # Focus on readable high-DPI questions (9p @150dpi = 24.5K + 34p @96dpi = 26.5K incl. record 60!)
    test_items = [
        # (record_idx, dpi)
        (59, 96),   # Proposal V2.3 record 60! reportq32015, 34p @96dpi = 26.5K, ep=[7, 15] (multi)
        (55, 96),   # reportq32015, 34p @96dpi = 26.5K, ep=[29, 30] (multi)
        (57, 96),   # reportq32015, 34p @96dpi = 26.5K, ep=[26, 27] (multi)
        (293, 150), # 2303.05039v2, 9p @150dpi = 24.5K, ep=[4, 5] (multi)
        (294, 150), # 2303.05039v2, 9p @150dpi = 24.5K, ep=[5, 6] (multi)
        (295, 150), # 2303.05039v2, 9p @150dpi = 24.5K, ep=[6, 8] (multi)
        (289, 150), # 2303.05039v2, 9p @150dpi = 24.5K, ep=[4] (single)
        (291, 150), # 2303.05039v2, 9p @150dpi = 24.5K, ep=[4] (single)
    ]

    img_cache = {}
    keep_ratio = 0.20  # 80% discretionary sparsity (matches VecAttention paper operating point!)
    lam = 1.5
    arms = ["dense", "g_pool", "uniform", "p_quest"]
    results = []

    for rec_idx, dpi in test_items:
        s = samples[rec_idx]
        doc_id = s["doc_id"]
        ep = s.get("evidence_pages", "[]")
        ev_pages = sorted(set(json.loads(ep) if isinstance(ep, str) else list(ep)))
        kind = "multi" if len(ev_pages) >= 2 else "single"

        key = (doc_id, dpi)
        if key not in img_cache:
            img_cache[key] = render_pdf_pages(PDF_DIR / doc_id, dpi)
        imgs = img_cache[key]

        prompt_text = (
            "Answer the question concisely based ONLY on the provided document pages. "
            "If the document does not contain enough information, reply 'Not answerable'.\n"
            f"Question: {s['question']}"
        )

        row = {
            "record_idx": rec_idx,
            "doc_id": doc_id,
            "dpi": dpi,
            "kind": kind,
            "evidence_pages": ev_pages,
            "question": s["question"],
            "gold": s.get("answer"),
            "keep_ratio": keep_ratio,
            "lambda": lam,
            "arms": {},
        }

        print(f"\n--- rec={rec_idx} ({kind}) {doc_id} @{dpi}dpi ep={ev_pages} | GOLD={s.get('answer')!r} ---", flush=True)
        for arm in arms:
            try:
                res = run_chunked_generate(
                    model, processor, imgs, prompt_text,
                    arm=arm, keep_ratio=keep_ratio, lam=lam,
                    ev_pages=ev_pages, vs_id=vs_id, ve_id=ve_id,
                )
                row["arms"][arm] = {"status": "ok", **res}
                print(
                    f"  [{arm:7s}] sp={res['sparsity']*100:5.1f}% | min_pg={res['ev_min_pg_cov']*100 if res['ev_min_pg_cov'] is not None else -1:5.1f}% | "
                    f"mean_pg={res['ev_mean_pg_cov']*100 if res['ev_mean_pg_cov'] is not None else -1:5.1f}% | "
                    f"peak={res['peak_gib']:5.2f}GiB | {res['elapsed_sec']:5.1f}s | pred={res['pred'][:65]!r}",
                    flush=True,
                )
            except Exception as e:
                row["arms"][arm] = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:120]}"}
                print(f"  [{arm:7s}] ERR: {type(e).__name__}: {str(e)[:100]}", flush=True)

        results.append(row)

    out_path = WORK_DIR / "l4_matched_budget_4arm_report.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL DONE! Saved 4-arm matched-budget report to {out_path}", flush=True)


if __name__ == "__main__":
    main()

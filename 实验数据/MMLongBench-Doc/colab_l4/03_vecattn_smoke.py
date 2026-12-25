"""VecAttention smoke test on Qwen2.5-VL-7B-Instruct (L4 24GB) over the exact same
MMLongBench-Doc subset used in 02_dense_smoke_and_vram.py.

Logs:
  - End-to-end answers (Dense vs VecAttention @ thresholds)
  - Prefill latency & peak VRAM on L4
  - Per-layer effective sparsity (selected key columns / causal valid pairs)
  - Post-hoc diagnostic: evidence-page column retention rate for question query groups
    (gold evidence pages NEVER enter selection!)
"""
import argparse
import gc
import inspect
import json
import math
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
    apply_multimodal_rotary_pos_emb,
    repeat_kv,
)

# Add cloned VecAttention repo to sys.path
VECATTN_DIR = Path("/content/VecAttention")
if VECATTN_DIR.exists() and str(VECATTN_DIR) not in sys.path:
    sys.path.insert(0, str(VECATTN_DIR))

from spattn.src.utils import average_vector
from spattn.src.kernels.vecattention_kernels import fuse_qk_softmax_minp_wo_causal
from vllm_flash_attn import sparse_attn_func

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


def vecattention_prefill_with_stats(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    threshold: float = 0.85,
    q_pooling_size: int = 64,
    k_local_size: int = 16,
    group_k_block: int = 16,
    chunk_size: int = 16 * 1024,
    stats_out: dict = None,
    ev_token_mask: torch.Tensor = None,
):
    """Exact VecAttention_prefill (causal=True) plus post-hoc sparsity & evidence-page retention stats."""
    assert chunk_size % q_pooling_size == 0
    assert q_pooling_size in (64, 128)
    SPATTN_BLOCK_SIZE_K = 64

    gap = -math.log(threshold + 1e-9, math.e)
    batch_size, num_heads, seq_len, head_dim = query_states.shape
    num_q_blocks = math.ceil(seq_len / q_pooling_size)

    attn_output = torch.empty(
        batch_size, num_heads, seq_len, head_dim,
        dtype=query_states.dtype, device=query_states.device,
    )

    n = q_pooling_size // SPATTN_BLOCK_SIZE_K
    blk_count = torch.full(
        (batch_size, num_heads, num_q_blocks), 2 * n,
        dtype=torch.int32, device=query_states.device,
    )
    blk_count[..., 0] = math.ceil(min(seq_len, q_pooling_size) / SPATTN_BLOCK_SIZE_K)
    if seq_len > q_pooling_size and seq_len % q_pooling_size != 0:
        blk_count[..., -1] = n + math.ceil(
            (seq_len - math.floor(seq_len / q_pooling_size) * q_pooling_size) / SPATTN_BLOCK_SIZE_K
        )
    blk_idx = torch.zeros(
        batch_size, num_heads, num_q_blocks, 2 * n,
        dtype=torch.int32, device=query_states.device,
    )
    offsets = torch.arange(n, device=query_states.device, dtype=torch.int32) * SPATTN_BLOCK_SIZE_K
    blk_idx[..., :n] = offsets
    base = (
        torch.arange(0, num_q_blocks, device=query_states.device, dtype=torch.int32) * q_pooling_size
    ).unsqueeze(-1)
    blk_idx[..., n:] = base + offsets

    total_selected_cols = 0
    total_possible_cols = 0
    last_qblk_ev_cov = None

    for i in range(0, seq_len, chunk_size):
        q_chunk = query_states[:, :, i : i + chunk_size, :]
        avg_q_chunk = average_vector(q_chunk, q_pooling_size, use_triton=True)
        col_count, col_idx = fuse_qk_softmax_minp_wo_causal(
            avg_q_chunk, key_states, i // q_pooling_size, gap,
            True, q_pooling_size, k_local_size,
            wo_initial=True, group_k_block=group_k_block,
        )

        # Stats: selected columns vs causal upper bound (approximate per q-block)
        n_qb_chunk = col_count.shape[2]
        qb_starts = torch.arange(n_qb_chunk, device=query_states.device) * q_pooling_size + i
        qb_ends = torch.clamp(qb_starts + q_pooling_size, max=seq_len)
        total_possible_cols += int(qb_ends.sum().item()) * num_heads
        blk_count_chunk = blk_count[:, :, i // q_pooling_size : (i + chunk_size) // q_pooling_size]
        blk_idx_chunk = blk_idx[:, :, i // q_pooling_size : (i + chunk_size) // q_pooling_size, :]

        # Selected key columns = sparse columns + forced local/initial blocks
        selected_this_chunk = int(col_count.sum().item()) + int(blk_count_chunk.sum().item()) * SPATTN_BLOCK_SIZE_K
        total_selected_cols += min(selected_this_chunk, int(qb_ends.sum().item()) * num_heads)

        # Post-hoc diagnostic on the LAST query block (contains question tokens):
        # fraction of gold evidence-page tokens selected across heads
        if ev_token_mask is not None and (i + chunk_size >= seq_len):
            ev_total = int(ev_token_mask.sum().item())
            if ev_total > 0:
                last_cc = col_count[0, :, -1]  # (H,)
                last_ci = col_idx[0, :, -1, :]  # (H, max_cols)
                hits = []
                for h in range(num_heads):
                    c = int(last_cc[h].item())
                    if c > 0:
                        sel = last_ci[h, :c].long()
                        sel = sel[(sel >= 0) & (sel < seq_len)]
                        hits.append(float(ev_token_mask[sel].sum().item()) / ev_total)
                    else:
                        hits.append(0.0)
                last_qblk_ev_cov = sum(hits) / len(hits)

        k_chunk = key_states[:, :, : i + chunk_size, :]
        v_chunk = value_states[:, :, : i + chunk_size, :]

        attn_output[:, :, i : i + chunk_size, :] = sparse_attn_func(
            q_chunk.transpose(1, 2).contiguous(),
            k_chunk.transpose(1, 2).contiguous(),
            v_chunk.transpose(1, 2).contiguous(),
            blk_count_chunk,
            blk_idx_chunk,
            col_count,
            col_idx,
            q_pooling_size,
            SPATTN_BLOCK_SIZE_K,
            causal=True,
        ).transpose(1, 2)

    if stats_out is not None:
        density = total_selected_cols / max(total_possible_cols, 1)
        stats_out["sparsities"].append(1.0 - density)
        if last_qblk_ev_cov is not None:
            stats_out["last_qblk_ev_cov"].append(last_qblk_ev_cov)

    return attn_output


def make_patched_forward(orig_forward, returns_tuple_len: int):
    @torch.no_grad()
    def patched_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.size()
        # Use original forward for decode (q_len == 1) -> exact dense decode over full KV!
        if q_len == 1 or not getattr(self, "_va_enabled", True):
            return orig_forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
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
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rope_scaling["mrope_section"]
        )

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_output = vecattention_prefill_with_stats(
            query_states,
            key_states,
            value_states,
            threshold=self._va_threshold,
            q_pooling_size=64,
            k_local_size=16,
            group_k_block=16,
            chunk_size=16 * 1024,
            stats_out=self._va_stats,
            ev_token_mask=self._va_ev_mask,
        )

        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        if returns_tuple_len == 2:
            return attn_output, None
        return attn_output, None, past_key_value

    return patched_forward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense_results", type=str, default=str(WORK_DIR / "dense_smoke_results.json"))
    parser.add_argument("--thresholds", type=str, default="0.8,0.9")
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--out", type=str, default=str(WORK_DIR / "vecattn_smoke_results.json"))
    args = parser.parse_args()

    dense_rows = json.loads(Path(args.dense_results).read_text(encoding="utf-8"))
    ok_rows = [r for r in dense_rows if r.get("status") == "ok"]
    thresholds = [float(x) for x in args.thresholds.split(",")]
    print(f"Loaded {len(ok_rows)} successful dense rows; testing VecAttention thresholds={thresholds}")

    # Quick kernel sanity test on L4
    print("0. Running synthetic L4 VecAttention kernel sanity test (1, 28, 4096, 128)...")
    q_t = torch.randn(1, 28, 4096, 128, dtype=torch.bfloat16, device="cuda")
    k_t = torch.randn(1, 28, 4096, 128, dtype=torch.bfloat16, device="cuda")
    v_t = torch.randn(1, 28, 4096, 128, dtype=torch.bfloat16, device="cuda")
    o_t = vecattention_prefill_with_stats(q_t, k_t, v_t, threshold=0.85)
    torch.cuda.synchronize()
    assert o_t.shape == q_t.shape and torch.isfinite(o_t).all(), "Non-finite output in kernel sanity test!"
    del q_t, k_t, v_t, o_t
    torch.cuda.empty_cache()
    print("   Kernel sanity test PASSED!")

    processor = AutoProcessor.from_pretrained(QWEN_REPO, revision=QWEN_REV)
    try:
        import flash_attn  # noqa: F401
        attn_impl = "flash_attention_2"
    except Exception:
        attn_impl = "sdpa"

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_REPO,
        revision=QWEN_REV,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn_impl,
    ).eval()

    # Detect whether Qwen2_5_VLAttention.forward returns 2 or 3 values
    # In transformers >= 4.49 it typically returns 2 (attn_output, attn_weights)
    src = inspect.getsource(model.model.layers[0].self_attn.forward)
    ret_len = 2 if "return attn_output, attn_weights\n" in src or "return attn_output, None\n" in src else 3
    print(f"Detected Qwen2_5_VLAttention.forward return tuple length = {ret_len}")

    for layer in model.model.layers:
        attn = layer.self_attn
        orig_fwd = attn.forward
        attn._va_enabled = True
        attn._va_threshold = 0.85
        attn._va_stats = None
        attn._va_ev_mask = None
        attn.forward = types.MethodType(make_patched_forward(orig_fwd, ret_len), attn)

    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    img_cache = {}
    out_rows = []

    for row in ok_rows:
        doc_id = row["doc_id"]
        dpi = row["dpi"]
        cache_key = (doc_id, dpi)
        if cache_key not in img_cache:
            img_cache[cache_key] = render_pdf_pages(PDF_DIR / doc_id, dpi)
        imgs = img_cache[cache_key]

        prompt_text = (
            "Answer the question concisely based ONLY on the provided document pages. "
            "If the document does not contain enough information, reply 'Not answerable'.\n"
            f"Question: {row['question']}"
        )
        msgs = [{
            "role": "user",
            "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt_text}],
        }]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=imgs, return_tensors="pt")
        input_ids_list = inputs["input_ids"][0].tolist()
        seq_len = len(input_ids_list)
        spans = extract_page_spans(input_ids_list, vs_id, ve_id)

        # Build post-hoc gold evidence-page token mask (1-indexed physical pages; diagnostic only)
        ev_mask = torch.zeros(seq_len, dtype=torch.bool, device="cuda")
        for p1 in row.get("evidence_pages", []):
            if 1 <= p1 <= len(spans):
                s_tok, e_tok = spans[p1 - 1]
                ev_mask[s_tok : e_tok + 1] = True

        inputs = {k: v.to("cuda") for k, v in inputs.items()}

        for th in thresholds:
            stats = {"sparsities": [], "last_qblk_ev_cov": []}
            for layer in model.model.layers:
                layer.self_attn._va_threshold = th
                layer.self_attn._va_stats = stats
                layer.self_attn._va_ev_mask = ev_mask

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            res = {
                "record_idx": row["record_idx"],
                "doc_id": doc_id,
                "kind": row["kind"],
                "dpi": dpi,
                "seq_len": seq_len,
                "evidence_pages": row["evidence_pages"],
                "gold": row["answer"],
                "dense_pred": row["pred"],
                "dense_prefill_sec": row["prefill_sec"],
                "threshold": th,
            }
            try:
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.inference_mode():
                    gen_ids = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        use_cache=True,
                    )
                torch.cuda.synchronize()
                gen_s = time.time() - t0
                peak_gib = torch.cuda.max_memory_allocated() / 1024**3
                pred = processor.tokenizer.decode(gen_ids[0, seq_len:], skip_special_tokens=True).strip()
                mean_sp = sum(stats["sparsities"]) / max(len(stats["sparsities"]), 1)
                mean_ev_cov = (
                    sum(stats["last_qblk_ev_cov"]) / len(stats["last_qblk_ev_cov"])
                    if stats["last_qblk_ev_cov"] else None
                )
                res.update({
                    "status": "ok",
                    "va_pred": pred,
                    "gen_total_sec": round(gen_s, 3),
                    "peak_gen_gib": round(peak_gib, 3),
                    "mean_sparsity": round(mean_sp, 4),
                    "last_qblk_ev_cov": round(mean_ev_cov, 4) if mean_ev_cov is not None else None,
                })
                print(
                    f"[VA th={th}] rec={row['record_idx']:4d} ({row['kind']:6s}) seq={seq_len:5d} | "
                    f"sp={mean_sp*100:5.1f}% | ev_cov={mean_ev_cov*100 if mean_ev_cov is not None else -1:5.1f}% | "
                    f"peak={peak_gib:.2f}GiB | gold={str(row['answer'])[:25]!r} | "
                    f"dense={row['pred'][:30]!r} | va={pred[:30]!r}"
                )
            except Exception as e:
                res.update({"status": "error", "error": f"{type(e).__name__}: {e}"})
                print(f"[VA ERR th={th}] rec={row['record_idx']}: {type(e).__name__}: {e}")

            out_rows.append(res)

        del inputs, ev_mask
        gc.collect()
        torch.cuda.empty_cache()

    Path(args.out).write_text(json.dumps(out_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(out_rows)} VecAttention results to {args.out}")


if __name__ == "__main__":
    main()

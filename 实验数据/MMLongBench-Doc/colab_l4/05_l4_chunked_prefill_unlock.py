"""L4 (22.03 GiB) Engineering Breakthrough Verification:
Prove whether Page-Batched ViT Encoding + Chunked LLM Prefill unlocks 24.5K -> 45.5K -> 62.1K
(full 150 DPI multi-page PDFs!) on a single 22.03 GiB L4 without quantization.

Compares directly against Part 1's naive single-shot OOM failures (which OOMed at 24,473 tokens).
Also verifies numerical equivalence against naive single-shot prefill at 9,965 tokens (max abs diff).
"""
import gc
import json
import time
from pathlib import Path

import fitz
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.cache_utils import DynamicCache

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


@torch.inference_mode()
def chunked_prefill_qwen25vl(model, processor, imgs, question_text, vit_batch_pages=4, llm_chunk_size=4096):
    """Memory-bounded exact BF16 prefill:
      1. Build full input_ids & image_grid_thw via processor
      2. Encode pixel_values through ViT in mini-batches of `vit_batch_pages` pages
      3. Scatter visual embeddings into inputs_embeds
      4. Compute exact 3D mRoPE position_ids once
      5. Run LM forward in `llm_chunk_size` chunks, building full DynamicCache KV
      Returns: (last_token_logits, past_key_values, inputs_ids, seq_len, peak_vram_gib, elapsed_s)
    """
    msgs = [{
        "role": "user",
        "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": question_text}],
    }]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=imgs, return_tensors="pt")
    input_ids = inputs["input_ids"].to("cuda")
    pixel_values = inputs["pixel_values"]  # keep on CPU until mini-batched to GPU!
    image_grid_thw = inputs["image_grid_thw"]  # (N_pages, 3) on CPU
    seq_len = int(input_ids.shape[1])

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()

    # Step 1: Text token embeddings
    lm = getattr(model.model, "language_model", model.model)
    embed_tokens = lm.embed_tokens if hasattr(lm, "embed_tokens") else model.get_input_embeddings()
    inputs_embeds = embed_tokens(input_ids)  # (1, S, 3584) BF16 -> only ~440 MB at 64K!

    # Step 2: Page-batched ViT encoding
    visual = model.model.visual if hasattr(model.model, "visual") else model.visual
    n_pages = image_grid_thw.shape[0]
    patch_counts = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).tolist()
    vis_embeds_list = []
    p_offset = 0
    for start_p in range(0, n_pages, vit_batch_pages):
        end_p = min(n_pages, start_p + vit_batch_pages)
        n_patches = sum(patch_counts[start_p:end_p])
        pv_batch = pixel_values[p_offset : p_offset + n_patches].to("cuda", dtype=visual.dtype)
        thw_batch = image_grid_thw[start_p:end_p].to("cuda")
        p_offset += n_patches
        out_v = visual(pv_batch, grid_thw=thw_batch)
        # transformers 5.x visual() may return BaseModelOutputWithPooling or tensor
        if hasattr(out_v, "pooler_output") and out_v.pooler_output is not None:
            out_v = out_v.pooler_output
        elif hasattr(out_v, "last_hidden_state"):
            out_v = out_v.last_hidden_state
        elif isinstance(out_v, tuple):
            out_v = out_v[0]
        vis_embeds_list.append(out_v)
        del pv_batch, thw_batch
    image_embeds = torch.cat(vis_embeds_list, dim=0).to(inputs_embeds.dtype)
    del vis_embeds_list, pixel_values

    img_token_id = model.config.image_token_id
    special_image_mask = (input_ids == img_token_id)
    assert int(special_image_mask.sum().item()) == image_embeds.shape[0], (
        f"Visual embed mismatch: mask={special_image_mask.sum().item()} vs embeds={image_embeds.shape[0]}"
    )
    inputs_embeds = inputs_embeds.masked_scatter(
        special_image_mask.unsqueeze(-1).expand_as(inputs_embeds),
        image_embeds,
    )
    del image_embeds, special_image_mask
    torch.cuda.empty_cache()

    # Step 3: Compute exact 3D mRoPE position_ids + rope_deltas once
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

    # Step 4: Chunked LM prefill into full DynamicCache
    past_key_values = DynamicCache()
    last_hidden = None
    for s in range(0, seq_len, llm_chunk_size):
        e = min(seq_len, s + llm_chunk_size)
        chunk_embeds = inputs_embeds[:, s:e, :]
        chunk_pos = position_ids[:, :, s:e]
        cache_pos = torch.arange(s, e, device="cuda")
        out = lm(
            inputs_embeds=chunk_embeds,
            position_ids=chunk_pos,
            past_key_values=past_key_values,
            use_cache=True,
            cache_position=cache_pos,
        )
        if e == seq_len:
            last_hidden = out.last_hidden_state[:, -1:, :]
        del out, chunk_embeds, chunk_pos, cache_pos

    last_logits = model.lm_head(last_hidden)  # (1, 1, vocab)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    peak_gib = torch.cuda.max_memory_allocated() / 1024**3
    post_gib = torch.cuda.memory_allocated() / 1024**3
    del inputs_embeds, position_ids
    return last_logits, past_key_values, input_ids, rope_deltas, seq_len, peak_gib, post_gib, elapsed


def main():
    print("=" * 72, flush=True)
    print("L4 22.03 GiB Chunked Prefill Unlock Test (Page-Batched ViT + 4K Chunked LM)", flush=True)
    print("=" * 72, flush=True)

    processor = AutoProcessor.from_pretrained(QWEN_REPO, revision=QWEN_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_REPO,
        revision=QWEN_REV,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()
    print(f"Loaded model: {torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    # 1) Exactness verification vs naive single-shot at 9,965 tokens
    print("\n[Check 1] Numerical equivalence check vs single-shot at 9,965 tokens...", flush=True)
    imgs_96 = render_pdf_pages(PDF_DIR / "2303.05039v2.pdf", 96)
    q_txt = "Summarize the main topic in one sentence."
    msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs_96] + [{"type": "text", "text": q_txt}]}]
    txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = processor(text=[txt], images=imgs_96, return_tensors="pt")
    inp_gpu = {k: v.to("cuda") for k, v in inp.items()}
    with torch.inference_mode():
        naive_logits = model(**inp_gpu, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
    del inp_gpu, inp
    gc.collect()
    torch.cuda.empty_cache()

    chunk_logits, pkv, ids, rdeltas, sl, pk, po, dt = chunked_prefill_qwen25vl(model, processor, imgs_96, q_txt)
    diff = (naive_logits - chunk_logits[:, -1, :].float()).abs()
    max_diff = float(diff.max().item())
    top1_same = int(naive_logits.argmax().item()) == int(chunk_logits[:, -1, :].argmax().item())
    print(f"   seq={sl} | max_abs_logit_diff={max_diff:.5f} | top1_token_match={top1_same} | peak={pk:.2f} GiB", flush=True)
    del naive_logits, chunk_logits, pkv, ids, rdeltas
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Scaling sweep across EVERY case that OOMed in Part 1!
    print("\n[Check 2] Re-testing all Part 1 OOM cases (24.5K -> 62.1K) with Chunked Prefill...", flush=True)
    specs = [
        ("2303.05039v2.pdf", 96, 4, 4096),                                # 10.0K (ref)
        ("2303.05039v2.pdf", 150, 4, 4096),                               # 24.5K (Part 1 OOM!)
        ("reportq32015-151009093138-lva1-app6891_95.pdf", 96, 4, 4096),   # 26.5K (Part 1 OOM!)
        ("12-15-15-ISIS-and-terrorism-release-final.pdf", 96, 4, 4096),   # 30.9K (Part 1 OOM!)
        ("san-francisco-11-contents.pdf", 150, 4, 4096),                  # 45.5K (Part 1 OOM!)
        ("reportq32015-151009093138-lva1-app6891_95.pdf", 150, 2, 4096),  # 62.1K (Part 1 OOM!)
    ]

    results = []
    for doc_id, dpi, vb, cs in specs:
        p = PDF_DIR / doc_id
        if not p.exists():
            continue
        imgs = render_pdf_pages(p, dpi)
        row = {"doc_id": doc_id, "n_pages": len(imgs), "dpi": dpi, "vit_batch": vb, "llm_chunk": cs}
        try:
            logits, pkv, ids, rdeltas, sl, pk, po, dt = chunked_prefill_qwen25vl(
                model, processor, imgs, q_txt, vit_batch_pages=vb, llm_chunk_size=cs
            )
            # Also verify 16-token greedy decode succeeds cleanly from the cached KV!
            t_dec = time.time()
            cur_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_toks = [int(cur_tok.item())]
            lm = getattr(model.model, "language_model", model.model)
            cur_pos = sl
            rdelta_val = rdeltas.to("cuda").view(1, 1, 1)
            with torch.inference_mode():
                for _ in range(15):
                    c_emb = lm.embed_tokens(cur_tok)
                    pos3 = torch.full((3, 1, 1), cur_pos, device="cuda", dtype=torch.long) + rdelta_val
                    cpos = torch.tensor([cur_pos], device="cuda", dtype=torch.long)
                    o = lm(inputs_embeds=c_emb, position_ids=pos3, past_key_values=pkv, use_cache=True, cache_position=cpos)
                    cur_tok = model.lm_head(o.last_hidden_state[:, -1:, :]).argmax(dim=-1)
                    gen_toks.append(int(cur_tok.item()))
                    cur_pos += 1
                    if int(cur_tok.item()) == processor.tokenizer.eos_token_id:
                        break
            torch.cuda.synchronize()
            dec_s = time.time() - t_dec
            peak_with_dec = torch.cuda.max_memory_allocated() / 1024**3
            preview = processor.tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
            del logits, pkv, ids, rdeltas
            row.update({
                "status": "ok",
                "seq_len": sl,
                "prefill_sec": round(dt, 2),
                "tok_per_sec": round(sl / max(dt, 1e-6), 1),
                "peak_vram_gib": round(peak_with_dec, 2),
                "post_prefill_vram_gib": round(po, 2),
                "decode_16tok_sec": round(dec_s, 2),
                "preview": preview[:80],
            })
            print(
                f"  [OK ] {doc_id[:28]:28s} {len(imgs):2d}p @{dpi:3d}dpi | seq={sl:6d} | "
                f"prefill={dt:5.2f}s ({sl/dt:6.0f} tok/s) | peak={peak_with_dec:5.2f} GiB | post={po:5.2f} GiB | "
                f"dec16={dec_s:.2f}s | {preview[:40]!r}",
                flush=True,
            )
        except Exception as e:
            pk = torch.cuda.max_memory_allocated() / 1024**3
            row.update({"status": "oom_or_err", "error": f"{type(e).__name__}: {str(e)[:140]}", "peak_vram_gib": round(pk, 2)})
            print(f"  [ERR] {doc_id[:28]:28s} {len(imgs):2d}p @{dpi:3d}dpi | {type(e).__name__}: {str(e)[:100]}", flush=True)
        finally:
            del imgs
            gc.collect()
            torch.cuda.empty_cache()
        results.append(row)

    out = {
        "equivalence_check_9965tok": {
            "max_abs_logit_diff": round(max_diff, 5),
            "top1_token_match": top1_same,
        },
        "chunked_scaling": results,
    }
    out_path = WORK_DIR / "l4_chunked_unlock_report.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL DONE! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()

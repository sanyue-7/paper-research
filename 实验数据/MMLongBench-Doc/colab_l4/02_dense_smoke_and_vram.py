"""Dense baseline + L4 (24GB) VRAM & latency profiling on representative MMLongBench-Doc samples.
Tests multi-page vs single-page questions (including record 60) across candidate DPIs (72, 96, 150)
to establish:
  1. Real L4 24GB peak VRAM vs sequence length (including ViT activations + full KV cache)
  2. Dense Qwen2.5-VL-7B-Instruct accuracy floor on multi-page & single-page PDF QA
  3. Exact prefill latency and tokens/sec
"""
import argparse
import gc
import json
import os
import time
import traceback
from pathlib import Path

import fitz
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpi", type=int, default=96)
    parser.add_argument("--max_pages", type=int, default=45, help="Skip docs longer than this for quick smoke")
    parser.add_argument("--max_questions", type=int, default=12)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--attn_impl", type=str, default="auto")
    parser.add_argument("--out", type=str, default=str(WORK_DIR / "dense_smoke_results.json"))
    args = parser.parse_args()

    samples = json.loads((WORK_DIR / "samples.json").read_text(encoding="utf-8"))
    avail_pdfs = {p.name: p for p in PDF_DIR.glob("*.pdf")}

    # Collect questions from downloaded PDFs within max_pages, prioritizing record 60 + balanced multi/single
    doc_pages = {}
    for name, p in avail_pdfs.items():
        d = fitz.open(p)
        doc_pages[name] = len(d)
        d.close()

    by_doc = {}
    for idx, s in enumerate(samples):
        if s["doc_id"] not in avail_pdfs:
            continue
        if doc_pages[s["doc_id"]] > args.max_pages:
            continue
        ep = s.get("evidence_pages", "[]")
        ep_list = json.loads(ep) if isinstance(ep, str) else list(ep)
        uniq_ep = sorted(set(ep_list))
        by_doc.setdefault(s["doc_id"], []).append({
            "record_idx": idx,
            "doc_id": s["doc_id"],
            "n_pages": doc_pages[s["doc_id"]],
            "question": s["question"],
            "answer": s.get("answer"),
            "answer_format": s.get("answer_format"),
            "evidence_pages": uniq_ep,
            "kind": "multi" if len(uniq_ep) >= 2 else ("single" if len(uniq_ep) == 1 else "unans"),
        })

    selected = []
    # Always include record 60 if its doc fits
    rec60_doc = samples[60]["doc_id"]
    if rec60_doc in by_doc:
        for q in by_doc[rec60_doc]:
            if q["record_idx"] == 60:
                selected.append(q)
                break

    # Add balanced multi-page and single-page questions from available docs
    for kind in ["multi", "single"]:
        for doc_id in sorted(by_doc.keys()):
            for q in by_doc[doc_id]:
                if q["kind"] == kind and q["record_idx"] not in {x["record_idx"] for x in selected}:
                    selected.append(q)
                    break
            if sum(1 for x in selected if x["kind"] == kind) >= args.max_questions // 2:
                break

    selected = selected[:args.max_questions]
    print(f"Selected {len(selected)} questions across {len(set(x['doc_id'] for x in selected))} docs at {args.dpi} dpi:")
    for q in selected:
        print(f"  rec={q['record_idx']:4d} | {q['kind']:6s} | {q['n_pages']:2d}p | {q['doc_id']} | ep={q['evidence_pages']}")

    attn_impl = args.attn_impl
    if attn_impl == "auto":
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
        except Exception:
            attn_impl = "sdpa"
    print(f"\nLoading {QWEN_REPO} @ {QWEN_REV} (bf16, attn={attn_impl})...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(QWEN_REPO, revision=QWEN_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_REPO,
        revision=QWEN_REV,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn_impl,
    ).eval()
    print(f"Model loaded in {time.time()-t0:.1f}s | allocated={torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")

    # Cache rendered images per doc_id
    img_cache = {}
    results = []

    for q in selected:
        doc_id = q["doc_id"]
        if doc_id not in img_cache:
            img_cache[doc_id] = render_pdf_pages(avail_pdfs[doc_id], args.dpi)
        imgs = img_cache[doc_id]

        prompt_text = (
            "Answer the question concisely based ONLY on the provided document pages. "
            "If the document does not contain enough information, reply 'Not answerable'.\n"
            f"Question: {q['question']}"
        )
        msgs = [{
            "role": "user",
            "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt_text}],
        }]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=imgs, return_tensors="pt")
        seq_len = int(inputs["input_ids"].shape[1])
        spans = extract_page_spans(inputs["input_ids"][0].tolist(), vs_id, ve_id)
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        rec_out = {
            **q,
            "dpi": args.dpi,
            "seq_len": seq_len,
            "vision_start": spans[0][0],
            "vision_end_excl": spans[-1][1] + 1,
            "attn_impl": attn_impl,
        }
        try:
            torch.cuda.synchronize()
            t_start = time.time()
            with torch.inference_mode():
                # 1) Measure prefill separately using logits_to_keep=1 to avoid [B, S, V] OOM
                try:
                    prefill_out = model(**inputs, use_cache=True, logits_to_keep=1)
                except TypeError:
                    prefill_out = model(**inputs, use_cache=True)
                torch.cuda.synchronize()
                prefill_s = time.time() - t_start
                peak_prefill_gib = torch.cuda.max_memory_allocated() / 1024**3
                del prefill_out
                torch.cuda.empty_cache()

                # 2) Run full greedy generation
                t_gen = time.time()
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
                torch.cuda.synchronize()
                gen_total_s = time.time() - t_gen
                peak_gen_gib = torch.cuda.max_memory_allocated() / 1024**3

            new_tokens = gen_ids[0, seq_len:]
            pred = processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            del gen_ids
            rec_out.update({
                "status": "ok",
                "pred": pred,
                "gen_tokens": int(new_tokens.shape[0]),
                "prefill_sec": round(prefill_s, 3),
                "prefill_tok_per_sec": round(seq_len / max(prefill_s, 1e-6), 1),
                "gen_total_sec": round(gen_total_s, 3),
                "peak_prefill_gib": round(peak_prefill_gib, 3),
                "peak_gen_gib": round(peak_gen_gib, 3),
            })
            print(
                f"[OK] rec={q['record_idx']:4d} ({q['kind']:6s}) seq={seq_len:5d} | "
                f"prefill={prefill_s:.2f}s | peak={peak_gen_gib:.2f}GiB | "
                f"gold={str(q['answer'])[:40]!r} | pred={pred[:60]!r}"
            )
        except Exception as e:
            rec_out.update({
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "peak_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            })
            print(f"[ERR] rec={q['record_idx']:4d} seq={seq_len} | {type(e).__name__}: {e}")
        finally:
            del inputs
            gc.collect()
            torch.cuda.empty_cache()

        results.append(rec_out)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(results)} results to {out_path}")


if __name__ == "__main__":
    main()

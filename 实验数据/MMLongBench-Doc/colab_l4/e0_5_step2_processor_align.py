import json
import math
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image
from transformers import AutoProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

MMLONGBENCH_COMMIT = "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384"
SAMPLES_URL = f"https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/{MMLONGBENCH_COMMIT}/data/samples.json"
PDF_RAW_BASE = f"https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/{MMLONGBENCH_COMMIT}/data/documents"
PDF_HF_BASE = "https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/resolve/main/documents"

QWEN_REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
QWEN_REV = "cc594898137f460bfe9f0759e9844b3ce807cfb5"

WORK_DIR = Path("/content/pdf_sparse_exp")
PDF_DIR = WORK_DIR / "pdfs"
WORK_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dst.write_bytes(data)
    return dst


def download_pdf(doc_id: str) -> Path:
    dst = PDF_DIR / doc_id
    if dst.exists() and dst.stat().st_size > 100 and dst.read_bytes()[:4] == b"%PDF":
        return dst
    # Try GitHub raw first (pinned commit), fallback to HF
    for base in [PDF_RAW_BASE, PDF_HF_BASE]:
        url = f"{base}/{urllib.parse.quote(doc_id)}"
        try:
            download_file(url, dst)
            if dst.read_bytes()[:4] == b"%PDF":
                return dst
            else:
                dst.unlink(missing_ok=True)
        except Exception as e:
            print(f"  [warn] download {doc_id} from {base} failed: {e}")
    raise RuntimeError(f"Failed to download valid PDF for {doc_id}")


import urllib.parse

print("1. Fetching pinned MMLongBench-Doc samples.json...")
samples_path = download_file(SAMPLES_URL, WORK_DIR / "samples.json")
samples = json.loads(samples_path.read_text(encoding="utf-8"))
print(f"   Loaded {len(samples)} samples.")

# Inspect record 60 and pick a compact diverse set of PDFs for E0.5 Step 2 + smoke test
rec60 = samples[60]
print(f"   record 60: doc_id={rec60['doc_id']}, evidence_pages={rec60['evidence_pages']}, q={rec60['question'][:80]}...")

# Group questions by doc_id and parse evidence pages
by_doc = {}
for idx, s in enumerate(samples):
    ep = s.get("evidence_pages", "[]")
    if isinstance(ep, str):
        try:
            ep_list = json.loads(ep)
        except Exception:
            ep_list = []
    else:
        ep_list = list(ep)
    uniq_ep = sorted(set(ep_list))
    by_doc.setdefault(s["doc_id"], []).append({
        "idx": idx,
        "question": s["question"],
        "answer": s.get("answer"),
        "answer_format": s.get("answer_format"),
        "evidence_pages": uniq_ep,
        "evidence_sources": s.get("evidence_sources"),
    })

print(f"   Total unique docs: {len(by_doc)}")

# Pick representative docs:
# 1) record 60's doc
# 2) san-francisco-11-contents.pdf (PageLabels doc from D-045)
# 3) Plus 4 more docs with both multi-page and single-page questions
candidate_docs = [rec60["doc_id"]]
if "san-francisco-11-contents.pdf" in by_doc and "san-francisco-11-contents.pdf" not in candidate_docs:
    candidate_docs.append("san-francisco-11-contents.pdf")

for d, qs in sorted(by_doc.items()):
    n_multi = sum(1 for q in qs if len(q["evidence_pages"]) >= 2)
    n_single = sum(1 for q in qs if len(q["evidence_pages"]) == 1)
    if n_multi >= 2 and n_single >= 2 and d not in candidate_docs:
        candidate_docs.append(d)
    if len(candidate_docs) >= 8:
        break

print(f"2. Downloading {len(candidate_docs)} representative PDFs...")
downloaded = []
for d in candidate_docs:
    p = download_pdf(d)
    doc = fitz.open(p)
    n_pages = len(doc)
    doc.close()
    downloaded.append((d, p, n_pages))
    print(f"   {d}: {n_pages} pages ({p.stat().st_size/1024:.1f} KB)")

print(f"\n3. Loading AutoProcessor ({QWEN_REPO} @ {QWEN_REV})...")
processor = AutoProcessor.from_pretrained(QWEN_REPO, revision=QWEN_REV)
tok = processor.tokenizer
ip = processor.image_processor

min_pixels = getattr(ip, "min_pixels", None)
if min_pixels is None:
    min_pixels = ip.size.get("shortest_edge", 3136)
max_pixels = getattr(ip, "max_pixels", None)
if max_pixels is None:
    max_pixels = ip.size.get("longest_edge", 12845056)

print(f"   image_processor ({type(ip).__name__}): patch_size={ip.patch_size}, merge_size={ip.merge_size}, "
      f"min_pixels={min_pixels}, max_pixels={max_pixels}, size={getattr(ip, 'size', None)}")

# Check special token IDs
vs_id = tok.convert_tokens_to_ids("<|vision_start|>")
ve_id = tok.convert_tokens_to_ids("<|vision_end|>")
img_pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
print(f"   special token ids: <|vision_start|>={vs_id}, <|vision_end|>={ve_id}, <|image_pad|>={img_pad_id}")

# Check add_vision_id behavior on 2 dummy images
dummy_msgs = [{
    "role": "user",
    "content": [
        {"type": "image"},
        {"type": "image"},
        {"type": "text", "text": "What is the total revenue?"},
    ],
}]
t_default = processor.apply_chat_template(dummy_msgs, tokenize=False, add_generation_prompt=True)
t_vid_true = processor.apply_chat_template(dummy_msgs, tokenize=False, add_generation_prompt=True, add_vision_id=True)
t_vid_false = processor.apply_chat_template(dummy_msgs, tokenize=False, add_generation_prompt=True, add_vision_id=False)
print("\n4. Checking add_vision_id default behavior:")
print(f"   default == add_vision_id=False: {t_default == t_vid_false}")
print(f"   default == add_vision_id=True:  {t_default == t_vid_true}")
print(f"   default template snippet: {t_default!r}")
print(f"   add_vision_id=True snippet: {t_vid_true!r}")

print("\n5. Running exact arithmetic vs AutoProcessor verification across PDFs & DPIs...")
factor = ip.patch_size * ip.merge_size  # 14 * 2 = 28
dpis = [72, 96, 150]
report = {
    "qwen_repo": QWEN_REPO,
    "qwen_rev": QWEN_REV,
    "mmlongbench_commit": MMLONGBENCH_COMMIT,
    "image_processor_cfg": {
        "class": type(ip).__name__,
        "patch_size": ip.patch_size,
        "merge_size": ip.merge_size,
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
        "size": dict(ip.size) if getattr(ip, "size", None) is not None else None,
    },
    "special_token_ids": {
        "vision_start": vs_id,
        "vision_end": ve_id,
        "image_pad": img_pad_id,
    },
    "add_vision_id_default_is_false": (t_default == t_vid_false),
    "docs": [],
}

total_pages_checked = 0
total_pix_mismatch = 0
total_tok_mismatch = 0

for doc_id, pdf_path, n_pages in downloaded:
    # For very long PDFs (>40 pages), verify first 12 + last 4 pages at all DPIs so Step 2 finishes in <2 min,
    # and verify full doc if <= 40 pages
    doc = fitz.open(pdf_path)
    if n_pages <= 40:
        page_indices = list(range(n_pages))
    else:
        page_indices = list(range(12)) + list(range(n_pages - 4, n_pages))

    doc_entry = {
        "doc_id": doc_id,
        "total_pages": n_pages,
        "checked_pages": len(page_indices),
        "page_labels_sample": [doc[i].get_label() for i in page_indices[:10]],
        "dpi_results": {},
    }

    sample_q = by_doc[doc_id][0]["question"]

    for dpi in dpis:
        t0 = time.time()
        mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        pil_images = []
        arith_per_page = []
        pix_mismatches = 0

        for pidx in page_indices:
            page = doc[pidx]
            irect = (page.rect * mat).irect
            pix = page.get_pixmap(matrix=mat, alpha=False)
            if (pix.width, pix.height) != (irect.width, irect.height):
                pix_mismatches += 1
            rh, rw = smart_resize(
                irect.height, irect.width,
                factor=factor, min_pixels=min_pixels, max_pixels=max_pixels,
            )
            arith_img_tokens = (rh // factor) * (rw // factor)
            arith_per_page.append({
                "page_1idx": pidx + 1,
                "label": page.get_label(),
                "irect_wh": [irect.width, irect.height],
                "pix_wh": [pix.width, pix.height],
                "arith_img_pad_tokens": arith_img_tokens,
            })
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            pil_images.append(img)

        msgs = [{
            "role": "user",
            "content": [{"type": "image"} for _ in pil_images] + [{"type": "text", "text": sample_q}],
        }]
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=pil_images, return_tensors="pt")
        input_ids = inputs["input_ids"][0].tolist()
        grid_thw = inputs["image_grid_thw"].tolist()

        # Locate exact page spans from <|vision_start|> ... <|vision_end|>
        vs_positions = [i for i, tid in enumerate(input_ids) if tid == vs_id]
        ve_positions = [i for i, tid in enumerate(input_ids) if tid == ve_id]
        assert len(vs_positions) == len(ve_positions) == len(pil_images), (
            f"Span count mismatch: vs={len(vs_positions)}, ve={len(ve_positions)}, pages={len(pil_images)}"
        )

        tok_mismatches = 0
        page_spans = []
        for k, (s_pos, e_pos) in enumerate(zip(vs_positions, ve_positions)):
            inner = input_ids[s_pos + 1 : e_pos]
            assert all(t == img_pad_id for t in inner), f"Non-image-pad token inside vision span {k}!"
            actual_pad = len(inner)
            arith_pad = arith_per_page[k]["arith_img_pad_tokens"]
            t_g, h_g, w_g = grid_thw[k]
            grid_pad = (t_g * h_g * w_g) // (ip.merge_size ** 2)
            if actual_pad != arith_pad or actual_pad != grid_pad:
                tok_mismatches += 1
            page_spans.append({
                "page_1idx": arith_per_page[k]["page_1idx"],
                "start_tok": s_pos,
                "end_tok_incl": e_pos,
                "actual_img_pad": actual_pad,
                "arith_img_pad": arith_pad,
                "grid_img_pad": grid_pad,
            })

        total_pages_checked += len(page_indices)
        total_pix_mismatch += pix_mismatches
        total_tok_mismatch += tok_mismatches

        pre_vision_tokens = vs_positions[0]
        post_vision_start = ve_positions[-1] + 1
        post_vision_tokens = len(input_ids) - post_vision_start
        elapsed = time.time() - t0

        doc_entry["dpi_results"][str(dpi)] = {
            "total_seq_len": len(input_ids),
            "pre_vision_tokens": pre_vision_tokens,
            "vision_total_tokens": sum(p["actual_img_pad"] + 2 for p in page_spans),
            "post_vision_tokens": post_vision_tokens,
            "pix_mismatches": pix_mismatches,
            "tok_mismatches": tok_mismatches,
            "elapsed_sec": round(elapsed, 2),
            "first_span": page_spans[0],
            "last_span": page_spans[-1],
        }
        print(
            f"   {doc_id} ({len(page_indices)}/{n_pages}p) @ {dpi}dpi: "
            f"seq={len(input_ids)} (pre={pre_vision_tokens}, vis={sum(p['actual_img_pad']+2 for p in page_spans)}, post={post_vision_tokens}), "
            f"pix_err={pix_mismatches}, tok_err={tok_mismatches}, {elapsed:.1f}s"
        )

    doc.close()
    report["docs"].append(doc_entry)

report["summary"] = {
    "total_pages_checked": total_pages_checked,
    "total_pix_mismatch": total_pix_mismatch,
    "total_tok_mismatch": total_tok_mismatch,
}

out_path = WORK_DIR / "e0_5_step2_report.json"
out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print("\n=== SUMMARY ===")
print(json.dumps(report["summary"], indent=2))
print(f"Saved report to {out_path}")

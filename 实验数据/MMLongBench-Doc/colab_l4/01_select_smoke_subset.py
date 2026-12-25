"""Select a deterministic small smoke-test subset from pinned MMLongBench-Doc samples.json
that covers both multi-page and single-page questions across short/medium PDFs,
including Proposal V2.3's record 60.
"""
import json
from pathlib import Path
import fitz
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

WORK_DIR = Path("/content/pdf_sparse_exp")
samples = json.loads((WORK_DIR / "samples.json").read_text(encoding="utf-8"))

# Build summary of docs already downloaded in PDF_DIR
pdf_dir = WORK_DIR / "pdfs"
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
        "record_idx": idx,
        "doc_id": s["doc_id"],
        "question": s["question"],
        "answer": s.get("answer"),
        "answer_format": s.get("answer_format"),
        "evidence_pages": uniq_ep,
        "evidence_sources": s.get("evidence_sources"),
        "is_multi_page": len(uniq_ep) >= 2,
        "is_single_page": len(uniq_ep) == 1,
    })

def estimate_doc_tokens(pdf_path: Path, dpi: int) -> int:
    doc = fitz.open(pdf_path)
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    tot = 0
    for page in doc:
        r = (page.rect * mat).irect
        rh, rw = smart_resize(r.height, r.width, factor=28, min_pixels=3136, max_pixels=12845056)
        tot += (rh // 28) * (rw // 28) + 2
    doc.close()
    return tot

rows = []
for p in sorted(pdf_dir.glob("*.pdf")):
    doc_id = p.name
    doc = fitz.open(p)
    n_pages = len(doc)
    doc.close()
    qs = by_doc.get(doc_id, [])
    t72 = estimate_doc_tokens(p, 72)
    t96 = estimate_doc_tokens(p, 96)
    t150 = estimate_doc_tokens(p, 150)
    rows.append({
        "doc_id": doc_id,
        "n_pages": n_pages,
        "tok_72dpi": t72,
        "tok_96dpi": t96,
        "tok_150dpi": t150,
        "n_multi": sum(1 for q in qs if q["is_multi_page"]),
        "n_single": sum(1 for q in qs if q["is_single_page"]),
        "n_unans": sum(1 for q in qs if len(q["evidence_pages"]) == 0),
    })

print(json.dumps(rows, indent=2, ensure_ascii=False))
(WORK_DIR / "downloaded_docs_token_summary.json").write_text(
    json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
)

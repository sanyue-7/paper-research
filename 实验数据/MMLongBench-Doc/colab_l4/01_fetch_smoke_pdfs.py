"""Fast fetcher for pinned MMLongBench-Doc samples.json + 8 representative PDFs onto Colab /content."""
import json
import urllib.parse
import urllib.request
from pathlib import Path
import fitz

MMLONGBENCH_COMMIT = "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384"
SAMPLES_URL = f"https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/{MMLONGBENCH_COMMIT}/data/samples.json"
PDF_RAW_BASE = f"https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/{MMLONGBENCH_COMMIT}/data/documents"
PDF_HF_BASE = "https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/resolve/main/documents"

WORK_DIR = Path("/content/pdf_sparse_exp")
PDF_DIR = WORK_DIR / "pdfs"
PDF_DIR.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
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
            print(f"  [warn] {doc_id} from {base}: {e}")
    raise RuntimeError(f"Failed to download {doc_id}")


samples_path = download_file(SAMPLES_URL, WORK_DIR / "samples.json")
samples = json.loads(samples_path.read_text(encoding="utf-8"))
print(f"Loaded {len(samples)} samples.")

# Find cross-page record around index 58-62 (Proposal V2.3 record 60)
for i in range(57, 63):
    s = samples[i]
    print(f"  idx={i}: doc={s['doc_id']} ep={s['evidence_pages']} q={s['question'][:65]!r}")

by_doc = {}
for idx, s in enumerate(samples):
    ep = s.get("evidence_pages", "[]")
    ep_list = json.loads(ep) if isinstance(ep, str) else list(ep)
    uniq_ep = sorted(set(ep_list))
    by_doc.setdefault(s["doc_id"], []).append((idx, uniq_ep))

# Pick 8 diverse PDFs (short 9p -> medium 40p) with both multi-page and single-page Qs
target_docs = [
    samples[59]["doc_id"],
    samples[60]["doc_id"],
    "san-francisco-11-contents.pdf",
    "2303.05039v2.pdf",
    "2210.02442v1.pdf",
    "12-15-15-ISIS-and-terrorism-release-final.pdf",
    "2303.08559v2.pdf",
    "2024.ug.eprospectus.pdf",
]
seen = []
for d in target_docs:
    if d in by_doc and d not in seen:
        seen.append(d)

print(f"\nDownloading {len(seen)} PDFs...")
for d in seen:
    p = download_pdf(d)
    doc = fitz.open(p)
    n = len(doc)
    doc.close()
    qs = by_doc[d]
    nm = sum(1 for _, e in qs if len(e) >= 2)
    ns = sum(1 for _, e in qs if len(e) == 1)
    print(f"  OK {d}: {n:2d}p | multi={nm}, single={ns}")

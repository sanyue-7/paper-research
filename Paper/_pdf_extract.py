import fitz, sys, re

def extract(path, out_txt, page_range=None, keywords=None):
    doc = fitz.open(path)
    lines = []
    total = doc.page_count
    pages = range(total) if page_range is None else page_range
    for i in pages:
        page = doc[i]
        text = page.get_text("text")
        lines.append(f"\n===== PAGE {i+1}/{total} =====\n")
        lines.append(text)
    full = "\n".join(lines)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(full)
    print(f"OK pages={len(list(pages)) if hasattr(pages,'__len__') else 'range'} total={total} chars={len(full)} -> {out_txt}")
    if keywords:
        for kw in keywords:
            hits = [m.start() for m in re.finditer(re.escape(kw), full, re.IGNORECASE)]
            print(f"KW '{kw}': {len(hits)} hits")

if __name__ == "__main__":
    path = sys.argv[1]
    out = sys.argv[2]
    # option: --pages "0-10" or --kw "word1,word2"
    pg = None; kws = None
    if "--pages" in sys.argv:
        s = sys.argv[sys.argv.index("--pages")+1]
        a,b = s.split("-"); pg = range(int(a), int(b)+1)
    if "--kw" in sys.argv:
        kws = sys.argv[sys.argv.index("--kw")+1].split(",")
    extract(path, out, pg, kws)

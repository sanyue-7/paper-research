# -*- coding: utf-8 -*-
"""下载 MMLongBench-Doc 的 135 份 PDF（E0.4 前置），并做来源完整性校验。

规范来源：GitHub mayubo2333/MMLongBench-Doc commit
d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384，路径 data/documents/。
raw.githubusercontent 在本机被墙，改由 hf-mirror 抓取同名文件；每个文件下载后
用 git blob SHA-1 = sha1(b"blob <len>\\0"+content) 与 GitHub contents API 登记的
blob sha 比对，从而证明镜像内容等于固定 commit，而非仅信任镜像。

可断点续传：已存在且校验通过的文件跳过。逐文件状态写入 manifest.json。
抓取通道用 curl（本机 urllib 直连镜像慢到不可用，curl 约 2.4 MB/s）；先落到
_fetch_part/ 临时文件，校验通过后才写入 pdfs/，因此中断不会留下半截 PDF。
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))          # 仓库根
PDF_DIR = os.path.join(HERE, "pdfs")
PART_DIR = os.path.join(HERE, "_fetch_part")
LISTING = os.path.join(HERE, "provenance", "github_pinned_documents_listing.json")
COMMIT = "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384"
MIRROR = ("https://hf-mirror.com/datasets/yubo2333/MMLongBench-Doc"
          "/resolve/main/documents/")
MANIFEST = os.path.join(HERE, "manifest.json")
os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(PART_DIR, exist_ok=True)


def git_blob_sha(path_or_bytes, is_path=True):
    data = open(path_or_bytes, "rb").read() if is_path else path_or_bytes
    h = hashlib.sha1()
    h.update(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


def load_manifest():
    if os.path.exists(MANIFEST):
        return json.load(open(MANIFEST, encoding="utf-8"))
    return {"commit": COMMIT, "source_of_truth": "GitHub blob sha",
            "fetch_via": "hf-mirror", "files": {}}


def fetch(name, tries=4):
    """经 hf-mirror 抓取到临时文件后读回；curl 比 urllib 在本机快一个量级。

    下载完先做完整性校验再落正式文件名，因此中断/半截文件不会污染 pdfs/。
    """
    url = MIRROR + urllib.request.quote(name)
    tmp = os.path.join(PART_DIR, "fetch.part")
    last = None
    for i in range(tries):
        if os.path.exists(tmp):
            os.remove(tmp)
        r = subprocess.run(
            ["curl", "-sSL", "--fail", "--max-time", "300",
             "--retry", "2", "--retry-delay", "2", "-o", tmp, url],
            capture_output=True, text=True)
        if r.returncode != 0:
            last = RuntimeError("curl rc=%d %s" % (r.returncode, r.stderr.strip()[:200]))
            time.sleep(1 + 2 * i)
            continue
        if not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
            last = RuntimeError("curl produced empty file")
            continue
        with open(tmp, "rb") as f:
            data = f.read()
        if os.path.exists(tmp):
            os.remove(tmp)
        return data
    raise last


def main():
    listing = json.load(open(LISTING, encoding="utf-8"))
    if len(sys.argv) > 1:                 # 冒烟测试：只处理前 N 个文件
        listing = listing[:int(sys.argv[1])]
    mf = load_manifest()
    total = len(listing)
    ok = fail = skip = 0
    for idx, e in enumerate(listing, 1):
        name, want_sha, want_size = e["name"], e["sha"], e["size"]
        dst = os.path.join(PDF_DIR, name)
        prev = mf["files"].get(name)
        if prev and prev.get("status") == "ok" and os.path.exists(dst):
            if git_blob_sha(dst) == want_sha:
                skip += 1
                continue
        try:
            data = fetch(name)
            if len(data) != want_size:
                raise ValueError("size %d != expected %d" % (len(data), want_size))
            if not data.startswith(b"%PDF"):
                raise ValueError("not a PDF (magic bytes)")
            got = git_blob_sha(data, is_path=False)
            if got != want_sha:
                raise ValueError("git blob sha mismatch got %s want %s" % (got, want_sha))
            with open(dst, "wb") as f:
                f.write(data)
            mf["files"][name] = {
                "status": "ok", "size": want_size,
                "git_blob_sha1": got,
                "sha256": hashlib.sha256(data).hexdigest(),
                "github_url": e["html_url"],
            }
            ok += 1
            print("[%3d/%3d] OK  %s" % (idx, total, name), flush=True)
        except Exception as ex:            # noqa
            mf["files"][name] = {"status": "error", "expected_size": want_size,
                                 "expected_blob_sha1": want_sha, "error": str(ex)}
            fail += 1
            print("[%3d/%3d] ERR %s :: %s" % (idx, total, name, ex), flush=True)
        json.dump(mf, open(MANIFEST, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    done = sum(1 for v in mf["files"].values() if v.get("status") == "ok")
    print("=== ok=%d skip=%d fail=%d | total_ok=%d/%d ===" % (ok, skip, fail, done, total))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

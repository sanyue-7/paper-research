"""Diagnostic Probe (Exp 7a) on Colab L4:
Inspect exact attention score distributions of Qwen2.5-VL-7B-Instruct across
layers (0..27), heads (0..27), and PDF pages (1..N) on 7 critical Exp-6 questions
(middle-page failures vs edge-page cases).

Measures:
1. Per-page score profiles (mean, median, std, p90, top16, top64, trimmed top)
   for distinct clean query blocks:
     - q_old64   : Exp-6 last Q-block (can mix visual+text or be tiny tail)
     - q_alltxt  : Pure post-vision text tokens [q_text_start : seq_len]
     - q_quest   : Pure question+assistant tokens [q_content_start : seq_len]
     - q_tail32  : Last 32 tokens [seq_len - 32 : seq_len]
     - q_last1   : Very last token [seq_len - 1 : seq_len]
     - q_boiler  : Generic instruction prefix [q_text_start : q_content_start]
     - q_vis_last: Last visual Q-block [q_text_start - 64 : q_text_start]
2. Layer-band breakdown (early 0..7, mid 8..19, late 20..27) of Page-1 sink
   spillover, Last-page recency bias, and evidence-page signal.
3. Offline evaluation of zero-leakage page-ranking & debiased token-selection
   rules on the exact real Dense scores + check of Dense-visual / Sparse-question
   vs Full-sparse on rec=507 and rec=516.
"""
import gc
import json
import math
import time
import types
import urllib.parse
import urllib.request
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
MMLONGBENCH_COMMIT = "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384"
SAMPLES_URL = f"https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/{MMLONGBENCH_COMMIT}/data/samples.json"
PDF_RAW_BASE = f"https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/{MMLONGBENCH_COMMIT}/data/documents"
PDF_HF_BASE = "https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/resolve/main/documents"

WORK_DIR = Path("/content/pdf_sparse_exp")
PDF_DIR = WORK_DIR / "pdfs"
PDF_DIR.mkdir(parents=True, exist_ok=True)

DIAG_TARGETS = [
    ("8dfc21ec151fb9d3578fc32d5c4e5df9.pdf", [507, 516, 515]),
    ("camry_ebrochure.pdf", [485, 480]),
    ("c31e6580d0175ab3f9d99d1ff0bfa000.pdf", [823, 825]),
]


def download_file(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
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
            print(f"  [warn] {doc_id} from {base}: {e}", flush=True)
    raise RuntimeError(f"Failed to download {doc_id}")


class PreallocatedKVCache(Cache):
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

    def reset(self):
        self.cur_len = 0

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


def get_lm_layers(model):
    if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    return model.model.layers


def summarize_page_scores(sc_vec: torch.Tensor, page_spans: list, sink_end: int = 64):
    """
    sc_vec: (H, k_len) float32 tensor on CUDA for one query block.
    Returns per-page dict of statistics averaged over heads, plus per-head raw topk coverage.
    """
    H, k_len = sc_vec.shape
    last_ve = page_spans[-1][1]
    disc_end = last_ve + 1
    sc_disc = sc_vec[:, sink_end:disc_end]
    disc_len = sc_disc.shape[1]
    budget = max(1, int(round(disc_len * 0.10)))

    # Raw global topk coverage per page
    raw_idx = torch.topk(sc_disc, k=budget, dim=-1, largest=True, sorted=False).indices
    raw_mask = torch.zeros_like(sc_disc, dtype=torch.bool)
    raw_mask.scatter_(1, raw_idx, True)

    # Compute per-page stats
    n_pg = len(page_spans)
    pg_bounds = []
    pg_mean = []
    pg_median = []
    pg_std = []
    pg_p90 = []
    pg_top16 = []
    pg_top64 = []
    pg_trim = []
    pg_raw_cov = []

    z_disc = torch.empty_like(sc_disc)

    for ps, pe in page_spans:
        a = max(ps, sink_end) - sink_end
        b = min(pe + 1, disc_end) - sink_end
        pg_bounds.append((a, b))
        seg = sc_disc[:, a:b]  # (H, plen)
        plen = b - a
        m = seg.mean(dim=-1, keepdim=True)
        med = seg.median(dim=-1, keepdim=True).values
        sd = seg.std(dim=-1, keepdim=True).clamp(min=1e-5)
        z_disc[:, a:b] = (seg - med) / sd

        sorted_seg = torch.sort(seg, dim=-1, descending=True).values
        k16 = min(16, plen)
        k64 = min(64, plen)
        t16 = sorted_seg[:, :k16].mean(dim=-1)
        t64 = sorted_seg[:, :k64].mean(dim=-1)
        t_trim = sorted_seg[:, min(4, plen - 1):min(36, plen)].mean(dim=-1) if plen > 8 else t16
        p90 = torch.quantile(seg, 0.90, dim=-1)

        pg_mean.append(m.squeeze(-1))
        pg_median.append(med.squeeze(-1))
        pg_std.append(sd.squeeze(-1))
        pg_p90.append(p90)
        pg_top16.append(t16)
        pg_top64.append(t64)
        pg_trim.append(t_trim)
        pg_raw_cov.append(raw_mask[:, a:b].float().mean(dim=-1))

    # Stack -> (H, n_pg)
    pg_mean_t = torch.stack(pg_mean, dim=-1)
    pg_median_t = torch.stack(pg_median, dim=-1)
    pg_std_t = torch.stack(pg_std, dim=-1)
    pg_p90_t = torch.stack(pg_p90, dim=-1)
    pg_top16_t = torch.stack(pg_top16, dim=-1)
    pg_top64_t = torch.stack(pg_top64, dim=-1)
    pg_trim_t = torch.stack(pg_trim, dim=-1)
    pg_raw_cov_t = torch.stack(pg_raw_cov, dim=-1)

    # Within-page z-score global topk
    z_idx = torch.topk(z_disc, k=budget, dim=-1, largest=True, sorted=False).indices
    z_mask = torch.zeros_like(sc_disc, dtype=torch.bool)
    z_mask.scatter_(1, z_idx, True)
    pg_z_cov_t = torch.stack([z_mask[:, a:b].float().mean(dim=-1) for a, b in pg_bounds], dim=-1)

    # Excess signals (H, n_pg)
    ex16 = pg_top16_t - pg_median_t
    ex64 = pg_top64_t - pg_median_t
    ex_trim = pg_trim_t - pg_median_t
    z_ex16 = ex16 / pg_std_t
    z_ex64 = ex64 / pg_std_t
    z_ex_trim = ex_trim / pg_std_t

    return {
        "mean": pg_mean_t.mean(dim=0).tolist(),
        "median": pg_median_t.mean(dim=0).tolist(),
        "std": pg_std_t.mean(dim=0).tolist(),
        "p90": pg_p90_t.mean(dim=0).tolist(),
        "top16": pg_top16_t.mean(dim=0).tolist(),
        "top64": pg_top64_t.mean(dim=0).tolist(),
        "ex16": ex16.mean(dim=0).tolist(),
        "ex64": ex64.mean(dim=0).tolist(),
        "ex_trim": ex_trim.mean(dim=0).tolist(),
        "z_ex16": z_ex16.mean(dim=0).tolist(),
        "z_ex64": z_ex64.mean(dim=0).tolist(),
        "z_ex_trim": z_ex_trim.mean(dim=0).tolist(),
        "raw_cov": pg_raw_cov_t.mean(dim=0).tolist(),
        "z_cov": pg_z_cov_t.mean(dim=0).tolist(),
        # Keep raw (H, n_pg) tensors summary for head-wise top-M check
        "_ex16_h": ex16.cpu(),
        "_ex64_h": ex64.cpu(),
        "_ex_trim_h": ex_trim.cpu(),
        "_z_ex16_h": z_ex16.cpu(),
        "_z_ex64_h": z_ex64.cpu(),
        "_raw_top64_h": pg_top64_t.cpu(),
        "_raw_cov_h": pg_raw_cov_t.cpu(),
    }


def make_diag_forward(orig_forward):
    @torch.no_grad()
    def diag_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        position_embeddings=None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.size()
        cache_pos = kwargs.get("cache_position")
        diag_cfg = getattr(self, "_diag_cfg", None)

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

            k_total = key_states.shape[2]
            q_offset = k_total - q_len

            if diag_cfg is not None and q_len > 1 and k_total == diag_cfg["seq_len"]:
                # Final chunk! Compute clean score diagnostics for each query slice
                sm_scale = 1.0 / math.sqrt(self.head_dim)
                q_slices = diag_cfg["q_slices"]  # dict name -> (g_start, g_end)
                k_f = key_states[0].float().transpose(1, 2)  # (H, D, k_total)
                layer_out = {}
                raw_scores = {}
                for sname, (gs, ge) in q_slices.items():
                    ls = max(0, gs - q_offset)
                    le = min(q_len, ge - q_offset)
                    if le <= ls:
                        continue
                    q_avg = query_states[0, :, ls:le, :].mean(dim=1, keepdim=True).float()  # (H, 1, D)
                    sc = torch.bmm(q_avg * sm_scale, k_f).squeeze(1)  # (H, k_total)
                    raw_scores[sname] = sc
                    layer_out[sname] = summarize_page_scores(sc, diag_cfg["page_spans"], sink_end=64)

                # Differential scores (quest - boiler) and (alltxt - vis_last)
                if "q_quest" in raw_scores and "q_boiler" in raw_scores:
                    layer_out["diff_quest_boiler"] = summarize_page_scores(
                        raw_scores["q_quest"] - raw_scores["q_boiler"], diag_cfg["page_spans"], sink_end=64
                    )
                if "q_alltxt" in raw_scores and "q_vis_last" in raw_scores:
                    layer_out["diff_alltxt_vis"] = summarize_page_scores(
                        raw_scores["q_alltxt"] - raw_scores["q_vis_last"], diag_cfg["page_spans"], sink_end=64
                    )

                diag_cfg["layers"][self.layer_idx] = layer_out
                del raw_scores, k_f

            if q_len == 1:
                attn_out = F.scaled_dot_product_attention(query_states, key_states, value_states, is_causal=False)
            else:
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

    return diag_forward


@torch.inference_mode()
def render_and_encode_pdf(model, processor, pdf_path: Path, vit_batch=2):
    chosen_dpi = 120
    imgs = None
    inp = None
    for dpi in [120, 96, 72]:
        imgs = render_pdf_pages(pdf_path, dpi)
        dummy_msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": "hi"}]}]
        dummy_txt = processor.apply_chat_template(dummy_msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[dummy_txt], images=imgs, return_tensors="pt")
        est_len = inp["input_ids"].shape[1]
        chosen_dpi = dpi
        if est_len <= 36000 or dpi == 72:
            break
        del imgs, inp
        gc.collect()

    pixel_values = inp["pixel_values"]
    image_grid_thw = inp["image_grid_thw"]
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
    del vis_list_cpu, pixel_values, inp
    return chosen_dpi, imgs, image_embeds_cpu, image_grid_thw


@torch.inference_mode()
def prepare_question_inputs(model, processor, imgs, question_text, image_embeds_cpu, image_grid_thw, vs_id, ve_id):
    msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": question_text}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=imgs, return_tensors="pt")
    input_ids_cpu = inputs["input_ids"]
    ids_list = input_ids_cpu[0].tolist()
    seq_len = len(ids_list)
    page_spans = extract_page_spans(ids_list, vs_id, ve_id)

    # Find exact token split inside post-vision suffix
    q_text_start = page_spans[-1][1] + 1
    suffix_ids = ids_list[q_text_start:]
    # Find "Question:" boundary by tokenizing prefix up to "Question:"
    prefix_str = (
        "Answer the question concisely based ONLY on the provided document pages. "
        "Give only the direct final answer (exact number, name, or short list). "
        "If the document does not contain enough information, reply 'Not answerable'.\nQuestion:"
    )
    prefix_toks = processor.tokenizer.encode(prefix_str, add_special_tokens=False)
    q_content_start = q_text_start + min(len(prefix_toks), max(1, len(suffix_ids) - 5))

    lm = getattr(model.model, "language_model", model.model)
    embed_tokens = lm.embed_tokens if hasattr(lm, "embed_tokens") else model.get_input_embeddings()
    inputs_embeds_cpu = embed_tokens(input_ids_cpu.to("cuda")).cpu()
    img_mask_cpu = (input_ids_cpu == model.config.image_token_id)
    assert int(img_mask_cpu.sum().item()) == image_embeds_cpu.shape[0]
    inputs_embeds_cpu = inputs_embeds_cpu.masked_scatter(
        img_mask_cpu.unsqueeze(-1).expand_as(inputs_embeds_cpu), image_embeds_cpu
    )

    mm_tti = inputs.get("mm_token_type_ids")
    if mm_tti is None:
        mm_tti = (input_ids_cpu == model.config.image_token_id).to(torch.int32)
    pos_ids_gpu, rope_deltas = model.model.get_rope_index(
        input_ids_cpu.to("cuda"), mm_token_type_ids=mm_tti.to("cuda"), image_grid_thw=image_grid_thw.to("cuda")
    )
    pos_ids_cpu = pos_ids_gpu.cpu()
    del pos_ids_gpu, rope_deltas, inputs
    torch.cuda.empty_cache()

    return {
        "inputs_embeds_cpu": inputs_embeds_cpu,
        "pos_ids_cpu": pos_ids_cpu,
        "seq_len": seq_len,
        "page_spans": page_spans,
        "q_text_start": q_text_start,
        "q_content_start": q_content_start,
        "suffix_tok_len": len(suffix_ids),
    }


def agg_layer_stats(layers_dict: dict, key: str, layer_range: range, metric: str):
    arrs = [layers_dict[l][key][metric] for l in layer_range if l in layers_dict and key in layers_dict[l]]
    if not arrs:
        return []
    n_pg = len(arrs[0])
    return [round(sum(a[p] for a in arrs) / len(arrs), 4) for p in range(n_pg)]


def simulate_page_alloc_from_layers(layers_dict: dict, q_key: str, page_spans: list, metric_key: str, top_m: int, floor_frac: float, cap_cov: float, cross_head: bool = False, sink_end: int = 64):
    """Simulate a candidate page-budget allocation across all 28 layers and report mean per-page coverage."""
    n_pg = len(page_spans)
    last_ve = page_spans[-1][1]
    disc_end = last_ve + 1
    pg_lens = [min(pe + 1, disc_end) - max(ps, sink_end) for ps, pe in page_spans]
    total_disc = sum(pg_lens)
    total_budget = int(round(total_disc * 0.10))

    layer_covs = []
    for l_idx, l_data in layers_dict.items():
        if q_key not in l_data:
            continue
        rel_h = l_data[q_key][metric_key]  # (H, n_pg)
        H = rel_h.shape[0]
        if cross_head:
            # Z-normalize across pages per head, then average across heads
            rel_z = (rel_h - rel_h.mean(dim=-1, keepdim=True)) / (rel_h.std(dim=-1, keepdim=True) + 1e-5)
            rel_consensus = rel_z.mean(dim=0, keepdim=True).expand(H, n_pg)
            rel_use = rel_consensus
        else:
            rel_use = rel_h
        cov_h = torch.zeros((H, n_pg), dtype=torch.float32)
        for h in range(H):
            rel = rel_use[h]
            k_alloc = [min(pl, int(round(pl * floor_frac))) for pl in pg_lens]
            used = sum(k_alloc)
            rem = max(0, total_budget - used)
            if rem > 0:
                top_vals, top_idx = torch.topk(rel, k=min(top_m, n_pg), largest=True)
                z_top = top_vals - top_vals.mean()
                w = torch.softmax(z_top * 2.0, dim=0).tolist()
                caps = [min(pl, int(round(pl * cap_cov))) for pl in pg_lens]
                for rank_i, pi in enumerate(top_idx.tolist()):
                    add = min(caps[pi] - k_alloc[pi], int(round(rem * w[rank_i])))
                    if add > 0:
                        k_alloc[pi] += add
                left = total_budget - sum(k_alloc)
                order = torch.argsort(rel, descending=True).tolist()
                for pi in order:
                    if left <= 0:
                        break
                    room = caps[pi] - k_alloc[pi]
                    if room > 0:
                        give = min(left, room)
                        k_alloc[pi] += give
                        left -= give
                if left > 0:
                    for pi in order:
                        if left <= 0:
                            break
                        room = pg_lens[pi] - k_alloc[pi]
                        if room > 0:
                            give = min(left, room)
                            k_alloc[pi] += give
                            left -= give
            for pi in range(n_pg):
                cov_h[h, pi] = k_alloc[pi] / max(1, pg_lens[pi])
        layer_covs.append(cov_h.mean(dim=0))
    mean_cov = torch.stack(layer_covs, dim=0).mean(dim=0)
    return [round(float(x), 4) for x in mean_cov.tolist()]


def main():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("Diagnostic Probe Exp 7a: Per-Layer / Per-Page Score Geometry", flush=True)
    print("=" * 80, flush=True)

    samples_path = download_file(SAMPLES_URL, WORK_DIR / "samples.json")
    samples = json.loads(samples_path.read_text(encoding="utf-8"))

    processor = AutoProcessor.from_pretrained(QWEN_REPO, revision=QWEN_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_REPO, revision=QWEN_REV, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()

    for layer in get_lm_layers(model):
        a = layer.self_attn
        a._diag_cfg = None
        a.forward = types.MethodType(make_diag_forward(a.forward), a)

    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config

    out_records = []

    for doc_id, rec_ids in DIAG_TARGETS:
        print(f"\n=== Doc: {doc_id} ===", flush=True)
        pdf_path = download_pdf(doc_id)
        dpi, imgs, image_embeds_cpu, image_grid_thw = render_and_encode_pdf(model, processor, pdf_path, vit_batch=2)
        pkv = PreallocatedKVCache(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            max_len=int(image_embeds_cpu.shape[0]) + 1024,
            head_dim=cfg.hidden_size // cfg.num_attention_heads,
            dtype=torch.bfloat16,
            device="cuda",
        )
        lm = getattr(model.model, "language_model", model.model)

        for rec_idx in rec_ids:
            s = samples[rec_idx]
            ep = s.get("evidence_pages", "[]")
            ev_pages = sorted(set(json.loads(ep) if isinstance(ep, str) else list(ep)))
            q_txt = (
                "Answer the question concisely based ONLY on the provided document pages. "
                "Give only the direct final answer (exact number, name, or short list). "
                "If the document does not contain enough information, reply 'Not answerable'.\n"
                f"Question: {s['question']}"
            )
            prep = prepare_question_inputs(
                model, processor, imgs, q_txt, image_embeds_cpu, image_grid_thw, vs_id, ve_id
            )
            seq_len = prep["seq_len"]
            q_text_start = prep["q_text_start"]
            q_content_start = prep["q_content_start"]
            llm_chunk = 2048
            last_chunk_start = ((seq_len - 1) // llm_chunk) * llm_chunk
            last_chunk_len = seq_len - last_chunk_start
            rem = last_chunk_len % 64
            old_qb_start = seq_len - (rem if rem > 0 else 64)

            q_slices = {
                "q_old64": (old_qb_start, seq_len),
                "q_alltxt": (q_text_start, seq_len),
                "q_quest": (q_content_start, seq_len),
                "q_tail32": (max(q_text_start, seq_len - 32), seq_len),
                "q_last1": (seq_len - 1, seq_len),
                "q_boiler": (q_text_start, q_content_start),
                "q_vis_last": (max(last_chunk_start, q_text_start - 64), q_text_start),
            }
            diag_cfg = {
                "seq_len": seq_len,
                "page_spans": prep["page_spans"],
                "q_slices": q_slices,
                "layers": {},
            }
            for layer in get_lm_layers(model):
                layer.self_attn._diag_cfg = diag_cfg

            pkv.reset()
            with torch.inference_mode():
                for st in range(0, seq_len, llm_chunk):
                    en = min(seq_len, st + llm_chunk)
                    emb_g = prep["inputs_embeds_cpu"][:, st:en, :].to("cuda", non_blocking=True)
                    pos_g = prep["pos_ids_cpu"][:, :, st:en].to("cuda", non_blocking=True)
                    cpos_g = torch.arange(st, en, device="cuda")
                    o = lm(inputs_embeds=emb_g, position_ids=pos_g, past_key_values=pkv, use_cache=True, cache_position=cpos_g)
                    del o, emb_g, pos_g, cpos_g
            torch.cuda.synchronize()

            layers_dict = diag_cfg["layers"]
            n_pg = len(prep["page_spans"])

            # Offline simulations of candidate scoring rules
            sims = {
                "raw_q_old64": agg_layer_stats(layers_dict, "q_old64", range(28), "raw_cov"),
                "raw_q_quest": agg_layer_stats(layers_dict, "q_quest", range(28), "raw_cov"),
                "raw_q_alltxt": agg_layer_stats(layers_dict, "q_alltxt", range(28), "raw_cov"),
                "raw_q_tail32": agg_layer_stats(layers_dict, "q_tail32", range(28), "raw_cov"),
                "raw_q_last1": agg_layer_stats(layers_dict, "q_last1", range(28), "raw_cov"),
                "z_within_quest": agg_layer_stats(layers_dict, "q_quest", range(28), "z_cov"),
                "diff_quest_boiler_cov": agg_layer_stats(layers_dict, "diff_quest_boiler", range(28), "raw_cov"),
                "diff_alltxt_vis_cov": agg_layer_stats(layers_dict, "diff_alltxt_vis", range(28), "raw_cov"),
                "sim_top5_ex16_quest": simulate_page_alloc_from_layers(layers_dict, "q_quest", prep["page_spans"], "_ex16_h", top_m=5, floor_frac=0.02, cap_cov=0.35),
                "sim_top5_ex64_quest": simulate_page_alloc_from_layers(layers_dict, "q_quest", prep["page_spans"], "_ex64_h", top_m=5, floor_frac=0.02, cap_cov=0.35),
                "sim_top5_zex16_quest": simulate_page_alloc_from_layers(layers_dict, "q_quest", prep["page_spans"], "_z_ex16_h", top_m=5, floor_frac=0.02, cap_cov=0.35),
                "sim_top5_zex64_quest": simulate_page_alloc_from_layers(layers_dict, "q_quest", prep["page_spans"], "_z_ex64_h", top_m=5, floor_frac=0.02, cap_cov=0.35),
                "sim_top5_extrim_quest": simulate_page_alloc_from_layers(layers_dict, "q_quest", prep["page_spans"], "_ex_trim_h", top_m=5, floor_frac=0.02, cap_cov=0.35),
                "sim_top5_ex64_xhead": simulate_page_alloc_from_layers(layers_dict, "q_quest", prep["page_spans"], "_ex64_h", top_m=5, floor_frac=0.02, cap_cov=0.35, cross_head=True),
                "sim_top5_zex64_xhead": simulate_page_alloc_from_layers(layers_dict, "q_quest", prep["page_spans"], "_z_ex64_h", top_m=5, floor_frac=0.02, cap_cov=0.35, cross_head=True),
                "sim_top5_diff_boiler": simulate_page_alloc_from_layers(layers_dict, "diff_quest_boiler", prep["page_spans"], "_raw_top64_h", top_m=5, floor_frac=0.02, cap_cov=0.35),
                "sim_top5_diff_xhead": simulate_page_alloc_from_layers(layers_dict, "diff_quest_boiler", prep["page_spans"], "_raw_top64_h", top_m=5, floor_frac=0.02, cap_cov=0.35, cross_head=True),
                "sim_top5_ex64_alltxt": simulate_page_alloc_from_layers(layers_dict, "q_alltxt", prep["page_spans"], "_ex64_h", top_m=5, floor_frac=0.02, cap_cov=0.35),
                "sim_top5_ex64_tail32": simulate_page_alloc_from_layers(layers_dict, "q_tail32", prep["page_spans"], "_ex64_h", top_m=5, floor_frac=0.02, cap_cov=0.35),
                "sim_top5_ex64_last1": simulate_page_alloc_from_layers(layers_dict, "q_last1", prep["page_spans"], "_ex64_h", top_m=5, floor_frac=0.02, cap_cov=0.35),
            }

            rec_summary = {
                "record_idx": rec_idx,
                "doc_id": doc_id,
                "n_pages": n_pg,
                "dpi": dpi,
                "seq_len": seq_len,
                "q_text_start": q_text_start,
                "q_content_start": q_content_start,
                "suffix_tok_len": prep["suffix_tok_len"],
                "old_qb_len": seq_len - old_qb_start,
                "evidence_pages": ev_pages,
                "question": s["question"],
                "layer_bands_q_quest": {
                    "early_0_7_raw_cov": agg_layer_stats(layers_dict, "q_quest", range(0, 8), "raw_cov"),
                    "mid_8_19_raw_cov": agg_layer_stats(layers_dict, "q_quest", range(8, 20), "raw_cov"),
                    "late_20_27_raw_cov": agg_layer_stats(layers_dict, "q_quest", range(20, 28), "raw_cov"),
                    "all_median": agg_layer_stats(layers_dict, "q_quest", range(28), "median"),
                    "all_ex16": agg_layer_stats(layers_dict, "q_quest", range(28), "ex16"),
                    "all_ex64": agg_layer_stats(layers_dict, "q_quest", range(28), "ex64"),
                    "all_z_ex16": agg_layer_stats(layers_dict, "q_quest", range(28), "z_ex16"),
                    "all_z_ex_trim": agg_layer_stats(layers_dict, "q_quest", range(28), "z_ex_trim"),
                },
                "simulations": sims,
            }
            out_records.append(rec_summary)

            print(f"\n  rec={rec_idx} ep={ev_pages} suffix={prep['suffix_tok_len']} old_qb_len={seq_len - old_qb_start}", flush=True)
            for k_sim, vals in sims.items():
                ev_vals = [vals[p - 1] for p in ev_pages]
                ev_min = min(ev_vals)
                ev_mean = sum(ev_vals) / len(ev_vals)
                p1 = vals[0]
                plast = vals[-1]
                print(f"    {k_sim:23s} | ev_min={ev_min*100:5.2f}% ev_mean={ev_mean*100:5.2f}% | P1={p1*100:5.2f}% Plast={plast*100:5.2f}%", flush=True)

            # Free large tensors inside diag_cfg
            for layer in get_lm_layers(model):
                layer.self_attn._diag_cfg = None
            del diag_cfg, layers_dict, prep
            gc.collect()
            torch.cuda.empty_cache()

        del pkv, imgs, image_embeds_cpu, image_grid_thw
        gc.collect()
        torch.cuda.empty_cache()

    out_path = WORK_DIR / "l4_exp07_diag_scores.json"
    out_path.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "records": out_records}, indent=2), encoding="utf-8")
    print(f"\nDIAG DONE in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

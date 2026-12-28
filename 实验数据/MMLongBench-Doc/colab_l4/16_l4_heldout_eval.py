"""Step A (E2 Held-Out Evaluation) on Colab L4 (22.03 GiB):
Follows E1_PREANALYSIS_PROTOCOL.md (frozen 2026-12-28):
- Reuses verified PreallocatedKVCache, ViT-once caching, and exact sparse attention
  forward from `14_l4_budget_curve_full28.py` (zero algorithmic drift).
- Explicitly enforces `visual_mode="fast_z"` (asserted in meta & runtime).
- Uses `e0_14_scorer_suite.py` (`score_prediction_v2` primary, `score_prediction_v1` sensitivity).
- Resolves `/PageLabels` via PyMuPDF ONLY for diagnostic metrics (`ev_min`, `SNR`, `per_page_cov`),
  never passed to selection algorithms (zero gold leakage).
- Incremental JSON save after EVERY PDF with full resume support.

Usage on Colab L4:
  python 16_l4_heldout_eval.py --manifest heldout_manifest_seed20261228.json \
      --keep 0.20 --arms dense,g_pool,uniform,v3 --start-doc 0 --end-doc 14 \
      --out l4_stepA_wave1_k20.json
"""
from __future__ import annotations

import argparse
import ast
import gc
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from e0_14_scorer_suite import score_prediction_v1, score_prediction_v2


def _load_exp14():
    spec = importlib.util.spec_from_file_location("exp14_mod", HERE / "14_l4_budget_curve_full28.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_evidence_pages(raw_ep: list[int], n_pages: int, page_labels: list[str]):
    """Resolve 1-indexed evidence_pages to 1-indexed physical pages for DIAGNOSTICS ONLY.

    Returns (resolved_1idx_sorted, status) where status is one of:
      "empty", "identity", "page_label", "partial_unresolved", "unresolved_oob".
    Never clamps invalid indices silently.
    """
    uniq = sorted(set(int(x) for x in raw_ep))
    if not uniq:
        return [], "empty"
    if all(1 <= p <= n_pages for p in uniq):
        return uniq, "identity"

    # Build printed-label -> 1-indexed physical page map (prefer first exact match)
    label_to_phys = {}
    for idx0, lbl in enumerate(page_labels):
        s = str(lbl or "").strip()
        if s and s not in label_to_phys:
            label_to_phys[s] = idx0 + 1

    resolved = []
    used_label = False
    unresolved = []
    for p in uniq:
        s = str(p)
        if s in label_to_phys:
            resolved.append(label_to_phys[s])
            used_label = True
        elif 1 <= p <= n_pages:
            resolved.append(p)
        else:
            unresolved.append(p)

    resolved = sorted(set(resolved))
    if not resolved:
        return [], "unresolved_oob"
    if unresolved:
        return resolved, "partial_unresolved"
    return resolved, ("page_label" if used_label else "identity")


def build_arm_specs(exp14, arms_arg: str, keep_ratio: float):
    arm_names = [a.strip() for a in arms_arg.split(",") if a.strip()]
    arm_specs = []
    for name in arm_names:
        if name == "dense":
            arm_specs.append(("dense", "dense", None, 1.0))
        elif name == "g_pool":
            arm_specs.append(("g_pool", "g_pool", None, keep_ratio))
        elif name == "uniform":
            arm_specs.append(("uniform", "uniform", None, keep_ratio))
        elif name == "v3":
            cfg = exp14.make_v3_cfg(keep_ratio, visual_mode="fast_z")
            assert cfg["visual_mode"] == "fast_z", "E1 protocol requires visual_mode='fast_z'!"
            arm_specs.append(("pquest_v3", "v3", cfg, keep_ratio))
        else:
            raise ValueError(f"Unsupported arm in E1 protocol: {name}")
    return arm_specs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default=str(HERE / "heldout_manifest_seed20261228.json"))
    parser.add_argument("--keep", type=float, default=0.20)
    parser.add_argument("--arms", type=str, default="dense,g_pool,uniform,v3")
    parser.add_argument("--start-doc", type=int, default=0)
    parser.add_argument("--end-doc", type=int, default=0, help="0 means all remaining docs in manifest")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--max-vis-tokens", type=int, default=36000)
    args = parser.parse_args()

    exp14 = _load_exp14()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    all_docs = manifest["docs"]
    end_doc = args.end_doc if args.end_doc > 0 else len(all_docs)
    target_docs = all_docs[args.start_doc : end_doc]

    arm_specs = build_arm_specs(exp14, args.arms, args.keep)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = exp14.WORK_DIR / out_path

    import fitz
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from transformers.cache_utils import Cache
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        apply_rotary_pos_emb,
        repeat_kv,
    )

    class PreallocatedKVCache(Cache):
        def __init__(self, num_layers: int, num_kv_heads: int, max_len: int, head_dim: int, dtype=torch.bfloat16, device="cuda"):
            try:
                super().__init__(layers=[])
            except TypeError:
                super().__init__()
            self.num_layers = num_layers
            self.max_len = max_len
            self.cur_len = 0
            self.k_cache = [torch.empty((1, num_kv_heads, max_len, head_dim), dtype=dtype, device=device) for _ in range(num_layers)]
            self.v_cache = [torch.empty((1, num_kv_heads, max_len, head_dim), dtype=dtype, device=device) for _ in range(num_layers)]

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

    def render_pdf_pages_and_labels(pdf_path: Path, dpi: int):
        doc = fitz.open(pdf_path)
        mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        imgs = []
        labels = []
        for page in doc:
            pix = page.get_pixmap(matrix=mat, alpha=False)
            imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
            try:
                labels.append(page.get_label() or "")
            except Exception:
                labels.append("")
        doc.close()
        return imgs, labels

    @torch.inference_mode()
    def render_and_encode_pdf(model, processor, pdf_path: Path, vit_batch: int = 2):
        chosen_dpi, imgs, labels, inp = None, None, None, None
        vis_toks = 0
        for dpi in (120, 96, 72):
            imgs, labels = render_pdf_pages_and_labels(pdf_path, dpi)
            msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": "x"}]}]
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = processor(text=[text], images=imgs, return_tensors="pt")
            vis_toks = int((inp["input_ids"] == model.config.image_token_id).sum().item())
            if vis_toks <= args.max_vis_tokens or dpi == 72:
                chosen_dpi = dpi
                break

        if vis_toks > args.max_vis_tokens:
            del inp, imgs
            return chosen_dpi, vis_toks, None, None, None, labels

        pixel_values = inp["pixel_values"]
        image_grid_thw = inp["image_grid_thw"]
        n_imgs = image_grid_thw.shape[0]
        patch_counts = (image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]).tolist()
        vis_list_cpu = []
        p_off = 0
        for b0 in range(0, n_imgs, vit_batch):
            b1 = min(n_imgs, b0 + vit_batch)
            n_p = sum(patch_counts[b0:b1])
            pv_b = pixel_values[p_off : p_off + n_p].to("cuda", dtype=model.dtype)
            thw_b = image_grid_thw[b0:b1].to("cuda")
            p_off += n_p
            v_out = model.model.get_image_features(pv_b, thw_b)
            if hasattr(v_out, "pooler_output") and v_out.pooler_output is not None:
                v_out = v_out.pooler_output
            if isinstance(v_out, (list, tuple)):
                v_out = torch.cat(v_out, dim=0)
            vis_list_cpu.append(v_out.cpu())
            del pv_b, thw_b, v_out
            torch.cuda.empty_cache()
        image_embeds_cpu = torch.cat(vis_list_cpu, dim=0)
        del vis_list_cpu, pixel_values, inp
        return chosen_dpi, vis_toks, imgs, image_embeds_cpu, image_grid_thw, labels

    @torch.inference_mode()
    def prepare_question_inputs(model, processor, imgs, question_text, image_embeds_cpu, image_grid_thw, vs_id, ve_id):
        msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": question_text}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=imgs, return_tensors="pt")
        input_ids_cpu = inputs["input_ids"]
        ids_list = input_ids_cpu[0].tolist()
        seq_len = len(ids_list)
        page_spans = exp14.extract_page_spans(ids_list, vs_id, ve_id)
        q_text_start = page_spans[-1][1] + 1

        prefix_str = (
            "Answer the question concisely based ONLY on the provided document pages. "
            "Give only the direct final answer (exact number, name, or short list). "
            "If the document does not contain enough information, reply 'Not answerable'.\nQuestion:"
        )
        prefix_toks = processor.tokenizer.encode(prefix_str, add_special_tokens=False)
        suffix_len = seq_len - q_text_start
        q_content_start = q_text_start + min(len(prefix_toks), max(1, suffix_len - 5))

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
        rdelta_val = rope_deltas.to("cuda").view(1, 1, 1)
        del pos_ids_gpu, rope_deltas, inputs
        torch.cuda.empty_cache()

        return {
            "inputs_embeds_cpu": inputs_embeds_cpu,
            "pos_ids_cpu": pos_ids_cpu,
            "rdelta_val": rdelta_val,
            "seq_len": seq_len,
            "page_spans": page_spans,
            "q_text_start": q_text_start,
            "q_content_start": q_content_start,
        }

    @torch.inference_mode()
    def run_arm(model, processor, prep, pkv, mode, keep_ratio, v3_cfg=None, ev_pages_resolved=None, llm_chunk=2048, max_new_tokens=64):
        seq_len = prep["seq_len"]
        stats = {
            "kept_pairs": 0, "causal_pairs": 0, "ev_min_pg": [], "ev_mean_pg": [],
            "non_ev_mean_pg": [], "per_page_cov_layers": [],
        }
        for layer in exp14.get_lm_layers(model):
            a = layer.self_attn
            a._exp_mode = mode
            a._exp_keep_ratio = keep_ratio
            a._exp_page_spans = prep["page_spans"]
            a._exp_ev_pages = ev_pages_resolved or []
            a._exp_total_seq_len = seq_len
            a._exp_q_text_start = prep["q_text_start"]
            a._exp_q_content_start = prep["q_content_start"]
            a._exp_v3_cfg = v3_cfg
            a._exp_stats = stats

        pkv.reset()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()

        lm = getattr(model.model, "language_model", model.model)
        embed_tokens = lm.embed_tokens if hasattr(lm, "embed_tokens") else model.get_input_embeddings()
        last_hidden = None
        for s in range(0, seq_len, llm_chunk):
            e = min(seq_len, s + llm_chunk)
            emb_g = prep["inputs_embeds_cpu"][:, s:e, :].to("cuda", non_blocking=True)
            pos_g = prep["pos_ids_cpu"][:, :, s:e].to("cuda", non_blocking=True)
            cpos_g = torch.arange(s, e, device="cuda")
            o = lm(inputs_embeds=emb_g, position_ids=pos_g, past_key_values=pkv, use_cache=True, cache_position=cpos_g)
            if e == seq_len:
                last_hidden = o.last_hidden_state[:, -1:, :].clone()
            del o, emb_g, pos_g, cpos_g

        torch.cuda.synchronize()
        prefill_s = time.time() - t0
        t_dec = time.time()
        cur_tok = model.lm_head(last_hidden)[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_toks = [int(cur_tok.item())]
        eos_ids = {processor.tokenizer.eos_token_id}
        if isinstance(model.generation_config.eos_token_id, list):
            eos_ids.update(model.generation_config.eos_token_id)
        cur_pos = seq_len
        for _ in range(max_new_tokens - 1):
            if gen_toks[-1] in eos_ids:
                break
            o = lm(
                inputs_embeds=embed_tokens(cur_tok),
                position_ids=torch.full((3, 1, 1), cur_pos, device="cuda", dtype=torch.long) + prep["rdelta_val"],
                past_key_values=pkv, use_cache=True,
                cache_position=torch.tensor([cur_pos], device="cuda", dtype=torch.long),
            )
            cur_tok = model.lm_head(o.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_toks.append(int(cur_tok.item()))
            cur_pos += 1
            del o

        torch.cuda.synchronize()
        dec_s = time.time() - t_dec
        peak_gib = torch.cuda.max_memory_allocated() / 1024**3
        pred = processor.tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
        del last_hidden

        sparsity = 0.0 if mode == "dense" else 1.0 - (stats["kept_pairs"] / max(stats["causal_pairs"], 1))
        ev_min = sum(stats["ev_min_pg"]) / len(stats["ev_min_pg"]) if stats["ev_min_pg"] else None
        ev_mean = sum(stats["ev_mean_pg"]) / len(stats["ev_mean_pg"]) if stats["ev_mean_pg"] else None
        non_ev = sum(stats["non_ev_mean_pg"]) / len(stats["non_ev_mean_pg"]) if stats["non_ev_mean_pg"] else None
        snr = (ev_mean / non_ev) if (ev_mean is not None and non_ev and non_ev > 0) else None
        per_page_cov = None
        if stats["per_page_cov_layers"]:
            nl = len(stats["per_page_cov_layers"])
            np_ = len(stats["per_page_cov_layers"][0])
            per_page_cov = [round(sum(row[p] for row in stats["per_page_cov_layers"]) / nl, 4) for p in range(np_)]

        return {
            "pred": pred, "seq_len": seq_len, "keep_ratio": keep_ratio,
            "prefill_sec": round(prefill_s, 2), "decode_sec": round(dec_s, 2),
            "peak_gib": round(peak_gib, 2), "sparsity": round(sparsity, 4),
            "ev_min_pg_cov": round(ev_min, 4) if ev_min is not None else None,
            "ev_mean_pg_cov": round(ev_mean, 4) if ev_mean is not None else None,
            "non_ev_mean_pg_cov": round(non_ev, 4) if non_ev is not None else None,
            "ev_to_nonev_ratio": round(snr, 4) if snr is not None else None,
            "per_page_cov": per_page_cov,
        }

    t_start = time.time()
    print("=" * 84, flush=True)
    print(f"Step A Held-Out Eval (keep={args.keep:.2f}, docs[{args.start_doc}:{end_doc}]/{len(all_docs)})", flush=True)
    print("=" * 84, flush=True)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {gpu_name} ({gpu_gb:.2f} GiB) | Arms: {[a[0] for a in arm_specs]} | out={out_path}", flush=True)

    exp14.PDF_DIR.mkdir(parents=True, exist_ok=True)
    samples_path = exp14.download_file(exp14.SAMPLES_URL, exp14.WORK_DIR / "samples.json")
    samples = json.loads(samples_path.read_text(encoding="utf-8"))

    existing_by_id = {}
    excluded_docs = []
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for r in prev.get("records", []):
                existing_by_id[r["record_idx"]] = r
            excluded_docs = list(prev.get("meta", {}).get("excluded_docs", []))
            print(f"  Resuming from existing {len(existing_by_id)} records in {out_path.name}", flush=True)
        except Exception as e:
            print(f"  [warn] Could not resume {out_path}: {e}", flush=True)

    processor = AutoProcessor.from_pretrained(exp14.QWEN_REPO, revision=exp14.QWEN_REV)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        exp14.QWEN_REPO, revision=exp14.QWEN_REV, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()

    for layer in exp14.get_lm_layers(model):
        a = layer.self_attn
        a._exp_mode = "dense"
        a.forward = types.MethodType(exp14.make_arm_forward(a.forward, PreallocatedKVCache, apply_rotary_pos_emb, repeat_kv), a)

    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    ve_id = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config

    ordered_ids = [rid for d in target_docs for rid in d["question_ids"]]

    for doc_i, entry in enumerate(target_docs, start=args.start_doc + 1):
        doc_id = entry["doc_id"]
        rec_ids = entry["question_ids"]
        need_any = any(
            (rid not in existing_by_id) or any(tag not in existing_by_id[rid].get("arms", {}) for tag, _, _, _ in arm_specs)
            for rid in rec_ids
        )
        if not need_any:
            print(f"\n================ [{doc_i}/{end_doc}] {doc_id} (ALREADY DONE, SKIP) ================", flush=True)
            continue

        print(f"\n================ [{doc_i}/{end_doc}] {doc_id} ({entry['doc_type']}, {entry['n_pages']}p) ================", flush=True)
        try:
            pdf_path = exp14.download_pdf(doc_id)
            t_vit = time.time()
            dpi, vis_toks, imgs, image_embeds_cpu, image_grid_thw, page_labels = render_and_encode_pdf(model, processor, pdf_path, vit_batch=2)
        except Exception as e:
            print(f"  [EXCLUDE] {doc_id}: {e}", flush=True)
            excluded_docs.append({"doc_id": doc_id, "reason": str(e)})
            continue

        if image_embeds_cpu is None:
            print(f"  [EXCLUDE] {doc_id}: vis_toks={vis_toks} > cap={args.max_vis_tokens} even at 72dpi", flush=True)
            excluded_docs.append({"doc_id": doc_id, "reason": f"vis_toks={vis_toks} > {args.max_vis_tokens}"})
            continue

        print(f"  Rendered {len(imgs)}p @{dpi}dpi ({vis_toks} vis tok) | ViT cached {tuple(image_embeds_cpu.shape)} in {time.time()-t_vit:.1f}s", flush=True)
        pkv = PreallocatedKVCache(
            num_layers=cfg.num_hidden_layers, num_kv_heads=cfg.num_key_value_heads,
            max_len=int(image_embeds_cpu.shape[0]) + 1024,
            head_dim=cfg.hidden_size // cfg.num_attention_heads, dtype=torch.bfloat16, device="cuda",
        )

        for rec_idx in rec_ids:
            rec = existing_by_id.get(rec_idx)
            missing_arms = [sp for sp in arm_specs if rec is None or sp[0] not in rec.get("arms", {})]
            if not missing_arms:
                continue

            s = samples[rec_idx]
            ep_raw = s.get("evidence_pages", "[]")
            if isinstance(ep_raw, str):
                try:
                    raw_ep = list(ast.literal_eval(ep_raw))
                except Exception:
                    raw_ep = json.loads(ep_raw)
            else:
                raw_ep = list(ep_raw)
            ev_resolved, ev_status = resolve_evidence_pages(raw_ep, len(imgs), page_labels)
            gold = str(s.get("answer", ""))
            fmt = s.get("answer_format", "Str")
            if fmt is None:
                fmt = "None"
            if gold.strip().lower() == "not answerable":
                kind = "unans"
            elif len(ev_resolved) >= 2:
                kind = "multi"
            elif len(ev_resolved) == 1:
                kind = "single"
            else:
                kind = "empty"

            q_txt = (
                "Answer the question concisely based ONLY on the provided document pages. "
                "Give only the direct final answer (exact number, name, or short list). "
                "If the document does not contain enough information, reply 'Not answerable'.\n"
                f"Question: {s['question']}"
            )
            prep = prepare_question_inputs(model, processor, imgs, q_txt, image_embeds_cpu, image_grid_thw, vs_id, ve_id)
            if rec is None:
                rec = {
                    "record_idx": rec_idx, "doc_id": doc_id, "doc_type": s.get("doc_type", ""),
                    "n_pages": len(imgs), "dpi": dpi, "seq_len": prep["seq_len"],
                    "kind": kind, "evidence_pages_raw": sorted(set(raw_ep)),
                    "evidence_pages": ev_resolved, "ev_resolution_status": ev_status,
                    "answer_format": fmt, "question": s["question"], "gold": gold, "arms": {},
                }
            for tag, mode, v3_cfg, eff_keep in missing_arms:
                res = run_arm(
                    model, processor, prep, pkv, mode=mode, keep_ratio=eff_keep, v3_cfg=v3_cfg,
                    ev_pages_resolved=ev_resolved, llm_chunk=2048, max_new_tokens=64,
                )
                sc_v1 = score_prediction_v1(res["pred"], gold, fmt)
                sc_v2 = score_prediction_v2(res["pred"], gold, fmt)
                res["auto_score_v1"] = round(sc_v1, 4)
                res["auto_score_v2"] = round(sc_v2, 4)
                res["auto_score"] = round(sc_v2, 4)
                rec["arms"][tag] = res
                _evm = res["ev_min_pg_cov"] if res["ev_min_pg_cov"] is not None else float("nan")
                _snr = res["ev_to_nonev_ratio"] if res["ev_to_nonev_ratio"] is not None else float("nan")
                print(
                    f"  rec={rec_idx:4d} ({kind:6s}|{ev_status[:4]}) [{tag:10s}] v2={sc_v2:.2f} (v1={sc_v1:.2f}) "
                    f"| min={_evm*100:5.2f}% | SNR={_snr:.2f}x | sp={res['sparsity']*100:5.2f}% "
                    f"| t={res['prefill_sec']:4.1f}+{res['decode_sec']:.1f}s | pred={res['pred'][:42]!r}",
                    flush=True,
                )
            existing_by_id[rec_idx] = rec
            del prep
            torch.cuda.empty_cache()

        del pkv, image_embeds_cpu, image_grid_thw, imgs
        gc.collect()
        torch.cuda.empty_cache()

        ordered_records = [existing_by_id[rid] for rid in ordered_ids if rid in existing_by_id]
        # Preserve any records from other slices in out_path
        extra_records = [r for rid, r in existing_by_id.items() if rid not in set(ordered_ids)]
        all_saved = extra_records + ordered_records
        out_path.write_text(
            json.dumps({
                "meta": {
                    "protocol": "E1_PREANALYSIS_PROTOCOL.md (2026-12-28)",
                    "manifest": Path(args.manifest).name,
                    "seed": manifest.get("seed"),
                    "gpu": gpu_name, "gpu_gib": round(gpu_gb, 2),
                    "keep_ratio": args.keep,
                    "arms": {a[0]: {"mode": a[1], "cfg": a[2], "keep_ratio": a[3]} for a in arm_specs},
                    "start_doc": args.start_doc, "end_doc": end_doc,
                    "n_records_done": len(all_saved),
                    "excluded_docs": excluded_docs,
                    "elapsed_sec": round(time.time() - t_start, 1),
                },
                "records": all_saved,
            }, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    all_saved = list(existing_by_id.values())
    print("\n" + "=" * 84, flush=True)
    print(f"DONE: {len(all_saved)} records saved (keep={args.keep:.2f}) in {(time.time()-t_start)/60:.1f} min! excluded={len(excluded_docs)}", flush=True)
    for tag, _, _, _ in arm_specs:
        sub = [r for r in all_saved if tag in r["arms"]]
        if not sub:
            continue
        for lbl, filt in [("ANS", lambda r: r["kind"] in ("multi", "single")),
                          ("MULTI", lambda r: r["kind"] == "multi"),
                          ("SINGLE", lambda r: r["kind"] == "single"),
                          ("UNANS", lambda r: r["kind"] == "unans")]:
            rs = [r for r in sub if filt(r)]
            if not rs:
                continue
            s2 = sum(r["arms"][tag]["auto_score_v2"] for r in rs) / len(rs) * 100
            s1 = sum(r["arms"][tag]["auto_score_v1"] for r in rs) / len(rs) * 100
            print(f"  {tag:10s} | {lbl:6s} (n={len(rs):3d}) | v2={s2:5.1f}% (v1={s1:5.1f}%)", flush=True)


if __name__ == "__main__":
    main()

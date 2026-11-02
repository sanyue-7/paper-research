# VecAttention code-to-proposal audit

**Audit date:** 2026-11-02  
**Scope:** Static read of the official public implementation, not an execution test.  
**Pinned parent repository:** `anminliu/VecAttention`, commit `0c0bfcd98c273ca20ae6d662641ca826d3c68c67`.  
**Pinned sparse-attention submodule:** `anminliu/vllm-flash-attention`, commit `4a6393c19c953bab156d763d5091ece18c40817b`.

## Source paths inspected

- [VecAttention.py at pinned commit](https://github.com/anminliu/VecAttention/blob/0c0bfcd98c273ca20ae6d662641ca826d3c68c67/spattn/src/VecAttention.py)
- [Qwen2.5-VL dispatch wrapper at pinned commit](https://github.com/anminliu/VecAttention/blob/0c0bfcd98c273ca20ae6d662641ca826d3c68c67/spattn/src/models/utils.py)
- [Qwen2.5-VL attention patch at pinned commit](https://github.com/anminliu/VecAttention/blob/0c0bfcd98c273ca20ae6d662641ca826d3c68c67/spattn/src/models/load_qwen2p5_vl.py)
- [query/key selection kernel at pinned commit](https://github.com/anminliu/VecAttention/blob/0c0bfcd98c273ca20ae6d662641ca826d3c68c67/spattn/src/kernels/vecattention_kernels.py)
- [Qwen prefill configuration at pinned commit](https://github.com/anminliu/VecAttention/blob/0c0bfcd98c273ca20ae6d662641ca826d3c68c67/spattn/src/models/config_args.py)
- [sparse FlashAttention API at pinned submodule commit](https://github.com/anminliu/vllm-flash-attention/blob/4a6393c19c953bab156d763d5091ece18c40817b/csrc/flash_attn/flash_api_sparse.cpp)
- [sparse FlashAttention kernel at pinned submodule commit](https://github.com/anminliu/vllm-flash-attention/blob/4a6393c19c953bab156d763d5091ece18c40817b/csrc/flash_attn/src/flash_fwd_sparse_kernel.h)

## What the inspected code establishes

1. `VecAttention_prefill` accepts `q_pooling_size` 64 or 128 and averages consecutive query rows into one pooled query vector before selecting key indices. The selected indices are shared by rows within the corresponding pooled query group.
2. The selection routine returns `column_count` and `column_index` for each query group; `column_index` contains selected key-token positions. It does not expose a page-ID map or a question-span boundary parameter.
3. The sparse-attention call also receives `block_count`/`block_offset` for forced block structure. Its key compute block is 64 in the checked wrapper/submodule path. Selected key columns and executed 64-key blocks are therefore different cost measures.
4. In `customize_prefill_attention`, an unsliced `vecattention` call covers the full sequence. With vision boundaries, the wrapper runs VecAttention only through `vision_end` and runs full attention on the post-vision query rows when `vision_end` is set. If the PDF question follows the page-image span, this branch leaves those question rows dense.
5. The Qwen2.5-VL loader patches model attention to call the wrapper during prefill, but the inspected path contains no PDF page-token alignment or question-only q-group construction.

## Consequences for Proposal V2.1

- Use the native candidate representation `(layer, head, query-group, key-token-column)`, with page ownership supplied by a separately verified PDF processor map.
- Define legal mask cost from the induced causal QK pairs. For a q-group `G` and selected key position `j`, its logical cost is `c(G,j) = |{i in G : j <= i}|`, provided the verified kernel applies standard causal alignment. Forced block costs are identical across arms and are reported separately. The implementation must compute the exact count from its actual sequence offsets rather than assume a uniform q-by-k tile area.
- Report selected key columns, the number of 64-key compute blocks touched, block utilization, estimated FLOPs, and measured latency separately. Token-pair matching is a quality-control criterion, not a latency equivalence claim.
- Describe the page-group selector as conditional on a boundary-aware adapter. It may use exact question vectors to score page-owned key columns, but the native mask is shared by the full q-group. Record the number and proportion of question rows sharing a group with non-question rows. Do not claim exact question-row-only sparsification until a custom implementation demonstrates it.
- Do not use the current `vision_end` dispatch unchanged when the question is post-vision and is meant to receive sparse prefill.

## Correctness gate required before any QA experiment

1. Freeze both repository commits above or a later explicitly reviewed commit.
2. Produce exact `input_ids`, image/vision feature spans, question offsets, and page ownership for representative one-page, multi-page, chart, and mixed-evidence samples.
3. Assert which query rows each q-group contains; prove the selected sparse path actually affects the intended question-bearing groups.
4. Verify that every selected column is legal under causal positions, that forced blocks are identical, and that all sparse arms induce the declared token-pair budget within the preregistered tolerance.
5. Compare dense and sparse outputs on a small deterministic synthetic attention case before measuring QA; the static code read does not satisfy this check.
6. If the boundary-aware q-group/path or page-token map fails, remove the page-group method arm and report only the prespecified sparse-versus-dense boundary study, or revise the topic.

## What remains unknown

- No source in this audit demonstrates that a complete PDF page can be mapped correctly to Qwen2.5-VL key-token positions.
- No adapter, mask, sparse kernel, model output, memory peak, speedup, or RTX 4090 run was executed.
- Code structure indicates a plausible adaptation path, not that the proposal method is already implemented or feasible.

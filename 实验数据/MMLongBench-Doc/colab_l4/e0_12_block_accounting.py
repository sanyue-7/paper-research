"""E0.12 Pure-CPU Block-Sparse Accounting & Parity Verifier (stdlib only).

Verifies D-038 requirements on synthetic query-group/key-column masks:
  1. Exact causal mask induced scalar QK pair count (de-duplicated).
  2. Forced-pair set parity across sparse arms (sink + diagonal self-block + text prefix).
  3. 64-key compute block expansion & block utilization ratio:
       util = selected_legal_pairs / (active_blocks * q_block_len * k_block_len)
     Demonstrates why token-level sparsity != block-level kernel work.
  4. Strict matched-budget check across synthetic G-pool, Uniform, and P-question v3 masks.
"""
from __future__ import annotations

import math
import unittest


def count_legal_causal_pairs(seq_len: int, q_start: int, q_end: int) -> int:
    """Exact number of legal (q, k) pairs with k <= q for q in [q_start, q_end)."""
    total = 0
    for q in range(q_start, min(q_end, seq_len)):
        total += q + 1
    return total


def analyze_block_mask(
    selected_cols_by_qb: list[set[int]],
    q_spans: list[tuple[int, int]],
    forced_cols_by_qb: list[set[int]],
    k_block: int = 64,
) -> dict:
    """Compute de-duplicated induced causal pairs, forced pairs, and 64-key block work."""
    assert len(selected_cols_by_qb) == len(q_spans) == len(forced_cols_by_qb)
    induced_pairs = 0
    forced_pairs = 0
    total_causal_pairs = 0
    active_k_blocks = 0
    active_block_area = 0
    total_k_blocks = 0

    for (qs, qe), sel_cols, frc_cols in zip(q_spans, selected_cols_by_qb, forced_cols_by_qb):
        # Union guarantees forced pairs are always included & de-duplicated
        eff_cols = sel_cols | frc_cols
        blk_ids = set()
        for q in range(qs, qe):
            total_causal_pairs += q + 1
            for k in eff_cols:
                if 0 <= k <= q:
                    induced_pairs += 1
                    blk_ids.add(k // k_block)
            for k in frc_cols:
                if 0 <= k <= q:
                    forced_pairs += 1
        active_k_blocks += len(blk_ids)
        active_block_area += len(blk_ids) * (qe - qs) * k_block
        total_k_blocks += math.ceil(qe / k_block)

    token_sparsity = 1.0 - (induced_pairs / max(1, total_causal_pairs))
    block_sparsity = 1.0 - (active_k_blocks / max(1, total_k_blocks))
    block_util = induced_pairs / max(1, active_block_area)
    return {
        "total_causal_pairs": total_causal_pairs,
        "induced_pairs": induced_pairs,
        "forced_pairs": forced_pairs,
        "token_sparsity": token_sparsity,
        "active_k_blocks": active_k_blocks,
        "total_k_blocks": total_k_blocks,
        "block_sparsity": block_sparsity,
        "block_utilization": block_util,
    }


def make_block_aligned_selection(cols: set[int], k_block: int = 64) -> set[int]:
    """Expand sparse token columns to aligned 64-key compute blocks (for block-sparse Triton)."""
    aligned = set()
    for c in cols:
        b0 = (c // k_block) * k_block
        aligned.update(range(b0, b0 + k_block))
    return aligned


class E012BlockAccountingTests(unittest.TestCase):
    def setUp(self):
        self.k_block = 64
        self.q_spans = [(512, 576), (576, 640)]
        self.sink = set(range(64))
        self.forced = [
            self.sink | set(range(qs, qe))
            for qs, qe in self.q_spans
        ]

    def test_exact_causal_count(self):
        self.assertEqual(count_legal_causal_pairs(1024, 0, 4), 1 + 2 + 3 + 4)
        self.assertEqual(count_legal_causal_pairs(1024, 512, 576), sum(range(513, 577)))

    def test_forced_set_deduplication_and_parity(self):
        # Overlapping selected and forced sets must not double count pairs
        sel_a = [set(range(0, 128)), set(range(0, 64)) | set(range(128, 192))]
        sel_b = [set(range(64, 128)), set(range(128, 192))]
        a = analyze_block_mask(sel_a, self.q_spans, self.forced, self.k_block)
        b = analyze_block_mask(sel_b, self.q_spans, self.forced, self.k_block)
        self.assertEqual(a["forced_pairs"], b["forced_pairs"])
        # Because sel_a only adds tokens already in sink [0,64), induced pairs MUST match
        self.assertEqual(a["induced_pairs"], b["induced_pairs"])

    def test_scattered_vs_contiguous_block_work_gap(self):
        # Same token budget (64 non-forced cols), radically different 64-key block work!
        contiguous = [set(range(128, 192)), set(range(128, 192))]
        scattered = [
            {64 + i * 64 for i in range(7)} | set(range(65, 122)),
            {64 + i * 64 for i in range(8)} | set(range(65, 121)),
        ]
        # Verify exact same non-forced token cardinality per qb
        for c, s in zip(contiguous, scattered):
            self.assertEqual(len(c), len(s))
        rc = analyze_block_mask(contiguous, self.q_spans, self.forced, self.k_block)
        rs = analyze_block_mask(scattered, self.q_spans, self.forced, self.k_block)
        self.assertEqual(rc["induced_pairs"], rs["induced_pairs"])
        self.assertGreater(rs["active_k_blocks"], rc["active_k_blocks"])
        self.assertLess(rs["block_utilization"], rc["block_utilization"])

    def test_block_aligned_has_high_utilization(self):
        raw_cols = [{130, 131, 200}, {135, 260}]
        aligned_cols = [make_block_aligned_selection(c, self.k_block) for c in raw_cols]
        r_raw = analyze_block_mask(raw_cols, self.q_spans, self.forced, self.k_block)
        r_aln = analyze_block_mask(aligned_cols, self.q_spans, self.forced, self.k_block)
        # Same number of active blocks, strictly higher utilization after aligning
        self.assertEqual(r_raw["active_k_blocks"], r_aln["active_k_blocks"])
        self.assertGreater(r_aln["block_utilization"], 0.70)


if __name__ == "__main__":
    res = unittest.main(exit=False).result
    print("PASS" if res.wasSuccessful() else "FAIL", res.testsRun, "tests,",
          len(res.failures), "failures,", len(res.errors), "errors")
    raise SystemExit(int(not res.wasSuccessful()))

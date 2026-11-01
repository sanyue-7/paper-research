# Proposal source register

The canonical bibliographic authority is [Paper/Paper文献库板块索引_2026-09-08.md](../../../Paper/Paper文献库板块索引_2026-09-08.md), including its 1 November 2026 targeted additions. This report-specific register records the papers actually cited by the English proposal and the local main-text PDFs.

On 1 November 2026, all 18 cited research-paper main texts were downloaded from official publisher, proceedings, conference, or arXiv sources. All 18 passed PDF-header, page-count, first-page title-marker, and SHA-256 checks. The user requested only main papers; Supporting Information was not downloaded. The canonical Paper/ library was not modified. The one additional bibliography entry is a pinned dataset repository commit, not a paper.

| # | Citation key | Local main-text PDF | Official source | Pages | Bytes |
|---:|---|---|---|---:|---:|
| 1 | minference | [Jiang_2024_MInference.pdf](papers/PDFs/Jiang_2024_MInference.pdf) | NeurIPS official proceedings | 35 | 4691541 |
| 2 | flexprefill | [Lai_2025_FlexPrefill.pdf](papers/PDFs/Lai_2025_FlexPrefill.pdf) | ICLR official proceedings | 27 | 5295065 |
| 3 | quest | [Tang_2024_Quest.pdf](papers/PDFs/Tang_2024_Quest.pdf) | PMLR official proceedings repository | 11 | 2128506 |
| 4 | sparsefrontier | [Nawrot_2026_Sparse_Frontier.pdf](papers/PDFs/Nawrot_2026_Sparse_Frontier.pdf) | ACL Anthology | 35 | 993938 |
| 5 | vecattention | [Liu_2026_VecAttention.pdf](papers/PDFs/Liu_2026_VecAttention.pdf) | CVF Open Access | 12 | 4746349 |
| 6 | blindsight | [Srikrishnan_2026_BlindSight_arXiv2507.09071v3.pdf](papers/PDFs/Srikrishnan_2026_BlindSight_arXiv2507.09071v3.pdf) | arXiv official preprint | 34 | 20571209 |
| 7 | mminference | [Li_2025_MMInference.pdf](papers/PDFs/Li_2025_MMInference.pdf) | PMLR official proceedings repository | 23 | 5371548 |
| 8 | mmshiftkv | [Shu_2026_MM-ShiftKV.pdf](papers/PDFs/Shu_2026_MM-ShiftKV.pdf) | ACL Anthology | 19 | 31456193 |
| 9 | arctic | [Borchmann_2025_Arctic-TILT.pdf](papers/PDFs/Borchmann_2025_Arctic-TILT.pdf) | ACL Anthology | 20 | 2440373 |
| 10 | crisp | [Nguyen_2026_CRISP_arXiv2609.01925v1.pdf](papers/PDFs/Nguyen_2026_CRISP_arXiv2609.01925v1.pdf) | arXiv official preprint | 16 | 575305 |
| 11 | ssa | [Joshi_2026_SSA_arXiv2610.28441v1.pdf](papers/PDFs/Joshi_2026_SSA_arXiv2610.28441v1.pdf) | arXiv official preprint | 26 | 2219456 |
| 12 | anchorkv | [Wang_2026_AnchorKV.pdf](papers/PDFs/Wang_2026_AnchorKV.pdf) | ACL Anthology | 15 | 7373263 |
| 13 | structuredattention | [Liu_2025_Structured_Attention_arXiv2506.21600v1.pdf](papers/PDFs/Liu_2025_Structured_Attention_arXiv2506.21600v1.pdf) | arXiv official preprint | 10 | 1469225 |
| 14 | multipagevqa | [Kang_2024_Multi-page_Document_VQA_arXiv2404.19024.pdf](papers/PDFs/Kang_2024_Multi-page_Document_VQA_arXiv2404.19024.pdf) | arXiv official author preprint; Springer DOI record also present | 14 | 1221763 |
| 15 | pdfwukong | [Xie_2026_PDF-WuKong_arXiv2410.05970v3.pdf](papers/PDFs/Xie_2026_PDF-WuKong_arXiv2410.05970v3.pdf) | arXiv official preprint | 26 | 5987321 |
| 16 | svrag | [Chen_2025_SV-RAG.pdf](papers/PDFs/Chen_2025_SV-RAG.pdf) | ICLR official proceedings | 16 | 3440019 |
| 17 | mmlongbench | [Ma_2024_MMLongBench-Doc.pdf](papers/PDFs/Ma_2024_MMLongBench-Doc.pdf) | NeurIPS official proceedings | 48 | 20958055 |
| 18 | qwen25vl | [Bai_2025_Qwen2.5-VL_arXiv2502.13923.pdf](papers/PDFs/Bai_2025_Qwen2.5-VL_arXiv2502.13923.pdf) | arXiv official preprint | 23 | 2219929 |

## Bibliographic notes

- FlexPrefill first author is Xunhao Lai; the BibTeX entry has been corrected.
- Sparse Frontier has a publisher-metadata/PDF discrepancy in the second author. The reference uses the title and first author only.
- AnchorKV official PDF title page says Attention-Based Importance Scoring; current Anthology metadata says Semantic Importance Scoring. The reference follows the PDF title page.
- CRISP and SSA are cited as arXiv versions. CRISP official arXiv record lists Huu Huy Nguyen first, while its PDF title page reverses the given-name order; the reference follows arXiv metadata and preserves the discrepancy for review. The arXiv record says CRISP was accepted to EMNLP 2026 Main; no separate Anthology record was located as of 1 November 2026.
- CRISP and SSA arXiv primary categories in the BibTeX follow their official records: cs.LG and cs.AI, respectively.
- SV-RAG official ICLR record does not supply page numbers, so none are asserted.
- PDF-WuKong is cited as arXiv:2410.05970v3; final journal volume, issue, and pages were not confirmed.
- MMLongBench-Doc metadata and official NeurIPS URL are corrected; dataset counts are tied to the separately pinned repository snapshot.

The JSON manifest records source URLs, hashes, download date, SI status, and integrity checks. Related project records: [D-033 to D-036 in DECISIONS.md](../../../DECISIONS.md), [the quantified ruling](../../方法调研/稀疏注意力多模态候选_量化评分与方案裁决_2026-11-01.md), and [the targeted audit](../../方法调研/PDF跨页稀疏预填_定向增量审计_2026-11-01.md).

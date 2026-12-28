# Exp 10 | Paired accuracy and page coverage

All calculations use the supplied local predictions. Scores are percentages of mean credit, including fractional list recall. Keep is the nominal retained budget, not measured sparsity.

## Integrity and scorer audit

Rescored 406 predictions. Checked 364 stored scores. Full precision differences above 1e-9: 14. After rounding v1 to four decimals: 0. The supplied differences are fractional list scores on record 485. Statistics use unrounded scores. Exp 5 has no stored score or format. Its formats come from samples.json after matching ID, PDF, question and gold.

Exp 6 vs 10b Dense, mismatching records by field: {"pred": [], "auto_score": [], "v1": [], "v2": []}

At 10% use Exp 8 pquest_v3 against Exp 6 g_pool_a0.0, uniform_a1.0 and dense. At 20% and 30% use Exp 10 with Exp 10b Dense. Pair by record ID after metadata checks. The two Dense runs are repeated observations of the same questions.

### All 4 v1 to v2 changes (keep as a fraction)

~~~json
[
  {
    "file": "l4_exp06_multidoc_accuracy.json",
    "rec": 730,
    "arm": "dense",
    "keep": 1.0,
    "gold": "['yellow', 'black and white']",
    "fmt": "List",
    "pred": "The Lufthansa logo within the first 90 minutes is not specified, but afterward until 120 minutes, it is black and white.",
    "v1": 0.0,
    "v2": 0.5
  },
  {
    "file": "l4_exp10_full28_k20.json",
    "rec": 381,
    "arm": "uniform",
    "keep": 0.2,
    "gold": "6",
    "fmt": "Int",
    "pred": "The document does not provide a specific number of quizzes for the entire course. However, it mentions several quizzes throughout the course, such as Quiz #1, Quiz #2, Quiz #3, Quiz #4, Quiz #5, and Quiz #6. Therefore, the answer is not a single number but rather multiple",
    "v1": 0.0,
    "v2": 1.0
  },
  {
    "file": "l4_exp10_full28_k30.json",
    "rec": 381,
    "arm": "uniform",
    "keep": 0.3,
    "gold": "6",
    "fmt": "Int",
    "pred": "The document does not provide a specific number of quizzes for the entire course. However, it mentions several quizzes throughout the course, such as Quiz #1, Quiz #2, Quiz #3, Quiz #4, Quiz #5, and Quiz #6. Therefore, the answer is not a single number but rather multiple",
    "v1": 0.0,
    "v2": 1.0
  },
  {
    "file": "l4_exp10b_full28_dense_t5241.json",
    "rec": 730,
    "arm": "dense",
    "keep": 1.0,
    "gold": "['yellow', 'black and white']",
    "fmt": "List",
    "pred": "The Lufthansa logo within the first 90 minutes is not specified, but afterward until 120 minutes, it is black and white.",
    "v1": 0.0,
    "v2": 0.5
  }
]
~~~

- 730 (both Dense runs): the first color is missing. The second is explicitly black and white. One of two list items earns 0.5.
- 381 (Uniform at 20% and 30%): the response lists Quiz #1 through Quiz #6 and trails off. The inherited integer rule accepts any matching number. A quiz label does not establish the course total. The awarded 1.0 may overstate correctness.
- 488 at 20% supplies no percentage. 828 explicitly refuses at both budgets. Both remain zero. Unanswerable gold retains the original keyword rule. Clause detection is heuristic.

## Stored score differences

| File | ID | Arm | Stored | v1 |
|---|---|---|---|---|
| l4_exp06_multidoc_accuracy.json | 485 | dense | 0.8333 | 0.8333333333333334 |
| l4_exp06_multidoc_accuracy.json | 485 | g_pool_a0.0 | 0.1667 | 0.16666666666666666 |
| l4_exp06_multidoc_accuracy.json | 485 | pquest_a0.5 | 0.1667 | 0.16666666666666666 |
| l4_exp06_multidoc_accuracy.json | 485 | uniform_a1.0 | 0.1667 | 0.16666666666666666 |
| l4_exp08_pquest_v3_full28.json | 485 | pquest_v3 | 0.1667 | 0.16666666666666666 |
| l4_exp09_stage1_diag.json | 485 | v3_plocal_k10 | 0.1667 | 0.16666666666666666 |
| l4_exp09_stage1_diag.json | 485 | g_pool_k20 | 0.1667 | 0.16666666666666666 |
| l4_exp09_stage1_diag.json | 485 | v3_k20 | 0.3333 | 0.3333333333333333 |
| l4_exp09_stage1_diag.json | 485 | v3_plocal_k20 | 0.1667 | 0.16666666666666666 |
| l4_exp10_full28_k20.json | 485 | g_pool | 0.1667 | 0.16666666666666666 |
| l4_exp10_full28_k20.json | 485 | pquest_v3 | 0.3333 | 0.3333333333333333 |
| l4_exp10_full28_k30.json | 485 | g_pool | 0.1667 | 0.16666666666666666 |
| l4_exp10_full28_k30.json | 485 | pquest_v3 | 0.8333 | 0.8333333333333334 |
| l4_exp10b_full28_dense_t5241.json | 485 | dense | 0.8333 | 0.8333333333333334 |

## Cohort accuracy (%)

| Group | n | Keep % | Score | G-pool | Uniform | P-question v3 | Dense |
|---|---|---|---|---|---|---|---|
| ALL | 28 | 10 | v1 | 32.74 | 23.81 | 34.52 | 40.48 |
| MULTI | 14 | 10 | v1 | 15.48 | 11.90 | 19.05 | 30.95 |
| SINGLE | 14 | 10 | v1 | 50.00 | 35.71 | 50.00 | 50.00 |
| ALL | 28 | 10 | v2 | 32.74 | 23.81 | 34.52 | 42.26 |
| MULTI | 14 | 10 | v2 | 15.48 | 11.90 | 19.05 | 34.52 |
| SINGLE | 14 | 10 | v2 | 50.00 | 35.71 | 50.00 | 50.00 |
| ALL | 28 | 20 | v1 | 30.95 | 19.64 | 40.48 | 40.48 |
| MULTI | 14 | 20 | v1 | 19.05 | 25.00 | 30.95 | 30.95 |
| SINGLE | 14 | 20 | v1 | 42.86 | 14.29 | 50.00 | 50.00 |
| ALL | 28 | 20 | v2 | 30.95 | 23.21 | 40.48 | 42.26 |
| MULTI | 14 | 20 | v2 | 19.05 | 32.14 | 30.95 | 34.52 |
| SINGLE | 14 | 20 | v2 | 42.86 | 14.29 | 50.00 | 50.00 |
| ALL | 28 | 30 | v1 | 32.74 | 41.07 | 45.83 | 40.48 |
| MULTI | 14 | 30 | v1 | 22.62 | 32.14 | 41.67 | 30.95 |
| SINGLE | 14 | 30 | v1 | 42.86 | 50.00 | 50.00 | 50.00 |
| ALL | 28 | 30 | v2 | 32.74 | 44.64 | 45.83 | 42.26 |
| MULTI | 14 | 30 | v2 | 22.62 | 39.29 | 41.67 | 34.52 |
| SINGLE | 14 | 30 | v2 | 42.86 | 50.00 | 50.00 | 50.00 |

## Per-domain accuracy (%)

| Group | n | Keep % | Score | G-pool | Uniform | P-question v3 | Dense |
|---|---|---|---|---|---|---|---|
| Academic paper | 4 | 10 | v1 | 25.00 | 0.00 | 25.00 | 25.00 |
| Administration/Industry file | 4 | 10 | v1 | 25.00 | 25.00 | 50.00 | 0.00 |
| Brochure | 4 | 10 | v1 | 29.17 | 29.17 | 29.17 | 45.83 |
| Financial report | 4 | 10 | v1 | 50.00 | 50.00 | 50.00 | 50.00 |
| Guidebook | 4 | 10 | v1 | 0.00 | 0.00 | 0.00 | 75.00 |
| Research report / Introduction | 4 | 10 | v1 | 50.00 | 0.00 | 62.50 | 50.00 |
| Tutorial/Workshop | 4 | 10 | v1 | 50.00 | 62.50 | 25.00 | 37.50 |
| Academic paper | 4 | 10 | v2 | 25.00 | 0.00 | 25.00 | 25.00 |
| Administration/Industry file | 4 | 10 | v2 | 25.00 | 25.00 | 50.00 | 0.00 |
| Brochure | 4 | 10 | v2 | 29.17 | 29.17 | 29.17 | 45.83 |
| Financial report | 4 | 10 | v2 | 50.00 | 50.00 | 50.00 | 50.00 |
| Guidebook | 4 | 10 | v2 | 0.00 | 0.00 | 0.00 | 75.00 |
| Research report / Introduction | 4 | 10 | v2 | 50.00 | 0.00 | 62.50 | 62.50 |
| Tutorial/Workshop | 4 | 10 | v2 | 50.00 | 62.50 | 25.00 | 37.50 |
| Academic paper | 4 | 20 | v1 | 25.00 | 0.00 | 50.00 | 25.00 |
| Administration/Industry file | 4 | 20 | v1 | 0.00 | 0.00 | 0.00 | 0.00 |
| Brochure | 4 | 20 | v1 | 29.17 | 25.00 | 33.33 | 45.83 |
| Financial report | 4 | 20 | v1 | 50.00 | 0.00 | 50.00 | 50.00 |
| Guidebook | 4 | 20 | v1 | 25.00 | 75.00 | 50.00 | 75.00 |
| Research report / Introduction | 4 | 20 | v1 | 62.50 | 12.50 | 62.50 | 50.00 |
| Tutorial/Workshop | 4 | 20 | v1 | 25.00 | 25.00 | 37.50 | 37.50 |
| Academic paper | 4 | 20 | v2 | 25.00 | 0.00 | 50.00 | 25.00 |
| Administration/Industry file | 4 | 20 | v2 | 0.00 | 25.00 | 0.00 | 0.00 |
| Brochure | 4 | 20 | v2 | 29.17 | 25.00 | 33.33 | 45.83 |
| Financial report | 4 | 20 | v2 | 50.00 | 0.00 | 50.00 | 50.00 |
| Guidebook | 4 | 20 | v2 | 25.00 | 75.00 | 50.00 | 75.00 |
| Research report / Introduction | 4 | 20 | v2 | 62.50 | 12.50 | 62.50 | 62.50 |
| Tutorial/Workshop | 4 | 20 | v2 | 25.00 | 25.00 | 37.50 | 37.50 |
| Academic paper | 4 | 30 | v1 | 25.00 | 25.00 | 50.00 | 25.00 |
| Administration/Industry file | 4 | 30 | v1 | 0.00 | 50.00 | 0.00 | 0.00 |
| Brochure | 4 | 30 | v1 | 29.17 | 25.00 | 45.83 | 45.83 |
| Financial report | 4 | 30 | v1 | 50.00 | 25.00 | 50.00 | 50.00 |
| Guidebook | 4 | 30 | v1 | 25.00 | 75.00 | 75.00 | 75.00 |
| Research report / Introduction | 4 | 30 | v1 | 62.50 | 62.50 | 62.50 | 50.00 |
| Tutorial/Workshop | 4 | 30 | v1 | 37.50 | 25.00 | 37.50 | 37.50 |
| Academic paper | 4 | 30 | v2 | 25.00 | 25.00 | 50.00 | 25.00 |
| Administration/Industry file | 4 | 30 | v2 | 0.00 | 75.00 | 0.00 | 0.00 |
| Brochure | 4 | 30 | v2 | 29.17 | 25.00 | 45.83 | 45.83 |
| Financial report | 4 | 30 | v2 | 50.00 | 25.00 | 50.00 | 50.00 |
| Guidebook | 4 | 30 | v2 | 25.00 | 75.00 | 75.00 | 75.00 |
| Research report / Introduction | 4 | 30 | v2 | 62.50 | 62.50 | 62.50 | 62.50 |
| Tutorial/Workshop | 4 | 30 | v2 | 37.50 | 25.00 | 37.50 | 37.50 |

## Paired inference

Differences are P-question v3 minus comparator in percentage points. W/T/L counts and IDs refer to questions. Both two-sided tests omit zero differences. Sign p is exact binomial. Wilcoxon p uses average ranks, tie-adjusted variance, normal approximation without continuity correction, and p=1 for all ties. Differences are rounded to 12 decimals for ranking. The 95% percentile CI resamples paired questions including ties 10,000 times with seed 20261228 reset per comparison and linear quantile interpolation.

Power is limited with 28 questions from seven PDFs and many ties. Questions in one PDF can be correlated. Intervals ignore clustering and p-values are unadjusted across comparisons. Small nonzero counts make the normal approximation fragile. A non-significant result cannot establish equivalence. PyTorch mask simulation still incurs dense operations and mask construction. These results cannot establish sparse-kernel latency savings.

## Paired results v1

| Group | Keep % | vs | W/T/L | Diff (pp) | 95% CI | Sign p | W min | Wilcoxon p (approx.) |
|---|---|---|---|---|---|---|---|---|
| ALL | 10 | g_pool | 2/25/1 | 1.79 | [-8.93, 12.50] | 1.00000 | 2.5 | 0.78549 |
| ALL | 10 | uniform | 5/21/2 | 10.71 | [-5.36, 26.79] | 0.45312 | 6.5 | 0.18746 |
| ALL | 10 | dense | 3/20/5 | -5.95 | [-23.21, 10.71] | 0.72656 | 13.5 | 0.51763 |
| MULTI | 10 | g_pool | 1/13/0 | 3.57 | [0.00, 10.71] | 1.00000 | 0 | 0.31731 |
| MULTI | 10 | uniform | 2/11/1 | 7.14 | [-7.14, 25.00] | 1.00000 | 1.5 | 0.41422 |
| MULTI | 10 | dense | 2/8/4 | -11.90 | [-39.29, 14.29] | 0.68750 | 6.5 | 0.39511 |
| SINGLE | 10 | g_pool | 1/12/1 | 0.00 | [-21.43, 21.43] | 1.00000 | 1.5 | 1.00000 |
| SINGLE | 10 | uniform | 3/10/1 | 14.29 | [-14.29, 42.86] | 0.62500 | 2.5 | 0.31731 |
| SINGLE | 10 | dense | 1/12/1 | 0.00 | [-21.43, 21.43] | 1.00000 | 1.5 | 1.00000 |
| ALL | 20 | g_pool | 4/24/0 | 9.52 | [0.60, 20.24] | 0.12500 | 0 | 0.06560 |
| ALL | 20 | uniform | 8/19/1 | 20.83 | [3.57, 38.69] | 0.03906 | 6.0 | 0.03954 |
| ALL | 20 | dense | 2/24/2 | 0.00 | [-10.71, 10.71] | 1.00000 | 5.0 | 1.00000 |
| MULTI | 20 | g_pool | 3/11/0 | 11.90 | [0.00, 28.57] | 0.25000 | 0 | 0.10881 |
| MULTI | 20 | uniform | 3/10/1 | 5.95 | [-14.29, 27.38] | 0.62500 | 3.5 | 0.58071 |
| MULTI | 20 | dense | 2/10/2 | 0.00 | [-21.43, 21.43] | 1.00000 | 5.0 | 1.00000 |
| SINGLE | 20 | g_pool | 1/13/0 | 7.14 | [0.00, 21.43] | 1.00000 | 0 | 0.31731 |
| SINGLE | 20 | uniform | 5/9/0 | 35.71 | [14.29, 64.29] | 0.06250 | 0 | 0.02535 |
| SINGLE | 20 | dense | 0/14/0 | 0.00 | [0.00, 0.00] | 1.00000 | 0 | 1.00000 |
| ALL | 30 | g_pool | 4/24/0 | 13.10 | [2.38, 26.19] | 0.12500 | 0 | 0.05878 |
| ALL | 30 | uniform | 4/22/2 | 4.76 | [-10.71, 20.24] | 0.68750 | 9.0 | 0.74632 |
| ALL | 30 | dense | 2/26/0 | 5.36 | [0.00, 14.29] | 0.50000 | 0 | 0.17971 |
| MULTI | 30 | g_pool | 3/11/0 | 19.05 | [0.00, 40.48] | 0.25000 | 0 | 0.10247 |
| MULTI | 30 | uniform | 3/10/1 | 9.52 | [-14.29, 32.14] | 0.62500 | 3.5 | 0.58071 |
| MULTI | 30 | dense | 2/12/0 | 10.71 | [0.00, 28.57] | 0.50000 | 0 | 0.17971 |
| SINGLE | 30 | g_pool | 1/13/0 | 7.14 | [0.00, 21.43] | 1.00000 | 0 | 0.31731 |
| SINGLE | 30 | uniform | 1/12/1 | 0.00 | [-21.43, 21.43] | 1.00000 | 1.5 | 1.00000 |
| SINGLE | 30 | dense | 0/14/0 | 0.00 | [0.00, 0.00] | 1.00000 | 0 | 1.00000 |

## Record IDs v1

| Group | Keep % | vs | Wins | Ties | Losses |
|---|---|---|---|---|---|
| ALL | 10 | g_pool | 730, 826 | 381, 382, 453, 454, 457, 459, 480, 482, 485, 487, 488, 490, 494, 495, 507, 509, 515, 516, 726, 728, 731, 823, 824, 828, 929 | 825 |
| ALL | 10 | uniform | 381, 454, 726, 728, 730 | 382, 453, 457, 459, 480, 482, 485, 487, 488, 490, 494, 495, 507, 509, 515, 516, 731, 824, 826, 828, 929 | 823, 825 |
| ALL | 10 | dense | 381, 730, 826 | 382, 453, 454, 457, 459, 480, 482, 487, 488, 490, 494, 495, 509, 726, 728, 731, 824, 825, 828, 929 | 485, 507, 515, 516, 823 |
| MULTI | 10 | g_pool | 730 | 381, 382, 457, 459, 485, 487, 494, 495, 515, 516, 731, 823, 824 | - |
| MULTI | 10 | uniform | 381, 730 | 382, 457, 459, 485, 487, 494, 495, 515, 516, 731, 824 | 823 |
| MULTI | 10 | dense | 381, 730 | 382, 457, 459, 487, 494, 495, 731, 824 | 485, 515, 516, 823 |
| SINGLE | 10 | g_pool | 826 | 453, 454, 480, 482, 488, 490, 507, 509, 726, 728, 828, 929 | 825 |
| SINGLE | 10 | uniform | 454, 726, 728 | 453, 480, 482, 488, 490, 507, 509, 826, 828, 929 | 825 |
| SINGLE | 10 | dense | 826 | 453, 454, 480, 482, 488, 490, 509, 726, 728, 825, 828, 929 | 507 |
| ALL | 20 | g_pool | 457, 485, 507, 823 | 381, 382, 453, 454, 459, 480, 482, 487, 488, 490, 494, 495, 509, 515, 516, 726, 728, 730, 731, 824, 825, 826, 828, 929 | - |
| ALL | 20 | uniform | 454, 457, 485, 488, 490, 726, 728, 823 | 381, 382, 453, 459, 480, 482, 487, 494, 495, 507, 509, 515, 730, 731, 824, 825, 826, 828, 929 | 516 |
| ALL | 20 | dense | 457, 730 | 381, 382, 453, 454, 459, 480, 482, 487, 488, 490, 494, 495, 507, 509, 515, 726, 728, 731, 823, 824, 825, 826, 828, 929 | 485, 516 |
| MULTI | 20 | g_pool | 457, 485, 823 | 381, 382, 459, 487, 494, 495, 515, 516, 730, 731, 824 | - |
| MULTI | 20 | uniform | 457, 485, 823 | 381, 382, 459, 487, 494, 495, 515, 730, 731, 824 | 516 |
| MULTI | 20 | dense | 457, 730 | 381, 382, 459, 487, 494, 495, 515, 731, 823, 824 | 485, 516 |
| SINGLE | 20 | g_pool | 507 | 453, 454, 480, 482, 488, 490, 509, 726, 728, 825, 826, 828, 929 | - |
| SINGLE | 20 | uniform | 454, 488, 490, 726, 728 | 453, 480, 482, 507, 509, 825, 826, 828, 929 | - |
| SINGLE | 20 | dense | - | 453, 454, 480, 482, 488, 490, 507, 509, 726, 728, 825, 826, 828, 929 | - |
| ALL | 30 | g_pool | 457, 485, 507, 516 | 381, 382, 453, 454, 459, 480, 482, 487, 488, 490, 494, 495, 509, 515, 726, 728, 730, 731, 823, 824, 825, 826, 828, 929 | - |
| ALL | 30 | uniform | 457, 485, 490, 823 | 381, 453, 454, 459, 480, 482, 487, 488, 494, 495, 507, 509, 515, 516, 726, 728, 730, 731, 824, 825, 828, 929 | 382, 826 |
| ALL | 30 | dense | 457, 730 | 381, 382, 453, 454, 459, 480, 482, 485, 487, 488, 490, 494, 495, 507, 509, 515, 516, 726, 728, 731, 823, 824, 825, 826, 828, 929 | - |
| MULTI | 30 | g_pool | 457, 485, 516 | 381, 382, 459, 487, 494, 495, 515, 730, 731, 823, 824 | - |
| MULTI | 30 | uniform | 457, 485, 823 | 381, 459, 487, 494, 495, 515, 516, 730, 731, 824 | 382 |
| MULTI | 30 | dense | 457, 730 | 381, 382, 459, 485, 487, 494, 495, 515, 516, 731, 823, 824 | - |
| SINGLE | 30 | g_pool | 507 | 453, 454, 480, 482, 488, 490, 509, 726, 728, 825, 826, 828, 929 | - |
| SINGLE | 30 | uniform | 490 | 453, 454, 480, 482, 488, 507, 509, 726, 728, 825, 828, 929 | 826 |
| SINGLE | 30 | dense | - | 453, 454, 480, 482, 488, 490, 507, 509, 726, 728, 825, 826, 828, 929 | - |

## Paired results v2

| Group | Keep % | vs | W/T/L | Diff (pp) | 95% CI | Sign p | W min | Wilcoxon p (approx.) |
|---|---|---|---|---|---|---|---|---|
| ALL | 10 | g_pool | 2/25/1 | 1.79 | [-8.93, 12.50] | 1.00000 | 2.5 | 0.78549 |
| ALL | 10 | uniform | 5/21/2 | 10.71 | [-5.36, 26.79] | 0.45312 | 6.5 | 0.18746 |
| ALL | 10 | dense | 2/21/5 | -7.74 | [-25.00, 8.33] | 0.45312 | 10.0 | 0.48290 |
| MULTI | 10 | g_pool | 1/13/0 | 3.57 | [0.00, 10.71] | 1.00000 | 0 | 0.31731 |
| MULTI | 10 | uniform | 2/11/1 | 7.14 | [-7.14, 25.00] | 1.00000 | 1.5 | 0.41422 |
| MULTI | 10 | dense | 1/9/4 | -15.48 | [-40.48, 10.71] | 0.37500 | 4.0 | 0.33629 |
| SINGLE | 10 | g_pool | 1/12/1 | 0.00 | [-21.43, 21.43] | 1.00000 | 1.5 | 1.00000 |
| SINGLE | 10 | uniform | 3/10/1 | 14.29 | [-14.29, 42.86] | 0.62500 | 2.5 | 0.31731 |
| SINGLE | 10 | dense | 1/12/1 | 0.00 | [-21.43, 21.43] | 1.00000 | 1.5 | 1.00000 |
| ALL | 20 | g_pool | 4/24/0 | 9.52 | [0.60, 20.24] | 0.12500 | 0 | 0.06560 |
| ALL | 20 | uniform | 8/18/2 | 17.26 | [-1.79, 36.31] | 0.10938 | 13.0 | 0.11738 |
| ALL | 20 | dense | 1/25/2 | -1.79 | [-12.50, 8.93] | 1.00000 | 2.5 | 0.78549 |
| MULTI | 20 | g_pool | 3/11/0 | 11.90 | [0.00, 28.57] | 0.25000 | 0 | 0.10881 |
| MULTI | 20 | uniform | 3/9/2 | -1.19 | [-27.38, 23.81] | 1.00000 | 7.0 | 0.89075 |
| MULTI | 20 | dense | 1/11/2 | -3.57 | [-25.00, 17.86] | 1.00000 | 2.5 | 0.78549 |
| SINGLE | 20 | g_pool | 1/13/0 | 7.14 | [0.00, 21.43] | 1.00000 | 0 | 0.31731 |
| SINGLE | 20 | uniform | 5/9/0 | 35.71 | [14.29, 64.29] | 0.06250 | 0 | 0.02535 |
| SINGLE | 20 | dense | 0/14/0 | 0.00 | [0.00, 0.00] | 1.00000 | 0 | 1.00000 |
| ALL | 30 | g_pool | 4/24/0 | 13.10 | [2.38, 26.19] | 0.12500 | 0 | 0.05878 |
| ALL | 30 | uniform | 4/21/3 | 1.19 | [-15.48, 17.86] | 1.00000 | 13.0 | 0.86076 |
| ALL | 30 | dense | 1/27/0 | 3.57 | [0.00, 10.71] | 1.00000 | 0 | 0.31731 |
| MULTI | 30 | g_pool | 3/11/0 | 19.05 | [0.00, 40.48] | 0.25000 | 0 | 0.10247 |
| MULTI | 30 | uniform | 3/9/2 | 2.38 | [-25.00, 29.76] | 1.00000 | 7.0 | 0.89075 |
| MULTI | 30 | dense | 1/13/0 | 7.14 | [0.00, 21.43] | 1.00000 | 0 | 0.31731 |
| SINGLE | 30 | g_pool | 1/13/0 | 7.14 | [0.00, 21.43] | 1.00000 | 0 | 0.31731 |
| SINGLE | 30 | uniform | 1/12/1 | 0.00 | [-21.43, 21.43] | 1.00000 | 1.5 | 1.00000 |
| SINGLE | 30 | dense | 0/14/0 | 0.00 | [0.00, 0.00] | 1.00000 | 0 | 1.00000 |

## Record IDs v2

| Group | Keep % | vs | Wins | Ties | Losses |
|---|---|---|---|---|---|
| ALL | 10 | g_pool | 730, 826 | 381, 382, 453, 454, 457, 459, 480, 482, 485, 487, 488, 490, 494, 495, 507, 509, 515, 516, 726, 728, 731, 823, 824, 828, 929 | 825 |
| ALL | 10 | uniform | 381, 454, 726, 728, 730 | 382, 453, 457, 459, 480, 482, 485, 487, 488, 490, 494, 495, 507, 509, 515, 516, 731, 824, 826, 828, 929 | 823, 825 |
| ALL | 10 | dense | 381, 826 | 382, 453, 454, 457, 459, 480, 482, 487, 488, 490, 494, 495, 509, 726, 728, 730, 731, 824, 825, 828, 929 | 485, 507, 515, 516, 823 |
| MULTI | 10 | g_pool | 730 | 381, 382, 457, 459, 485, 487, 494, 495, 515, 516, 731, 823, 824 | - |
| MULTI | 10 | uniform | 381, 730 | 382, 457, 459, 485, 487, 494, 495, 515, 516, 731, 824 | 823 |
| MULTI | 10 | dense | 381 | 382, 457, 459, 487, 494, 495, 730, 731, 824 | 485, 515, 516, 823 |
| SINGLE | 10 | g_pool | 826 | 453, 454, 480, 482, 488, 490, 507, 509, 726, 728, 828, 929 | 825 |
| SINGLE | 10 | uniform | 454, 726, 728 | 453, 480, 482, 488, 490, 507, 509, 826, 828, 929 | 825 |
| SINGLE | 10 | dense | 826 | 453, 454, 480, 482, 488, 490, 509, 726, 728, 825, 828, 929 | 507 |
| ALL | 20 | g_pool | 457, 485, 507, 823 | 381, 382, 453, 454, 459, 480, 482, 487, 488, 490, 494, 495, 509, 515, 516, 726, 728, 730, 731, 824, 825, 826, 828, 929 | - |
| ALL | 20 | uniform | 454, 457, 485, 488, 490, 726, 728, 823 | 382, 453, 459, 480, 482, 487, 494, 495, 507, 509, 515, 730, 731, 824, 825, 826, 828, 929 | 381, 516 |
| ALL | 20 | dense | 457 | 381, 382, 453, 454, 459, 480, 482, 487, 488, 490, 494, 495, 507, 509, 515, 726, 728, 730, 731, 823, 824, 825, 826, 828, 929 | 485, 516 |
| MULTI | 20 | g_pool | 457, 485, 823 | 381, 382, 459, 487, 494, 495, 515, 516, 730, 731, 824 | - |
| MULTI | 20 | uniform | 457, 485, 823 | 382, 459, 487, 494, 495, 515, 730, 731, 824 | 381, 516 |
| MULTI | 20 | dense | 457 | 381, 382, 459, 487, 494, 495, 515, 730, 731, 823, 824 | 485, 516 |
| SINGLE | 20 | g_pool | 507 | 453, 454, 480, 482, 488, 490, 509, 726, 728, 825, 826, 828, 929 | - |
| SINGLE | 20 | uniform | 454, 488, 490, 726, 728 | 453, 480, 482, 507, 509, 825, 826, 828, 929 | - |
| SINGLE | 20 | dense | - | 453, 454, 480, 482, 488, 490, 507, 509, 726, 728, 825, 826, 828, 929 | - |
| ALL | 30 | g_pool | 457, 485, 507, 516 | 381, 382, 453, 454, 459, 480, 482, 487, 488, 490, 494, 495, 509, 515, 726, 728, 730, 731, 823, 824, 825, 826, 828, 929 | - |
| ALL | 30 | uniform | 457, 485, 490, 823 | 453, 454, 459, 480, 482, 487, 488, 494, 495, 507, 509, 515, 516, 726, 728, 730, 731, 824, 825, 828, 929 | 381, 382, 826 |
| ALL | 30 | dense | 457 | 381, 382, 453, 454, 459, 480, 482, 485, 487, 488, 490, 494, 495, 507, 509, 515, 516, 726, 728, 730, 731, 823, 824, 825, 826, 828, 929 | - |
| MULTI | 30 | g_pool | 457, 485, 516 | 381, 382, 459, 487, 494, 495, 515, 730, 731, 823, 824 | - |
| MULTI | 30 | uniform | 457, 485, 823 | 459, 487, 494, 495, 515, 516, 730, 731, 824 | 381, 382 |
| MULTI | 30 | dense | 457 | 381, 382, 459, 485, 487, 494, 495, 515, 516, 730, 731, 823, 824 | - |
| SINGLE | 30 | g_pool | 507 | 453, 454, 480, 482, 488, 490, 509, 726, 728, 825, 826, 828, 929 | - |
| SINGLE | 30 | uniform | 490 | 453, 454, 480, 482, 488, 507, 509, 726, 728, 825, 828, 929 | 826 |
| SINGLE | 30 | dense | - | 453, 454, 480, 482, 488, 490, 507, 509, 726, 728, 825, 826, 828, 929 | - |

## Exp 9 Stage 1 diagnostic subset

| Arm | Group | n | v1 % | v2 % | Ev min % | SNR |
|---|---|---|---|---|---|---|
| v3_plocal_k10 | ALL | 7 | 30.95 | 30.95 | 13.08 | 1.6690 |
| v3_plocal_k10 | MULTI | 5 | 23.33 | 23.33 | 11.19 | 1.5979 |
| v3_plocal_k10 | SINGLE | 2 | 50.00 | 50.00 | 17.80 | 1.8467 |
| g_pool_k20 | ALL | 7 | 45.24 | 45.24 | 15.69 | 0.9794 |
| g_pool_k20 | MULTI | 5 | 43.33 | 43.33 | 11.94 | 0.8594 |
| g_pool_k20 | SINGLE | 2 | 50.00 | 50.00 | 25.08 | 1.2796 |
| v3_k20 | ALL | 7 | 69.05 | 69.05 | 25.18 | 1.6119 |
| v3_k20 | MULTI | 5 | 56.67 | 56.67 | 22.17 | 1.5827 |
| v3_k20 | SINGLE | 2 | 100.00 | 100.00 | 32.70 | 1.6847 |
| v3_plocal_k20 | ALL | 7 | 52.38 | 52.38 | 25.32 | 1.6152 |
| v3_plocal_k20 | MULTI | 5 | 33.33 | 33.33 | 22.32 | 1.5849 |
| v3_plocal_k20 | SINGLE | 2 | 100.00 | 100.00 | 32.81 | 1.6908 |

## Multi-page evidence (14 questions)

| Keep % | Arm | Ev min % | Mean SNR |
|---|---|---|---|
| 10 | g_pool | 7.16 | 0.9494 |
| 10 | uniform | 9.95 | 0.9932 |
| 10 | pquest_v3 | 10.86 | 1.5484 |
| 20 | g_pool | 14.73 | 0.9342 |
| 20 | uniform | 20.04 | 0.9980 |
| 20 | pquest_v3 | 21.77 | 1.5337 |
| 30 | g_pool | 22.90 | 0.9348 |
| 30 | uniform | 30.06 | 0.9994 |
| 30 | pquest_v3 | 32.87 | 1.5328 |

Ev min and SNR average the recorded per-question minimum and ratio. Edge statistics pool question-page observations, so longer PDFs contribute more middle pages. Convert evidence page numbers to zero-based indices and exclude both endpoints from middle groups. Counts follow column order. Exp 6 lacks per_page_cov. No pages were imputed.

## Edge-page coverage (%)

| Exp | Keep % | Arm | Page 1 | Middle evidence | Middle non-evidence | Last page | Counts |
|---|---|---|---|---|---|---|---|
| 5 | 10 | alpha_0.0 | 18.46 | 10.21 | 8.00 | 11.80 | 6/10/32/6 |
| 5 | 10 | alpha_0.5 | 17.38 | 10.37 | 8.32 | 10.92 | 6/10/32/6 |
| 5 | 10 | alpha_1.0 | 11.82 | 9.98 | 9.98 | 9.98 | 6/10/32/6 |
| 6 | 10 | g_pool_a0.0 | N/A | N/A | N/A | N/A | 0/0/0/0 |
| 6 | 10 | uniform_a1.0 | N/A | N/A | N/A | N/A | 0/0/0/0 |
| 8 | 10 | pquest_v3 | 17.05 | 14.94 | 9.24 | 11.95 | 28/38/574/28 |
| 10 | 20 | g_pool | 40.39 | 18.76 | 17.93 | 45.99 | 28/38/574/28 |
| 10 | 20 | uniform | 23.44 | 20.03 | 20.02 | 19.96 | 28/38/574/28 |
| 10 | 20 | pquest_v3 | 30.42 | 29.68 | 18.59 | 25.62 | 28/38/574/28 |
| 10 | 30 | g_pool | 51.43 | 28.56 | 27.68 | 59.91 | 28/38/574/28 |
| 10 | 30 | uniform | 33.03 | 30.05 | 30.02 | 29.98 | 28/38/574/28 |
| 10 | 30 | pquest_v3 | 43.74 | 44.57 | 27.91 | 39.49 | 28/38/574/28 |

![fig1_pareto_accuracy_vs_sparsity.svg](figures/fig1_pareto_accuracy_vs_sparsity.svg)

![fig2_evidence_coverage_snr.svg](figures/fig2_evidence_coverage_snr.svg)

![fig3_edge_page_siphoning.svg](figures/fig3_edge_page_siphoning.svg)

## LaTeX tables

Requires booktabs and graphicx.

~~~latex
% Cohort accuracy (%)
\begin{table*}[htbp]
\centering\small
\caption{Cohort accuracy (\%)}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Group & n & Keep \% & Score & G-pool & Uniform & P-question v3 & Dense \\
\midrule
ALL & 28 & 10 & v1 & 32.74 & 23.81 & 34.52 & 40.48 \\
MULTI & 14 & 10 & v1 & 15.48 & 11.90 & 19.05 & 30.95 \\
SINGLE & 14 & 10 & v1 & 50.00 & 35.71 & 50.00 & 50.00 \\
ALL & 28 & 10 & v2 & 32.74 & 23.81 & 34.52 & 42.26 \\
MULTI & 14 & 10 & v2 & 15.48 & 11.90 & 19.05 & 34.52 \\
SINGLE & 14 & 10 & v2 & 50.00 & 35.71 & 50.00 & 50.00 \\
ALL & 28 & 20 & v1 & 30.95 & 19.64 & 40.48 & 40.48 \\
MULTI & 14 & 20 & v1 & 19.05 & 25.00 & 30.95 & 30.95 \\
SINGLE & 14 & 20 & v1 & 42.86 & 14.29 & 50.00 & 50.00 \\
ALL & 28 & 20 & v2 & 30.95 & 23.21 & 40.48 & 42.26 \\
MULTI & 14 & 20 & v2 & 19.05 & 32.14 & 30.95 & 34.52 \\
SINGLE & 14 & 20 & v2 & 42.86 & 14.29 & 50.00 & 50.00 \\
ALL & 28 & 30 & v1 & 32.74 & 41.07 & 45.83 & 40.48 \\
MULTI & 14 & 30 & v1 & 22.62 & 32.14 & 41.67 & 30.95 \\
SINGLE & 14 & 30 & v1 & 42.86 & 50.00 & 50.00 & 50.00 \\
ALL & 28 & 30 & v2 & 32.74 & 44.64 & 45.83 & 42.26 \\
MULTI & 14 & 30 & v2 & 22.62 & 39.29 & 41.67 & 34.52 \\
SINGLE & 14 & 30 & v2 & 42.86 & 50.00 & 50.00 & 50.00 \\
\bottomrule
\end{tabular}}
\end{table*}

% Per-domain accuracy (%)
\begin{table*}[htbp]
\centering\small
\caption{Per-domain accuracy (\%)}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Group & n & Keep \% & Score & G-pool & Uniform & P-question v3 & Dense \\
\midrule
Academic paper & 4 & 10 & v1 & 25.00 & 0.00 & 25.00 & 25.00 \\
Administration/Industry file & 4 & 10 & v1 & 25.00 & 25.00 & 50.00 & 0.00 \\
Brochure & 4 & 10 & v1 & 29.17 & 29.17 & 29.17 & 45.83 \\
Financial report & 4 & 10 & v1 & 50.00 & 50.00 & 50.00 & 50.00 \\
Guidebook & 4 & 10 & v1 & 0.00 & 0.00 & 0.00 & 75.00 \\
Research report / Introduction & 4 & 10 & v1 & 50.00 & 0.00 & 62.50 & 50.00 \\
Tutorial/Workshop & 4 & 10 & v1 & 50.00 & 62.50 & 25.00 & 37.50 \\
Academic paper & 4 & 10 & v2 & 25.00 & 0.00 & 25.00 & 25.00 \\
Administration/Industry file & 4 & 10 & v2 & 25.00 & 25.00 & 50.00 & 0.00 \\
Brochure & 4 & 10 & v2 & 29.17 & 29.17 & 29.17 & 45.83 \\
Financial report & 4 & 10 & v2 & 50.00 & 50.00 & 50.00 & 50.00 \\
Guidebook & 4 & 10 & v2 & 0.00 & 0.00 & 0.00 & 75.00 \\
Research report / Introduction & 4 & 10 & v2 & 50.00 & 0.00 & 62.50 & 62.50 \\
Tutorial/Workshop & 4 & 10 & v2 & 50.00 & 62.50 & 25.00 & 37.50 \\
Academic paper & 4 & 20 & v1 & 25.00 & 0.00 & 50.00 & 25.00 \\
Administration/Industry file & 4 & 20 & v1 & 0.00 & 0.00 & 0.00 & 0.00 \\
Brochure & 4 & 20 & v1 & 29.17 & 25.00 & 33.33 & 45.83 \\
Financial report & 4 & 20 & v1 & 50.00 & 0.00 & 50.00 & 50.00 \\
\bottomrule
\end{tabular}}
\end{table*}

% Per-domain accuracy (%)
\begin{table*}[htbp]
\centering\small
\caption{Per-domain accuracy (\%) (continued)}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Group & n & Keep \% & Score & G-pool & Uniform & P-question v3 & Dense \\
\midrule
Guidebook & 4 & 20 & v1 & 25.00 & 75.00 & 50.00 & 75.00 \\
Research report / Introduction & 4 & 20 & v1 & 62.50 & 12.50 & 62.50 & 50.00 \\
Tutorial/Workshop & 4 & 20 & v1 & 25.00 & 25.00 & 37.50 & 37.50 \\
Academic paper & 4 & 20 & v2 & 25.00 & 0.00 & 50.00 & 25.00 \\
Administration/Industry file & 4 & 20 & v2 & 0.00 & 25.00 & 0.00 & 0.00 \\
Brochure & 4 & 20 & v2 & 29.17 & 25.00 & 33.33 & 45.83 \\
Financial report & 4 & 20 & v2 & 50.00 & 0.00 & 50.00 & 50.00 \\
Guidebook & 4 & 20 & v2 & 25.00 & 75.00 & 50.00 & 75.00 \\
Research report / Introduction & 4 & 20 & v2 & 62.50 & 12.50 & 62.50 & 62.50 \\
Tutorial/Workshop & 4 & 20 & v2 & 25.00 & 25.00 & 37.50 & 37.50 \\
Academic paper & 4 & 30 & v1 & 25.00 & 25.00 & 50.00 & 25.00 \\
Administration/Industry file & 4 & 30 & v1 & 0.00 & 50.00 & 0.00 & 0.00 \\
Brochure & 4 & 30 & v1 & 29.17 & 25.00 & 45.83 & 45.83 \\
Financial report & 4 & 30 & v1 & 50.00 & 25.00 & 50.00 & 50.00 \\
Guidebook & 4 & 30 & v1 & 25.00 & 75.00 & 75.00 & 75.00 \\
Research report / Introduction & 4 & 30 & v1 & 62.50 & 62.50 & 62.50 & 50.00 \\
Tutorial/Workshop & 4 & 30 & v1 & 37.50 & 25.00 & 37.50 & 37.50 \\
Academic paper & 4 & 30 & v2 & 25.00 & 25.00 & 50.00 & 25.00 \\
\bottomrule
\end{tabular}}
\end{table*}

% Per-domain accuracy (%)
\begin{table*}[htbp]
\centering\small
\caption{Per-domain accuracy (\%) (continued)}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Group & n & Keep \% & Score & G-pool & Uniform & P-question v3 & Dense \\
\midrule
Administration/Industry file & 4 & 30 & v2 & 0.00 & 75.00 & 0.00 & 0.00 \\
Brochure & 4 & 30 & v2 & 29.17 & 25.00 & 45.83 & 45.83 \\
Financial report & 4 & 30 & v2 & 50.00 & 25.00 & 50.00 & 50.00 \\
Guidebook & 4 & 30 & v2 & 25.00 & 75.00 & 75.00 & 75.00 \\
Research report / Introduction & 4 & 30 & v2 & 62.50 & 62.50 & 62.50 & 62.50 \\
Tutorial/Workshop & 4 & 30 & v2 & 37.50 & 25.00 & 37.50 & 37.50 \\
\bottomrule
\end{tabular}}
\end{table*}

% Paired results v1
\begin{table*}[htbp]
\centering\small
\caption{Paired results v1}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrrr}
\toprule
Group & Keep \% & vs & W/T/L & Diff (pp) & 95\% CI & Sign p & W min & Wilcoxon p (approx.) \\
\midrule
ALL & 10 & g\_pool & 2/25/1 & 1.79 & [-8.93, 12.50] & 1.00000 & 2.5 & 0.78549 \\
ALL & 10 & uniform & 5/21/2 & 10.71 & [-5.36, 26.79] & 0.45312 & 6.5 & 0.18746 \\
ALL & 10 & dense & 3/20/5 & -5.95 & [-23.21, 10.71] & 0.72656 & 13.5 & 0.51763 \\
MULTI & 10 & g\_pool & 1/13/0 & 3.57 & [0.00, 10.71] & 1.00000 & 0 & 0.31731 \\
MULTI & 10 & uniform & 2/11/1 & 7.14 & [-7.14, 25.00] & 1.00000 & 1.5 & 0.41422 \\
MULTI & 10 & dense & 2/8/4 & -11.90 & [-39.29, 14.29] & 0.68750 & 6.5 & 0.39511 \\
SINGLE & 10 & g\_pool & 1/12/1 & 0.00 & [-21.43, 21.43] & 1.00000 & 1.5 & 1.00000 \\
SINGLE & 10 & uniform & 3/10/1 & 14.29 & [-14.29, 42.86] & 0.62500 & 2.5 & 0.31731 \\
SINGLE & 10 & dense & 1/12/1 & 0.00 & [-21.43, 21.43] & 1.00000 & 1.5 & 1.00000 \\
ALL & 20 & g\_pool & 4/24/0 & 9.52 & [0.60, 20.24] & 0.12500 & 0 & 0.06560 \\
ALL & 20 & uniform & 8/19/1 & 20.83 & [3.57, 38.69] & 0.03906 & 6.0 & 0.03954 \\
ALL & 20 & dense & 2/24/2 & 0.00 & [-10.71, 10.71] & 1.00000 & 5.0 & 1.00000 \\
MULTI & 20 & g\_pool & 3/11/0 & 11.90 & [0.00, 28.57] & 0.25000 & 0 & 0.10881 \\
MULTI & 20 & uniform & 3/10/1 & 5.95 & [-14.29, 27.38] & 0.62500 & 3.5 & 0.58071 \\
MULTI & 20 & dense & 2/10/2 & 0.00 & [-21.43, 21.43] & 1.00000 & 5.0 & 1.00000 \\
SINGLE & 20 & g\_pool & 1/13/0 & 7.14 & [0.00, 21.43] & 1.00000 & 0 & 0.31731 \\
SINGLE & 20 & uniform & 5/9/0 & 35.71 & [14.29, 64.29] & 0.06250 & 0 & 0.02535 \\
SINGLE & 20 & dense & 0/14/0 & 0.00 & [0.00, 0.00] & 1.00000 & 0 & 1.00000 \\
\bottomrule
\end{tabular}}
\end{table*}

% Paired results v1
\begin{table*}[htbp]
\centering\small
\caption{Paired results v1 (continued)}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrrr}
\toprule
Group & Keep \% & vs & W/T/L & Diff (pp) & 95\% CI & Sign p & W min & Wilcoxon p (approx.) \\
\midrule
ALL & 30 & g\_pool & 4/24/0 & 13.10 & [2.38, 26.19] & 0.12500 & 0 & 0.05878 \\
ALL & 30 & uniform & 4/22/2 & 4.76 & [-10.71, 20.24] & 0.68750 & 9.0 & 0.74632 \\
ALL & 30 & dense & 2/26/0 & 5.36 & [0.00, 14.29] & 0.50000 & 0 & 0.17971 \\
MULTI & 30 & g\_pool & 3/11/0 & 19.05 & [0.00, 40.48] & 0.25000 & 0 & 0.10247 \\
MULTI & 30 & uniform & 3/10/1 & 9.52 & [-14.29, 32.14] & 0.62500 & 3.5 & 0.58071 \\
MULTI & 30 & dense & 2/12/0 & 10.71 & [0.00, 28.57] & 0.50000 & 0 & 0.17971 \\
SINGLE & 30 & g\_pool & 1/13/0 & 7.14 & [0.00, 21.43] & 1.00000 & 0 & 0.31731 \\
SINGLE & 30 & uniform & 1/12/1 & 0.00 & [-21.43, 21.43] & 1.00000 & 1.5 & 1.00000 \\
SINGLE & 30 & dense & 0/14/0 & 0.00 & [0.00, 0.00] & 1.00000 & 0 & 1.00000 \\
\bottomrule
\end{tabular}}
\end{table*}

% Paired results v2
\begin{table*}[htbp]
\centering\small
\caption{Paired results v2}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrrr}
\toprule
Group & Keep \% & vs & W/T/L & Diff (pp) & 95\% CI & Sign p & W min & Wilcoxon p (approx.) \\
\midrule
ALL & 10 & g\_pool & 2/25/1 & 1.79 & [-8.93, 12.50] & 1.00000 & 2.5 & 0.78549 \\
ALL & 10 & uniform & 5/21/2 & 10.71 & [-5.36, 26.79] & 0.45312 & 6.5 & 0.18746 \\
ALL & 10 & dense & 2/21/5 & -7.74 & [-25.00, 8.33] & 0.45312 & 10.0 & 0.48290 \\
MULTI & 10 & g\_pool & 1/13/0 & 3.57 & [0.00, 10.71] & 1.00000 & 0 & 0.31731 \\
MULTI & 10 & uniform & 2/11/1 & 7.14 & [-7.14, 25.00] & 1.00000 & 1.5 & 0.41422 \\
MULTI & 10 & dense & 1/9/4 & -15.48 & [-40.48, 10.71] & 0.37500 & 4.0 & 0.33629 \\
SINGLE & 10 & g\_pool & 1/12/1 & 0.00 & [-21.43, 21.43] & 1.00000 & 1.5 & 1.00000 \\
SINGLE & 10 & uniform & 3/10/1 & 14.29 & [-14.29, 42.86] & 0.62500 & 2.5 & 0.31731 \\
SINGLE & 10 & dense & 1/12/1 & 0.00 & [-21.43, 21.43] & 1.00000 & 1.5 & 1.00000 \\
ALL & 20 & g\_pool & 4/24/0 & 9.52 & [0.60, 20.24] & 0.12500 & 0 & 0.06560 \\
ALL & 20 & uniform & 8/18/2 & 17.26 & [-1.79, 36.31] & 0.10938 & 13.0 & 0.11738 \\
ALL & 20 & dense & 1/25/2 & -1.79 & [-12.50, 8.93] & 1.00000 & 2.5 & 0.78549 \\
MULTI & 20 & g\_pool & 3/11/0 & 11.90 & [0.00, 28.57] & 0.25000 & 0 & 0.10881 \\
MULTI & 20 & uniform & 3/9/2 & -1.19 & [-27.38, 23.81] & 1.00000 & 7.0 & 0.89075 \\
MULTI & 20 & dense & 1/11/2 & -3.57 & [-25.00, 17.86] & 1.00000 & 2.5 & 0.78549 \\
SINGLE & 20 & g\_pool & 1/13/0 & 7.14 & [0.00, 21.43] & 1.00000 & 0 & 0.31731 \\
SINGLE & 20 & uniform & 5/9/0 & 35.71 & [14.29, 64.29] & 0.06250 & 0 & 0.02535 \\
SINGLE & 20 & dense & 0/14/0 & 0.00 & [0.00, 0.00] & 1.00000 & 0 & 1.00000 \\
\bottomrule
\end{tabular}}
\end{table*}

% Paired results v2
\begin{table*}[htbp]
\centering\small
\caption{Paired results v2 (continued)}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrrr}
\toprule
Group & Keep \% & vs & W/T/L & Diff (pp) & 95\% CI & Sign p & W min & Wilcoxon p (approx.) \\
\midrule
ALL & 30 & g\_pool & 4/24/0 & 13.10 & [2.38, 26.19] & 0.12500 & 0 & 0.05878 \\
ALL & 30 & uniform & 4/21/3 & 1.19 & [-15.48, 17.86] & 1.00000 & 13.0 & 0.86076 \\
ALL & 30 & dense & 1/27/0 & 3.57 & [0.00, 10.71] & 1.00000 & 0 & 0.31731 \\
MULTI & 30 & g\_pool & 3/11/0 & 19.05 & [0.00, 40.48] & 0.25000 & 0 & 0.10247 \\
MULTI & 30 & uniform & 3/9/2 & 2.38 & [-25.00, 29.76] & 1.00000 & 7.0 & 0.89075 \\
MULTI & 30 & dense & 1/13/0 & 7.14 & [0.00, 21.43] & 1.00000 & 0 & 0.31731 \\
SINGLE & 30 & g\_pool & 1/13/0 & 7.14 & [0.00, 21.43] & 1.00000 & 0 & 0.31731 \\
SINGLE & 30 & uniform & 1/12/1 & 0.00 & [-21.43, 21.43] & 1.00000 & 1.5 & 1.00000 \\
SINGLE & 30 & dense & 0/14/0 & 0.00 & [0.00, 0.00] & 1.00000 & 0 & 1.00000 \\
\bottomrule
\end{tabular}}
\end{table*}

% Exp 9 Stage 1 diagnostic subset
\begin{table*}[htbp]
\centering\small
\caption{Exp 9 Stage 1 diagnostic subset}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrr}
\toprule
Arm & Group & n & v1 \% & v2 \% & Ev min \% & SNR \\
\midrule
v3\_plocal\_k10 & ALL & 7 & 30.95 & 30.95 & 13.08 & 1.6690 \\
v3\_plocal\_k10 & MULTI & 5 & 23.33 & 23.33 & 11.19 & 1.5979 \\
v3\_plocal\_k10 & SINGLE & 2 & 50.00 & 50.00 & 17.80 & 1.8467 \\
g\_pool\_k20 & ALL & 7 & 45.24 & 45.24 & 15.69 & 0.9794 \\
g\_pool\_k20 & MULTI & 5 & 43.33 & 43.33 & 11.94 & 0.8594 \\
g\_pool\_k20 & SINGLE & 2 & 50.00 & 50.00 & 25.08 & 1.2796 \\
v3\_k20 & ALL & 7 & 69.05 & 69.05 & 25.18 & 1.6119 \\
v3\_k20 & MULTI & 5 & 56.67 & 56.67 & 22.17 & 1.5827 \\
v3\_k20 & SINGLE & 2 & 100.00 & 100.00 & 32.70 & 1.6847 \\
v3\_plocal\_k20 & ALL & 7 & 52.38 & 52.38 & 25.32 & 1.6152 \\
v3\_plocal\_k20 & MULTI & 5 & 33.33 & 33.33 & 22.32 & 1.5849 \\
v3\_plocal\_k20 & SINGLE & 2 & 100.00 & 100.00 & 32.81 & 1.6908 \\
\bottomrule
\end{tabular}}
\end{table*}

% Multi-page evidence (14 questions)
\begin{table*}[htbp]
\centering\small
\caption{Multi-page evidence (14 questions)}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrr}
\toprule
Keep \% & Arm & Ev min \% & Mean SNR \\
\midrule
10 & g\_pool & 7.16 & 0.9494 \\
10 & uniform & 9.95 & 0.9932 \\
10 & pquest\_v3 & 10.86 & 1.5484 \\
20 & g\_pool & 14.73 & 0.9342 \\
20 & uniform & 20.04 & 0.9980 \\
20 & pquest\_v3 & 21.77 & 1.5337 \\
30 & g\_pool & 22.90 & 0.9348 \\
30 & uniform & 30.06 & 0.9994 \\
30 & pquest\_v3 & 32.87 & 1.5328 \\
\bottomrule
\end{tabular}}
\end{table*}

% Edge-page coverage (%)
\begin{table*}[htbp]
\centering\small
\caption{Edge-page coverage (\%)}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lrrrrrrr}
\toprule
Exp & Keep \% & Arm & Page 1 & Middle evidence & Middle non-evidence & Last page & Counts \\
\midrule
5 & 10 & alpha\_0.0 & 18.46 & 10.21 & 8.00 & 11.80 & 6/10/32/6 \\
5 & 10 & alpha\_0.5 & 17.38 & 10.37 & 8.32 & 10.92 & 6/10/32/6 \\
5 & 10 & alpha\_1.0 & 11.82 & 9.98 & 9.98 & 9.98 & 6/10/32/6 \\
6 & 10 & g\_pool\_a0.0 & N/A & N/A & N/A & N/A & 0/0/0/0 \\
6 & 10 & uniform\_a1.0 & N/A & N/A & N/A & N/A & 0/0/0/0 \\
8 & 10 & pquest\_v3 & 17.05 & 14.94 & 9.24 & 11.95 & 28/38/574/28 \\
10 & 20 & g\_pool & 40.39 & 18.76 & 17.93 & 45.99 & 28/38/574/28 \\
10 & 20 & uniform & 23.44 & 20.03 & 20.02 & 19.96 & 28/38/574/28 \\
10 & 20 & pquest\_v3 & 30.42 & 29.68 & 18.59 & 25.62 & 28/38/574/28 \\
10 & 30 & g\_pool & 51.43 & 28.56 & 27.68 & 59.91 & 28/38/574/28 \\
10 & 30 & uniform & 33.03 & 30.05 & 30.02 & 29.98 & 28/38/574/28 \\
10 & 30 & pquest\_v3 & 43.74 & 44.57 & 27.91 & 39.49 & 28/38/574/28 \\
\bottomrule
\end{tabular}}
\end{table*}

~~~

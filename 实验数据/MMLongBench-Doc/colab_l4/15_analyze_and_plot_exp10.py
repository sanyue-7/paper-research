"""Offline Step B. Run with Python 3.8+ from any working directory."""
import ast
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

from e0_14_scorer_suite import score_prediction_v1, score_prediction_v2

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
FILES = dict(zip(("5", "6", "8", "9", "20", "30", "10b"), (
    "l4_exp05_alpha_sweep.json", "l4_exp06_multidoc_accuracy.json",
    "l4_exp08_pquest_v3_full28.json", "l4_exp09_stage1_diag.json",
    "l4_exp10_full28_k20.json", "l4_exp10_full28_k30.json",
    "l4_exp10b_full28_dense_t5241.json")))
BUDGETS = (10, 20, 30)
ARMS = ("g_pool", "uniform", "pquest_v3")
DENSE = "dense"
VERSIONS = ("v1", "v2")
SEED = 20261228
NBOOT = 10000
EPS = 1e-9
PAGES = ("Page 1", "Middle evidence", "Middle non-evidence", "Last page")


def load():
    samples = json.loads((ROOT / "samples.json").read_text(encoding="utf8"))
    db, rows, mismatches, flips = {}, [], [], []
    checked = 0
    for exp, name in FILES.items():
        raw = json.loads((RESULTS / name).read_text(encoding="utf8"))
        db[exp] = {}
        for r in raw["records"]:
            i, gold = r["record_idx"], r["gold"]
            if i in db[exp]:
                raise ValueError((name, "duplicate", i))
            db[exp][i] = r
            if exp == "5":
                ref = samples[i]
                if (ref["doc_id"], ref["question"], ref["answer"]) != (r["doc_id"], r["question"], gold):
                    raise ValueError(("samples mismatch", i))
                r["answer_format"] = ref["answer_format"]
            fmt = r["answer_format"]
            # Never pass executable expressions from JSON to the frozen legacy scorer.
            if fmt.strip().lower() == "list" and str(gold).strip().lower() != "not answerable":
                if not isinstance(ast.literal_eval(gold.strip()), list):
                    raise ValueError(("unexpected list gold", i))
            for arm, t in r["arms"].items():
                keep = 1.0 if arm == DENSE else t.get("keep_ratio", raw["meta"].get("keep_ratio"))
                args = t["pred"], gold, fmt
                t["v1"], t["v2"] = score_prediction_v1(*args), score_prediction_v2(*args)
                row = dict(file=name, rec=i, arm=arm, keep=keep, gold=gold, fmt=fmt,
                           pred=t["pred"], v1=t["v1"], v2=t["v2"])
                rows.append(row)
                if exp != "5":
                    checked += 1
                    if abs(t["auto_score"] - t["v1"]) > EPS:
                        mismatches.append(dict(row, stored=t["auto_score"]))
                if abs(t["v1"] - t["v2"]) > EPS:
                    flips.append(row)
    print("Stored v1 checks:", checked, "mismatches:", len(mismatches))
    storage = [r for r in mismatches if round(r["v1"], 4) != r["stored"]]
    print("Mismatches at stored precision:", len(storage))
    print("Rescored:", len(rows), "flips:", len(flips))
    for label, entries in (("MISMATCH", mismatches), ("FLIP", flips)):
        for row in entries:
            print(label, json.dumps(row))
    return db, dict(checked=checked, storage_mismatches=storage, mismatches=mismatches, flips=flips, scores=rows)


def paired(ids, left, right):
    delta = {i: round(left[i] - right[i], 12) for i in ids}
    wins = [i for i, x in delta.items() if x > EPS]
    losses = [i for i, x in delta.items() if x < -EPS]
    ties = [i for i, x in delta.items() if abs(x) <= EPS]
    n = len(wins) + len(losses)
    k = min(len(wins), len(losses))
    sign = min(1., 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2**n)
    # Average ranks within each absolute difference. Conditional variance
    # is sum(midrank^2)/4, including the adjustment for tied ranks.
    freq = Counter(abs(x) for x in delta.values() if abs(x) > EPS)
    rank, start = {}, 1
    for x, count in sorted(freq.items()):
        rank[x] = start + (count - 1) / 2
        start += count
    wp = sum(rank[delta[i]] for i in wins)
    wm = sum(rank[-delta[i]] for i in losses)
    var = sum(freq[x] * rank[x]**2 for x in freq) / 4
    z = (wp - wm) / (2 * math.sqrt(var)) if n else 0.
    rng = random.Random(SEED)
    values = [left[i] - right[i] for i in ids]
    size = len(values)
    boot = sorted(sum(rng.choices(values, k=size)) / size for _ in range(NBOOT))

    def quantile(q):
        j = q * (NBOOT - 1)
        a = math.floor(j)
        return boot[a] + (j - a) * (boot[a + 1] - boot[a])

    return dict(n=size, wtl=[len(wins), len(ties), len(losses)], wins=wins,
                ties=ties, losses=losses, mean_diff=mean(values),
                ci95=[quantile(.025), quantile(.975)], sign_exact_p=sign,
                w_plus=wp, w_minus=wm, w_min=min(wp, wm), z=z,
                wilcoxon_normal_p=math.erfc(abs(z) / math.sqrt(2)))


def page_stats(records, arm):
    buckets = [[] for _ in PAGES]
    for r in records.values():
        cov = r["arms"][arm].get("per_page_cov")
        if cov is None:
            continue
        ev = {p - 1 for p in r["evidence_pages"]}
        if len(cov) != r.get("n_pages", 9) or not ev.issubset(range(len(cov))):
            raise ValueError(("page indexing", r["record_idx"]))
        buckets[0].append(cov[0])
        buckets[3].append(cov[-1])
        for j in range(1, len(cov) - 1):
            buckets[1 if j in ev else 2].append(cov[j])
    return dict(counts=list(map(len, buckets)), means=[mean(b) if b else None for b in buckets])


def analyze(db, audit):
    base = db["6"]
    ids = sorted(base)
    groups = {"ALL": ids}
    for kind in ("multi", "single"):
        groups[kind.upper()] = [i for i in ids if base[i]["kind"] == kind]
    domains = {d: [i for i in ids if base[i]["doc_type"] == d]
               for d in sorted({r["doc_type"] for r in base.values()})}
    if list(map(len, groups.values())) != [28, 14, 14] or len(domains) != 7:
        raise ValueError("unexpected cohort")
    for exp in ("8", "20", "30", "10b"):
        if sorted(db[exp]) != ids:
            raise ValueError(("unpaired", exp))
        for i in ids:
            for key in ("doc_id", "doc_type", "kind", "question", "gold", "answer_format", "evidence_pages"):
                if db[exp][i][key] != base[i][key]:
                    raise ValueError((exp, i, key))

    def series(exp, arm):
        return {i: r["arms"][arm] for i, r in db[exp].items()}

    dense, repeat = series("6", DENSE), series("10b", DENSE)
    audit["dense_crosscheck"] = {
        key: [dict(rec=i, exp6=dense[i][key], exp10b=repeat[i][key])
              for i in ids if dense[i][key] != repeat[i][key]]
        for key in ("pred", "auto_score", "v1", "v2")}
    print("Dense differences:", audit["dense_crosscheck"])
    curves = {10: dict(g_pool=series("6", "g_pool_a0.0"), uniform=series("6", "uniform_a1.0"),
                       pquest_v3=series("8", "pquest_v3"), dense=dense)}
    for b in (20, 30):
        curves[b] = {a: series(str(b), a) for a in ARMS}
        curves[b][DENSE] = repeat
    stats, accuracy, evidence = [], [], []
    for b, curve in curves.items():
        for a in ARMS:
            multi = [curve[a][i] for i in groups["MULTI"]]
            evidence.append(dict(keep=b, arm=a, ev_min=mean(t["ev_min_pg_cov"] for t in multi),
                                 snr=mean(t["ev_to_nonev_ratio"] for t in multi)))
        for v in VERSIONS:
            scores = {a: {i: t[v] for i, t in seq.items()} for a, seq in curve.items()}
            for group, subset in {**groups, **domains}.items():
                accuracy.append(dict(version=v, keep=b, group=group, n=len(subset),
                                     **{a: mean(seq[i] for i in subset) for a, seq in scores.items()}))
                if group in groups:
                    for a in ("g_pool", "uniform", DENSE):
                        stats.append(dict(version=v, keep=b, group=group, versus=a,
                                          **paired(subset, scores["pquest_v3"], scores[a])))
    edge = []
    for exp, arms in (("5", ("alpha_0.0", "alpha_0.5", "alpha_1.0")),
                      ("6", ("g_pool_a0.0", "uniform_a1.0")), ("8", ("pquest_v3",)),
                      ("20", ARMS), ("30", ARMS)):
        for arm in arms:
            edge.append(dict(exp="10" if exp in ("20", "30") else exp,
                             keep=int(exp) if exp in ("20", "30") else 10,
                             arm=arm, **page_stats(db[exp], arm)))
    stage = []
    for a in next(iter(db["9"].values()))["arms"]:
        seq = series("9", a)
        for group, subset in groups.items():
            selected = [t for i, t in seq.items() if i in subset]
            stage.append(dict(arm=a, group=group, n=len(selected),
                              **{k: mean(t[k] for t in selected)
                                 for k in (*VERSIONS, "ev_min_pg_cov", "ev_to_nonev_ratio")}))
    audit.update(groups=groups, domains=domains, paired=stats, accuracy=accuracy,
                 evidence=evidence, edge=edge, stage1=stage, bootstrap_seed=SEED,
                 bootstrap_resamples=NBOOT, keep_units="percent in tables, fraction in scores and flips")


def pct(x):
    return "N/A" if x is None else f"{100*x:.2f}"


def report(a):
    lines = ["# Exp 10 | Paired accuracy and page coverage", "",
             "All calculations use the supplied local predictions. Scores are percentages of mean credit, "
             "including fractional list recall. Keep is the nominal retained budget, not measured sparsity.",
             "", "## Integrity and scorer audit", "",
             f"Rescored {len(a['scores'])} predictions. Checked {a['checked']} stored scores. "
             f"Full precision differences above 1e-9: {len(a['mismatches'])}. "
             f"After rounding v1 to four decimals: {len(a['storage_mismatches'])}. "
             "The supplied differences are fractional list scores on record 485. Statistics use unrounded scores. "
             "Exp 5 has no stored score or format. Its formats come from samples.json after matching ID, PDF, question and gold.",
             "", "Exp 6 vs 10b Dense, mismatching records by field: " +
             json.dumps(a["dense_crosscheck"]), "",
             "At 10% use Exp 8 pquest_v3 against Exp 6 g_pool_a0.0, uniform_a1.0 and dense. "
             "At 20% and 30% use Exp 10 with Exp 10b Dense. Pair by record ID after metadata checks. "
             "The two Dense runs are repeated observations of the same questions.", "",
             f"### All {len(a['flips'])} v1 to v2 changes (keep as a fraction)", "",
             "~~~json", json.dumps(a["flips"], ensure_ascii=False, indent=2), "~~~", "",
             "- 730 (both Dense runs): the first color is missing. The second is explicitly black and white. "
             "One of two list items earns 0.5.",
             "- 381 (Uniform at 20% and 30%): the response lists Quiz #1 through Quiz #6 and trails off. "
             "The inherited integer rule accepts any matching number. A quiz label does not establish the course total. "
             "The awarded 1.0 may overstate correctness.",
             "- 488 at 20% supplies no percentage. 828 explicitly refuses at both budgets. Both remain zero. "
             "Unanswerable gold retains the original keyword rule. Clause detection is heuristic.", ""]
    tex = []

    def table(title, headers, rows, latex=True):
        rows = [list(map(str, row)) for row in rows]
        lines.extend(["## " + title, "", "| " + " | ".join(headers) + " |",
                      "|" + "---|" * len(headers)])
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        if not latex:
            return

        def cell(s):
            return "".join(("\\" if c in "_%&#" else "") + c for c in s)

        def line(row):
            return " & ".join(map(cell, row)) + r" \\"

        for i in range(0, len(rows), 18):
            tex.extend(["% " + title, r"\begin{table*}[htbp]", r"\centering\small",
                        r"\caption{" + cell(title) + (" (continued)" if i else "") + "}",
                        r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{l" + "r"*(len(headers)-1) + "}",
                        r"\toprule", line(headers), r"\midrule"])
            tex.extend(line(row) for row in rows[i:i+18])
            tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""])

    table("Stored score differences", ["File", "ID", "Arm", "Stored", "v1"],
          [(r["file"], r["rec"], r["arm"], r["stored"], r["v1"]) for r in a["mismatches"]], False)
    for domain in (False, True):
        table(("Per-domain" if domain else "Cohort") + " accuracy (%)",
              ["Group", "n", "Keep %", "Score", "G-pool", "Uniform", "P-question v3", "Dense"],
              [(r["group"], r["n"], r["keep"], r["version"], *(pct(r[k]) for k in (*ARMS, DENSE)))
               for r in a["accuracy"] if (r["group"] in a["domains"]) == domain])
    lines.extend(["## Paired inference", "",
                  "Differences are P-question v3 minus comparator in percentage points. "
                  "W/T/L counts and IDs refer to questions. Both two-sided tests omit zero differences. "
                  "Sign p is exact binomial. Wilcoxon p uses average ranks, tie-adjusted variance, normal approximation "
                  "without continuity correction, and p=1 for all ties. Differences are rounded to 12 decimals for ranking. "
                  "The 95% percentile CI resamples paired questions including ties 10,000 times "
                  "with seed 20261228 reset per comparison and linear quantile interpolation.", "",
                  "Power is limited with 28 questions from seven PDFs and many ties. Questions in one PDF can be correlated. "
                  "Intervals ignore clustering and p-values are unadjusted across comparisons. "
                  "Small nonzero counts make the normal approximation fragile. A non-significant result cannot establish equivalence. "
                  "PyTorch mask simulation still incurs dense operations and mask construction. "
                  "These results cannot establish sparse-kernel latency savings.", ""])
    for v in VERSIONS:
        subset = [r for r in a["paired"] if r["version"] == v]
        table("Paired results " + v, ["Group", "Keep %", "vs", "W/T/L", "Diff (pp)", "95% CI", "Sign p", "W min", "Wilcoxon p (approx.)"],
              [(r["group"], r["keep"], r["versus"], "/".join(map(str, r["wtl"])), pct(r["mean_diff"]),
                "[" + ", ".join(map(pct, r["ci95"])) + "]", f"{r['sign_exact_p']:.5f}",
                r["w_min"], f"{r['wilcoxon_normal_p']:.5f}") for r in subset])
        table("Record IDs " + v, ["Group", "Keep %", "vs", "Wins", "Ties", "Losses"],
              [(r["group"], r["keep"], r["versus"],
                *(", ".join(map(str, r[k])) or "-" for k in ("wins", "ties", "losses"))) for r in subset], False)
    table("Exp 9 Stage 1 diagnostic subset", ["Arm", "Group", "n", "v1 %", "v2 %", "Ev min %", "SNR"],
          [(r["arm"], r["group"], r["n"], pct(r["v1"]), pct(r["v2"]), pct(r["ev_min_pg_cov"]),
            f"{r['ev_to_nonev_ratio']:.4f}") for r in a["stage1"]])
    table("Multi-page evidence (14 questions)", ["Keep %", "Arm", "Ev min %", "Mean SNR"],
          [(r["keep"], r["arm"], pct(r["ev_min"]), f"{r['snr']:.4f}") for r in a["evidence"]])
    lines.extend(["Ev min and SNR average the recorded per-question minimum and ratio. "
                  "Edge statistics pool question-page observations, so longer PDFs contribute more middle pages. "
                  "Convert evidence page numbers to zero-based indices and exclude both endpoints from middle groups. "
                  "Counts follow column order. Exp 6 lacks per_page_cov. No pages were imputed.", ""])
    table("Edge-page coverage (%)", ["Exp", "Keep %", "Arm", *PAGES, "Counts"],
          [(r["exp"], r["keep"], r["arm"], *map(pct, r["means"]), "/".join(map(str, r["counts"])))
           for r in a["edge"]])
    for file in CHARTS:
        lines.extend([f"![{file}](figures/{file})", ""])
    lines.extend(["## LaTeX tables", "", "Requires booktabs and graphicx.", "", "~~~latex", *tex, "~~~", ""])
    (RESULTS / "EXP10_STAT_AUDIT_AND_TABLES.md").write_text("\n".join(lines), encoding="utf8")


CHARTS = ("fig1_pareto_accuracy_vs_sparsity.svg", "fig2_evidence_coverage_snr.svg",
          "fig3_edge_page_siphoning.svg")
INK, MUTED, GRID = "#142E43", "#455D70", "#D8E2E9"
COLORS = ("#0072B2", "#C94C00", "#008568", "#A34E88")
LABELS = ("G-pool", "Uniform", "P-question v3", "Dense")


class SVG:
    def __init__(self, width, height, title, subtitle):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                      f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans, Arial, Helvetica, sans-serif">',
                      f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="white"/>']
        self.text(38, 43, title, 28, "start", bold=True)
        self.text(39, 75, subtitle, 17, "start", MUTED)

    def text(self, x, y, val, size=16, anchor="middle", color=INK, bold=False):
        self.parts.append(f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}" '
                          f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(val))}</text>')

    def line(self, x, y, u, v, color=GRID, width=1, dash=False):
        style = ' stroke-dasharray="9 6"' if dash else ""
        self.parts.append(f'<line x1="{x:g}" y1="{y:g}" x2="{u:g}" y2="{v:g}" '
                          f'stroke="{color}" stroke-width="{width}"{style}/>')

    def rect(self, x, y, w, h, color):
        self.parts.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{color}"/>')

    def marker(self, x, y, index):
        color = COLORS[index]
        if index == 0:
            self.rect(x-7, y-7, 14, 14, color)
        elif index == 1:
            self.parts.append(f'<path d="M{x:g} {y-8:g}l8 14h-16Z" fill="{color}"/>')
        else:
            self.parts.append(f'<circle cx="{x:g}" cy="{y:g}" r="4.5" stroke="white" fill="{color}"/>')

    def save(self, i):
        (FIG / CHARTS[i]).write_text("\n".join(self.parts + ["</svg>"]), encoding="utf8")


def panel(svg, left, width, title, data, ticks, ratio=False):
    svg.text(left+10, 125, title, 20, "start", bold=True)
    x0, x1 = left+71, left+width-30
    xs = [left+201, (left+201+x1-40)/2, x1-40]

    def y(v):
        return 417 - 255 * (v-ticks[0]) / (ticks[-1]-ticks[0])

    for tick in ticks:
        svg.line(x0, y(tick), x1, y(tick))
        svg.text(x0-12, y(tick)+5, f"{tick:.1f}" if ratio else tick, 15, "end", MUTED)
    for x, b in zip(xs, BUDGETS):
        svg.text(x, 447, f"{b}%", 16, bold=True)
    svg.text(left+12, 447, "Keep", 16, "start", MUTED)
    svg.line(left+10, 461, x1, 461)
    if ratio or len(data) == 4:
        ref = y(1 if ratio else data[3][0])
        svg.line(x0, ref, x1, ref, MUTED, 2.5, True)
    for j, values in enumerate(data):
        row = 486 + 29*j
        if j == 3:
            svg.line(left+8, row-5, left+28, row-5, MUTED, 2, True)
        else:
            svg.marker(left+17, row-5, j)
            for k in range(2):
                svg.line(xs[k], y(values[k]), xs[k+1], y(values[k+1]), COLORS[j], 3)
            for x, v in zip(xs, values):
                svg.marker(x, y(v), j)
        svg.text(left+35, row, LABELS[j], 15, "start", bold=j == 2)
        for x, v in zip(xs, values):
            svg.text(x, row, f"{v:.3f}" if ratio else f"{v:.2f}", 16, bold=j == 2)


def figures(a):
    FIG.mkdir(exist_ok=True)
    svg = SVG(1560, 675, "Accuracy by keep budget",
              "Mean credit (%)   /   Solid lines show v2 sparse runs. The dashed line shows Dense. Equal scores share a point.")
    for j, (group, ids) in enumerate(a["groups"].items()):
        rows = [r for r in a["accuracy"] if r["group"] == group and r["version"] == "v2"]
        panel(svg, 25+510*j, 500, f"{'ABC'[j]}    {group}   (n = {len(ids)})",
              [[100*r[k] for r in rows] for k in (*ARMS, DENSE)], list(range(0, 61, 10)))
    svg.line(38, 596, 1510, 596)
    old = {(r["group"], r["keep"]): r for r in a["accuracy"] if r["version"] == "v1"}
    dense = [pct(old[g, 10]["dense"]) for g in ("ALL", "MULTI")]
    uniform = [pct(old[g, b]["uniform"]) for g in ("ALL", "MULTI") for b in (20, 30)]
    svg.text(38, 625, f"v1 Dense (730)   /   All budgets: {dense[0]}% overall and {dense[1]}% multi-page. "
             "Single-page scores are unchanged.", 17, "start")
    svg.text(38, 652, f"v1 Uniform (381)   /   At 20% and 30% keep: {uniform[0]}% and {uniform[1]}% overall, "
             f"{uniform[2]}% and {uniform[3]}% multi-page.", 17, "start")
    svg.save(0)
    svg = SVG(1340, 600, "Evidence retention on multi-page questions",
              "14 paired questions   /   Means of per-question minima and evidence-to-non-evidence coverage ratios.")
    for j, key in enumerate(("ev_min", "snr")):
        series = [[r[key]*(1 if j else 100) for r in a["evidence"] if r["arm"] == arm] for arm in ARMS]
        panel(svg, 26+650*j, 640, ("A    Minimum evidence-page coverage (%)", "B    Signal-to-noise ratio (×)")[j],
              series, [.8, 1., 1.2, 1.4, 1.6] if j else list(range(0, 41, 10)), bool(j))
    svg.line(685, 576, 722, 576, MUTED, 2, True)
    svg.text(734, 582, "1.0× random baseline", 16, "start", MUTED)
    svg.save(1)
    svg = SVG(1740, 610, "Where the retained budget goes",
              "Mean page coverage (%)   /   Middle groups exclude the first and last pages. Each question-page pair has equal weight.")
    for j, name in enumerate(PAGES):
        x = (40, 235, 495, 810)[j]
        svg.rect(x, 97, 17, 17, COLORS[j])
        svg.text(x+26, 112, name, 17, "start")
    for exp, left, title, step, ceiling in (
            ("5", 85, "A    Exp 5   /   One 9-page PDF", 179, 25),
            ("10", 714, "B    Exp 10   /   Seven PDFs", 164, 70)):
        rows = [r for r in a["edge"] if r["exp"] == exp]
        svg.text(left-42, 168, title, 21, "start", bold=True)

        def y(v):
            return 500 - v * 290 / ceiling

        for tick in range(0, ceiling+1, 5 if exp == "5" else 10):
            svg.line(left, y(tick), left+step*len(rows), y(tick))
            svg.text(left-10, y(tick)+5, tick, 15, "end", MUTED)
        for j, row in enumerate(rows):
            center = left+(j+.5)*step
            for k, val in enumerate(row["means"]):
                x, top = center+(k-1.5)*37, y(100*val)
                svg.rect(x-14, top, 28, 500-top, COLORS[k])
                svg.text(x, top-8, f"{100*val:.1f}", 14)
            label = "α = " + row["arm"][-3:] if exp == "5" else LABELS[j % 3]
            svg.text(center, 531, label, 16)
            if j % 3 == 1:
                svg.line(center-step*1.5+8, 550, center+step*1.5-8, 550, MUTED)
                svg.text(center, 578, f"{row['keep']}% keep", 17, bold=True)
    svg.save(2)


def main():
    db, audit = load()
    analyze(db, audit)
    figures(audit)
    report(audit)
    (RESULTS / "exp10_stat_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    print("Wrote audit, report and three SVGs to", RESULTS)


if __name__ == "__main__":
    main()

"""Rebuild the V2.2 proposal figures from the pinned benchmark snapshot."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import fitz
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageOps


HERE = Path(__file__).resolve().parent
OUT = HERE / "figures_v2_2"
PROJECT = HERE.parent
SOURCE_PDF = (
    PROJECT
    / "06_revision_audit"
    / "supervisor_feedback_2026-11-03"
    / "reportq32015-151009093138-lva1-app6891_95.pdf"
)
SKILL_SCRIPTS = Path(r"C:\Users\xining\.codex\skills\nature-figure\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8.2,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "axes.labelcolor": "#243447",
        "text.color": "#243447",
        "xtick.color": "#536273",
        "ytick.color": "#243447",
        "savefig.facecolor": "white",
    }
)

NAVY = "#214761"
BLUE = "#3978A8"
TEAL = "#318A83"
GOLD = "#D49A38"
PALE_BLUE = "#EAF1F6"
PALE_TEAL = "#E8F3F0"
PALE_GOLD = "#FBF1DF"
PALE_RED = "#F8E9E6"
MUTED_RED = "#A4564B"
GRAY = "#6B7785"


def export_figure(fig: plt.Figure, stem: str, *, aligned: bool = False) -> None:
    base = OUT / stem
    if aligned:
        require_matplotlib_panel_alignment(
            fig,
            json_out=f"{base}.alignment.json",
            overlay_svg=f"{base}.alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    fig.savefig(f"{base}.eps", format="eps", bbox_inches="tight")
    fig.savefig(f"{base}.svg", bbox_inches="tight")
    fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_profile_figure() -> None:
    rows = [
        ("Evidence page count", "Cross-page", 358, "per question; one class"),
        ("Evidence page count", "Single-page", 496, "per question; one class"),
        ("Evidence page count", "No annotated page", 228, "per question; one class"),
        ("Answer format", "Integer", 299, "mutually exclusive"),
        ("Answer format", "String", 250, "mutually exclusive"),
        ("Answer format", "Float", 159, "mutually exclusive"),
        ("Answer format", "List", 151, "mutually exclusive"),
        ("Answer format", "None", 223, "mutually exclusive"),
        ("Evidence source", "Text", 305, "multi-label; may overlap"),
        ("Evidence source", "Figure", 304, "multi-label; may overlap"),
        ("Evidence source", "Table", 218, "multi-label; may overlap"),
        ("Evidence source", "Chart", 178, "multi-label; may overlap"),
        ("Evidence source", "Layout text", 119, "multi-label; may overlap"),
    ]
    df = pd.DataFrame(rows, columns=["panel", "category", "question_count", "counting_note"])
    df.to_csv(OUT / "dataset_profile_source.csv", index=False, encoding="utf-8")

    panels = [
        ("Evidence-page annotation", df[df.panel == "Evidence page count"], "page annotation"),
        ("Recorded answer format", df[df.panel == "Answer format"], "answer format"),
        ("Evidence-source tags", df[df.panel == "Evidence source"], "tag occurrences"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.28, 3.10), sharex=True)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.79, bottom=0.22, wspace=0.62)
    max_x = 1082
    for idx, (ax, (title, sub, xlabel)) in enumerate(zip(axes, panels)):
        sub = sub.iloc[::-1]
        y = list(range(len(sub)))
        color = [BLUE, TEAL, GOLD][idx]
        ax.barh(y, sub.question_count, height=0.64, color=color, edgecolor="none")
        ax.set_yticks(y, labels=sub.category)
        ax.set_xlim(0, max_x)
        ax.set_xticks([0, 500, 1000])
        ax.grid(False)
        ax.set_title(title, fontsize=8.9, fontweight="bold", loc="left", pad=9)
        ax.set_xlabel("Question records", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7.2, length=2)
        ax.tick_params(axis="y", labelsize=7.4, length=0, pad=3)
        for yi, value in zip(y, sub.question_count):
            ax.text(value + 55, yi, f"{value}", va="center", ha="left", fontsize=7.6, color=NAVY)
        ax.text(
            0,
            -0.19,
            "one class per question" if idx < 2 else "tags may overlap",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.9,
            color=GRAY,
        )
        ax.text(-0.21, 1.13, "abc"[idx], transform=ax.transAxes, fontsize=9.5, fontweight="bold", color=NAVY)
    fig.suptitle(
        "MMLongBench-Doc snapshot profile (1,082 questions)",
        x=0.52,
        y=0.97,
        fontsize=10.2,
        fontweight="bold",
        color=NAVY,
    )
    export_figure(fig, "dataset_profile_v2_2", aligned=True)


def make_source_pages() -> tuple[Path, Path]:
    if not SOURCE_PDF.exists():
        raise FileNotFoundError(f"Pinned sample source PDF is missing: {SOURCE_PDF}")
    doc = fitz.open(SOURCE_PDF)
    result: list[Path] = []
    for physical_page in (7, 15):
        page = doc[physical_page - 1]
        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
        full_path = OUT / f"example_source_page_{physical_page}_full.png"
        pix.save(full_path)
        with Image.open(full_path) as source_page:
            width, height = source_page.size
            bounds = (
                (0.50, 0.26, 0.98, 0.81)
                if physical_page == 7
                else (0.45, 0.27, 0.98, 0.84)
            )
            crop = source_page.crop(tuple(int(v * d) for v, d in zip(bounds, (width, height, width, height))))
            crop = ImageOps.pad(crop, (1600, 1000), method=Image.Resampling.LANCZOS, color="white")
            path = OUT / f"example_source_page_{physical_page}_crop.png"
            crop.save(path)
        result.append(path)
    doc.close()
    return result[0], result[1]


def make_evidence_figure() -> None:
    global_path, vietnam_path = make_source_pages()
    global_img = Image.open(global_path).convert("RGB")
    vietnam_img = Image.open(vietnam_path).convert("RGB")
    # Matched crops keep the charts and source legends legible at proposal print size.
    assert abs(global_img.width / global_img.height - vietnam_img.width / vietnam_img.height) < 0.002

    fig, axes = plt.subplots(1, 2, figsize=(7.28, 3.40))
    fig.subplots_adjust(left=0.035, right=0.985, top=0.79, bottom=0.18, wspace=0.035)
    for ax, img, title, label in zip(
        axes,
        (global_img, vietnam_img),
        ("Global source page (slide 7): iOS 9 = 51%", "Vietnam source page (slide 15): Q3 2015 = 13%"),
        ("a", "b"),
    ):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(title, fontsize=8.3, fontweight="bold", pad=6, color=NAVY)
        ax.text(-0.035, 1.06, label, transform=ax.transAxes, fontsize=9.5, fontweight="bold", color=NAVY)
    fig.suptitle(
        "Cross-page chart evidence for one benchmark question",
        x=0.5,
        y=0.98,
        fontsize=10,
        fontweight="bold",
        color=NAVY,
    )
    fig.text(
        0.5,
        0.055,
        "13% - 51% = -38 percentage points; reference answer: lower by 38 percentage points.",
        ha="center",
        fontsize=8.5,
        color=NAVY,
    )
    export_figure(fig, "evidence_example_v2_2", aligned=True)


def add_box(ax: plt.Axes, xy: tuple[float, float], wh: tuple[float, float], text: str,
            face: str, edge: str, *, fontsize: float = 8.2, weight: str = "normal") -> None:
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.014,rounding_size=0.02",
        linewidth=1.15,
        edgecolor=edge,
        facecolor=face,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            color="#1F3040", fontweight=weight, transform=ax.transAxes, zorder=3, wrap=True)


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], *, color: str = GRAY,
          rad: float = 0.0) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.15,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            transform=ax.transAxes,
            zorder=1,
        )
    )


def make_method_figure() -> None:
    fig, ax = plt.subplots(figsize=(7.28, 2.75))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.96, "From a complete PDF question to a paired sparse-prefill comparison",
            transform=ax.transAxes, ha="center", va="center", fontsize=9.8, fontweight="bold", color=NAVY)

    add_box(ax, (0.025, 0.68), (0.17, 0.18), "Complete ordered\nPDF + question", PALE_BLUE, BLUE, fontsize=8.2, weight="bold")
    add_box(ax, (0.235, 0.68), (0.21, 0.18), "Render every page;\nmap visual keys to\nsource-page IDs", PALE_BLUE, BLUE, fontsize=7.8)
    add_box(ax, (0.49, 0.68), (0.22, 0.18), "Shared candidates\n(query group, key column)\nand question-aware score", PALE_TEAL, TEAL, fontsize=7.7)
    arrow(ax, (0.195, 0.77), (0.235, 0.77))
    arrow(ax, (0.445, 0.77), (0.49, 0.77))

    add_box(ax, (0.25, 0.35), (0.23, 0.19), "Global allocation\nG-question\npage reward = 0", PALE_GOLD, GOLD, fontsize=7.4, weight="bold")
    add_box(ax, (0.52, 0.35), (0.25, 0.19), "Page-aware allocation\nP-question\nsame score +\ndiminishing page reward", PALE_GOLD, GOLD, fontsize=7.0, weight="bold")
    arrow(ax, (0.56, 0.68), (0.365, 0.54), color=BLUE)
    arrow(ax, (0.65, 0.68), (0.645, 0.54), color=TEAL)
    add_box(ax, (0.35, 0.08), (0.34, 0.16), "Matched legal-pair budget T\nSparse mask  →  answer", PALE_BLUE, BLUE, fontsize=7.3, weight="bold")
    arrow(ax, (0.365, 0.35), (0.45, 0.24), color=GOLD)
    arrow(ax, (0.645, 0.35), (0.59, 0.24), color=GOLD)
    export_figure(fig, "method_overview_v2_2")


def make_resource_figure() -> None:
    fig, ax = plt.subplots(figsize=(7.28, 3.20))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.96, "Post-approval resource and correctness gate",
            transform=ax.transAxes, ha="center", va="center", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.90, "A planned validation sequence; no pilot is required before Proposal submission",
            transform=ax.transAxes, ha="center", va="center", fontsize=7.5, color=GRAY)

    add_box(ax, (0.025, 0.67), (0.22, 0.16), "Confirm usable device;\nfreeze model and software", PALE_BLUE, BLUE, fontsize=7.6, weight="bold")
    add_box(ax, (0.30, 0.67), (0.22, 0.16), "8K smoke test\nload, render, evaluator,\nsparse-mask correctness", PALE_TEAL, TEAL, fontsize=7.1)
    add_box(ax, (0.58, 0.67), (0.25, 0.16), "Full-page 64K gate\ncorrectness, stability,\ncomplete-document eligibility", PALE_TEAL, TEAL, fontsize=7.0, weight="bold")
    arrow(ax, (0.245, 0.75), (0.30, 0.75))
    arrow(ax, (0.52, 0.75), (0.58, 0.75))

    # A simple splitter makes the three gate outcomes explicit without crossing text blocks.
    ax.plot([0.705, 0.705], [0.67, 0.55], transform=ax.transAxes, color=GRAY, linewidth=1.1, clip_on=False)
    ax.plot([0.17, 0.83], [0.55, 0.55], transform=ax.transAxes, color=GRAY, linewidth=1.1, clip_on=False)
    labels = [(0.17, "adapter / mapping failure"), (0.50, "resource / eligibility failure"), (0.83, "pass")]
    for x, label in labels:
        arrow(ax, (x, 0.55), (x, 0.48), color=GRAY)
        ax.text(x, 0.585, label, transform=ax.transAxes, ha="center", va="center", fontsize=6.7, color=GRAY)

    add_box(ax, (0.025, 0.20), (0.29, 0.28),
            "Adapter / mapping failure\n\nRepair the adapter. If page ownership\nor question-bearing dispatch remains\nunverifiable, narrow to the evidence-\nspan comparison.",
            PALE_RED, MUTED_RED, fontsize=7.0, weight="normal")
    add_box(ax, (0.355, 0.20), (0.29, 0.28),
            "Resource / eligibility failure\n\nIf complete 64K documents do not fit\nor remain unstable, reassess resources\nand scope. Keep every page intact.",
            PALE_RED, MUTED_RED, fontsize=7.0, weight="normal")
    add_box(ax, (0.685, 0.20), (0.29, 0.28),
            "Pass\n\nFreeze 64K core settings for\ndevelopment and held-out work.\nOptional 128K only after\nthe same gate passes.",
            PALE_GOLD, GOLD, fontsize=7.0, weight="bold")
    ax.text(0.5, 0.09, "Gold-page labels never enter selection; no page truncation to force eligibility.",
            transform=ax.transAxes, ha="center", va="center", fontsize=7.1, color=GRAY)
    export_figure(fig, "resource_gate_v2_2")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_profile_figure()
    make_evidence_figure()
    make_method_figure()
    make_resource_figure()
    print(f"Generated V2.2 figures in {OUT}")


if __name__ == "__main__":
    main()

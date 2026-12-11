"""Generate the images used by the slides (QR codes and charts) into slides/assets/.

    uv run --with segno==1.6.6 python scripts/make_slide_assets.py

Charts are redrawn from the CSVs committed in reports/ with projector-sized Spanish labels,
so no data download is needed.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import segno

ROOT = Path(__file__).resolve().parents[1]
REPORTS, ASSETS = ROOT / "reports", ROOT / "slides" / "assets"
BLUE, ORANGE, INK = "#1f5fbf", "#b8430f", "#111827"
# Change the branch here (and in slides/index.html) after merging to main.
QR_CODES = {
    "qr-linkedin.svg": "https://www.linkedin.com/in/juanf-contreras/",
    "qr-repo.svg": "https://github.com/contreras-juan/credit-drift-workshop/tree/feature/baseline-drift-compliance",
}

plt.rcParams.update({
    "font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
    "legend.frameon": False, "lines.linewidth": 2.5, "svg.hashsalt": "slides",  # stable output between runs
})


def two_panels():
    return plt.subplots(2, 1, figsize=(11.6, 4.7), sharex=True)


def save(fig, name):
    plt.setp(fig.axes[-1].get_xticklabels(), rotation=45, ha="right", fontsize=12)
    fig.tight_layout()
    fig.savefig(ASSETS / name, transparent=True, metadata={"Date": None})
    plt.close(fig)
    print("wrote", name)


def temporal_chart():
    r = pd.read_csv(REPORTS / "auc_by_quarter.csv").query("model == 'lgbm' and features == 'full'")
    fig, (top, bottom) = two_panels()
    top.plot(r.quarter, r.auc, marker="o", color=BLUE)
    top.set_ylabel("AUC")
    bottom.plot(r.quarter, r.oe_ratio, marker="o", color=ORANGE)
    bottom.axhline(1, ls=":", color="gray")
    bottom.set_ylabel("O/E")
    save(fig, "fig-temporal.svg")


def censoring_chart():
    t = pd.read_csv(REPORTS / "censoring_36m.csv")
    fig, (top, bottom) = two_panels()
    top.plot(t.quarter, 100 * t.resolved_share, marker="o", color=INK)
    top.set_ylabel("% con etiqueta")
    bottom.plot(t.quarter, 100 * t.default_rate, marker="o", color=BLUE, label="impago observado")
    bottom.plot(t.quarter, 100 * t.mean_pred, marker="s", color=ORANGE, label="impago predicho")
    bottom.set_ylabel("% impago")
    bottom.legend(fontsize=13)
    save(fig, "fig-censoring.svg")


def synthetic_chart():
    s = pd.read_csv(REPORTS / "synthetic_drift.csv")
    fig, axes = two_panels()
    for ax, column, label in zip(axes, ["auc", "oe_ratio"], ["AUC", "O/E"]):
        for data, color, name, style in [("real", BLUE, "real", "o-"), ("SYNTHETIC", ORANGE, "SINTÉTICO", "s--")]:
            g = s[s.data == data]
            ax.plot(g.month, g[column], style, color=color, label=name)
        ax.set_ylabel(label)
    axes[0].set_title("DRIFT SINTÉTICO desde 2015-04 (el modelo no se reentrena)", color=ORANGE, fontsize=15)
    axes[0].legend(fontsize=13)
    save(fig, "fig-synthetic-drift.svg")


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, url in QR_CODES.items():
        # white background + quiet zone so it scans from a projector
        segno.make(url, error="m").save(ASSETS / name, scale=10, border=4, dark=INK, light="#ffffff")
        print("wrote", name, "->", url)
    temporal_chart()
    censoring_chart()
    synthetic_chart()


if __name__ == "__main__":
    main()

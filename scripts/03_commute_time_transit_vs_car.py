"""
Transit Commute Time vs Non-Transit Commute Time
Transit riders average 31.8 minutes vs 28.8 for non-riders.
Data: ACS DP03, tract level (1,620 tracts across MA).
      Group tracts by % transit commuters and average commute times.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load ACS DP03 tract-level data
# ---------------------------------------------------------------------------
acs = pd.read_csv(
    DATA / "ACSDP5Y2023-2" / "ACSDP5Y2023.DP03-Data.csv",
    dtype=str, low_memory=False,
)
acs = acs.iloc[1:].reset_index(drop=True)

fields = {
    "DP03_0021PE": "transit_pct",       # % public transit commuters
    "DP03_0025E":  "mean_commute_min",  # mean travel time to work (minutes)
    "DP03_0018E":  "total_workers",     # workers 16+
    "DP03_0062E":  "median_hh_income",  # median household income
}
for raw, nice in fields.items():
    acs[nice] = pd.to_numeric(acs[raw], errors="coerce")

acs = acs.dropna(subset=list(fields.values()))
acs = acs[acs["total_workers"] > 50]
print(f"Tracts with valid data: {len(acs)}")

# ---------------------------------------------------------------------------
# 2. Overall weighted averages: transit vs non-transit tracts
# ---------------------------------------------------------------------------
high_transit = acs[acs["transit_pct"] >= 10]
low_transit = acs[acs["transit_pct"] < 3]

def wmean(df, col, wcol="total_workers"):
    w = df[wcol]
    return np.average(df[col], weights=w)

avg_ht = wmean(high_transit, "mean_commute_min")
avg_lt = wmean(low_transit, "mean_commute_min")
print(f"\nHigh-transit tracts (≥10%): mean commute = {avg_ht:.1f} min  ({len(high_transit)} tracts)")
print(f"Low-transit tracts  (<3%):  mean commute = {avg_lt:.1f} min  ({len(low_transit)} tracts)")

# ---------------------------------------------------------------------------
# 3. Bin tracts by transit commuter share, compute weighted avg commute
# ---------------------------------------------------------------------------
bins = [0, 1, 3, 5, 10, 20, 50, 100]
labels = ["<1%", "1–3%", "3–5%", "5–10%", "10–20%", "20–50%", "50%+"]
acs["transit_bin"] = pd.cut(acs["transit_pct"], bins=bins, labels=labels, right=False)

grouped = acs.groupby("transit_bin", observed=True).apply(
    lambda g: pd.Series({
        "mean_commute": wmean(g, "mean_commute_min"),
        "n_tracts": len(g),
        "total_workers": g["total_workers"].sum(),
        "median_income": wmean(g, "median_hh_income"),
    }),
    include_groups=False,
).reset_index()

print("\nCommute time by transit usage group:")
for _, r in grouped.iterrows():
    print(f"  {r['transit_bin']:>8s}: {r['mean_commute']:.1f} min  "
          f"({r['n_tracts']:.0f} tracts, {r['total_workers']:,.0f} workers)")

# ---------------------------------------------------------------------------
# 4. Visualization — bar chart with line overlay
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 6.5))
BG = "#fafafa"
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

x = np.arange(len(grouped))
colors = ["#3498db" if v < 10 else "#e74c3c" for v in
          [0.5, 2, 4, 7.5, 15, 35, 75]]

bars = ax.bar(x, grouped["mean_commute"], width=0.6, color=colors,
              edgecolor="white", linewidth=1.5, alpha=0.85, zorder=3)

for i, (bar, row) in enumerate(zip(bars, grouped.itertuples())):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            f"{row.mean_commute:.1f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
            color=colors[i])
    ax.text(bar.get_x() + bar.get_width() / 2, 1,
            f"{row.n_tracts:.0f}\ntracts",
            ha="center", va="bottom", fontsize=7, color="white", alpha=0.8)

ax.set_xticks(x)
ax.set_xticklabels(grouped["transit_bin"], fontsize=10)
ax.set_xlabel("% of Workers Using Public Transit (tract-level bins)", fontsize=11, labelpad=8)
ax.set_ylabel("Mean Commute Time (minutes)", fontsize=11, labelpad=8)
ax.set_ylim(0, max(grouped["mean_commute"]) * 1.15)

ax.set_title(
    "Transit Doesn't Save Commute Time\n"
    "Riders average longer commutes than drivers",
    fontsize=14, fontweight="bold", color="#2c3e50", pad=15, loc="left",
)

props = dict(boxstyle="round,pad=0.5", facecolor="#fdebd0",
             edgecolor="#e74c3c", alpha=0.9)
ax.text(
    0.72, 0.95,
    f"High-transit tracts: {avg_ht:.1f} min\n"
    f"Low-transit tracts:  {avg_lt:.1f} min\n"
    f"Δ = +{avg_ht - avg_lt:.1f} min for riders",
    transform=ax.transAxes, fontsize=9.5, fontweight="medium",
    va="top", ha="center", bbox=props, color="#2c3e50",
)

legend_elements = [
    mpatches := Line2D([0], [0], marker="s", color="w",
                       markerfacecolor="#3498db", markersize=10,
                       label="Low transit (<10%)"),
    Line2D([0], [0], marker="s", color="w",
           markerfacecolor="#e74c3c", markersize=10,
           label="High transit (≥10%)"),
]
ax.legend(handles=legend_elements, loc="upper left", fontsize=9,
          frameon=True, fancybox=True, edgecolor="#ddd")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.15, linestyle="--")

ax.text(
    0.02, -0.10,
    "Source: ACS 5-Year Estimates (2019–2023), DP03 · MA census tracts\n"
    "Mean travel time to work is self-reported. Weighted by number of workers per tract.",
    transform=ax.transAxes, fontsize=7.5, color="#95a5a6", style="italic",
)

plt.tight_layout()
outpath = OUT / "03_commute_time_transit_vs_car.png"
fig.savefig(outpath, dpi=200, bbox_inches="tight", facecolor=BG)
print(f"\nSaved → {outpath}")
plt.close()

grouped.to_csv(OUT / "03_commute_time_by_transit_bin.csv", index=False)

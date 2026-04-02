"""
Income vs Commute Time — Higher Earners Commute Further
Low-income tracts: ~27.1 min avg commute. High-income: ~31.1 min.
Data: ACS DP03 (Selected Economic Characteristics), tract level.
      Median household income and mean commute time, self-reported.
      Binned by income bracket, averaged within each.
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

for col in ["DP03_0062E", "DP03_0025E", "DP03_0018E"]:
    acs[col] = pd.to_numeric(acs[col], errors="coerce")

acs = acs.rename(columns={
    "DP03_0062E": "median_income",
    "DP03_0025E": "mean_commute",
    "DP03_0018E": "total_workers",
})
acs = acs.dropna(subset=["median_income", "mean_commute", "total_workers"])
acs = acs[acs["total_workers"] > 50]
acs = acs[acs["median_income"] > 0]
print(f"Valid tracts: {len(acs)}")

# ---------------------------------------------------------------------------
# 2. Bin tracts by median household income
# ---------------------------------------------------------------------------
bins = [0, 35_000, 50_000, 75_000, 100_000, 150_000, 300_000]
labels = ["<$35k", "$35–50k", "$50–75k", "$75–100k", "$100–150k", "$150k+"]
acs["income_bin"] = pd.cut(acs["median_income"], bins=bins, labels=labels, right=False)

def wmean(df, col, w="total_workers"):
    mask = df[col].notna() & df[w].notna() & (df[w] > 0)
    if mask.sum() == 0:
        return np.nan
    return np.average(df.loc[mask, col], weights=df.loc[mask, w])

grouped = acs.groupby("income_bin", observed=True).apply(
    lambda g: pd.Series({
        "mean_commute": wmean(g, "mean_commute"),
        "avg_income": wmean(g, "median_income"),
        "n_tracts": len(g),
        "total_workers": g["total_workers"].sum(),
    }),
    include_groups=False,
).reset_index()

print("\nCommute time by income bracket:")
for _, r in grouped.iterrows():
    print(f"  {r['income_bin']:>12s}: {r['mean_commute']:.1f} min  "
          f"(avg income ${r['avg_income']:,.0f}, {r['n_tracts']:.0f} tracts)")

# ---------------------------------------------------------------------------
# 3. Visualization — slope chart with income brackets
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 6.5))
BG = "#fafafa"
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

x = np.arange(len(grouped))
gradient = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(grouped)))

bars = ax.bar(x, grouped["mean_commute"], width=0.55, color=gradient,
              edgecolor="white", linewidth=1.5, zorder=3)

ax.plot(x, grouped["mean_commute"], color="#2c3e50", linewidth=2.5,
        marker="o", markersize=8, markerfacecolor="white",
        markeredgecolor="#2c3e50", markeredgewidth=2, zorder=5)

for i, (bar, row) in enumerate(zip(bars, grouped.itertuples())):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.25,
            f"{row.mean_commute:.1f}",
            ha="center", va="bottom", fontsize=10.5, fontweight="bold",
            color="#2c3e50")
    ax.text(bar.get_x() + bar.get_width() / 2, 1,
            f"{row.n_tracts:.0f} tracts",
            ha="center", va="bottom", fontsize=7, color="white", alpha=0.8)

ax.set_xticks(x)
ax.set_xticklabels(grouped["income_bin"], fontsize=10, fontweight="medium")
ax.set_xlabel("Tract Median Household Income Bracket", fontsize=11, labelpad=8)
ax.set_ylabel("Mean Commute Time (minutes)", fontsize=11, labelpad=8)
ax.set_ylim(0, max(grouped["mean_commute"]) * 1.18)

ax.set_title(
    "Higher Earners Commute Further\n"
    "Low-income workers take nearby jobs — or can't afford the commute to distant ones",
    fontsize=14, fontweight="bold", color="#2c3e50", pad=15, loc="left",
)

low = grouped.iloc[0]["mean_commute"]
high = grouped.iloc[-1]["mean_commute"]
props = dict(boxstyle="round,pad=0.5", facecolor="#eaf2f8",
             edgecolor="#2980b9", alpha=0.9)
ax.text(
    0.75, 0.95,
    f"Low-income tracts: {low:.1f} min\n"
    f"High-income tracts: {high:.1f} min\n"
    f"Δ = +{high - low:.1f} min\n\n"
    "Caveat: correlation, not\n"
    "causation — multiple factors\n"
    "may explain this pattern.",
    transform=ax.transAxes, fontsize=8.5, va="top", ha="center",
    bbox=props, color="#2c3e50",
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.15, linestyle="--")

ax.text(
    0.02, -0.10,
    "Source: ACS 5-Year Estimates (2019–2023), DP03 · MA census tracts\n"
    "Tracts binned by median household income. Commute time weighted by workers per tract.",
    transform=ax.transAxes, fontsize=7.5, color="#95a5a6", style="italic",
)

plt.tight_layout()
outpath = OUT / "04_income_vs_commute_time.png"
fig.savefig(outpath, dpi=200, bbox_inches="tight", facecolor=BG)
print(f"\nSaved → {outpath}")
plt.close()

grouped.to_csv(OUT / "04_income_vs_commute_time.csv", index=False)

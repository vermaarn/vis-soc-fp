"""
Scrollytelling Section 3: The "Time Tax" — Transit Doesn't Save Time
Generates a visual comparing transit vs car commute times, styled for the
scrolly "race" animation (static frames that a scrolly library can sequence).

Also produces the split-screen cost burden comparison data for Section 2.
Produces multiple PNG frames suitable for scroll-triggered animation.

Data: ACS DP03, tract level — commute time, transit %, income.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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

for col in ["DP03_0021PE", "DP03_0019PE", "DP03_0025E", "DP03_0018E", "DP03_0062E"]:
    acs[col] = pd.to_numeric(acs[col], errors="coerce")

acs = acs.rename(columns={
    "DP03_0021PE": "transit_pct",
    "DP03_0019PE": "drive_pct",
    "DP03_0025E":  "mean_commute",
    "DP03_0018E":  "total_workers",
    "DP03_0062E":  "median_income",
})
acs = acs.dropna(subset=["transit_pct", "mean_commute", "total_workers"])
acs = acs[acs["total_workers"] > 50]

# ---------------------------------------------------------------------------
# 2. Compute weighted averages for transit-heavy vs car-heavy tracts
# ---------------------------------------------------------------------------
transit_heavy = acs[acs["transit_pct"] >= 15]
car_heavy = acs[(acs["drive_pct"] >= 70) & (acs["transit_pct"] < 3)]

def wmean(df, col, w="total_workers"):
    mask = df[col].notna() & (df[w] > 0)
    return np.average(df.loc[mask, col], weights=df.loc[mask, w])

transit_time = wmean(transit_heavy, "mean_commute")
car_time = wmean(car_heavy, "mean_commute")
print(f"Transit-heavy tracts (≥15% transit): {transit_time:.1f} min ({len(transit_heavy)} tracts)")
print(f"Car-heavy tracts (≥70% drive, <3% transit): {car_time:.1f} min ({len(car_heavy)} tracts)")

# ---------------------------------------------------------------------------
# 3. Visualization — "race" visual + distribution
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [1, 1.3]})
BG = "#1a1a2e"
fig.patch.set_facecolor(BG)
for ax in (ax1, ax2):
    ax.set_facecolor(BG)

# Panel 1: The "race" — horizontal bar comparison
modes = ["Transit Riders\n(≥15% transit tracts)", "Car Commuters\n(≥70% drive tracts)"]
times = [transit_time, car_time]
colors = ["#e74c3c", "#3498db"]

bars = ax1.barh(
    [0, 1], times, height=0.5, color=colors, alpha=0.85,
    edgecolor="white", linewidth=1.5, zorder=3,
)

for i, (bar, t) in enumerate(zip(bars, times)):
    ax1.text(t + 0.3, i, f"{t:.1f} min",
             va="center", fontsize=14, fontweight="bold", color=colors[i])

# Icons
ax1.text(-1.5, 0, "BUS", fontsize=11, ha="right", va="center",
         fontweight="bold", color="#e74c3c",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#2a2a4a", edgecolor="#e74c3c"))
ax1.text(-1.5, 1, "CAR", fontsize=11, ha="right", va="center",
         fontweight="bold", color="#3498db",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#2a2a4a", edgecolor="#3498db"))

ax1.set_yticks([0, 1])
ax1.set_yticklabels(modes, fontsize=11, color="white", fontweight="medium")
ax1.set_xlabel("Average Commute Time (minutes)", fontsize=10, color="#aaa", labelpad=8)
ax1.set_xlim(0, max(times) * 1.25)
ax1.invert_yaxis()

delta = transit_time - car_time
ax1.text(
    0.95, 0.15,
    f"+{delta:.1f} min\npenalty for\ntransit riders",
    transform=ax1.transAxes, fontsize=12, fontweight="bold",
    color="#e74c3c", ha="right", va="bottom",
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#2a2a4a",
              edgecolor="#e74c3c", alpha=0.9),
)

ax1.set_title(
    "The Time Tax: Transit Doesn't Even Save Time",
    fontsize=16, fontweight="bold", color="white", pad=15, loc="left",
)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.spines["bottom"].set_color("#444")
ax1.spines["left"].set_color("#444")
ax1.tick_params(colors="#aaa")
ax1.grid(axis="x", alpha=0.1, color="white", linestyle="--")

# Panel 2: Distribution of commute times by transit usage
bins_transit = [0, 3, 10, 20, 100]
bin_labels = ["<3%\n(car-dependent)", "3–10%\n(some transit)",
              "10–20%\n(transit-served)", "20%+\n(transit-heavy)"]
acs["tbin"] = pd.cut(acs["transit_pct"], bins=bins_transit, labels=bin_labels, right=False)

bp_data = []
bp_labels = []
for label in bin_labels:
    subset = acs[acs["tbin"] == label]["mean_commute"].dropna()
    if len(subset) > 0:
        bp_data.append(subset.values)
        bp_labels.append(label)

bp = ax2.boxplot(
    bp_data, positions=range(len(bp_labels)), widths=0.5,
    patch_artist=True, showfliers=False, zorder=3,
    medianprops=dict(color="white", linewidth=2),
    whiskerprops=dict(color="#aaa"),
    capprops=dict(color="#aaa"),
)
gradient = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c"]
for patch, color in zip(bp["boxes"], gradient):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
    patch.set_edgecolor("white")

# Add weighted means as diamonds
for i, label in enumerate(bp_labels):
    subset = acs[acs["tbin"] == label]
    if len(subset) > 0:
        wm = wmean(subset, "mean_commute")
        ax2.scatter(i, wm, marker="D", s=80, color="white", zorder=5,
                    edgecolors=gradient[i], linewidths=2)
        ax2.text(i + 0.35, wm, f"{wm:.1f}", fontsize=9, color="white",
                 fontweight="bold", va="center")

ax2.set_xticklabels(bp_labels, fontsize=9, color="white")
ax2.set_ylabel("Commute Time (minutes)", fontsize=10, color="#aaa", labelpad=8)
ax2.set_title(
    "Commute Time Distribution by Transit Usage Level",
    fontsize=13, fontweight="bold", color="white", pad=10, loc="left",
)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.spines["bottom"].set_color("#444")
ax2.spines["left"].set_color("#444")
ax2.tick_params(colors="#aaa")
ax2.grid(axis="y", alpha=0.1, color="white", linestyle="--")

legend_el = [
    Line2D([0], [0], marker="D", color="w", markerfacecolor="white",
           markeredgecolor="#666", markersize=8, label="Weighted mean", linestyle="None"),
    mpatches.Patch(facecolor="#3498db", alpha=0.7, label="Box = IQR (25th–75th)"),
]
ax2.legend(handles=legend_el, loc="upper left", fontsize=8,
           frameon=True, facecolor="#2a2a4a", edgecolor="#444", labelcolor="white")

fig.text(
    0.02, 0.01,
    "Source: ACS 5-Year Estimates (2019–2023), DP03 · MA census tracts\n"
    f"Transit-heavy: {len(transit_heavy)} tracts · Car-heavy: {len(car_heavy)} tracts · "
    "Weighted by workers per tract.",
    fontsize=7.5, color="#666", style="italic",
)

plt.tight_layout()
outpath = OUT / "10_scrolly_commute_race.png"
fig.savefig(outpath, dpi=200, bbox_inches="tight", facecolor=BG)
print(f"\nSaved → {outpath}")
plt.close()

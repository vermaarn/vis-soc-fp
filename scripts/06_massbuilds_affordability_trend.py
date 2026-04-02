"""
MassBuilds Affordability Trend: New Housing Affordability Peaked at 36% in 2019,
Dropped to 14% Today
Data: MassBuilds (March 2026) — 6,447 development projects across Greater Boston.
      Each record has total housing units (hu) and affordable units (affrd_unit).
      Grouped by completion year, compute affordable units as % of total.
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
# 1. Load MassBuilds
# ---------------------------------------------------------------------------
mb = pd.read_csv(DATA / "massbuilds-20260315.csv", low_memory=False)
print(f"Total projects: {len(mb)}")
print(f"Total housing units: {mb['hu'].sum():,.0f}")

mb["hu"] = pd.to_numeric(mb["hu"], errors="coerce").fillna(0)
mb["affrd_unit"] = pd.to_numeric(mb["affrd_unit"], errors="coerce").fillna(0)
mb["year_compl"] = pd.to_numeric(mb["year_compl"], errors="coerce")

has_units = mb[mb["hu"] > 0].copy()
print(f"Projects with housing units: {len(has_units)}")
print(f"Total affordable units: {has_units['affrd_unit'].sum():,.0f}")

# ---------------------------------------------------------------------------
# 2. Group by completion year
# ---------------------------------------------------------------------------
has_year = has_units[has_units["year_compl"].notna() & (has_units["year_compl"] >= 2010)].copy()
has_year["year"] = has_year["year_compl"].astype(int)

yearly = has_year.groupby("year").agg(
    total_units=("hu", "sum"),
    affordable_units=("affrd_unit", "sum"),
    n_projects=("hu", "count"),
).reset_index()
yearly["pct_affordable"] = yearly["affordable_units"] / yearly["total_units"] * 100

# Filter to years with meaningful data
yearly = yearly[yearly["total_units"] >= 100]

print("\nAffordability by year:")
for _, r in yearly.iterrows():
    print(f"  {r['year']:.0f}: {r['pct_affordable']:5.1f}% affordable  "
          f"({r['affordable_units']:,.0f}/{r['total_units']:,.0f} units, "
          f"{r['n_projects']:.0f} projects)")

# ---------------------------------------------------------------------------
# 3. Also analyze by project status
# ---------------------------------------------------------------------------
status_summary = has_units.groupby("status").agg(
    total_units=("hu", "sum"),
    affordable_units=("affrd_unit", "sum"),
    n_projects=("hu", "count"),
).reset_index()
status_summary["pct_affordable"] = (
    status_summary["affordable_units"] / status_summary["total_units"] * 100
)
print("\nBy project status:")
for _, r in status_summary.iterrows():
    print(f"  {r['status']:20s}: {r['pct_affordable']:5.1f}%  "
          f"({r['total_units']:,.0f} units)")

# ---------------------------------------------------------------------------
# 4. Visualization — dual axis: total units bar + affordability % line
# ---------------------------------------------------------------------------
fig, ax1 = plt.subplots(figsize=(12, 6.5))
BG = "#fafafa"
fig.patch.set_facecolor(BG)
ax1.set_facecolor(BG)

x = yearly["year"].values
bar_colors = ["#27ae60" if p >= 30 else "#f39c12" if p >= 20 else "#e74c3c"
              for p in yearly["pct_affordable"]]

bars = ax1.bar(x, yearly["total_units"], width=0.7, color="#3498db", alpha=0.35,
               edgecolor="white", linewidth=1, zorder=2, label="Total units")
ax1.bar(x, yearly["affordable_units"], width=0.7, color="#27ae60", alpha=0.7,
        edgecolor="white", linewidth=1, zorder=3, label="Affordable units")

ax1.set_xlabel("Completion Year", fontsize=11, labelpad=8)
ax1.set_ylabel("Housing Units", fontsize=11, color="#3498db", labelpad=8)
ax1.tick_params(axis="y", labelcolor="#3498db")

ax2 = ax1.twinx()
ax2.plot(x, yearly["pct_affordable"], color="#e74c3c", linewidth=3,
         marker="o", markersize=8, markerfacecolor="white",
         markeredgecolor="#e74c3c", markeredgewidth=2, zorder=5)

for yr, pct in zip(x, yearly["pct_affordable"]):
    ax2.text(yr, pct + 1.5, f"{pct:.0f}%",
             ha="center", fontsize=9, fontweight="bold", color="#e74c3c")

ax2.set_ylabel("% Affordable Units", fontsize=11, color="#e74c3c", labelpad=8)
ax2.tick_params(axis="y", labelcolor="#e74c3c")
ax2.set_ylim(0, max(yearly["pct_affordable"]) * 1.3)

peak_yr = yearly.loc[yearly["pct_affordable"].idxmax()]
latest = yearly.iloc[-1]
if peak_yr["year"] != latest["year"]:
    ax2.annotate(
        f"Peak: {peak_yr['pct_affordable']:.0f}%\n({peak_yr['year']:.0f})",
        xy=(peak_yr["year"], peak_yr["pct_affordable"]),
        xytext=(peak_yr["year"] - 2, peak_yr["pct_affordable"] + 8),
        fontsize=9, fontweight="bold", color="#c0392b",
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.5),
    )

ax1.set_title(
    "The New Development Mirage\n"
    "We're building more, but affordability has cratered",
    fontsize=14, fontweight="bold", color="#2c3e50", pad=15, loc="left",
)

props = dict(boxstyle="round,pad=0.5", facecolor="#fdebd0",
             edgecolor="#e74c3c", alpha=0.9)
ax1.text(
    0.98, 0.95,
    f"Affordability peaked at {peak_yr['pct_affordable']:.0f}%\n"
    f"in {peak_yr['year']:.0f} and has dropped\n"
    f"to {latest['pct_affordable']:.0f}% in {latest['year']:.0f}.\n"
    f"\nTotal: {has_units['hu'].sum():,.0f} units\n"
    f"Affordable: {has_units['affrd_unit'].sum():,.0f} units",
    transform=ax1.transAxes, fontsize=9, fontweight="medium",
    va="top", ha="right", bbox=props, color="#2c3e50",
)

lines1, labels1 = ax1.get_legend_handles_labels()
line2 = Line2D([0], [0], color="#e74c3c", linewidth=2, marker="o",
               markersize=6, label="% Affordable")
ax1.legend(handles=lines1 + [line2], loc="upper left", fontsize=9,
           frameon=True, fancybox=True, edgecolor="#ddd")

ax1.spines["top"].set_visible(False)
ax2.spines["top"].set_visible(False)
ax1.grid(axis="y", alpha=0.1, linestyle="--")

fig.text(
    0.02, -0.04,
    "Source: MassBuilds (March 2026, MAPC) — 6,447 development projects\n"
    "Affordable units = affrd_unit field. Includes proposed, under construction, and completed projects.",
    fontsize=7.5, color="#95a5a6", style="italic",
)

plt.tight_layout()
outpath = OUT / "06_massbuilds_affordability_trend.png"
fig.savefig(outpath, dpi=200, bbox_inches="tight", facecolor=BG)
print(f"\nSaved → {outpath}")
plt.close()

yearly.to_csv(OUT / "06_massbuilds_affordability_trend.csv", index=False)

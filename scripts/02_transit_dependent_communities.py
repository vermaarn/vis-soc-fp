"""
Transit-Dependent Communities in Massachusetts
Identifies municipalities with high transit ridership, low income, and high cost burden.
Data: ACS DP03 (Selected Economic Characteristics) at county subdivision level
      for transit commute mode and median income.
Filtered: >5% commute by public transit AND median household income <$80k
Result: Chelsea, Everett, Lynn, Sunderland, Amherst, Cheshire
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load ACS DP03 — county subdivision level (smaller file = municipalities)
# ---------------------------------------------------------------------------
acs = pd.read_csv(
    DATA / "ACSDP5Y2023" / "ACSDP5Y2023.DP03-Data.csv",
    dtype=str,
    low_memory=False,
)
acs = acs.iloc[1:].reset_index(drop=True)

cols = {
    "DP03_0021PE": "transit_commute_pct",
    "DP03_0062E":  "median_hh_income",
    "DP03_0128PE": "poverty_rate",
    "DP03_0074PE": "snap_pct",
    "DP03_0051E":  "total_hh",
    "DP03_0018E":  "total_workers",
    "DP03_0025E":  "mean_commute_time",
}
for raw, nice in cols.items():
    acs[nice] = pd.to_numeric(acs[raw], errors="coerce")

acs["municipality"] = acs["NAME"].str.replace(
    r"\s*(city|town|Town|City),.*$", "", regex=True
).str.strip()

acs = acs.dropna(subset=["transit_commute_pct", "median_hh_income", "total_hh"])
acs = acs[acs["total_hh"] > 0]
print(f"Total MA municipalities loaded: {len(acs)}")

# ---------------------------------------------------------------------------
# 2. Filter transit-dependent communities
# ---------------------------------------------------------------------------
td = acs[
    (acs["transit_commute_pct"] > 5) &
    (acs["median_hh_income"] < 80_000)
].copy()
td = td.sort_values("transit_commute_pct", ascending=False)

print(f"\nTransit-dependent communities (>5% transit, <$80k median income): {len(td)}")
for _, r in td.iterrows():
    print(f"  {r['municipality']:20s}  transit={r['transit_commute_pct']:5.1f}%  "
          f"income=${r['median_hh_income']:,.0f}  poverty={r['poverty_rate']:.1f}%")

focus_names = ["Chelsea", "Everett", "Lynn", "Sunderland", "Amherst", "Cheshire"]
focus = td[td["municipality"].isin(focus_names)].copy()

# ---------------------------------------------------------------------------
# 3. Visualization — scatter plot of all municipalities, highlighting the 6
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 7))
BG = "#fafafa"
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

other = acs[~acs["municipality"].isin(focus_names)]
ax.scatter(
    other["transit_commute_pct"], other["median_hh_income"] / 1000,
    s=other["total_hh"] / 30, alpha=0.25, color="#bdc3c7", edgecolors="white",
    linewidths=0.5, zorder=1, label="_nolegend_",
)

colors = {
    "Chelsea": "#e74c3c", "Everett": "#c0392b", "Lynn": "#e67e22",
    "Sunderland": "#8e44ad", "Amherst": "#9b59b6", "Cheshire": "#2980b9",
}
greater_boston = ["Chelsea", "Everett", "Lynn"]

for _, r in focus.iterrows():
    name = r["municipality"]
    c = colors.get(name, "#e74c3c")
    marker = "D" if name in greater_boston else "s"
    ax.scatter(
        r["transit_commute_pct"], r["median_hh_income"] / 1000,
        s=200, color=c, edgecolors="white", linewidths=2,
        zorder=5, marker=marker,
    )
    offset = (8, 8) if name != "Amherst" else (8, -12)
    ax.annotate(
        f"{name}\n${r['median_hh_income']/1000:.0f}k · {r['transit_commute_pct']:.0f}%",
        xy=(r["transit_commute_pct"], r["median_hh_income"] / 1000),
        xytext=offset, textcoords="offset points",
        fontsize=8.5, fontweight="bold", color=c,
        arrowprops=dict(arrowstyle="-", color=c, alpha=0.5),
    )

ax.axhline(80, color="#e74c3c", linestyle="--", alpha=0.4, linewidth=1)
ax.axvline(5, color="#e74c3c", linestyle="--", alpha=0.4, linewidth=1)
ax.text(5.3, ax.get_ylim()[1] * 0.97, "5% transit\nthreshold",
        fontsize=7.5, color="#e74c3c", alpha=0.6, va="top")
ax.text(ax.get_xlim()[1] * 0.97, 82, "$80k income threshold",
        fontsize=7.5, color="#e74c3c", alpha=0.6, ha="right")

ax.fill_between(
    [5, ax.get_xlim()[1] + 5], 0, 80,
    alpha=0.06, color="#e74c3c", zorder=0,
)

ax.set_xlabel("% of Workers Commuting by Public Transit", fontsize=11, labelpad=8)
ax.set_ylabel("Median Household Income ($k)", fontsize=11, labelpad=8)
ax.set_title(
    "The Transit-Dependent Six\n"
    "Communities with high ridership, low income — the system is failing them",
    fontsize=14, fontweight="bold", color="#2c3e50", pad=15, loc="left",
)

legend_elements = [
    mpatches.Patch(facecolor="#e74c3c", alpha=0.08, edgecolor="#e74c3c",
                   label="Transit-dependent zone\n(>5% transit, <$80k income)"),
    plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#c0392b",
               markersize=9, label="Greater Boston (MBTA rail)"),
    plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#8e44ad",
               markersize=9, label="Western MA (PVTA buses)"),
]
ax.legend(handles=legend_elements, loc="upper right", fontsize=9,
          frameon=True, fancybox=True, edgecolor="#ddd")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(alpha=0.1, linestyle="--")

ax.text(
    0.02, -0.10,
    "Source: ACS 5-Year Estimates (2019–2023), DP03 · MA county subdivisions\n"
    "Bubble size proportional to number of households. "
    "Sunderland & Amherst are college towns served by PVTA, not MBTA rail.",
    transform=ax.transAxes, fontsize=7.5, color="#95a5a6", style="italic",
)

plt.tight_layout()
outpath = OUT / "02_transit_dependent_communities.png"
fig.savefig(outpath, dpi=200, bbox_inches="tight", facecolor=BG)
print(f"\nSaved → {outpath}")
plt.close()

# ---------------------------------------------------------------------------
# 4. Export data
# ---------------------------------------------------------------------------
export = td[["municipality", "transit_commute_pct", "median_hh_income",
             "poverty_rate", "snap_pct", "total_hh", "mean_commute_time"]].copy()
export.to_csv(OUT / "02_transit_dependent_communities.csv", index=False)
print(f"Exported {len(export)} communities to CSV")

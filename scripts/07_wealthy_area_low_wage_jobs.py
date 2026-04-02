"""
The Service Worker Mismatch: ~150 Census Tracts with High Low-Wage Job
Concentrations in Wealthy Neighborhoods ($100k+ Median Income)
LODES WAC measures jobs located in a tract (workers may live anywhere).
ACS DP03 measures residents of that tract.
The mismatch IS the point: wealthy residents, served by low-wage workers
who commute in from elsewhere.

Data: LODES WAC (2022) for job wage mix + ACS DP03 for resident median income.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load LODES WAC — block-level jobs, aggregate to tracts
# ---------------------------------------------------------------------------
wac = pd.read_csv(DATA / "ma_wac_S000_JT00_2022.csv", dtype={"w_geocode": str})
wac["tract"] = wac["w_geocode"].str[:11]

tract_jobs = wac.groupby("tract").agg(
    total_jobs=("C000", "sum"),
    jobs_low=("CE01", "sum"),     # ≤$15k/yr
    jobs_mid=("CE02", "sum"),     # $15-40k/yr
    jobs_high=("CE03", "sum"),    # >$40k/yr
    retail=("CNS07", "sum"),
    food_accom=("CNS18", "sum"),
    healthcare=("CNS16", "sum"),
).reset_index()

tract_jobs = tract_jobs[tract_jobs["total_jobs"] >= 100]
tract_jobs["pct_low_wage"] = tract_jobs["jobs_low"] / tract_jobs["total_jobs"] * 100
print(f"Tracts with ≥100 jobs: {len(tract_jobs)}")

# ---------------------------------------------------------------------------
# 2. Load ACS DP03 — resident median income
# ---------------------------------------------------------------------------
acs = pd.read_csv(
    DATA / "ACSDP5Y2023-2" / "ACSDP5Y2023.DP03-Data.csv",
    dtype=str, low_memory=False,
)
acs = acs.iloc[1:].reset_index(drop=True)
acs["tract"] = acs["GEO_ID"].str.replace(r"^1400000US", "", regex=True)
acs["median_income"] = pd.to_numeric(acs["DP03_0062E"], errors="coerce")
acs["poverty_rate"] = pd.to_numeric(acs["DP03_0128PE"], errors="coerce")

merged = tract_jobs.merge(
    acs[["tract", "median_income", "poverty_rate", "NAME"]],
    on="tract", how="inner",
)
merged = merged.dropna(subset=["median_income"])
print(f"Merged tracts: {len(merged)}")

# ---------------------------------------------------------------------------
# 3. Identify mismatch tracts: high income + high low-wage job concentration
# ---------------------------------------------------------------------------
mismatch = merged[
    (merged["median_income"] >= 100_000) &
    (merged["pct_low_wage"] >= 26)
].copy()
mismatch = mismatch.sort_values("pct_low_wage", ascending=False)

print(f"\nMismatch tracts (≥$100k median income, ≥26% low-wage jobs): {len(mismatch)}")
print(f"Total low-wage jobs in these tracts: {mismatch['jobs_low'].sum():,.0f}")

top10 = mismatch.head(10)
print("\nTop 10 mismatch tracts:")
for _, r in top10.iterrows():
    name = r["NAME"][:50] if pd.notna(r["NAME"]) else r["tract"]
    print(f"  {name:50s}  income=${r['median_income']:,.0f}  "
          f"low-wage={r['pct_low_wage']:.1f}%  jobs={r['total_jobs']:,.0f}")

# ---------------------------------------------------------------------------
# 4. Visualization — scatter of all tracts, highlight mismatch
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 7))
BG = "#fafafa"
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

non_mismatch = merged[~merged["tract"].isin(mismatch["tract"])]
ax.scatter(
    non_mismatch["median_income"] / 1000, non_mismatch["pct_low_wage"],
    s=non_mismatch["total_jobs"] / 100, alpha=0.15, color="#bdc3c7",
    edgecolors="none", zorder=1,
)

ax.scatter(
    mismatch["median_income"] / 1000, mismatch["pct_low_wage"],
    s=mismatch["total_jobs"] / 50, alpha=0.7, color="#f1c40f",
    edgecolors="#e67e22", linewidths=1, zorder=4,
)

ax.axhline(15, color="#e74c3c", linestyle="--", alpha=0.4, linewidth=1)
ax.axvline(100, color="#e74c3c", linestyle="--", alpha=0.4, linewidth=1)

ax.fill_between(
    [100, ax.get_xlim()[1] + 50 if ax.get_xlim()[1] > 250 else 300],
    15, ax.get_ylim()[1] + 10 if ax.get_ylim()[1] > 50 else 60,
    alpha=0.06, color="#f1c40f", zorder=0,
)

ax.set_xlabel("Resident Median Household Income ($k)", fontsize=11, labelpad=8)
ax.set_ylabel("% of Jobs That Are Low-Wage (≤$15k/yr)", fontsize=11, labelpad=8)
ax.set_title(
    "The Wealthy Neighborhood Mismatch\n"
    f"{len(mismatch)} tracts where $100k+ residents rely on low-wage workers who can't afford to live there",
    fontsize=14, fontweight="bold", color="#2c3e50", pad=15, loc="left",
)

props = dict(boxstyle="round,pad=0.5", facecolor="#fef9e7",
             edgecolor="#f39c12", alpha=0.9)
ax.text(
    0.98, 0.95,
    f"{len(mismatch)} mismatch tracts\n"
    f"{mismatch['jobs_low'].sum():,.0f} low-wage jobs\n"
    f"in neighborhoods where\n"
    f"median income ≥ $100k\n\n"
    "LODES = jobs located here\n"
    "ACS = people living here\n"
    "Different populations → the mismatch",
    transform=ax.transAxes, fontsize=8.5, va="top", ha="right",
    bbox=props, color="#2c3e50",
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(alpha=0.1, linestyle="--")

ax.text(
    0.02, -0.10,
    "Source: LEHD LODES WAC (2022) for job counts · ACS DP03 (2019–2023) for resident income\n"
    "Low-wage = earning ≤$15k/yr. Tracts filtered to ≥100 total jobs. "
    "Bubble size proportional to total jobs in tract.",
    transform=ax.transAxes, fontsize=7.5, color="#95a5a6", style="italic",
)

plt.tight_layout()
outpath = OUT / "07_wealthy_area_low_wage_jobs.png"
fig.savefig(outpath, dpi=200, bbox_inches="tight", facecolor=BG)
print(f"\nSaved → {outpath}")
plt.close()

export = mismatch[["tract", "NAME", "median_income", "pct_low_wage",
                    "total_jobs", "jobs_low", "retail", "food_accom",
                    "healthcare"]].copy()
export.to_csv(OUT / "07_wealthy_area_low_wage_jobs.csv", index=False)
print(f"Exported {len(export)} mismatch tracts to CSV")

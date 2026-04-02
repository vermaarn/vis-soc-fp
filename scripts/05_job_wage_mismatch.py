"""
Job-Wage Mismatch: 70% of jobs in high-transit areas are high-wage ($40k+)
Finance & professional services cluster near the T; retail & food service
jobs that low-income workers hold are in car-dependent suburbs.

Data: LODES WAC (2022) — actual jobs at census block level, aggregated to tracts.
      ACS DP03 — tract-level transit commuter percentage.
      High-transit = tracts where >10% commute by public transit.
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
# 1. Load LODES WAC — block-level jobs, aggregate to tracts
# ---------------------------------------------------------------------------
wac = pd.read_csv(DATA / "ma_wac_S000_JT00_2022.csv", dtype={"w_geocode": str})
wac["tract"] = wac["w_geocode"].str[:11]

# Wage categories: CD01 = ≤$15k, CD02 = $15-40k, CD03 = >$40k
tract_jobs = wac.groupby("tract").agg(
    total_jobs=("C000", "sum"),
    jobs_low=("CE01", "sum"),     # ≤$15k/yr
    jobs_mid=("CE02", "sum"),     # $15k-$40k/yr
    jobs_high=("CE03", "sum"),    # >$40k/yr
    # Industry sectors
    retail=("CNS07", "sum"),           # Retail Trade
    food_accom=("CNS18", "sum"),       # Accommodation & Food Services
    finance=("CNS10", "sum"),          # Finance & Insurance
    professional=("CNS12", "sum"),     # Professional/Scientific/Technical
    healthcare=("CNS16", "sum"),       # Health Care
    education=("CNS15", "sum"),        # Educational Services
    public_admin=("CNS20", "sum"),     # Public Administration
    manufacturing=("CNS05", "sum"),    # Manufacturing
    construction=("CNS04", "sum"),     # Construction
    info=("CNS09", "sum"),             # Information
).reset_index()

print(f"Tracts with jobs: {len(tract_jobs)}")
print(f"Total jobs in MA: {tract_jobs['total_jobs'].sum():,.0f}")

# ---------------------------------------------------------------------------
# 2. Load ACS DP03 — get transit commute % per tract
# ---------------------------------------------------------------------------
acs = pd.read_csv(
    DATA / "ACSDP5Y2023-2" / "ACSDP5Y2023.DP03-Data.csv",
    dtype=str, low_memory=False,
)
acs = acs.iloc[1:].reset_index(drop=True)
acs["tract"] = acs["GEO_ID"].str.replace(r"^1400000US", "", regex=True)
acs["transit_pct"] = pd.to_numeric(acs["DP03_0021PE"], errors="coerce")

merged = tract_jobs.merge(acs[["tract", "transit_pct"]], on="tract", how="inner")
merged = merged[merged["total_jobs"] >= 10]  # filter tiny tracts
print(f"Merged tracts: {len(merged)}")

# ---------------------------------------------------------------------------
# 3. Classify tracts
# ---------------------------------------------------------------------------
high_transit = merged[merged["transit_pct"] >= 10]
low_transit = merged[merged["transit_pct"] < 3]

def compute_stats(df, label):
    total = df["total_jobs"].sum()
    pct_high = df["jobs_high"].sum() / total * 100
    pct_mid = df["jobs_mid"].sum() / total * 100
    pct_low = df["jobs_low"].sum() / total * 100
    print(f"\n{label} ({len(df)} tracts, {total:,.0f} jobs):")
    print(f"  High-wage (>$40k): {pct_high:.1f}%")
    print(f"  Mid-wage ($15-40k): {pct_mid:.1f}%")
    print(f"  Low-wage (≤$15k): {pct_low:.1f}%")
    sectors = {
        "Finance": df["finance"].sum(),
        "Professional": df["professional"].sum(),
        "Healthcare": df["healthcare"].sum(),
        "Education": df["education"].sum(),
        "Retail": df["retail"].sum(),
        "Food/Accom": df["food_accom"].sum(),
        "Manufacturing": df["manufacturing"].sum(),
        "Construction": df["construction"].sum(),
    }
    print("  Top sectors:")
    for s, v in sorted(sectors.items(), key=lambda x: -x[1])[:6]:
        print(f"    {s:15s}: {v:>8,}  ({v/total*100:.1f}%)")
    return {"pct_high": pct_high, "pct_mid": pct_mid, "pct_low": pct_low,
            "total": total, "n_tracts": len(df), **sectors}

ht_stats = compute_stats(high_transit, "High-transit tracts (≥10% transit)")
lt_stats = compute_stats(low_transit, "Low-transit tracts (<3% transit)")

# ---------------------------------------------------------------------------
# 4. Visualization — stacked bar + industry comparison
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={"width_ratios": [1, 1.3]})
BG = "#fafafa"
fig.patch.set_facecolor(BG)
for ax in (ax1, ax2):
    ax.set_facecolor(BG)

# Panel 1: Wage distribution comparison
categories = ["High-transit\n(≥10% transit)", "Low-transit\n(<3% transit)"]
high_wages = [ht_stats["pct_high"], lt_stats["pct_high"]]
mid_wages = [ht_stats["pct_mid"], lt_stats["pct_mid"]]
low_wages = [ht_stats["pct_low"], lt_stats["pct_low"]]

x = np.arange(2)
w = 0.45

ax1.barh(x, high_wages, height=w, color="#27ae60", label=">$40k/yr", zorder=3)
ax1.barh(x, mid_wages, height=w, left=high_wages, color="#f39c12", label="$15–40k/yr", zorder=3)
cum = [h + m for h, m in zip(high_wages, mid_wages)]
ax1.barh(x, low_wages, height=w, left=cum, color="#e74c3c", label="≤$15k/yr", zorder=3)

for i in range(2):
    ax1.text(high_wages[i] / 2, x[i], f"{high_wages[i]:.0f}%",
             ha="center", va="center", fontsize=10, fontweight="bold", color="white")
    ax1.text(high_wages[i] + mid_wages[i] / 2, x[i], f"{mid_wages[i]:.0f}%",
             ha="center", va="center", fontsize=9, color="white")

ax1.set_yticks(x)
ax1.set_yticklabels(categories, fontsize=10, fontweight="medium")
ax1.set_xlabel("% of Jobs", fontsize=10)
ax1.set_title("Job Wage Distribution", fontsize=12, fontweight="bold",
              color="#2c3e50", pad=10)
ax1.legend(loc="lower right", fontsize=8.5, frameon=True, edgecolor="#ddd")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.set_xlim(0, 105)

# Panel 2: Industry sector comparison
sectors_compare = ["Finance", "Professional", "Healthcare", "Education",
                   "Retail", "Food/Accom"]
ht_vals = [ht_stats[s] / ht_stats["total"] * 100 for s in sectors_compare]
lt_vals = [lt_stats[s] / lt_stats["total"] * 100 for s in sectors_compare]

y = np.arange(len(sectors_compare))
bw = 0.35
ax2.barh(y + bw/2, ht_vals, height=bw, color="#e74c3c", alpha=0.85,
         label="High-transit", zorder=3)
ax2.barh(y - bw/2, lt_vals, height=bw, color="#3498db", alpha=0.85,
         label="Low-transit", zorder=3)

for i, (hv, lv) in enumerate(zip(ht_vals, lt_vals)):
    ax2.text(max(hv, lv) + 0.5, y[i], f"{hv:.1f}% vs {lv:.1f}%",
             va="center", fontsize=7.5, color="#7f8c8d")

ax2.set_yticks(y)
ax2.set_yticklabels(sectors_compare, fontsize=10)
ax2.set_xlabel("% of Total Jobs in Area", fontsize=10)
ax2.set_title("Industry Mix: Near Transit vs Suburbs", fontsize=12,
              fontweight="bold", color="#2c3e50", pad=10)
ax2.legend(loc="lower right", fontsize=8.5, frameon=True, edgecolor="#ddd")
ax2.spines["top"].set_visible(False)
ax2.spines["left"].set_visible(False)
ax2.yaxis.tick_right()
ax2.yaxis.set_label_position("right")
ax2.grid(axis="x", alpha=0.15, linestyle="--")

fig.suptitle(
    "The Job Mismatch: High-Wage Jobs Cluster Near Transit,\n"
    "Service Jobs Scatter to Car-Dependent Suburbs",
    fontsize=14, fontweight="bold", color="#2c3e50", y=1.02,
)

fig.text(
    0.02, -0.04,
    "Source: LEHD LODES WAC (2022) — actual job counts at census block, aggregated to tract · "
    "ACS DP03 for transit commute %\n"
    f"High-transit: {ht_stats['n_tracts']} tracts, {ht_stats['total']:,.0f} jobs · "
    f"Low-transit: {lt_stats['n_tracts']} tracts, {lt_stats['total']:,.0f} jobs",
    fontsize=7.5, color="#95a5a6", style="italic",
)

plt.tight_layout()
outpath = OUT / "05_job_wage_mismatch.png"
fig.savefig(outpath, dpi=200, bbox_inches="tight", facecolor=BG)
print(f"\nSaved → {outpath}")
plt.close()

# Export summary
summary = pd.DataFrame({
    "metric": ["pct_high_wage", "pct_mid_wage", "pct_low_wage",
               "total_jobs", "n_tracts"],
    "high_transit": [ht_stats["pct_high"], ht_stats["pct_mid"], ht_stats["pct_low"],
                     ht_stats["total"], ht_stats["n_tracts"]],
    "low_transit": [lt_stats["pct_high"], lt_stats["pct_mid"], lt_stats["pct_low"],
                    lt_stats["total"], lt_stats["n_tracts"]],
})
summary.to_csv(OUT / "05_job_wage_mismatch.csv", index=False)

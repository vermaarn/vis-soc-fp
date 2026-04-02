"""
Transit-Adjacent Development Analysis
50% of housing units within 0.5 miles of rail transit, but affordability declining.
Transit-adjacent devs average ~95 units vs ~70 far away — larger but not more affordable.

Data: MassBuilds (March 2026) — 6,447 developments with lat/lon, unit counts, affordability.
      MBTA GTFS stops.txt — rail station locations (route_type 0,1,2 = light rail, subway, CR).
      Haversine distance from each development to nearest rail station.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from math import radians, sin, cos, sqrt, atan2

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Haversine distance
# ---------------------------------------------------------------------------
def haversine(lat1, lon1, lat2, lon2):
    R = 3958.8  # miles
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))

# ---------------------------------------------------------------------------
# 1. Load MBTA GTFS — rail stations only
# ---------------------------------------------------------------------------
stops = pd.read_csv(DATA / "MBTA_GTFS" / "stops.txt")
routes = pd.read_csv(DATA / "MBTA_GTFS" / "routes.txt")

rail_route_ids = routes[routes["route_type"].isin([0, 1, 2])]["route_id"].tolist()

trips = pd.read_csv(DATA / "MBTA_GTFS" / "trips.txt", usecols=["route_id", "trip_id"])
rail_trips = trips[trips["route_id"].isin(rail_route_ids)]

stop_times = pd.read_csv(
    DATA / "MBTA_GTFS" / "stop_times.txt",
    usecols=["trip_id", "stop_id"],
    dtype={"stop_id": str},
)
rail_stop_ids = stop_times[stop_times["trip_id"].isin(rail_trips["trip_id"])]["stop_id"].unique()

parent_stations = stops[
    (stops["stop_id"].isin(rail_stop_ids)) |
    (stops["location_type"] == 1)
].copy()

# Use parent stations where available
parent_stations = parent_stations.dropna(subset=["stop_lat", "stop_lon"])
parent_stations = parent_stations[parent_stations["stop_lat"] != 0]

# Deduplicate to parent stations
station_locs = parent_stations.drop_duplicates(subset=["stop_name"])[
    ["stop_name", "stop_lat", "stop_lon"]
].reset_index(drop=True)
print(f"Rail stations: {len(station_locs)}")

# ---------------------------------------------------------------------------
# 2. Load MassBuilds
# ---------------------------------------------------------------------------
mb = pd.read_csv(DATA / "massbuilds-20260315.csv", low_memory=False)
mb["hu"] = pd.to_numeric(mb["hu"], errors="coerce").fillna(0)
mb["affrd_unit"] = pd.to_numeric(mb["affrd_unit"], errors="coerce").fillna(0)
mb["latitude"] = pd.to_numeric(mb["latitude"], errors="coerce")
mb["longitude"] = pd.to_numeric(mb["longitude"], errors="coerce")

has_loc = mb.dropna(subset=["latitude", "longitude"])
has_units = has_loc[has_loc["hu"] > 0].copy()
print(f"Developments with location + housing units: {len(has_units)}")

# ---------------------------------------------------------------------------
# 3. Compute distance to nearest rail station for each development
# ---------------------------------------------------------------------------
station_coords = station_locs[["stop_lat", "stop_lon"]].values

def nearest_station_dist(lat, lon):
    dists = [haversine(lat, lon, slat, slon) for slat, slon in station_coords]
    return min(dists)

has_units["dist_to_rail"] = has_units.apply(
    lambda r: nearest_station_dist(r["latitude"], r["longitude"]), axis=1
)
print(f"Distance range: {has_units['dist_to_rail'].min():.2f} – "
      f"{has_units['dist_to_rail'].max():.2f} miles")

# ---------------------------------------------------------------------------
# 4. Classify by distance bands
# ---------------------------------------------------------------------------
dist_bins = [0, 0.25, 0.5, 1.0, 2.0, 3.0, 100]
dist_labels = ["<0.25mi", "0.25-0.5mi", "0.5-1mi", "1-2mi", "2-3mi", "3+mi"]
has_units["dist_band"] = pd.cut(
    has_units["dist_to_rail"], bins=dist_bins, labels=dist_labels, right=False,
)

summary = has_units.groupby("dist_band", observed=True).agg(
    n_projects=("hu", "count"),
    total_units=("hu", "sum"),
    affordable_units=("affrd_unit", "sum"),
    avg_units=("hu", "mean"),
    avg_affordable=("affrd_unit", "mean"),
).reset_index()
summary["pct_affordable"] = summary["affordable_units"] / summary["total_units"] * 100

print("\nDevelopment by distance to rail:")
for _, r in summary.iterrows():
    print(f"  {r['dist_band']:>12s}: {r['n_projects']:4.0f} projects, "
          f"{r['total_units']:>7,.0f} units, "
          f"{r['pct_affordable']:5.1f}% affordable, "
          f"avg {r['avg_units']:.0f} units/project")

# Near transit aggregates
near = has_units[has_units["dist_to_rail"] <= 0.5]
far = has_units[has_units["dist_to_rail"] > 3.0]
pct_near = near["hu"].sum() / has_units["hu"].sum() * 100
print(f"\nWithin 0.5mi: {pct_near:.0f}% of all housing units")
print(f"Near transit avg: {near['hu'].mean():.0f} units, far: {far['hu'].mean():.0f} units")

# ---------------------------------------------------------------------------
# 5. Visualization — two panels: distance distribution + affordability by band
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5))
BG = "#fafafa"
fig.patch.set_facecolor(BG)
for ax in (ax1, ax2):
    ax.set_facecolor(BG)

# Panel 1: Units by distance band
x = np.arange(len(summary))
ax1.bar(x, summary["total_units"], width=0.6, color="#3498db", alpha=0.7,
        edgecolor="white", linewidth=1.5, zorder=3)
for i, (xi, r) in enumerate(zip(x, summary.itertuples())):
    ax1.text(xi, r.total_units + 500, f"{r.total_units:,.0f}",
             ha="center", fontsize=8.5, fontweight="bold", color="#2c3e50")
    ax1.text(xi, r.total_units / 2, f"{r.n_projects:.0f}\nproj",
             ha="center", fontsize=7, color="white", alpha=0.8)

ax1.set_xticks(x)
ax1.set_xticklabels(summary["dist_band"], fontsize=9)
ax1.set_xlabel("Distance to Nearest Rail Station", fontsize=10, labelpad=8)
ax1.set_ylabel("Total Housing Units", fontsize=10, labelpad=8)
ax1.set_title("Housing Clusters Near Transit", fontsize=12,
              fontweight="bold", color="#2c3e50", pad=10)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(axis="y", alpha=0.1, linestyle="--")

# Panel 2: Affordability % by distance band
colors2 = ["#27ae60" if p >= 20 else "#f39c12" if p >= 10 else "#e74c3c"
           for p in summary["pct_affordable"]]
ax2.bar(x, summary["pct_affordable"], width=0.6, color=colors2, alpha=0.8,
        edgecolor="white", linewidth=1.5, zorder=3)
for i, (xi, r) in enumerate(zip(x, summary.itertuples())):
    ax2.text(xi, r.pct_affordable + 0.5, f"{r.pct_affordable:.1f}%",
             ha="center", fontsize=9, fontweight="bold", color=colors2[i])

ax2.set_xticks(x)
ax2.set_xticklabels(summary["dist_band"], fontsize=9)
ax2.set_xlabel("Distance to Nearest Rail Station", fontsize=10, labelpad=8)
ax2.set_ylabel("% Affordable Units", fontsize=10, labelpad=8)
ax2.set_title("Affordability Doesn't Follow Proximity", fontsize=12,
              fontweight="bold", color="#2c3e50", pad=10)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.grid(axis="y", alpha=0.1, linestyle="--")

fig.suptitle(
    f"Transit-Adjacent Development: {pct_near:.0f}% of Units Within 0.5mi of Rail,\n"
    "But Proximity Doesn't Guarantee Affordability",
    fontsize=14, fontweight="bold", color="#2c3e50", y=1.02,
)

fig.text(
    0.02, -0.04,
    "Source: MassBuilds (March 2026) + MBTA GTFS rail stations\n"
    f"Distance computed via haversine from each of {len(has_units):,} developments "
    f"to nearest of {len(station_locs)} rail stations.",
    fontsize=7.5, color="#95a5a6", style="italic",
)

plt.tight_layout()
outpath = OUT / "08_transit_adjacent_development.png"
fig.savefig(outpath, dpi=200, bbox_inches="tight", facecolor=BG)
print(f"\nSaved → {outpath}")
plt.close()

summary.to_csv(OUT / "08_transit_adjacent_development.csv", index=False)

# Also export enriched MassBuilds with distance
export = has_units[["name", "municipal", "status", "hu", "affrd_unit",
                    "latitude", "longitude", "dist_to_rail", "dist_band",
                    "year_compl"]].copy()
export.to_csv(OUT / "08_massbuilds_with_transit_dist.csv", index=False)
print(f"Exported enriched MassBuilds ({len(export)} rows)")

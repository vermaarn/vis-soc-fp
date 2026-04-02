"""
Scrollytelling Section 3/4: Job Geography Heatmap
High-wage jobs cluster near transit (downtown core), while low-wage retail
and food service jobs scatter into car-dependent suburbs.

Produces a two-panel geographic scatter showing where high-wage vs low-wage
jobs are physically located in Greater Boston.

Data: LODES WAC (2022) — block-level job counts with wage categories.
      MBTA GTFS — rail station overlay.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load LODES WAC — keep block-level for spatial precision
# ---------------------------------------------------------------------------
wac = pd.read_csv(DATA / "ma_wac_S000_JT00_2022.csv", dtype={"w_geocode": str})

# We need block lat/lon. LODES doesn't include coordinates directly,
# so derive approximate coordinates from the census block FIPS code.
# Use tract-level centroid from ACS as proxy.
wac["tract"] = wac["w_geocode"].str[:11]

tract_agg = wac.groupby("tract").agg(
    total_jobs=("C000", "sum"),
    jobs_low=("CE01", "sum"),
    jobs_high=("CE03", "sum"),
    retail=("CNS07", "sum"),
    food_accom=("CNS18", "sum"),
    finance=("CNS10", "sum"),
    professional=("CNS12", "sum"),
).reset_index()
tract_agg["pct_high"] = tract_agg["jobs_high"] / tract_agg["total_jobs"] * 100
tract_agg["pct_low"] = tract_agg["jobs_low"] / tract_agg["total_jobs"] * 100

# ---------------------------------------------------------------------------
# 2. Load pre-computed tract demographics (has GEOID with coordinates proxy)
#    Actually, load the census_tracts.geojson for coordinates
#    Fallback: use the ACS demographics CSV which has tract IDs
# ---------------------------------------------------------------------------
demo = pd.read_csv(OUT / "acs_demographics.csv")
demo["tract"] = demo["GEOID"].str.replace(r"^14000US", "", regex=True)

merged = tract_agg.merge(demo[["tract", "NAME"]], on="tract", how="inner")

# Extract approximate lat/lon from tract name or use a geojson
# For simplicity, use the census tract geojson if available
import json

geojson_path = OUT / "census_tracts.geojson"
if geojson_path.exists():
    with open(geojson_path) as f:
        gj = json.load(f)
    centroids = {}
    for feat in gj["features"]:
        geoid = feat["properties"].get("GEOID", "")
        tract_id = geoid.replace("14000US", "") if "14000US" in geoid else geoid
        coords = feat["geometry"]["coordinates"]
        if feat["geometry"]["type"] == "Polygon":
            all_pts = coords[0]
        elif feat["geometry"]["type"] == "MultiPolygon":
            all_pts = [pt for poly in coords for ring in poly for pt in ring]
        else:
            continue
        lons = [p[0] for p in all_pts]
        lats = [p[1] for p in all_pts]
        centroids[tract_id] = (np.mean(lats), np.mean(lons))

    merged["lat"] = merged["tract"].map(lambda t: centroids.get(t, (np.nan, np.nan))[0])
    merged["lon"] = merged["tract"].map(lambda t: centroids.get(t, (np.nan, np.nan))[1])
    merged = merged.dropna(subset=["lat", "lon"])
    print(f"Tracts with coordinates: {len(merged)}")
else:
    print("WARNING: census_tracts.geojson not found. Generating without geographic plot.")
    merged["lat"] = np.nan
    merged["lon"] = np.nan

# ---------------------------------------------------------------------------
# 3. Load MBTA rail stations for overlay
# ---------------------------------------------------------------------------
stops = pd.read_csv(DATA / "MBTA_GTFS" / "stops.txt")
routes = pd.read_csv(DATA / "MBTA_GTFS" / "routes.txt")
rail_routes = routes[routes["route_type"].isin([0, 1, 2])]
trips = pd.read_csv(DATA / "MBTA_GTFS" / "trips.txt", usecols=["route_id", "trip_id"])
rail_trips = trips[trips["route_id"].isin(rail_routes["route_id"])]
stop_times = pd.read_csv(DATA / "MBTA_GTFS" / "stop_times.txt",
                         usecols=["trip_id", "stop_id"], dtype={"stop_id": str})
rail_stop_ids = stop_times[stop_times["trip_id"].isin(rail_trips["trip_id"])]["stop_id"].unique()
rail_stops = stops[stops["stop_id"].isin(rail_stop_ids)].drop_duplicates("stop_name")

# ---------------------------------------------------------------------------
# 4. Visualization — two-panel heatmap: high-wage vs low-wage job geography
# ---------------------------------------------------------------------------
has_coords = merged.dropna(subset=["lat", "lon"])
has_coords = has_coords[has_coords["total_jobs"] >= 50]

# Focus on Greater Boston
boston = has_coords[
    (has_coords["lat"].between(42.2, 42.55)) &
    (has_coords["lon"].between(-71.25, -70.85))
]

if len(boston) < 10:
    print("Not enough tracts with coordinates for geographic plot.")
    print("Generating summary statistics only.")
else:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    DARK = "#1a1a2e"
    fig.patch.set_facecolor(DARK)
    for ax in (ax1, ax2):
        ax.set_facecolor(DARK)

    # Panel 1: High-wage job concentration
    sc1 = ax1.scatter(
        boston["lon"], boston["lat"],
        c=boston["pct_high"], cmap="YlOrRd",
        s=boston["total_jobs"] / 30, alpha=0.7,
        edgecolors="none", zorder=3,
        vmin=30, vmax=90,
    )
    ax1.scatter(
        rail_stops["stop_lon"], rail_stops["stop_lat"],
        s=8, color="cyan", alpha=0.5, zorder=4, edgecolors="none",
    )
    cb1 = fig.colorbar(sc1, ax=ax1, shrink=0.6, label="% High-Wage Jobs (>$40k)")
    cb1.ax.yaxis.label.set_color("white")
    cb1.ax.tick_params(colors="white")
    ax1.set_title("High-Wage Jobs Cluster\nNear Transit Stations",
                  fontsize=13, fontweight="bold", color="white", pad=10)
    ax1.set_axis_off()

    # Panel 2: Low-wage job concentration
    sc2 = ax2.scatter(
        boston["lon"], boston["lat"],
        c=boston["pct_low"], cmap="YlOrRd",
        s=boston["total_jobs"] / 30, alpha=0.7,
        edgecolors="none", zorder=3,
        vmin=5, vmax=40,
    )
    ax2.scatter(
        rail_stops["stop_lon"], rail_stops["stop_lat"],
        s=8, color="cyan", alpha=0.5, zorder=4, edgecolors="none",
    )
    cb2 = fig.colorbar(sc2, ax=ax2, shrink=0.6, label="% Low-Wage Jobs (≤$15k)")
    cb2.ax.yaxis.label.set_color("white")
    cb2.ax.tick_params(colors="white")
    ax2.set_title("Low-Wage Jobs Scatter\nInto Car-Dependent Suburbs",
                  fontsize=13, fontweight="bold", color="white", pad=10)
    ax2.set_axis_off()

    for ax in (ax1, ax2):
        ax.set_xlim(-71.22, -70.88)
        ax.set_ylim(42.22, 42.52)

    fig.suptitle(
        "The Job Geography Mismatch\n"
        "Finance clusters at the T stops; retail scatters to the suburbs",
        fontsize=15, fontweight="bold", color="white", y=1.01,
    )

    fig.text(
        0.02, 0.01,
        "Source: LEHD LODES WAC (2022) aggregated to census tracts · "
        "MBTA rail stations (cyan dots)\n"
        "Bubble size proportional to total jobs. Greater Boston view.",
        fontsize=7.5, color="#666", style="italic",
    )

    plt.tight_layout()
    outpath = OUT / "11_scrolly_job_heatmap.png"
    fig.savefig(outpath, dpi=200, bbox_inches="tight", facecolor=DARK)
    print(f"\nSaved → {outpath}")
    plt.close()

# ---------------------------------------------------------------------------
# 5. Export tract-level job data
# ---------------------------------------------------------------------------
export = merged[["tract", "NAME", "total_jobs", "jobs_low", "jobs_high",
                 "pct_low", "pct_high", "retail", "food_accom",
                 "finance", "professional"]].copy()
export.to_csv(OUT / "11_tract_job_geography.csv", index=False)
print(f"Exported {len(export)} tracts to CSV")

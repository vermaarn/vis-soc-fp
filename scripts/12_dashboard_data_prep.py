"""
Dashboard Data Preparation
Prepares all data layers for the interactive exploration dashboard:
  1. Job layer: LODES WAC jobs by industry and wage, with coordinates
  2. Transit layer: MBTA GTFS stops with line and frequency info
  3. Development layer: MassBuilds with unit counts, affordability, status
  4. Neighborhood context: ACS DP03 tract-level income, poverty, commute

Outputs JSON files optimized for web dashboard consumption.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from math import radians, sin, cos, sqrt, atan2

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "outputs" / "dashboard"
OUT.mkdir(parents=True, exist_ok=True)

def haversine(lat1, lon1, lat2, lon2):
    R = 3958.8
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))

# ===================================================================
# LAYER 1: Transit Stops with Line and Frequency
# ===================================================================
print("=== Layer 1: Transit Stops ===")
stops = pd.read_csv(DATA / "MBTA_GTFS" / "stops.txt")
routes = pd.read_csv(DATA / "MBTA_GTFS" / "routes.txt")
trips = pd.read_csv(DATA / "MBTA_GTFS" / "trips.txt",
                    usecols=["route_id", "trip_id", "shape_id", "direction_id"])
stop_times = pd.read_csv(DATA / "MBTA_GTFS" / "stop_times.txt",
                         usecols=["trip_id", "stop_id", "arrival_time"],
                         dtype={"stop_id": str})

rail_routes = routes[routes["route_type"].isin([0, 1, 2])]
rail_trips = trips[trips["route_id"].isin(rail_routes["route_id"])]
rail_st = stop_times[stop_times["trip_id"].isin(rail_trips["trip_id"])]

# Count trips per stop for frequency
trip_counts = rail_st.groupby("stop_id")["trip_id"].nunique().reset_index()
trip_counts.columns = ["stop_id", "daily_trips"]

rail_stop_ids = rail_st["stop_id"].unique()
rail_stops = stops[stops["stop_id"].isin(rail_stop_ids)].copy()

# Get route names per stop
stop_routes = (
    rail_st.merge(rail_trips[["trip_id", "route_id"]], on="trip_id")
    .groupby("stop_id")["route_id"].apply(lambda x: list(x.unique()))
    .reset_index()
)
stop_routes.columns = ["stop_id", "routes"]

rail_stops = rail_stops.merge(trip_counts, on="stop_id", how="left")
rail_stops = rail_stops.merge(stop_routes, on="stop_id", how="left")
rail_stops = rail_stops.dropna(subset=["stop_lat", "stop_lon"])

# Deduplicate by parent station
parent_stops = rail_stops.sort_values("daily_trips", ascending=False).drop_duplicates("stop_name")

route_colors = dict(zip(routes["route_id"], "#" + routes["route_color"].fillna("888888")))
route_names = dict(zip(routes["route_id"], routes["route_long_name"].fillna(routes["route_id"])))

transit_features = []
for _, s in parent_stops.iterrows():
    route_list = s["routes"] if isinstance(s["routes"], list) else []
    transit_features.append({
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "coordinates": [float(s["stop_lon"]), float(s["stop_lat"])],
        },
        "properties": {
            "name": s["stop_name"],
            "daily_trips": int(s.get("daily_trips", 0)),
            "routes": [route_names.get(r, r) for r in route_list],
            "route_colors": [route_colors.get(r, "#888") for r in route_list],
            "municipality": s.get("municipality", ""),
        },
    })

transit_geojson = {"type": "FeatureCollection", "features": transit_features}
with open(OUT / "transit_stops.geojson", "w") as f:
    json.dump(transit_geojson, f)
print(f"  Exported {len(transit_features)} transit stops")

# ===================================================================
# LAYER 2: MassBuilds Developments
# ===================================================================
print("\n=== Layer 2: MassBuilds Developments ===")
mb = pd.read_csv(DATA / "massbuilds-20260315.csv", low_memory=False)
mb["hu"] = pd.to_numeric(mb["hu"], errors="coerce").fillna(0)
mb["affrd_unit"] = pd.to_numeric(mb["affrd_unit"], errors="coerce").fillna(0)
mb["latitude"] = pd.to_numeric(mb["latitude"], errors="coerce")
mb["longitude"] = pd.to_numeric(mb["longitude"], errors="coerce")
mb["year_compl"] = pd.to_numeric(mb["year_compl"], errors="coerce")

has_loc = mb.dropna(subset=["latitude", "longitude"])
has_units = has_loc[has_loc["hu"] > 0].copy()

# Compute distance to nearest rail station
station_coords = parent_stops[["stop_lat", "stop_lon"]].values
def nearest_dist(lat, lon):
    return min(haversine(lat, lon, slat, slon) for slat, slon in station_coords)

has_units["dist_rail_mi"] = has_units.apply(
    lambda r: nearest_dist(r["latitude"], r["longitude"]), axis=1
)

dev_features = []
for _, d in has_units.iterrows():
    dev_features.append({
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "coordinates": [float(d["longitude"]), float(d["latitude"])],
        },
        "properties": {
            "name": str(d.get("name", "")),
            "status": str(d.get("status", "")),
            "municipal": str(d.get("municipal", "")),
            "total_units": int(d["hu"]),
            "affordable_units": int(d["affrd_unit"]),
            "pct_affordable": round(d["affrd_unit"] / d["hu"] * 100, 1) if d["hu"] > 0 else 0,
            "year_complete": int(d["year_compl"]) if pd.notna(d["year_compl"]) else None,
            "dist_to_rail_mi": round(d["dist_rail_mi"], 2),
        },
    })

dev_geojson = {"type": "FeatureCollection", "features": dev_features}
with open(OUT / "developments.geojson", "w") as f:
    json.dump(dev_geojson, f)
print(f"  Exported {len(dev_features)} developments")

# ===================================================================
# LAYER 3: Jobs by Industry and Wage (tract level)
# ===================================================================
print("\n=== Layer 3: LODES Jobs ===")
wac = pd.read_csv(DATA / "ma_wac_S000_JT00_2022.csv", dtype={"w_geocode": str})
wac["tract"] = wac["w_geocode"].str[:11]

naics_map = {
    "CNS01": "Agriculture", "CNS02": "Mining", "CNS03": "Utilities",
    "CNS04": "Construction", "CNS05": "Manufacturing", "CNS06": "Wholesale",
    "CNS07": "Retail", "CNS08": "Transportation", "CNS09": "Information",
    "CNS10": "Finance", "CNS11": "Real Estate", "CNS12": "Professional/Technical",
    "CNS13": "Management", "CNS14": "Admin/Waste", "CNS15": "Education",
    "CNS16": "Healthcare", "CNS17": "Arts/Entertainment", "CNS18": "Food/Accommodation",
    "CNS19": "Other Services", "CNS20": "Public Admin",
}
sector_cols = list(naics_map.keys())

tract_jobs = wac.groupby("tract").agg(
    total_jobs=("C000", "sum"),
    jobs_low=("CE01", "sum"),
    jobs_mid=("CE02", "sum"),
    jobs_high=("CE03", "sum"),
    **{naics_map[c]: (c, "sum") for c in sector_cols},
).reset_index()

# Get tract coordinates from geojson
geojson_path = BASE / "outputs" / "census_tracts.geojson"
tract_coords = {}
if geojson_path.exists():
    with open(geojson_path) as f:
        gj = json.load(f)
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
        tract_coords[tract_id] = (
            float(np.mean([p[1] for p in all_pts])),
            float(np.mean([p[0] for p in all_pts])),
        )

tract_jobs["lat"] = tract_jobs["tract"].map(lambda t: tract_coords.get(t, (None, None))[0])
tract_jobs["lon"] = tract_jobs["tract"].map(lambda t: tract_coords.get(t, (None, None))[1])
has_coords = tract_jobs.dropna(subset=["lat", "lon"])
has_coords = has_coords[has_coords["total_jobs"] >= 20]

job_features = []
for _, j in has_coords.iterrows():
    sectors = {}
    for s in naics_map.values():
        val = j.get(s, 0)
        if val > 0:
            sectors[s] = int(val)

    job_features.append({
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "coordinates": [float(j["lon"]), float(j["lat"])],
        },
        "properties": {
            "tract": j["tract"],
            "total_jobs": int(j["total_jobs"]),
            "jobs_low_wage": int(j["jobs_low"]),
            "jobs_mid_wage": int(j["jobs_mid"]),
            "jobs_high_wage": int(j["jobs_high"]),
            "pct_high_wage": round(j["jobs_high"] / j["total_jobs"] * 100, 1),
            "sectors": sectors,
        },
    })

jobs_geojson = {"type": "FeatureCollection", "features": job_features}
with open(OUT / "jobs_by_tract.geojson", "w") as f:
    json.dump(jobs_geojson, f)
print(f"  Exported {len(job_features)} tract job records")

# ===================================================================
# LAYER 4: Neighborhood Context (ACS DP03 tract level)
# ===================================================================
print("\n=== Layer 4: Neighborhood Context ===")
acs = pd.read_csv(
    DATA / "ACSDP5Y2023-2" / "ACSDP5Y2023.DP03-Data.csv",
    dtype=str, low_memory=False,
)
acs = acs.iloc[1:].reset_index(drop=True)
acs["tract"] = acs["GEO_ID"].str.replace(r"^1400000US", "", regex=True)

acs_fields = {
    "DP03_0062E": "median_income",
    "DP03_0128PE": "poverty_rate",
    "DP03_0021PE": "transit_pct",
    "DP03_0019PE": "drive_alone_pct",
    "DP03_0025E": "mean_commute_min",
    "DP03_0051E": "total_households",
    "DP03_0018E": "total_workers",
}
for raw, nice in acs_fields.items():
    acs[nice] = pd.to_numeric(acs[raw], errors="coerce")

acs_export = acs[["tract", "NAME"] + list(acs_fields.values())].copy()
acs_export = acs_export.dropna(subset=["median_income"])
acs_export["lat"] = acs_export["tract"].map(lambda t: tract_coords.get(t, (None, None))[0])
acs_export["lon"] = acs_export["tract"].map(lambda t: tract_coords.get(t, (None, None))[1])

context_features = []
for _, a in acs_export.dropna(subset=["lat", "lon"]).iterrows():
    context_features.append({
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "coordinates": [float(a["lon"]), float(a["lat"])],
        },
        "properties": {
            "tract": a["tract"],
            "name": str(a["NAME"]),
            "median_income": int(a["median_income"]) if pd.notna(a["median_income"]) else None,
            "poverty_rate": round(float(a["poverty_rate"]), 1) if pd.notna(a["poverty_rate"]) else None,
            "transit_pct": round(float(a["transit_pct"]), 1) if pd.notna(a["transit_pct"]) else None,
            "drive_pct": round(float(a["drive_alone_pct"]), 1) if pd.notna(a["drive_alone_pct"]) else None,
            "mean_commute": round(float(a["mean_commute_min"]), 1) if pd.notna(a["mean_commute_min"]) else None,
            "total_households": int(a["total_households"]) if pd.notna(a["total_households"]) else None,
        },
    })

context_geojson = {"type": "FeatureCollection", "features": context_features}
with open(OUT / "neighborhood_context.geojson", "w") as f:
    json.dump(context_geojson, f)
print(f"  Exported {len(context_features)} neighborhood context records")

# ===================================================================
# Summary
# ===================================================================
print(f"\n{'='*60}")
print(f"Dashboard data prepared in {OUT}/")
print(f"  transit_stops.geojson      — {len(transit_features)} stops")
print(f"  developments.geojson       — {len(dev_features)} developments")
print(f"  jobs_by_tract.geojson      — {len(job_features)} tracts")
print(f"  neighborhood_context.geojson — {len(context_features)} tracts")
print(f"{'='*60}")

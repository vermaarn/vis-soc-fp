"""
MBTA GTFS Transit & MassBuilds Housing Development Analysis
===========================================================
Downloads and parses:
  - MBTA GTFS data  (routes, stops, shapes, trip frequencies)
  - MassBuilds housing development data for Greater Boston

Core research question
----------------------
  "Do neighborhoods with strong access to jobs (via transit)
   also remain affordable for the people who need that access most?"

Sub-questions:
  1. Which tracts sit in the "transit premium trap"? (high access, high cost)
  2. Which low-income communities are transit deserts (high need, low service)?
  3. Where is new housing being built — near or far from quality transit?
  4. Is transit-service quality correlated with housing costs?

Run from the fp1/ project root:
    python3 gtfs/mbta_gtfs_analysis.py

Outputs are saved to outputs/gtfs/
Dependencies: requests, pandas, geopandas, matplotlib, shapely, numpy
"""

import warnings
warnings.filterwarnings("ignore")

import os
import io
import json
import zipfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from shapely.geometry import Point, LineString, MultiLineString

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SCRIPT_DIR  = Path(__file__).parent
REPO_DIR    = SCRIPT_DIR.parent
CACHE_DIR   = REPO_DIR / "cache" / "gtfs"
OUT_DIR     = REPO_DIR / "outputs" / "gtfs"
PREV_OUT    = REPO_DIR / "outputs"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CRS_WGS84     = "EPSG:4326"
CRS_PROJ      = "EPSG:26986"   # NAD83 / Massachusetts Mainland (meters)

# MBTA GTFS feed
MBTA_GTFS_URL  = "https://cdn.mbta.com/MBTA_GTFS.zip"
MBTA_GTFS_ZIP  = CACHE_DIR / "MBTA_GTFS.zip"

# MassBuilds / MAPC — several known public endpoints to try in order
# (The massbuilds.com API moved / requires auth; MAPC publishes the same data
#  through their ArcGIS Online Hub at hub.arcgis.com)
MASSBUILDS_URLS = [
    # MAPC ArcGIS Hub — MassBuilds Developments (public, no auth)
    "https://services.arcgis.com/hGdibHYSPO59RG1h/arcgis/rest/services/MassBuilds/FeatureServer/0/query?where=1%3D1&outFields=*&f=geojson&resultRecordCount=10000",
    "https://services1.arcgis.com/agLuLDzB9wgRFcvy/arcgis/rest/services/MassBuilds_Developments/FeatureServer/0/query?where=1%3D1&outFields=*&f=geojson&resultRecordCount=10000",
    # Fallback: direct massbuilds.com export (if the API is available)
    "https://massbuilds.com/api/developments.geojson",
]
MASSBUILDS_CACHE = CACHE_DIR / "massbuilds.geojson"

# Rail route types of interest (light rail, heavy rail, commuter rail)
RAIL_ROUTE_TYPES = {0, 1, 2}

# Greater Boston bbox (for filtering MassBuilds data)
BOSTON_BBOX = (-71.25, 42.20, -70.85, 42.55)   # lon_min, lat_min, lon_max, lat_max

# MBTA canonical line colours (route_color from GTFS)
LINE_COLORS = {
    "Red":     "#DA291C",
    "Orange":  "#ED8B00",
    "Blue":    "#003DA5",
    "Green":   "#00843D",
    "Silver":  "#7C878E",
    "Commuter Rail": "#80276C",
    "Ferry":   "#008EAA",
}

print("=" * 60)
print("MBTA GTFS + MassBuilds Transit–Affordability Analysis")
print("=" * 60)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def download_file(url: str, dest: Path, label: str = "") -> bool:
    """Download url → dest if dest does not already exist. Returns True on success."""
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"  [cache] {label or dest.name}")
        return True
    print(f"  [download] {label or url} …")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"    → saved {len(data)/1e6:.1f} MB to {dest.name}")
        return True
    except Exception as exc:
        print(f"    ✗ failed: {exc}")
        return False


def route_family(row: pd.Series) -> str:
    """Return a human-readable transit family name from a GTFS route row."""
    rtype = int(row.get("route_type", 3))
    short = str(row.get("route_short_name", "") or "").strip()
    long_ = str(row.get("route_long_name", "") or "").strip()
    name  = short or long_
    color = str(row.get("route_color", "") or "").strip().upper()

    if rtype == 2:
        return "Commuter Rail"
    if rtype in (0, 1):
        # Use route_color hex to identify MBTA lines
        color_map = {
            "DA291C": "Red", "ED8B00": "Orange", "003DA5": "Blue",
            "00843D": "Green", "7C878E": "Silver",
        }
        if color in color_map:
            return color_map[color]
        # Green line branches are named B, C, D, E
        if short in ("B", "C", "D", "E") or "Green" in long_:
            return "Green"
        for line in ("Red", "Orange", "Blue", "Green", "Silver"):
            if line.lower() in name.lower():
                return line
        return name or "Rail"
    if rtype == 4:
        return "Ferry"
    return "Bus"


# ---------------------------------------------------------------------------
# 1. Download & parse MBTA GTFS
# ---------------------------------------------------------------------------

print("\n[1] Downloading MBTA GTFS …")
gtfs_ok = download_file(MBTA_GTFS_URL, MBTA_GTFS_ZIP, "MBTA_GTFS.zip")

if not gtfs_ok:
    raise RuntimeError("Could not download MBTA GTFS feed. Check network access.")

print("  Parsing GTFS tables …")
with zipfile.ZipFile(MBTA_GTFS_ZIP) as zf:
    available = set(zf.namelist())

    def read_gtfs(name: str) -> pd.DataFrame:
        if name not in available:
            return pd.DataFrame()
        with zf.open(name) as f:
            return pd.read_csv(f, dtype=str, low_memory=False)

    routes_df     = read_gtfs("routes.txt")
    stops_df      = read_gtfs("stops.txt")
    trips_df      = read_gtfs("trips.txt")
    shapes_df     = read_gtfs("shapes.txt")
    stop_times_df = read_gtfs("stop_times.txt")
    calendar_df   = read_gtfs("calendar.txt")

print(f"    routes     : {len(routes_df):>6,}")
print(f"    stops      : {len(stops_df):>6,}")
print(f"    trips      : {len(trips_df):>6,}")
print(f"    shapes     : {len(shapes_df):>6,}")
print(f"    stop_times : {len(stop_times_df):>6,}")


# ---------------------------------------------------------------------------
# 2. Filter to rail routes (subway + commuter rail)
# ---------------------------------------------------------------------------

print("\n[2] Filtering to rail routes …")

routes_df["route_type"] = pd.to_numeric(routes_df["route_type"], errors="coerce")
rail_routes = routes_df[routes_df["route_type"].isin(RAIL_ROUTE_TYPES)].copy()
rail_routes["line_family"] = rail_routes.apply(route_family, axis=1)

print(f"  Rail routes: {len(rail_routes)} "
      f"(types: {sorted(rail_routes['route_type'].unique().tolist())})")
print(f"  Families: {sorted(rail_routes['line_family'].unique().tolist())}")

# Save routes metadata
rail_routes.to_csv(OUT_DIR / "routes.csv", index=False)


# ---------------------------------------------------------------------------
# 3. Build stop GeoDataFrame
# ---------------------------------------------------------------------------

print("\n[3] Building stops GeoDataFrame …")

stops_df["stop_lat"] = pd.to_numeric(stops_df["stop_lat"], errors="coerce")
stops_df["stop_lon"] = pd.to_numeric(stops_df["stop_lon"], errors="coerce")
stops_df = stops_df.dropna(subset=["stop_lat", "stop_lon"])

stops_gdf = gpd.GeoDataFrame(
    stops_df,
    geometry=gpd.points_from_xy(stops_df["stop_lon"], stops_df["stop_lat"]),
    crs=CRS_WGS84,
)

# Filter stops to rail routes via trips → stop_times
rail_trip_ids = set(trips_df[trips_df["route_id"].isin(rail_routes["route_id"])]["trip_id"])
rail_stop_ids = set(
    stop_times_df[stop_times_df["trip_id"].isin(rail_trip_ids)]["stop_id"]
)
rail_stops = stops_gdf[stops_gdf["stop_id"].isin(rail_stop_ids)].copy()

# Parent stations only (location_type == 1) or stops without parents
if "location_type" in rail_stops.columns and "parent_station" in rail_stops.columns:
    rail_stops_main = rail_stops[
        (rail_stops["location_type"].fillna("") == "1") |
        (rail_stops["parent_station"].fillna("").str.strip() == "")
    ].copy()
else:
    rail_stops_main = rail_stops.copy()

# Prefer parent-station nodes: get the parent_station IDs that exist in stops_gdf
if "parent_station" in rail_stops.columns:
    parent_ids = set(
        rail_stops["parent_station"]
        .dropna()
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .unique()
    )
    parent_nodes = stops_gdf[stops_gdf["stop_id"].isin(parent_ids)].copy()
    standalone   = rail_stops[rail_stops["parent_station"].fillna("").str.strip() == ""].copy()
    rail_stops_main = pd.concat([parent_nodes, standalone], ignore_index=True)

# Fallback: if deduplicated set is tiny or empty, just use all rail stops
if len(rail_stops_main) < 10:
    rail_stops_main = rail_stops.copy()

rail_stops_main = gpd.GeoDataFrame(rail_stops_main, geometry="geometry", crs=CRS_WGS84)

print(f"  Total stops : {len(stops_gdf):,}")
print(f"  Rail stops  : {len(rail_stops):,}")
print(f"  Display stations (dedup): {len(rail_stops_main):,}")

rail_stops_main.to_crs(CRS_WGS84).to_file(OUT_DIR / "stops.geojson", driver="GeoJSON")


# ---------------------------------------------------------------------------
# 4. Compute weekday trip frequency per stop
# ---------------------------------------------------------------------------

print("\n[4] Computing weekday trip frequency per stop …")

# Identify weekday service IDs
if not calendar_df.empty and "monday" in calendar_df.columns:
    weekday_services = set(
        calendar_df[
            (calendar_df["monday"] == "1") & (calendar_df["wednesday"] == "1")
        ]["service_id"]
    )
else:
    weekday_services = set(trips_df["service_id"].unique())

weekday_trip_rows = trips_df[trips_df["service_id"].isin(weekday_services)]
rail_weekday_trips = weekday_trip_rows[weekday_trip_rows["route_id"].isin(rail_routes["route_id"])]
rail_weekday_trip_ids = set(rail_weekday_trips["trip_id"])

# Count weekday trips per CHILD stop (child stops are referenced in stop_times)
rail_st = stop_times_df[stop_times_df["trip_id"].isin(rail_weekday_trip_ids)].copy()

stop_trip_counts = (
    rail_st.groupby("stop_id")["trip_id"]
    .nunique()
    .reset_index()
    .rename(columns={"trip_id": "weekday_trips"})
)

# Attach frequency to CHILD rail stops (not parent nodes)
rail_stops_freq = rail_stops.merge(stop_trip_counts, on="stop_id", how="left")
rail_stops_freq["weekday_trips"] = rail_stops_freq["weekday_trips"].fillna(0).astype(int)

# Attach primary line info
trip_route_map = (
    rail_weekday_trips[["trip_id", "route_id"]]
    .merge(rail_routes[["route_id", "route_long_name", "line_family"]], on="route_id")
    .drop_duplicates("trip_id")
)
stop_route = (
    rail_st[["stop_id", "trip_id"]]
    .merge(trip_route_map, on="trip_id")
    .groupby("stop_id")["line_family"]
    .agg(lambda x: x.value_counts().index[0] if len(x) > 0 else "Unknown")
    .reset_index()
    .rename(columns={"line_family": "primary_line"})
)
rail_stops_freq = rail_stops_freq.merge(stop_route, on="stop_id", how="left")
rail_stops_freq["primary_line"] = rail_stops_freq["primary_line"].fillna("Unknown")

# Aggregate frequency UP to parent display-stations
if "parent_station" in rail_stops_freq.columns:
    rail_stops_freq["station_key"] = (
        rail_stops_freq["parent_station"]
        .fillna("").str.strip()
        .where(rail_stops_freq["parent_station"].fillna("").str.strip() != "",
               rail_stops_freq["stop_id"])
    )
    station_freq_agg = (
        rail_stops_freq.groupby("station_key")
        .agg(weekday_trips=("weekday_trips", "sum"),
             primary_line=("primary_line", lambda x: x.value_counts().index[0]))
        .reset_index()
    )
    rail_stops_main = rail_stops_main.merge(
        station_freq_agg, left_on="stop_id", right_on="station_key", how="left",
    )
    rail_stops_main["weekday_trips"] = rail_stops_main["weekday_trips"].fillna(0).astype(int)
    rail_stops_main["primary_line"] = rail_stops_main["primary_line"].fillna("Unknown")
else:
    rail_stops_main = rail_stops_main.merge(
        stop_trip_counts, on="stop_id", how="left")
    rail_stops_main["weekday_trips"] = rail_stops_main["weekday_trips"].fillna(0).astype(int)
    rail_stops_main["primary_line"] = "Unknown"

rail_stops_main = gpd.GeoDataFrame(rail_stops_main, geometry="geometry", crs=CRS_WGS84)

print(f"  Weekday service IDs : {len(weekday_services):,}")
print(f"  Rail weekday trips  : {len(rail_weekday_trip_ids):,}")
print(f"  Child stops w/ data : {(rail_stops_freq['weekday_trips'] > 0).sum()}")
print(f"  Station stops w/ freq: {(rail_stops_main['weekday_trips'] > 0).sum()}")
print(f"  Median trips/station/day: {rail_stops_main['weekday_trips'].median():.0f}")

rail_stops_main.to_crs(CRS_WGS84).to_file(OUT_DIR / "stops_with_frequency.geojson", driver="GeoJSON")


# ---------------------------------------------------------------------------
# 5. Build route line geometries from shapes.txt
# ---------------------------------------------------------------------------

print("\n[5] Building route geometries from shapes.txt …")

route_lines = []

if not shapes_df.empty:
    shapes_df["shape_pt_lat"] = pd.to_numeric(shapes_df["shape_pt_lat"], errors="coerce")
    shapes_df["shape_pt_lon"] = pd.to_numeric(shapes_df["shape_pt_lon"], errors="coerce")
    shapes_df["shape_pt_sequence"] = pd.to_numeric(shapes_df["shape_pt_sequence"], errors="coerce")
    shapes_df = shapes_df.dropna(subset=["shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"])

    # Map shape_id → route_id (via trips)
    shape_to_route = (
        trips_df[trips_df["route_id"].isin(rail_routes["route_id"])]
        [["shape_id", "route_id"]]
        .dropna()
        .drop_duplicates("shape_id")
    )

    for shape_id, grp in shapes_df.groupby("shape_id"):
        grp = grp.sort_values("shape_pt_sequence")
        coords = list(zip(grp["shape_pt_lon"], grp["shape_pt_lat"]))
        if len(coords) < 2:
            continue
        route_rows = shape_to_route[shape_to_route["shape_id"] == shape_id]
        if route_rows.empty:
            continue
        route_id = route_rows.iloc[0]["route_id"]
        route_meta = rail_routes[rail_routes["route_id"] == route_id]
        if route_meta.empty:
            continue
        m = route_meta.iloc[0]
        route_lines.append({
            "shape_id"    : shape_id,
            "route_id"    : route_id,
            "route_name"  : m.get("route_long_name", ""),
            "line_family" : m.get("line_family", ""),
            "route_type"  : int(m.get("route_type", 3)),
            "geometry"    : LineString(coords),
        })

if route_lines:
    routes_gdf = gpd.GeoDataFrame(route_lines, crs=CRS_WGS84)
    # Dissolve to one geometry per route
    routes_dissolved = (
        routes_gdf.dissolve(by=["route_id", "route_name", "line_family", "route_type"])
        .reset_index()
    )
    routes_dissolved.to_file(OUT_DIR / "routes.geojson", driver="GeoJSON")
    print(f"  Route shapes: {len(routes_gdf):,} → dissolved to {len(routes_dissolved):,} routes")
else:
    routes_dissolved = gpd.GeoDataFrame(columns=["route_id", "route_name", "line_family", "route_type", "geometry"], crs=CRS_WGS84)
    print("  ⚠ No route shapes available")


# ---------------------------------------------------------------------------
# 6. Download MassBuilds housing developments
# ---------------------------------------------------------------------------

print("\n[6] Downloading MassBuilds housing development data …")

developments_gdf = None

def try_massbuilds_geojson():
    for url in MASSBUILDS_URLS:
        print(f"  Trying {url[:80]} …")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            if len(raw) < 200:
                print(f"    ✗ Response too small ({len(raw)} bytes)")
                continue
            gdf = gpd.read_file(io.BytesIO(raw))
            if gdf.empty:
                print("    ✗ Empty GeoDataFrame")
                continue
            MASSBUILDS_CACHE.write_bytes(raw)
            print(f"    ✓ {len(gdf)} features")
            return gdf
        except Exception as exc:
            print(f"    ✗ {exc}")
    return None

def try_massbuilds_json():
    """Paginate through JSON API and build GeoDataFrame."""
    base = "https://massbuilds.com/api/developments"
    records = []
    page = 1
    print(f"  Trying JSON API …")
    while True:
        url = f"{base}?per_page=500&page={page}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
            if isinstance(data, list):
                batch = data
            elif isinstance(data, dict):
                batch = data.get("data", data.get("developments", data.get("features", [])))
            else:
                break
            if not batch:
                break
            records.extend(batch)
            print(f"    page {page}: {len(batch)} records (total so far: {len(records)})")
            if len(batch) < 500:
                break
            page += 1
        except Exception as exc:
            print(f"    ✗ page {page}: {exc}")
            break

    if not records:
        return None

    rows = []
    for r in records:
        props = r.get("properties", r) if isinstance(r, dict) else {}
        lat = props.get("lat") or props.get("latitude")
        lon = props.get("lng") or props.get("lon") or props.get("longitude")
        if lat is None or lon is None:
            continue
        rows.append({
            "id"          : props.get("id", ""),
            "name"        : props.get("name", ""),
            "address"     : props.get("address", ""),
            "municipality": props.get("municipality", ""),
            "status"      : props.get("status", ""),
            "year_compl"  : props.get("yrcomp_est") or props.get("year_compl") or props.get("yrcomp"),
            "total_units" : props.get("total_units") or props.get("units_tot"),
            "affordable_units": props.get("affordable_units") or props.get("units_af") or props.get("income_restricted"),
            "project_type": props.get("project_type", ""),
            "lat"         : float(lat),
            "lon"         : float(lon),
        })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    return gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs=CRS_WGS84,
    )

# Manual download instructions (if API is unavailable):
#   1. Go to https://massbuilds.com → Export → Download CSV or GeoJSON
#      OR: https://opendata.mapc.org → search "MassBuilds"
#      OR: https://www.arcgis.com/home/search.html → search "MassBuilds MAPC"
#   2. Save the file to: cache/gtfs/massbuilds.geojson  (or .csv)
#   3. Re-run this script — it will load from cache

# Check for manually placed file first (CSV or GeoJSON)
MASSBUILDS_CSV = CACHE_DIR / "massbuilds.csv"

def load_massbuilds_csv(path: Path):
    try:
        df = pd.read_csv(path, low_memory=False)
        # Detect lat/lon columns
        lat_col = next((c for c in df.columns if c.lower() in ("lat", "latitude", "y")), None)
        lon_col = next((c for c in df.columns if c.lower() in ("lng", "lon", "longitude", "x")), None)
        if lat_col and lon_col:
            df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
            df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
            df = df.dropna(subset=[lat_col, lon_col])
            return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[lon_col], df[lat_col]), crs=CRS_WGS84)
        print("    ✗ Could not find lat/lon columns in CSV")
    except Exception as exc:
        print(f"    ✗ CSV load failed: {exc}")
    return None

# Try cached first
if MASSBUILDS_CACHE.exists() and MASSBUILDS_CACHE.stat().st_size > 5000:
    print("  [cache] massbuilds.geojson")
    try:
        developments_gdf = gpd.read_file(MASSBUILDS_CACHE)
    except Exception:
        developments_gdf = None

if (developments_gdf is None or developments_gdf.empty) and MASSBUILDS_CSV.exists():
    print(f"  [manual] Loading {MASSBUILDS_CSV.name} …")
    developments_gdf = load_massbuilds_csv(MASSBUILDS_CSV)

if developments_gdf is None or developments_gdf.empty:
    developments_gdf = try_massbuilds_geojson()

if developments_gdf is None or developments_gdf.empty:
    developments_gdf = try_massbuilds_json()

if developments_gdf is not None and not developments_gdf.empty:
    # Normalise field names (API returns snake_case but names vary)
    col_map = {}
    for c in developments_gdf.columns:
        cl = c.lower()
        if "total_unit" in cl or "units_tot" in cl:
            col_map[c] = "total_units"
        elif "afford" in cl or "units_af" in cl or "income_restricted" in cl:
            col_map[c] = "affordable_units"
        elif "munic" in cl:
            col_map[c] = "municipality"
        elif "yrcomp" in cl or "year_comp" in cl:
            col_map[c] = "year_compl"
    developments_gdf = developments_gdf.rename(columns=col_map)

    # Ensure CRS
    if developments_gdf.crs is None:
        developments_gdf = developments_gdf.set_crs(CRS_WGS84)
    elif developments_gdf.crs != CRS_WGS84:
        developments_gdf = developments_gdf.to_crs(CRS_WGS84)

    # Filter to Greater Boston bbox
    lon_min, lat_min, lon_max, lat_max = BOSTON_BBOX
    developments_gdf = developments_gdf.cx[lon_min:lon_max, lat_min:lat_max]

    # Numeric coercions
    for col in ["total_units", "affordable_units", "year_compl"]:
        if col in developments_gdf.columns:
            developments_gdf[col] = pd.to_numeric(developments_gdf[col], errors="coerce")

    # Affordability ratio
    if "affordable_units" in developments_gdf.columns and "total_units" in developments_gdf.columns:
        developments_gdf["affordable_pct"] = (
            developments_gdf["affordable_units"] / developments_gdf["total_units"].replace(0, np.nan)
        ).clip(0, 1) * 100

    developments_gdf.to_file(OUT_DIR / "developments.geojson", driver="GeoJSON")
    print(f"  Developments in Greater Boston: {len(developments_gdf):,}")
    if "status" in developments_gdf.columns:
        print("  Status breakdown:")
        print(developments_gdf["status"].value_counts().to_string(index=True))
else:
    print("  ⚠ MassBuilds data unavailable — skipping development analysis.")
    developments_gdf = gpd.GeoDataFrame(columns=["geometry"], crs=CRS_WGS84)


# ---------------------------------------------------------------------------
# 7. Load existing census / ACS data
# ---------------------------------------------------------------------------

print("\n[7] Loading census / ACS data from previous analysis …")

census_path = PREV_OUT / "census_tracts.geojson"
acs_path    = PREV_OUT / "acs_demographics.csv"

census_gdf = None
acs_df     = None

if census_path.exists():
    census_gdf = gpd.read_file(census_path)
    if census_gdf.crs != CRS_PROJ:
        census_gdf = census_gdf.to_crs(CRS_PROJ)
    print(f"  Census tracts: {len(census_gdf):,}")

if acs_path.exists():
    acs_df = pd.read_csv(acs_path)
    if census_gdf is not None and "GEOID" in acs_df.columns:
        for col in acs_df.columns:
            if col != "GEOID" and col not in census_gdf.columns:
                census_gdf = census_gdf.merge(acs_df[["GEOID", col]], on="GEOID", how="left")
    print(f"  ACS columns: {list(acs_df.columns[:10])} …")

HAVE_CENSUS = census_gdf is not None and len(census_gdf) > 0

if HAVE_CENSUS:
    for col in ["median_household_income", "poverty_rate", "transit_commute_pct",
                "total_population", "pct_white", "pct_black", "pct_hispanic"]:
        if col in census_gdf.columns:
            census_gdf[col] = pd.to_numeric(census_gdf[col], errors="coerce")

HAVE_DEV = developments_gdf is not None and not developments_gdf.empty and len(developments_gdf) > 0


# ---------------------------------------------------------------------------
# 8. Analysis: transit access score per census tract
# ---------------------------------------------------------------------------

if HAVE_CENSUS:
    print("\n[8] Computing tract-level transit access scores …")

    # Use child stops (rail_stops_freq) which have correct coordinates and frequencies
    rail_stops_proj = rail_stops_freq.to_crs(CRS_PROJ)
    census_proj = census_gdf.copy()

    # a) Simple count: stops per tract
    stops_in_tract = gpd.sjoin(
        rail_stops_proj[["stop_id", "weekday_trips", "geometry"]],
        census_proj[["GEOID", "geometry"]],
        how="inner",
        predicate="within",
    )
    stop_agg = stops_in_tract.groupby("GEOID").agg(
        n_rail_stops    = ("stop_id", "count"),
        total_trips_day = ("weekday_trips", "sum"),
        max_trips_stop  = ("weekday_trips", "max"),
    ).reset_index()

    census_gdf = census_gdf.merge(stop_agg, on="GEOID", how="left")
    census_gdf[["n_rail_stops", "total_trips_day", "max_trips_stop"]] = (
        census_gdf[["n_rail_stops", "total_trips_day", "max_trips_stop"]].fillna(0)
    )

    # b) Area-normalised frequency score (trips per km²)
    census_gdf["area_km2"] = census_gdf.to_crs(CRS_PROJ).geometry.area / 1e6
    census_gdf["transit_score"] = (
        census_gdf["total_trips_day"] / census_gdf["area_km2"].replace(0, np.nan)
    ).fillna(0)

    # c) Access quintile
    nonzero = census_gdf["transit_score"] > 0
    census_gdf["access_quintile"] = 0
    try:
        census_gdf.loc[nonzero, "access_quintile"] = pd.qcut(
            census_gdf.loc[nonzero, "transit_score"],
            q=5,
            labels=[1, 2, 3, 4, 5],
            duplicates="drop",
        ).astype(float).fillna(1).astype(int)
    except ValueError:
        # fallback: rank-based quintile
        ranks = census_gdf.loc[nonzero, "transit_score"].rank(method="first", pct=True)
        census_gdf.loc[nonzero, "access_quintile"] = np.ceil(ranks * 5).clip(1, 5).astype(int)

    print(f"  Tracts with ≥1 rail stop: {(census_gdf['n_rail_stops'] > 0).sum()}")
    print(f"  Max transit_score: {census_gdf['transit_score'].max():.1f}")
    print(f"  Transit access quintile distribution:")
    print(census_gdf["access_quintile"].value_counts().sort_index().to_string())

    census_gdf.to_crs(CRS_WGS84).to_file(OUT_DIR / "census_transit_access.geojson", driver="GeoJSON")


# ---------------------------------------------------------------------------
# 9. Analysis: affordability-access typology
# ---------------------------------------------------------------------------

if HAVE_CENSUS:
    print("\n[9] Building affordability × access typology …")

    df = census_gdf.copy()

    # Need index: high poverty + low income = high need
    if "poverty_rate" in df.columns and "median_household_income" in df.columns:
        df["need_score"] = (
            df["poverty_rate"].fillna(df["poverty_rate"].median()) / 100
            - df["median_household_income"].fillna(df["median_household_income"].median()) / 200_000
        )
        need_med = df["need_score"].median()
    else:
        df["need_score"] = 0
        need_med = 0

    access_med = df["transit_score"].median()

    def classify(row):
        hi_access = row["transit_score"] > access_med
        hi_need   = row["need_score"]    > need_med
        if hi_access and hi_need:
            return "Transit-Rich + High Need\n(Displacement Risk)"
        elif hi_access and not hi_need:
            return "Transit-Rich + Low Need\n(High Income Area)"
        elif not hi_access and hi_need:
            return "Transit Desert + High Need\n(Underserved)"
        else:
            return "Transit Desert + Low Need\n(Suburban)"

    df["typology"] = df.apply(classify, axis=1)
    census_gdf["typology"] = df["typology"].values
    census_gdf["need_score"] = df["need_score"].values

    typology_colors = {
        "Transit-Rich + High Need\n(Displacement Risk)": "#E63946",
        "Transit-Rich + Low Need\n(High Income Area)":   "#457B9D",
        "Transit Desert + High Need\n(Underserved)":     "#F4A261",
        "Transit Desert + Low Need\n(Suburban)":         "#A8DADC",
    }

    tsum = df.groupby("typology").agg(
        n_tracts=("GEOID", "count"),
        population=("total_population", "sum"),
        median_income=("median_household_income", "median"),
        poverty_pct=("poverty_rate", "mean"),
        transit_commute_pct=("transit_commute_pct", "mean"),
    ).round(1)
    print(tsum.to_string())
    tsum.to_csv(OUT_DIR / "typology_summary.csv")

    census_gdf.to_crs(CRS_WGS84).to_file(OUT_DIR / "census_typology.geojson", driver="GeoJSON")


# ---------------------------------------------------------------------------
# 10. Analysis: housing developments + nearest rail stop distance
# ---------------------------------------------------------------------------

if HAVE_DEV:
    print("\n[10] Computing distance from developments to nearest rail stop …")

    dev_proj = developments_gdf.to_crs(CRS_PROJ)
    stops_proj = rail_stops_main.to_crs(CRS_PROJ)

    stops_union = stops_proj.geometry.unary_union

    dev_proj["dist_to_rail_m"] = dev_proj.geometry.apply(
        lambda g: g.distance(stops_union)
    )
    dev_proj["dist_to_rail_km"] = (dev_proj["dist_to_rail_m"] / 1000).round(3)

    # Proximity categories
    def prox_cat(d):
        if d <= 400:    return "Walking (≤0.25 mi)"
        elif d <= 800:  return "Near (≤0.5 mi)"
        elif d <= 1600: return "Moderate (≤1 mi)"
        else:           return "Far (>1 mi)"

    dev_proj["transit_proximity"] = dev_proj["dist_to_rail_m"].apply(prox_cat)

    # Merge back
    developments_gdf = developments_gdf.copy()
    for col in ["dist_to_rail_m", "dist_to_rail_km", "transit_proximity"]:
        developments_gdf[col] = dev_proj[col].values

    print(f"  Transit proximity distribution:")
    print(developments_gdf["transit_proximity"].value_counts().sort_values(ascending=False).to_string())

    if "total_units" in developments_gdf.columns:
        by_prox = developments_gdf.groupby("transit_proximity")["total_units"].agg(["sum", "count"])
        by_prox.columns = ["total_units", "n_projects"]
        print("\n  Units by transit proximity:")
        print(by_prox.to_string())

    developments_gdf.to_file(OUT_DIR / "developments_transit.geojson", driver="GeoJSON")


# ---------------------------------------------------------------------------
# 11. Analysis: tract-level income vs transit access correlation
# ---------------------------------------------------------------------------

if HAVE_CENSUS and "median_household_income" in census_gdf.columns:
    print("\n[11] Correlation analysis …")
    corr_df = census_gdf[["transit_score", "median_household_income",
                           "poverty_rate", "transit_commute_pct"]].dropna()

    print(f"  transit_score vs median_income  : r = {corr_df['transit_score'].corr(corr_df['median_household_income']):+.3f}")
    print(f"  transit_score vs poverty_rate   : r = {corr_df['transit_score'].corr(corr_df['poverty_rate']):+.3f}")
    if "transit_commute_pct" in corr_df.columns:
        print(f"  transit_score vs transit_commute: r = {corr_df['transit_score'].corr(corr_df['transit_commute_pct']):+.3f}")


# ---------------------------------------------------------------------------
# 12. Visualisations
# ---------------------------------------------------------------------------

print("\n[12] Generating visualisations …")

# Shared basemap helper (no contextily required)
def simple_basemap(ax):
    ax.set_facecolor("#F0F0F0")


# ── Fig 1: MBTA Rail Network Map ─────────────────────────────────────────────

print("  12a: MBTA rail network map …")

fig, ax = plt.subplots(figsize=(12, 14))
simple_basemap(ax)

if not routes_dissolved.empty:
    routes_proj = routes_dissolved.to_crs(CRS_PROJ)
    for family, grp in routes_proj.groupby("line_family"):
        color = LINE_COLORS.get(family, "#888888")
        lw = 1.5 if family == "Commuter Rail" else 2.5
        grp.plot(ax=ax, color=color, linewidth=lw, alpha=0.85, zorder=2)

if not rail_stops_main.empty:
    sp = rail_stops_main.to_crs(CRS_PROJ)
    for family, grp in sp.groupby("primary_line"):
        color = LINE_COLORS.get(family, "#888888")
        grp.plot(ax=ax, color=color, markersize=18, marker="o",
                 edgecolor="white", linewidth=0.6, zorder=3)

legend_elements = [
    Line2D([0], [0], color=v, lw=2.5 if k != "Commuter Rail" else 1.5, label=k)
    for k, v in LINE_COLORS.items()
    if k in (routes_dissolved["line_family"].unique().tolist() if not routes_dissolved.empty else [])
       or k in (rail_stops_main["primary_line"].unique().tolist() if not rail_stops_main.empty else [])
]
ax.legend(handles=legend_elements, loc="lower right", fontsize=9, title="Route Type",
          framealpha=0.9)
ax.set_title("MBTA Rail Network — Subway & Commuter Rail", fontsize=15, fontweight="bold", pad=12)
ax.set_axis_off()
plt.tight_layout()
fig.savefig(OUT_DIR / "01_mbta_network.png", dpi=150, bbox_inches="tight")
plt.close()
print("    → 01_mbta_network.png")


# ── Fig 2: Transit Frequency × Income (scatter) ──────────────────────────────

if HAVE_CENSUS and "median_household_income" in census_gdf.columns:
    print("  12b: Transit-frequency × income scatter …")

    plot_df = census_gdf[
        (census_gdf["transit_score"] > 0) &
        (census_gdf["median_household_income"].notna()) &
        (census_gdf["median_household_income"] > 0)
    ].copy()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Left: transit_score vs income
    sc = axes[0].scatter(
        plot_df["transit_score"],
        plot_df["median_household_income"] / 1000,
        c=plot_df["poverty_rate"].fillna(0),
        cmap="RdYlGn_r",
        s=40, alpha=0.7, edgecolors="none",
    )
    cb = plt.colorbar(sc, ax=axes[0])
    cb.set_label("Poverty rate (%)", fontsize=9)
    if len(plot_df) > 1 and plot_df["transit_score"].std() > 0:
        m, b = np.polyfit(plot_df["transit_score"], plot_df["median_household_income"] / 1000, 1)
        xs = np.linspace(plot_df["transit_score"].min(), plot_df["transit_score"].max(), 100)
        axes[0].plot(xs, m * xs + b, "k--", lw=1.5, label=f"trend: y = {m:.2f}x + {b:.1f}")
        axes[0].legend(fontsize=8)
    axes[0].set_xlabel("Transit Access Score (weekday trips / km²)", fontsize=10)
    axes[0].set_ylabel("Median Household Income ($k)", fontsize=10)
    axes[0].set_title("Better transit → higher housing costs?\nColor = poverty rate", fontsize=11)

    # Right: box plot of income by access quintile (use all census tracts, not just plot_df)
    tract_plot = census_gdf[["access_quintile", "median_household_income"]].dropna()
    quintile_data = [
        tract_plot[tract_plot["access_quintile"] == q]["median_household_income"].dropna() / 1000
        for q in [1, 2, 3, 4, 5]
    ]
    # Ensure no empty arrays (substitute with single 0)
    quintile_data = [d if len(d) > 0 else pd.Series([0.0]) for d in quintile_data]
    bp = axes[1].boxplot(quintile_data, labels=["Q1\n(Lowest)", "Q2", "Q3", "Q4", "Q5\n(Highest)"],
                         patch_artist=True, notch=False)
    colors_q = ["#FFEDA0", "#FEB24C", "#FD8D3C", "#FC4E2A", "#E31A1C"]
    for patch, color in zip(bp["boxes"], colors_q):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    axes[1].set_xlabel("Transit Access Quintile", fontsize=10)
    axes[1].set_ylabel("Median Household Income ($k)", fontsize=10)
    axes[1].set_title("Income distribution by transit access level\n(Quintile 5 = best transit)", fontsize=11)

    fig.suptitle("Transit Access vs. Housing Affordability — Greater Boston Census Tracts",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "02_transit_vs_income.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("    → 02_transit_vs_income.png")


# ── Fig 3: Typology Map ───────────────────────────────────────────────────────

if HAVE_CENSUS and "typology" in census_gdf.columns:
    print("  12c: Typology map …")

    fig, ax = plt.subplots(figsize=(12, 14))
    simple_basemap(ax)

    census_proj = census_gdf.to_crs(CRS_PROJ)
    for typ, grp in census_proj.groupby("typology"):
        grp.plot(ax=ax, color=typology_colors.get(typ, "#CCCCCC"), alpha=0.75, zorder=1,
                 edgecolor="white", linewidth=0.3)

    # Overlay rail routes
    if not routes_dissolved.empty:
        routes_dissolved.to_crs(CRS_PROJ).plot(ax=ax, color="#333333", linewidth=1.2,
                                               alpha=0.6, zorder=2)

    # Overlay rail stops
    if not rail_stops_main.empty:
        rail_stops_main.to_crs(CRS_PROJ).plot(ax=ax, color="black", markersize=8, zorder=3)

    patches = [
        mpatches.Patch(color=c, label=t.replace("\n", " "), alpha=0.85)
        for t, c in typology_colors.items()
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=8.5,
              title="Neighborhood Typology", framealpha=0.9)

    ax.set_title(
        "Transit Access × Affordability Typology\nGreater Boston — MBTA Rail + Census Tracts",
        fontsize=13, fontweight="bold", pad=12
    )
    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_typology_map.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("    → 03_typology_map.png")


# ── Fig 4: Housing Developments vs Transit ───────────────────────────────────

if HAVE_DEV and "dist_to_rail_m" in developments_gdf.columns:
    print("  12d: Housing developments vs transit access …")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left: map of developments colored by proximity
    prox_order  = ["Walking (≤0.25 mi)", "Near (≤0.5 mi)", "Moderate (≤1 mi)", "Far (>1 mi)"]
    prox_colors = {"Walking (≤0.25 mi)": "#1A9850",
                   "Near (≤0.5 mi)"    : "#91CF60",
                   "Moderate (≤1 mi)"  : "#FEE08B",
                   "Far (>1 mi)"       : "#D73027"}

    dev_proj = developments_gdf.to_crs(CRS_PROJ)

    if not routes_dissolved.empty:
        routes_dissolved.to_crs(CRS_PROJ).plot(
            ax=axes[0], color="#AAAAAA", linewidth=1, alpha=0.5, zorder=1)

    for cat in prox_order:
        sub = dev_proj[dev_proj["transit_proximity"] == cat]
        if not sub.empty:
            sub.plot(ax=axes[0], color=prox_colors[cat], markersize=20,
                     marker="^", alpha=0.75, edgecolors="white",
                     linewidth=0.4, zorder=3, label=cat)

    axes[0].set_facecolor("#F0F0F0")
    axes[0].set_axis_off()
    axes[0].legend(title="Distance to Rail Stop", fontsize=8, loc="lower right", framealpha=0.9)
    axes[0].set_title("New Housing Developments\nby Distance to Rail Transit", fontsize=11, fontweight="bold")

    # Right: bar chart — units by proximity category
    if "total_units" in developments_gdf.columns:
        by_prox = (
            developments_gdf.groupby("transit_proximity")["total_units"]
            .sum()
            .reindex(prox_order)
            .fillna(0)
        )
        bars = axes[1].bar(
            range(len(prox_order)),
            by_prox.values / 1000,
            color=[prox_colors[p] for p in prox_order],
            edgecolor="white", linewidth=0.8,
        )
        axes[1].set_xticks(range(len(prox_order)))
        axes[1].set_xticklabels([p.replace(" ", "\n") for p in prox_order], fontsize=9)
        axes[1].set_ylabel("Housing Units (thousands)", fontsize=10)
        axes[1].set_title("New Housing Units by Proximity to Rail\n(Total units per proximity band)", fontsize=11, fontweight="bold")
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.05,
                             f"{h:.1f}k", ha="center", va="bottom", fontsize=8)
    else:
        # fallback: project count
        by_prox_cnt = (
            developments_gdf["transit_proximity"]
            .value_counts()
            .reindex(prox_order)
            .fillna(0)
        )
        axes[1].bar(range(len(prox_order)), by_prox_cnt.values,
                    color=[prox_colors[p] for p in prox_order], edgecolor="white")
        axes[1].set_xticks(range(len(prox_order)))
        axes[1].set_xticklabels([p.replace(" ", "\n") for p in prox_order], fontsize=9)
        axes[1].set_ylabel("Number of Projects", fontsize=10)
        axes[1].set_title("New Housing Projects by Proximity to Rail", fontsize=11, fontweight="bold")

    fig.suptitle("MassBuilds Housing Developments vs. MBTA Rail Accessibility — Greater Boston",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_developments_transit.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("    → 04_developments_transit.png")


# ── Fig 5: Transit Desert map (underserved low-income tracts) ─────────────────

if HAVE_CENSUS and "typology" in census_gdf.columns:
    print("  12e: Transit desert / underserved tracts map …")

    underserved_mask = census_gdf["typology"].str.contains("Underserved", na=False)
    displac_mask     = census_gdf["typology"].str.contains("Displacement", na=False)

    fig, ax = plt.subplots(figsize=(12, 14))
    simple_basemap(ax)
    census_proj = census_gdf.to_crs(CRS_PROJ)

    census_proj[~(underserved_mask | displac_mask)].plot(
        ax=ax, color="#DDDDDD", alpha=0.5, edgecolor="white", linewidth=0.3, zorder=1)
    census_proj[underserved_mask].plot(
        ax=ax, color="#F4A261", alpha=0.85, edgecolor="white", linewidth=0.3, zorder=2,
        label=f"Transit Desert + High Need ({underserved_mask.sum()} tracts)")
    census_proj[displac_mask].plot(
        ax=ax, color="#E63946", alpha=0.85, edgecolor="white", linewidth=0.3, zorder=2,
        label=f"Transit-Rich + High Need ({displac_mask.sum()} tracts)")

    if not routes_dissolved.empty:
        routes_dissolved.to_crs(CRS_PROJ).plot(
            ax=ax, color="#333333", linewidth=1.5, alpha=0.7, zorder=3)
    if not rail_stops_main.empty:
        rail_stops_main.to_crs(CRS_PROJ).plot(
            ax=ax, color="#333333", markersize=10, zorder=4)

    ax.legend(loc="lower right", fontsize=9, framealpha=0.9, title="Highlighted Areas")
    ax.set_title(
        "Where Do Low-Income Residents Lack Rail Access?\n"
        "Greater Boston Neighborhoods in Need of Better Transit",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(OUT_DIR / "05_transit_deserts.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("    → 05_transit_deserts.png")


# ── Fig 6: Service frequency distribution by poverty level ────────────────────

if HAVE_CENSUS and "transit_score" in census_gdf.columns and "poverty_rate" in census_gdf.columns:
    print("  12f: Transit frequency by poverty level …")

    df = census_gdf.dropna(subset=["poverty_rate", "transit_score"]).copy()
    df["poverty_quartile"] = pd.qcut(df["poverty_rate"], q=4,
                                      labels=["Q1\nLowest\nPoverty", "Q2", "Q3", "Q4\nHighest\nPoverty"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Violin plot: transit score by poverty quartile
    poverty_groups = [
        df[df["poverty_quartile"] == q]["transit_score"].values
        for q in df["poverty_quartile"].cat.categories
    ]
    vp = axes[0].violinplot(poverty_groups, positions=range(4), showmedians=True, showextrema=True)
    for pc, color in zip(vp["bodies"], ["#1A9850", "#91CF60", "#FEE08B", "#D73027"]):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(df["poverty_quartile"].cat.categories, fontsize=9)
    axes[0].set_ylabel("Transit Access Score\n(weekday trips / km²)", fontsize=10)
    axes[0].set_title("Do Poorer Neighborhoods Have\nWorse Transit Access?", fontsize=11, fontweight="bold")

    # Scatter: poverty rate vs. transit score, sized by population
    sc = axes[1].scatter(
        df["poverty_rate"],
        df["transit_score"],
        s=df["total_population"].fillna(100) / 50,
        c=df["transit_commute_pct"].fillna(0) if "transit_commute_pct" in df.columns else "#888888",
        cmap="Blues",
        alpha=0.6,
        edgecolors="none",
    )
    if "transit_commute_pct" in df.columns:
        cb = plt.colorbar(sc, ax=axes[1])
        cb.set_label("Transit commute (%)", fontsize=9)

    axes[1].set_xlabel("Poverty Rate (%)", fontsize=10)
    axes[1].set_ylabel("Transit Access Score", fontsize=10)
    axes[1].set_title("Poverty Rate vs. Transit Access\n(Size = population)", fontsize=11, fontweight="bold")

    # Annotate high-need / low-access quadrant
    q_med = df["poverty_rate"].median()
    a_med = df["transit_score"].median()
    axes[1].axvline(q_med, color="grey", linestyle="--", lw=1, alpha=0.5)
    axes[1].axhline(a_med, color="grey", linestyle="--", lw=1, alpha=0.5)
    axes[1].text(df["poverty_rate"].max() * 0.7, a_med * 0.1, "High Need\nLow Access\n(Underserved)",
                 fontsize=7, color="#D73027", ha="center")
    axes[1].text(df["poverty_rate"].min() * 1.5 + 1, df["transit_score"].max() * 0.8,
                 "Low Need\nHigh Access", fontsize=7, color="#1A9850", ha="center")

    fig.suptitle("Transit Access Equity — Greater Boston Census Tracts",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "06_equity_by_poverty.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("    → 06_equity_by_poverty.png")


# ── Fig 7: Developments affordability vs. transit (if data available) ─────────

if (HAVE_DEV and HAVE_CENSUS and
        "dist_to_rail_m" in developments_gdf.columns and
        "affordable_pct" in developments_gdf.columns):

    print("  12g: Affordability of developments vs transit proximity …")

    dev_af = developments_gdf.dropna(subset=["affordable_pct", "dist_to_rail_m", "total_units"]).copy()
    dev_af = dev_af[dev_af["total_units"] > 0]

    if len(dev_af) > 10:
        fig, ax = plt.subplots(figsize=(10, 7))

        sc = ax.scatter(
            dev_af["dist_to_rail_km"],
            dev_af["affordable_pct"],
            s=dev_af["total_units"].clip(0, 500),
            c=dev_af["affordable_pct"],
            cmap="RdYlGn",
            alpha=0.7,
            edgecolors="white",
            linewidth=0.5,
        )
        cb = plt.colorbar(sc, ax=ax)
        cb.set_label("% Affordable Units", fontsize=9)
        ax.axvline(0.4, color="#1A9850", linestyle="--", lw=1.5, label="0.25 mi walk threshold")
        ax.axvline(0.8, color="#FEB24C", linestyle="--", lw=1.5, label="0.5 mi walk threshold")
        ax.set_xlabel("Distance to Nearest Rail Stop (km)", fontsize=11)
        ax.set_ylabel("% Affordable Units in Development", fontsize=11)
        ax.set_title(
            "Are Affordable Housing Developments Being Built Near Rail?\n"
            "Greater Boston MassBuilds Projects (size = total units)",
            fontsize=12, fontweight="bold",
        )
        ax.legend(fontsize=9)
        plt.tight_layout()
        fig.savefig(OUT_DIR / "07_affordability_vs_transit.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("    → 07_affordability_vs_transit.png")


# ---------------------------------------------------------------------------
# 13. Summary report
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)
print(f"\nOutputs saved to: {OUT_DIR.relative_to(REPO_DIR)}/")
print()

outputs_made = sorted(OUT_DIR.glob("*.png")) + sorted(OUT_DIR.glob("*.geojson")) + sorted(OUT_DIR.glob("*.csv"))
for f in outputs_made:
    size = f.stat().st_size
    print(f"  {f.name:<45}  {size/1024:>7.1f} KB")

print()
print("Key findings to explore:")
if HAVE_CENSUS and "typology" in census_gdf.columns:
    print(f"  • Typology breakdown → {OUT_DIR.relative_to(REPO_DIR)}/typology_summary.csv")
    for t, grp in census_gdf.groupby("typology"):
        pop = grp["total_population"].sum() if "total_population" in grp.columns else 0
        print(f"    - {t.replace(chr(10), ' ')}: {len(grp)} tracts, ~{pop:,.0f} people")

if HAVE_DEV and "dist_to_rail_m" in developments_gdf.columns:
    walkers = developments_gdf[developments_gdf["dist_to_rail_m"] <= 400]
    total_u = developments_gdf["total_units"].sum() if "total_units" in developments_gdf.columns else len(developments_gdf)
    walk_u  = walkers["total_units"].sum() if "total_units" in walkers.columns else len(walkers)
    print(f"\n  • Housing developments: {len(developments_gdf):,} projects in Greater Boston")
    print(f"    - {len(walkers)} ({len(walkers)/len(developments_gdf)*100:.0f}%) within ¼-mile walk of rail")
    if total_u > 0:
        print(f"    - {walk_u/total_u*100:.0f}% of units are within walking distance of rail")

print()
print("Research question summary:")
print("  → See figures 02, 03, and 06 for the core transit-affordability story")
print("  → Fig 03 (typology map): which neighborhoods are 'transit-rich but costly'")
print("     vs 'transit desert + high need' (the equity gap)")
print("  → Fig 04: are new housing units being built near quality transit?")
print("  → Fig 07: are those near-transit developments actually affordable?")

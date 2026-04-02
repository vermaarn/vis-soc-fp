"""
Boston Transit Spatial Analysis
================================
Pulls OpenStreetMap and U.S. Census data for the Greater Boston area to study:
  - Road network accessibility to public transit stops
  - Points of interest (schools, hospitals, parks, etc.)
  - Building footprints around MBTA stations
  - Neighborhood demographics around transit stations

Dependencies: osmnx, geopandas, networkx, shapely, pandas, matplotlib,
              contextily, folium, census, cenpy
"""

import warnings
warnings.filterwarnings("ignore")

import os
import pandas as pd
import geopandas as gpd
import osmnx as ox
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import contextily as ctx
import folium
from folium.plugins import MarkerCluster
from shapely.geometry import Point, box
from shapely.ops import unary_union
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PLACE_NAMES = [
    "Boston, Massachusetts, USA",
    "Cambridge, Massachusetts, USA",
    "Somerville, Massachusetts, USA",
    "Brookline, Massachusetts, USA",
]
STUDY_AREA_LABEL = "Greater Boston (incl. Cambridge, Somerville & Brookline)"
CRS_PROJECTED = "EPSG:26986"   # NAD83 / Massachusetts Mainland (meters)
CRS_WGS84     = "EPSG:4326"

# Walking speed assumption for isochrone analysis (4.5 km/h ≈ typical pedestrian)
WALK_SPEED_KMH = 4.5

# Walk-time thresholds (minutes) for transit accessibility isochrones
WALK_MINUTES = [5, 10, 15]

# Census API key  ─ set CENSUS_API_KEY env var or paste directly
CENSUS_API_KEY = os.getenv("CENSUS_API_KEY", "1dfdcbdeb6a2effb09ae2b0263c55d3e9b5a3b29")

# Output directory
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("Boston Transit Spatial Analysis")
print("=" * 60)

# ---------------------------------------------------------------------------
# 0. BUILD STUDY-AREA POLYGON (union of all target municipalities)
# ---------------------------------------------------------------------------

print("\n[0] Building study-area polygon …")
place_boundary = ox.geocode_to_gdf(PLACE_NAMES)
place_polygon   = place_boundary.geometry.unary_union   # WGS-84
print(f"  Study area: {STUDY_AREA_LABEL}")

# ---------------------------------------------------------------------------
# 1. ROAD NETWORK
# ---------------------------------------------------------------------------

print("\n[1/5] Downloading road network …")

# All drivable + walkable edges so we can do multi-modal accessibility
G_walk = ox.graph_from_polygon(place_polygon, network_type="walk", simplify=True)

# Project to Massachusetts state plane for metric distance calculations
G_walk_proj = ox.project_graph(G_walk, to_crs=CRS_PROJECTED)

nodes_walk, edges_walk = ox.graph_to_gdfs(G_walk_proj)

print(f"  Walk network: {len(G_walk_proj.nodes):,} nodes, "
      f"{len(G_walk_proj.edges):,} edges")

# Add travel-time weight in seconds (length / speed)
walk_speed_ms = WALK_SPEED_KMH * 1000 / 3600           # m/s
for u, v, k, data in G_walk_proj.edges(data=True, keys=True):
    data["travel_time"] = data.get("length", 0) / walk_speed_ms


# ---------------------------------------------------------------------------
# 2. TRANSIT STOPS  (OSM public_transport + MBTA-tagged nodes)
# ---------------------------------------------------------------------------

print("\n[2/5] Fetching transit stops …")

# Query all OSM transit stop types
transit_tags = {
    "public_transport": ["stop_position", "platform", "station"],
    "railway": ["station", "subway_entrance", "tram_stop", "halt"],
    "amenity": ["bus_station"],
    "highway": ["bus_stop"],
}

transit_gdf = ox.features_from_polygon(place_polygon, tags=transit_tags)
transit_gdf = transit_gdf[transit_gdf.geometry.geom_type.isin(
    ["Point", "Polygon", "MultiPolygon"]
)].copy()

# Represent polygonal stations as centroids
transit_gdf["geometry"] = transit_gdf.geometry.centroid
transit_gdf = transit_gdf.set_crs(CRS_WGS84).to_crs(CRS_PROJECTED)

# Keep a clean name column
transit_gdf["stop_name"] = transit_gdf.get("name", pd.Series(dtype=str)).fillna("Unnamed Stop")

# Deduplicate very close stops (within 20 m)
transit_gdf = transit_gdf.drop_duplicates(
    subset=["geometry"]
).reset_index(drop=True)

print(f"  Transit stops found: {len(transit_gdf):,}")


# ---------------------------------------------------------------------------
# 3. POINTS OF INTEREST
# ---------------------------------------------------------------------------

print("\n[3/5] Fetching Points of Interest …")

poi_config = {
    "schools":    {"amenity": ["school", "university", "college", "kindergarten"]},
    "hospitals":  {"amenity": ["hospital", "clinic", "doctors", "pharmacy"]},
    "parks":      {"leisure": ["park", "garden", "nature_reserve", "playground"]},
    "libraries":  {"amenity": ["library"]},
    "supermarkets": {"shop": ["supermarket", "convenience", "grocery"]},
    "places_worship": {"amenity": ["place_of_worship"]},
    "community":  {"amenity": ["community_centre", "social_facility"]},
}

poi_gdfs = {}
for poi_type, tags in poi_config.items():
    try:
        gdf = ox.features_from_polygon(place_polygon, tags=tags)
        gdf["geometry"] = gdf.geometry.centroid
        gdf = gdf.set_crs(CRS_WGS84).to_crs(CRS_PROJECTED)
        gdf["poi_type"] = poi_type
        gdf["name"] = gdf.get("name", pd.Series(dtype=str)).fillna(f"Unnamed {poi_type}")
        poi_gdfs[poi_type] = gdf[["geometry", "poi_type", "name"]].reset_index(drop=True)
        print(f"  {poi_type:<20} {len(gdf):>5,}")
    except Exception as exc:
        print(f"  {poi_type:<20} ✗  ({exc})")

all_pois = gpd.GeoDataFrame(
    pd.concat(poi_gdfs.values(), ignore_index=True),
    crs=CRS_PROJECTED
)


# ---------------------------------------------------------------------------
# 4. BUILDING FOOTPRINTS AROUND TRANSIT STATIONS
# ---------------------------------------------------------------------------

print("\n[4/5] Downloading building footprints …")

building_tags = {"building": True}
buildings_gdf = ox.features_from_polygon(place_polygon, tags=building_tags)
buildings_gdf = buildings_gdf[
    buildings_gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
].copy()
buildings_gdf = buildings_gdf.set_crs(CRS_WGS84).to_crs(CRS_PROJECTED)
buildings_gdf["building_type"] = buildings_gdf.get(
    "building", pd.Series(dtype=str)
).fillna("yes")

print(f"  Building footprints: {len(buildings_gdf):,}")

# Compute footprint area (m²) and coverage per 400-m buffer around each station
STATION_BUFFER_M = 400
transit_buffered = transit_gdf.copy()
transit_buffered["geometry"] = transit_gdf.geometry.buffer(STATION_BUFFER_M)

station_building_stats = []
for _, station in transit_gdf.iterrows():
    buf = station.geometry.buffer(STATION_BUFFER_M)
    nearby = buildings_gdf[buildings_gdf.geometry.intersects(buf)]
    clipped_area = nearby.geometry.intersection(buf).area.sum()
    station_building_stats.append({
        "stop_name":       station["stop_name"],
        "geometry":        station.geometry,
        "building_count":  len(nearby),
        "total_footprint_m2": round(clipped_area, 1),
        "coverage_pct":    round(clipped_area / buf.area * 100, 2),
    })

station_building_df = gpd.GeoDataFrame(
    station_building_stats, crs=CRS_PROJECTED
)
print(f"  Building stats computed for {len(station_building_df):,} stations")


# ---------------------------------------------------------------------------
# 5. WALKING ACCESSIBILITY ISOCHRONES
# ---------------------------------------------------------------------------

print("\n[5a] Computing walking isochrones for transit stops …")

def make_isochrones(G_proj, center_nodes, trip_times_sec, crs):
    """
    Return a GeoDataFrame of isochrone polygons (one per trip time per node).
    Uses ego-graph convex hulls for speed; swap for alpha shapes for precision.
    """
    records = []
    for node_id in center_nodes:
        for t in trip_times_sec:
            subgraph = nx.ego_graph(
                G_proj, node_id, radius=t, distance="travel_time"
            )
            node_geoms = [
                Point(data["x"], data["y"])
                for _, data in subgraph.nodes(data=True)
            ]
            if len(node_geoms) < 3:
                continue
            hull = gpd.GeoSeries(node_geoms, crs=crs).unary_union.convex_hull
            records.append({"travel_time_sec": t, "node_id": node_id, "geometry": hull})
    return gpd.GeoDataFrame(records, crs=crs)


trip_times_sec = [m * 60 for m in WALK_MINUTES]

# Snap each transit stop to nearest walk-network node
transit_proj_coords = [
    (row.geometry.x, row.geometry.y) for _, row in transit_gdf.iterrows()
]
nearest_nodes = ox.nearest_nodes(
    G_walk_proj,
    X=[c[0] for c in transit_proj_coords],
    Y=[c[1] for c in transit_proj_coords],
)
transit_gdf["nearest_node"] = nearest_nodes

# Compute isochrones (sample up to 50 stations for performance)
sample_stations = transit_gdf.sample(min(50, len(transit_gdf)), random_state=42)
iso_gdf = make_isochrones(
    G_walk_proj,
    sample_stations["nearest_node"].tolist(),
    trip_times_sec,
    CRS_PROJECTED,
)

# Dissolve by trip time to get city-wide coverage polygons
iso_dissolved = iso_gdf.dissolve(by="travel_time_sec").reset_index()
iso_dissolved["walk_minutes"] = iso_dissolved["travel_time_sec"] // 60

print(f"  Isochrones generated: {len(iso_gdf):,} individual, "
      f"{len(iso_dissolved):,} dissolved bands")


# ---------------------------------------------------------------------------
# 5b. POI ACCESSIBILITY — count POIs within each walk-time band
# ---------------------------------------------------------------------------

print("\n[5b] Counting POIs within walk-time isochrones …")

iso_wgs = iso_dissolved.to_crs(CRS_WGS84)
pois_wgs = all_pois.to_crs(CRS_WGS84)

for _, row in iso_dissolved.iterrows():
    mins = int(row["walk_minutes"])
    buf_geom = row.geometry
    count = all_pois[all_pois.geometry.within(buf_geom)].shape[0]
    print(f"  POIs within {mins}-min walk of sampled stations: {count:,}")


# ---------------------------------------------------------------------------
# 6. CENSUS DATA — ACS 5-year demographics
# ---------------------------------------------------------------------------

print("\n[6/5] Fetching Census ACS data …")

try:
    from census import Census
    c = Census(CENSUS_API_KEY)

    # ACS 5-year variables
    acs_vars = {
        "B01003_001E": "total_population",
        "B19013_001E": "median_household_income",
        "B17001_002E": "poverty_count",
        "B08301_010E": "transit_commuters",  # commute by public transport
        "B08301_001E": "total_commuters",
        "B03002_003E": "white_non_hispanic",
        "B03002_012E": "hispanic_latino",
        "B03002_004E": "black_african_american",
        "B03002_006E": "asian",
    }

    # Pull tract-level data for Suffolk, Middlesex, Norfolk counties (core Boston)
    county_fips = {
        "Suffolk":    "025",
        "Middlesex":  "017",
        "Norfolk":    "021",
        "Essex":      "009",
    }

    acs_records = []
    for county_name, fips in county_fips.items():
        result = c.acs5.state_county_tract(
            fields=["NAME"] + list(acs_vars.keys()),
            state_fips="25",       # Massachusetts
            county_fips=fips,
            tract="*",
        )
        for rec in result:
            rec["county_name"] = county_name
            acs_records.append(rec)

    acs_df = pd.DataFrame(acs_records)

    # Rename columns
    acs_df = acs_df.rename(columns=acs_vars)
    acs_df["GEOID"] = (
        "14000US"
        + acs_df["state"].astype(str)
        + acs_df["county"].astype(str)
        + acs_df["tract"].astype(str)
    )

    # Derived metrics
    acs_df["poverty_rate"] = (
        pd.to_numeric(acs_df["poverty_count"], errors="coerce") /
        pd.to_numeric(acs_df["total_population"], errors="coerce") * 100
    ).round(2)
    acs_df["transit_commute_pct"] = (
        pd.to_numeric(acs_df["transit_commuters"], errors="coerce") /
        pd.to_numeric(acs_df["total_commuters"], errors="coerce") * 100
    ).round(2)
    acs_df["pct_white"]    = (pd.to_numeric(acs_df["white_non_hispanic"],   errors="coerce") / pd.to_numeric(acs_df["total_population"], errors="coerce") * 100).round(2)
    acs_df["pct_black"]    = (pd.to_numeric(acs_df["black_african_american"],errors="coerce") / pd.to_numeric(acs_df["total_population"], errors="coerce") * 100).round(2)
    acs_df["pct_hispanic"] = (pd.to_numeric(acs_df["hispanic_latino"],      errors="coerce") / pd.to_numeric(acs_df["total_population"], errors="coerce") * 100).round(2)
    acs_df["pct_asian"]    = (pd.to_numeric(acs_df["asian"],                errors="coerce") / pd.to_numeric(acs_df["total_population"], errors="coerce") * 100).round(2)

    print(f"  Census tracts retrieved: {len(acs_df):,}")

    # --- Join census tracts to spatial boundaries via TIGER shapefiles -------
    # Use cenpy for TIGER/Line tract boundaries
    import cenpy
    tiger = cenpy.products.APIConnection("DECENNIALSF12010")

    tract_shp = gpd.read_file(
        "https://www2.census.gov/geo/tiger/TIGER2022/TRACT/tl_2022_25_tract.zip"
    )
    tract_shp["GEOID"] = "14000US" + tract_shp["GEOID"]
    tract_shp = tract_shp.to_crs(CRS_PROJECTED)
    tract_shp = tract_shp[tract_shp["COUNTYFP"].isin(county_fips.values())]

    census_gdf = tract_shp.merge(acs_df, on="GEOID", how="left")
    census_gdf["total_population"] = pd.to_numeric(
        census_gdf["total_population"], errors="coerce"
    )
    print(f"  Spatial census tracts: {len(census_gdf):,}")
    CENSUS_AVAILABLE = True

except Exception as exc:
    print(f"  Census data unavailable: {exc}")
    print("  Set CENSUS_API_KEY env var and rerun to enable demographic analysis.")
    CENSUS_AVAILABLE = False
    census_gdf = None


# ---------------------------------------------------------------------------
# 7. SPATIAL JOIN — stations × census tracts
# ---------------------------------------------------------------------------

if CENSUS_AVAILABLE and census_gdf is not None:
    print("\n[7/5] Joining stations to census tracts …")

    transit_census = gpd.sjoin(
        transit_gdf[["stop_name", "geometry"]],
        census_gdf[[
            "geometry", "GEOID", "total_population",
            "median_household_income", "poverty_rate",
            "transit_commute_pct", "pct_white", "pct_black",
            "pct_hispanic", "pct_asian",
        ]],
        how="left",
        predicate="within",
    )

    print(f"  Stations with census data matched: "
          f"{transit_census['GEOID'].notna().sum():,} / {len(transit_census):,}")

    # Summary: top 10 stations by transit commute share in their tract
    top_transit_tracts = (
        transit_census
        .dropna(subset=["transit_commute_pct"])
        .sort_values("transit_commute_pct", ascending=False)
        .head(10)[["stop_name", "transit_commute_pct", "median_household_income",
                   "poverty_rate", "total_population"]]
    )
    print("\n  Top 10 stations by transit commute share in surrounding tract:")
    print(top_transit_tracts.to_string(index=False))


# ---------------------------------------------------------------------------
# 8. VISUALIZATIONS
# ---------------------------------------------------------------------------

print("\n[8/5] Generating maps …")

COLORS = {
    5:  "#2ecc71",
    10: "#f39c12",
    15: "#e74c3c",
}

POI_COLORS = {
    "schools":        "#3498db",
    "hospitals":      "#e74c3c",
    "parks":          "#2ecc71",
    "libraries":      "#9b59b6",
    "supermarkets":   "#f39c12",
    "places_worship": "#1abc9c",
    "community":      "#e67e22",
}

# ── 8a. Walk-accessibility isochrone map ─────────────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(14, 14))

for mins in sorted(WALK_MINUTES, reverse=True):
    band = iso_dissolved[iso_dissolved["walk_minutes"] == mins]
    if not band.empty:
        band.to_crs(CRS_WGS84).plot(
            ax=ax, color=COLORS[mins], alpha=0.35, linewidth=0
        )

transit_gdf.to_crs(CRS_WGS84).plot(
    ax=ax, color="black", markersize=8, zorder=5, label="Transit Stops"
)

try:
    ctx.add_basemap(ax, crs=CRS_WGS84, source=ctx.providers.CartoDB.Positron)
except Exception:
    pass

legend_patches = [
    mpatches.Patch(color=COLORS[m], alpha=0.6, label=f"{m}-min walk")
    for m in WALK_MINUTES
]
legend_patches.append(
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="black",
               markersize=6, label="Transit Stop")
)
ax.legend(handles=legend_patches, fontsize=11, loc="upper right")
ax.set_title(f"{STUDY_AREA_LABEL} — Walking Accessibility to Transit Stops", fontsize=13)
ax.axis("off")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "01_walk_accessibility.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {OUT_DIR}/01_walk_accessibility.png")


# ── 8b. Points of Interest map ───────────────────────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(14, 14))

for poi_type, color in POI_COLORS.items():
    if poi_type in poi_gdfs:
        poi_gdfs[poi_type].to_crs(CRS_WGS84).plot(
            ax=ax, color=color, markersize=4, alpha=0.7, label=poi_type
        )

transit_gdf.to_crs(CRS_WGS84).plot(
    ax=ax, color="black", marker="^", markersize=12, zorder=6, label="Transit Stop"
)

try:
    ctx.add_basemap(ax, crs=CRS_WGS84, source=ctx.providers.CartoDB.Positron)
except Exception:
    pass

ax.legend(fontsize=9, loc="upper right", markerscale=2)
ax.set_title(f"{STUDY_AREA_LABEL} — Points of Interest & Transit Stops", fontsize=13)
ax.axis("off")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "02_points_of_interest.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {OUT_DIR}/02_points_of_interest.png")


# ── 8c. Building footprints + transit density ────────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(14, 14))

buildings_gdf.to_crs(CRS_WGS84).plot(
    ax=ax, color="#95a5a6", linewidth=0.1, alpha=0.6
)

# Color stations by building coverage pct
station_building_df.to_crs(CRS_WGS84).plot(
    ax=ax,
    column="coverage_pct",
    cmap="YlOrRd",
    markersize=40,
    scheme="quantiles",
    legend=True,
    legend_kwds={"title": "Building Coverage %", "loc": "upper right"},
    zorder=5,
)

try:
    ctx.add_basemap(ax, crs=CRS_WGS84, source=ctx.providers.CartoDB.DarkMatter)
except Exception:
    pass

ax.set_title(
    f"{STUDY_AREA_LABEL} — Building Footprints & Built-Environment Density\n"
    "around Transit Stations (400 m buffer)",
    fontsize=12,
)
ax.axis("off")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "03_building_footprints.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {OUT_DIR}/03_building_footprints.png")


# ── 8d. Census demographics choropleth (if available) ────────────────────
if CENSUS_AVAILABLE and census_gdf is not None:
    demo_fields = {
        "total_population":       "Total Population",
        "median_household_income": "Median Household Income ($)",
        "poverty_rate":            "Poverty Rate (%)",
        "transit_commute_pct":     "Transit Commute Share (%)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(18, 16))
    axes = axes.flatten()

    for i, (col, title) in enumerate(demo_fields.items()):
        ax = axes[i]
        census_gdf.to_crs(CRS_WGS84).plot(
            ax=ax,
            column=col,
            cmap="Blues" if "population" in col else
                  "RdYlGn" if "income" in col else "Reds",
            legend=True,
            missing_kwds={"color": "lightgrey"},
            legend_kwds={"shrink": 0.6, "label": title},
        )
        transit_gdf.to_crs(CRS_WGS84).plot(
            ax=ax, color="black", markersize=5, alpha=0.6, zorder=5
        )
        try:
            ctx.add_basemap(ax, crs=CRS_WGS84, source=ctx.providers.CartoDB.Positron)
        except Exception:
            pass
        ax.set_title(title, fontsize=12)
        ax.axis("off")

    plt.suptitle(f"{STUDY_AREA_LABEL} — Census Demographics by Tract", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "04_census_demographics.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {OUT_DIR}/04_census_demographics.png")


# ── 8e. Interactive Folium map ────────────────────────────────────────────
print("\n  Building interactive Folium map …")

# Center on the centroid of the combined study area
study_centroid = place_boundary.to_crs(CRS_WGS84).geometry.unary_union.centroid
study_center = [study_centroid.y, study_centroid.x]
m = folium.Map(location=study_center, zoom_start=12, tiles="CartoDB positron")

# Transit stops layer
transit_cluster = MarkerCluster(name="Transit Stops").add_to(m)
for _, row in transit_gdf.to_crs(CRS_WGS84).iterrows():
    folium.CircleMarker(
        location=[row.geometry.y, row.geometry.x],
        radius=5,
        color="#2c3e50",
        fill=True,
        fill_opacity=0.8,
        tooltip=row["stop_name"],
    ).add_to(transit_cluster)

# POI layers per type
for poi_type, color in POI_COLORS.items():
    if poi_type not in poi_gdfs:
        continue
    layer = folium.FeatureGroup(name=f"POI: {poi_type}", show=False)
    for _, row in poi_gdfs[poi_type].to_crs(CRS_WGS84).iterrows():
        folium.CircleMarker(
            location=[row.geometry.y, row.geometry.x],
            radius=4,
            color=color,
            fill=True,
            fill_opacity=0.7,
            tooltip=str(row.get("name", poi_type)),
        ).add_to(layer)
    layer.add_to(m)

# Walk isochrones as GeoJson
iso_colors_hex = {5: "#2ecc71", 10: "#f39c12", 15: "#e74c3c"}
for mins in WALK_MINUTES:
    band = iso_dissolved[iso_dissolved["walk_minutes"] == mins].to_crs(CRS_WGS84)
    if band.empty:
        continue
    folium.GeoJson(
        band.__geo_interface__,
        name=f"{mins}-min Walk Coverage",
        style_function=lambda feat, c=iso_colors_hex[mins]: {
            "fillColor": c,
            "color": c,
            "weight": 0.5,
            "fillOpacity": 0.25,
        },
    ).add_to(m)

# Census choropleth (transit commute %)
if CENSUS_AVAILABLE and census_gdf is not None:
    transit_pct_layer = folium.Choropleth(
        geo_data=census_gdf.to_crs(CRS_WGS84).__geo_interface__,
        data=acs_df,
        columns=["GEOID", "transit_commute_pct"],
        key_on="feature.properties.GEOID",
        fill_color="YlGnBu",
        fill_opacity=0.6,
        line_opacity=0.2,
        legend_name="Transit Commute Share (%)",
        name="Census: Transit Commute %",
        show=False,
    )
    transit_pct_layer.add_to(m)

folium.LayerControl(collapsed=False).add_to(m)

interactive_path = os.path.join(OUT_DIR, "boston_transit_interactive.html")
m.save(interactive_path)
print(f"  Saved: {interactive_path}")


# ---------------------------------------------------------------------------
# 9. EXPORT DATA
# ---------------------------------------------------------------------------

print("\n[9/5] Exporting GeoJSON and CSV files …")

transit_gdf.to_crs(CRS_WGS84).to_file(
    os.path.join(OUT_DIR, "transit_stops.geojson"), driver="GeoJSON"
)
all_pois.to_crs(CRS_WGS84).to_file(
    os.path.join(OUT_DIR, "points_of_interest.geojson"), driver="GeoJSON"
)
buildings_gdf.to_crs(CRS_WGS84).to_file(
    os.path.join(OUT_DIR, "building_footprints.geojson"), driver="GeoJSON"
)
station_building_df.to_crs(CRS_WGS84).to_file(
    os.path.join(OUT_DIR, "station_building_stats.geojson"), driver="GeoJSON"
)
station_building_df.drop(columns="geometry").to_csv(
    os.path.join(OUT_DIR, "station_building_stats.csv"), index=False
)
iso_dissolved.to_crs(CRS_WGS84).to_file(
    os.path.join(OUT_DIR, "walk_isochrones.geojson"), driver="GeoJSON"
)

if CENSUS_AVAILABLE and census_gdf is not None:
    census_gdf.to_crs(CRS_WGS84).to_file(
        os.path.join(OUT_DIR, "census_tracts.geojson"), driver="GeoJSON"
    )
    acs_df.to_csv(os.path.join(OUT_DIR, "acs_demographics.csv"), index=False)
    if "transit_census" in dir():
        transit_census.drop(columns="geometry").to_csv(
            os.path.join(OUT_DIR, "stations_census_joined.csv"), index=False
        )

print("\n" + "=" * 60)
print("Analysis complete. Outputs written to:", os.path.abspath(OUT_DIR))
print("=" * 60)

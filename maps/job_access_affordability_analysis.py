"""
Boston Job Access & Affordability Analysis
==========================================
Uses outputs from boston_transit_analysis.py to answer:
  - Are neighborhoods with strong transit (job) access also affordable
    for people who need that access most?
  - Who lives within walking distance of transit?
  - Which stations sit in high-need vs affluent areas?
  - Correlation between transit access and income/poverty
  - Transit-dependent but poorly served tracts
  - TOD opportunity zones (MBTA Communities Act 0.5-mile context)

Run boston_transit_analysis.py first to generate outputs in maps/outputs/.
Dependencies: geopandas, pandas, matplotlib, contextily, numpy
"""

import warnings
warnings.filterwarnings("ignore")

import os
import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CRS_PROJECTED = "EPSG:26986"
CRS_WGS84 = "EPSG:4326"

# boston_transit_analysis.py writes to "outputs/" relative to where it's run (fp1/).
# This script lives in maps/, so outputs are one directory up.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)
OUT_DIR = os.path.join(REPO_DIR, "outputs")
OUT_EQUITY = os.path.join(OUT_DIR, "equity_analysis")
os.makedirs(OUT_EQUITY, exist_ok=True)

# Buffers
STATION_BUFFER_M = 400
TOD_BUFFER_M = 804  # ~0.5 mile for MBTA Communities Act

STUDY_AREA_LABEL = "Greater Boston (incl. Cambridge, Somerville & Brookline)"

print("=" * 60)
print("Greater Boston Job Access & Affordability Analysis")
print("=" * 60)

# ---------------------------------------------------------------------------
# Load data (from boston_transit_analysis outputs)
# ---------------------------------------------------------------------------

def load_geojson(name, required=True):
    path = os.path.join(OUT_DIR, name)
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(
                f"Missing {path}. Run boston_transit_analysis.py from maps/ first."
            )
        return None
    gdf = gpd.read_file(path)
    if gdf.crs != CRS_PROJECTED:
        gdf = gdf.to_crs(CRS_PROJECTED)
    return gdf

def load_csv(name, required=True):
    path = os.path.join(OUT_DIR, name)
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(
                f"Missing {path}. Run boston_transit_analysis.py from maps/ first."
            )
        return None
    return pd.read_csv(path)

print("\n[0] Loading data from boston_transit_analysis outputs …")

transit_gdf = load_geojson("transit_stops.geojson")
census_gdf = load_geojson("census_tracts.geojson", required=False)
acs_df = load_csv("acs_demographics.csv", required=False)
station_building_df = load_geojson("station_building_stats.geojson", required=False)
iso_dissolved = load_geojson("walk_isochrones.geojson", required=False)

CENSUS_AVAILABLE = census_gdf is not None and not census_gdf.empty and acs_df is not None
if not CENSUS_AVAILABLE:
    print("  Census/demographic data not found; equity analyses will be skipped.")
else:
    print(f"  Transit stops: {len(transit_gdf):,}")
    print(f"  Census tracts: {len(census_gdf):,}")
    print(f"  Station building stats: {len(station_building_df):,}" if station_building_df is not None else "  Station building stats: N/A")
    print(f"  Isochrones: {len(iso_dissolved):,}" if iso_dissolved is not None else "  Isochrones: N/A")

# Ensure numeric types for census
if CENSUS_AVAILABLE:
    for col in ["median_household_income", "poverty_rate", "transit_commute_pct",
                "total_population", "pct_white", "pct_black", "pct_hispanic", "pct_asian"]:
        if col in census_gdf.columns:
            census_gdf[col] = pd.to_numeric(census_gdf[col], errors="coerce")

# ---------------------------------------------------------------------------
# 1. Tract-level transit access index (stops per tract / area)
# ---------------------------------------------------------------------------

def build_tract_transit_access(census_gdf, transit_gdf):
    """Stations per tract (point-in-polygon) and per sq km."""
    tracts = census_gdf[["GEOID", "geometry"]].copy()
    n_stations = gpd.sjoin(
        transit_gdf[["geometry"]].assign(stop_id=range(len(transit_gdf))),
        tracts,
        how="inner",
        predicate="within",
    ).groupby("GEOID").size().reindex(tracts["GEOID"]).fillna(0).astype(int)
    tracts["n_stations"] = n_stations.values
    tracts["area_km2"] = tracts.geometry.to_crs(CRS_PROJECTED).area / 1e6
    tracts["stations_per_km2"] = (tracts["n_stations"] / tracts["area_km2"].replace(0, np.nan)).fillna(0)
    return tracts

if CENSUS_AVAILABLE:
    tract_access = build_tract_transit_access(census_gdf, transit_gdf)
    census_gdf = census_gdf.merge(
        tract_access[["GEOID", "n_stations", "stations_per_km2"]],
        on="GEOID",
        how="left",
    )

# ---------------------------------------------------------------------------
# 2. Job-access × affordability typology (tract categories)
# ---------------------------------------------------------------------------

def analysis_1_typology(census_gdf):
    """High/low access × high/low need -> 4 categories."""
    df = census_gdf.copy()
    df["need_index"] = (
        df["poverty_rate"].fillna(0) - df["poverty_rate"].median()
    ) - (df["median_household_income"].fillna(0) - df["median_household_income"].median()) / 1e4
    df["access_index"] = df["stations_per_km2"].fillna(0)
    # Terciles
    df["access_tercile"] = pd.qcut(
        df["access_index"].replace(0, np.nan),
        q=3,
        labels=["low", "mid", "high"],
        duplicates="drop",
    ).fillna("low")
    df["need_tercile"] = pd.qcut(
        df["need_index"].rank(method="first"),
        q=3,
        labels=["low", "mid", "high"],
    )
    df["typology"] = df["access_tercile"].astype(str) + "_access_" + df["need_tercile"].astype(str) + "_need"
    return df

if CENSUS_AVAILABLE:
    print("\n[1] Job-access × affordability typology …")
    census_typed = analysis_1_typology(census_gdf)
    summary_typology = (
        census_typed.groupby("typology", observed=True)
        .agg(
            tracts=("GEOID", "count"),
            pop=("total_population", "sum"),
            median_income=("median_household_income", "median"),
            poverty_rate_avg=("poverty_rate", "mean"),
            transit_commute_avg=("transit_commute_pct", "mean"),
        )
        .round(2)
    )
    print(summary_typology.to_string())
    census_typed.to_crs(CRS_WGS84).to_file(
        os.path.join(OUT_EQUITY, "tract_typology.geojson"), driver="GeoJSON"
    )
    summary_typology.to_csv(os.path.join(OUT_EQUITY, "typology_summary.csv"))

# ---------------------------------------------------------------------------
# 3. Who lives near transit? (population in isochrone bands)
# ---------------------------------------------------------------------------

def analysis_2_buffer_demographics(iso_dissolved, census_gdf):
    """Area-weighted demographics within 5/10/15 min walk bands."""
    if iso_dissolved is None or census_gdf is None:
        return None
    census_proj = census_gdf.to_crs(CRS_PROJECTED)
    census_proj["tract_area"] = census_proj.geometry.area
    results = []
    for _, row in iso_dissolved.iterrows():
        band = row.geometry
        mins = int(row.get("walk_minutes", 0))
        if band is None or band.is_empty:
            continue
        inter = census_proj.copy()
        inter["overlap"] = inter.geometry.intersection(band).area
        inter = inter[inter["overlap"] > 0]
        if inter.empty:
            results.append({"walk_minutes": mins, "population": 0})
            continue
        inter["weight"] = inter["overlap"] / inter["tract_area"].replace(0, np.nan)
        inter["weight"] = inter["weight"].clip(0, 1)
        pop = (inter["total_population"].fillna(0) * inter["weight"]).sum()
        income = (inter["median_household_income"].fillna(0) * inter["weight"]).sum() / inter["weight"].sum() if inter["weight"].sum() > 0 else np.nan
        poverty = (inter["poverty_rate"].fillna(0) * inter["weight"]).sum() / inter["weight"].sum() if inter["weight"].sum() > 0 else np.nan
        transit_pct = (inter["transit_commute_pct"].fillna(0) * inter["weight"]).sum() / inter["weight"].sum() if inter["weight"].sum() > 0 else np.nan
        results.append({
            "walk_minutes": mins,
            "population": round(pop, 0),
            "median_income_weighted": round(income, 0),
            "poverty_rate_weighted": round(poverty, 2),
            "transit_commute_pct_weighted": round(transit_pct, 2),
        })
    return pd.DataFrame(results)

if CENSUS_AVAILABLE and iso_dissolved is not None:
    print("\n[2] Demographics within walk-time bands …")
    band_demo = analysis_2_buffer_demographics(iso_dissolved, census_gdf)
    if band_demo is not None:
        print(band_demo.to_string(index=False))
        region_income = census_gdf["median_household_income"].median()
        region_poverty = census_gdf["poverty_rate"].mean()
        print(f"  Region median income: {region_income:,.0f}; region avg poverty: {region_poverty:.1f}%")
        band_demo.to_csv(os.path.join(OUT_EQUITY, "walk_band_demographics.csv"), index=False)

# ---------------------------------------------------------------------------
# 4. Station-level equity profile (buffer × census + building coverage)
# ---------------------------------------------------------------------------

def analysis_3_station_equity(transit_gdf, census_gdf, station_building_df):
    """Per-station: area-weighted income, poverty, transit share; join building coverage."""
    census_proj = census_gdf.to_crs(CRS_PROJECTED)
    census_proj["tract_area"] = census_proj.geometry.area
    records = []
    for _, station in transit_gdf.iterrows():
        buf = station.geometry.buffer(STATION_BUFFER_M)
        inter = census_proj.copy()
        inter["overlap"] = inter.geometry.intersection(buf).area
        inter = inter[inter["overlap"] > 0]
        name = station.get("stop_name", "Unnamed")
        rec = {"stop_name": name, "geometry": station.geometry}
        if inter.empty:
            for k in ["median_income_400m", "poverty_rate_400m", "transit_commute_pct_400m"]:
                rec[k] = np.nan
        else:
            inter["weight"] = (inter["overlap"] / inter["tract_area"]).clip(0, 1)
            w = inter["weight"]
            rec["median_income_400m"] = (inter["median_household_income"].fillna(0) * w).sum() / w.sum()
            rec["poverty_rate_400m"] = (inter["poverty_rate"].fillna(0) * w).sum() / w.sum()
            rec["transit_commute_pct_400m"] = (inter["transit_commute_pct"].fillna(0) * w).sum() / w.sum()
        if station_building_df is not None:
            match = station_building_df[
                station_building_df["stop_name"].astype(str).str.strip().str.lower()
                == str(name).strip().lower()
            ]
            if not match.empty:
                rec["coverage_pct"] = match["coverage_pct"].iloc[0]
                rec["building_count_400m"] = match["building_count"].iloc[0]
            else:
                rec["coverage_pct"] = np.nan
                rec["building_count_400m"] = np.nan
        records.append(rec)
    gdf = gpd.GeoDataFrame(records, crs=CRS_PROJECTED)
    # Simple equity type: high need = poverty above median, income below
    if "poverty_rate_400m" in gdf.columns:
        med_pov = gdf["poverty_rate_400m"].median()
        med_inc = gdf["median_income_400m"].median()
        gdf["equity_type"] = "mid"
        high_need = (gdf["poverty_rate_400m"] > med_pov) & (gdf["median_income_400m"] < med_inc)
        affluent = (gdf["poverty_rate_400m"] <= med_pov) & (gdf["median_income_400m"] >= med_inc)
        gdf.loc[high_need, "equity_type"] = "high_need"
        gdf.loc[affluent, "equity_type"] = "affluent"
    return gdf

if CENSUS_AVAILABLE:
    print("\n[3] Station-level equity profiles …")
    station_equity = analysis_3_station_equity(transit_gdf, census_gdf, station_building_df)
    station_equity.to_crs(CRS_WGS84).to_file(
        os.path.join(OUT_EQUITY, "station_equity_profiles.geojson"), driver="GeoJSON"
    )
    station_equity.drop(columns="geometry", errors="ignore").to_csv(
        os.path.join(OUT_EQUITY, "station_equity_profiles.csv"), index=False
    )
    if "equity_type" in station_equity.columns:
        print(station_equity["equity_type"].value_counts().to_string())

# ---------------------------------------------------------------------------
# 5. Correlation: transit access vs income / poverty
# ---------------------------------------------------------------------------

def analysis_4_correlation(census_gdf):
    """Correlation between tract-level access and affordability."""
    df = census_gdf.dropna(subset=["stations_per_km2", "median_household_income", "poverty_rate"])
    if df.empty or df["stations_per_km2"].var() == 0:
        return None
    r_income = df["stations_per_km2"].corr(df["median_household_income"])
    r_poverty = df["stations_per_km2"].corr(df["poverty_rate"])
    return {"corr_access_income": r_income, "corr_access_poverty": r_poverty, "n_tracts": len(df)}

if CENSUS_AVAILABLE:
    print("\n[4] Correlation: transit access vs income/poverty …")
    corr_result = analysis_4_correlation(census_gdf)
    if corr_result:
        print(f"  Correlation access vs median income: {corr_result['corr_access_income']:.3f}")
        print(f"  Correlation access vs poverty rate:  {corr_result['corr_access_poverty']:.3f}")
        pd.DataFrame([corr_result]).to_csv(
            os.path.join(OUT_EQUITY, "access_affordability_correlation.csv"), index=False
        )

# ---------------------------------------------------------------------------
# 6. Transit-dependent but poorly served tracts
# ---------------------------------------------------------------------------

def analysis_5_mismatch(census_gdf):
    """High transit_commute_pct but low stations_per_km2."""
    df = census_gdf.copy()
    df = df.dropna(subset=["transit_commute_pct", "stations_per_km2", "total_population"])
    df = df[df["total_population"] > 0]
    if df.empty:
        return None
    q_transit = df["transit_commute_pct"].quantile(0.75)
    q_access = df["stations_per_km2"].quantile(0.25)
    mismatch = df[(df["transit_commute_pct"] >= q_transit) & (df["stations_per_km2"] <= q_access)]
    return mismatch

if CENSUS_AVAILABLE:
    print("\n[5] Transit-dependent but poorly served tracts …")
    mismatch_tracts = analysis_5_mismatch(census_gdf)
    if mismatch_tracts is not None and not mismatch_tracts.empty:
        print(f"  Tracts (high transit use, low access): {len(mismatch_tracts):,}")
        mismatch_tracts.to_crs(CRS_WGS84).to_file(
            os.path.join(OUT_EQUITY, "transit_dependent_poorly_served.geojson"), driver="GeoJSON"
        )
        mismatch_tracts.drop(columns="geometry", errors="ignore").to_csv(
            os.path.join(OUT_EQUITY, "transit_dependent_poorly_served.csv"), index=False
        )
    else:
        print("  No tracts in high-use / low-access quadrant.")

# ---------------------------------------------------------------------------
# 7. TOD opportunity zones (0.5-mile buffer: high need + underdevelopment)
# ---------------------------------------------------------------------------

def analysis_6_tod_opportunity(transit_gdf, census_gdf, station_building_df):
    """Stations with 0.5-mile buffer: need (poverty, transit use) + low coverage."""
    census_proj = census_gdf.to_crs(CRS_PROJECTED)
    census_proj["tract_area"] = census_proj.geometry.area
    records = []
    for _, station in transit_gdf.iterrows():
        buf = station.geometry.buffer(TOD_BUFFER_M)
        inter = census_proj.copy()
        inter["overlap"] = inter.geometry.intersection(buf).area
        inter = inter[inter["overlap"] > 0]
        name = station.get("stop_name", "Unnamed")
        rec = {"stop_name": name, "geometry": station.geometry}
        if inter.empty:
            rec["poverty_rate_800m"] = rec["median_income_800m"] = rec["transit_commute_pct_800m"] = np.nan
        else:
            inter["weight"] = (inter["overlap"] / inter["tract_area"]).clip(0, 1)
            w = inter["weight"]
            rec["poverty_rate_800m"] = (inter["poverty_rate"].fillna(0) * w).sum() / w.sum()
            rec["median_income_800m"] = (inter["median_household_income"].fillna(0) * w).sum() / w.sum()
            rec["transit_commute_pct_800m"] = (inter["transit_commute_pct"].fillna(0) * w).sum() / w.sum()
        # Building coverage at 400m as proxy (or could recompute 800m)
        if station_building_df is not None:
            match = station_building_df[
                station_building_df["stop_name"].astype(str).str.strip().str.lower()
                == str(name).strip().lower()
            ]
            rec["coverage_pct_400m"] = match["coverage_pct"].iloc[0] if not match.empty else np.nan
        else:
            rec["coverage_pct_400m"] = np.nan
        records.append(rec)
    gdf = gpd.GeoDataFrame(records, crs=CRS_PROJECTED)
    # Opportunity: high need (poverty > median or income < median), low coverage
    pov_med = gdf["poverty_rate_800m"].median()
    inc_med = gdf["median_income_800m"].median()
    cov_med = gdf["coverage_pct_400m"].median()
    gdf["tod_opportunity"] = (
        (gdf["poverty_rate_800m"] >= pov_med) & (gdf["median_income_800m"] <= inc_med)
        & (gdf["coverage_pct_400m"] <= cov_med)
    )
    return gdf

if CENSUS_AVAILABLE:
    print("\n[6] TOD opportunity zones (0.5-mile, high need + low coverage) …")
    tod_opp = analysis_6_tod_opportunity(transit_gdf, census_gdf, station_building_df)
    tod_opp.to_crs(CRS_WGS84).to_file(
        os.path.join(OUT_EQUITY, "tod_opportunity_stations.geojson"), driver="GeoJSON"
    )
    n_opp = tod_opp["tod_opportunity"].sum()
    print(f"  Stations flagged as TOD opportunity: {int(n_opp):,}")
    tod_opp.drop(columns="geometry", errors="ignore").to_csv(
        os.path.join(OUT_EQUITY, "tod_opportunity_stations.csv"), index=False
    )

# ---------------------------------------------------------------------------
# 8. Visualizations
# ---------------------------------------------------------------------------

if CENSUS_AVAILABLE:
    print("\n[8] Generating equity maps …")
    try:
        import contextily as ctx
    except ImportError:
        ctx = None

    # 8a. Choropleth: tract typology (access × need)
    if "typology" in census_typed.columns:
        fig, ax = plt.subplots(1, 1, figsize=(12, 12))
        census_typed.to_crs(CRS_WGS84).plot(
            ax=ax,
            column="typology",
            categorical=True,
            legend=True,
            cmap="Set2",
            legend_kwds={"title": "Access × Need", "loc": "upper right"},
        )
        transit_gdf.to_crs(CRS_WGS84).plot(ax=ax, color="black", markersize=4, zorder=5)
        if ctx:
            try:
                ctx.add_basemap(ax, crs=CRS_WGS84, source=ctx.providers.CartoDB.Positron)
            except Exception:
                pass
        ax.set_title(f"{STUDY_AREA_LABEL} — Job Access × Affordability Typology by Tract")
        ax.axis("off")
        plt.tight_layout()
        fig.savefig(os.path.join(OUT_EQUITY, "map_typology.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {OUT_EQUITY}/map_typology.png")

    # 8b. Scatter: access vs median income
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    df = census_gdf.dropna(subset=["stations_per_km2", "median_household_income"])
    ax.scatter(
        df["stations_per_km2"],
        df["median_household_income"],
        alpha=0.5,
        s=20,
        c=df["poverty_rate"].fillna(0),
        cmap="YlOrRd",
    )
    ax.set_xlabel("Transit stations per km²")
    ax.set_ylabel("Median household income ($)")
    ax.set_title(f"{STUDY_AREA_LABEL}\nTracts: Transit Access vs Median Income (color = poverty rate %)")
    plt.colorbar(ax.collections[0], ax=ax, label="Poverty rate %")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_EQUITY, "scatter_access_income.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {OUT_EQUITY}/scatter_access_income.png")

    # 8c. Transit-dependent poorly served tracts map
    if mismatch_tracts is not None and not mismatch_tracts.empty:
        fig, ax = plt.subplots(1, 1, figsize=(12, 12))
        census_gdf.to_crs(CRS_WGS84).plot(ax=ax, facecolor="lightgrey", edgecolor="none", alpha=0.5)
        mismatch_tracts.to_crs(CRS_WGS84).plot(
            ax=ax, facecolor="coral", edgecolor="darkred", linewidth=0.5, label="High use, low access"
        )
        transit_gdf.to_crs(CRS_WGS84).plot(ax=ax, color="black", markersize=6, zorder=5)
        if ctx:
            try:
                ctx.add_basemap(ax, crs=CRS_WGS84, source=ctx.providers.CartoDB.Positron)
            except Exception:
                pass
        ax.legend(loc="upper right")
        ax.set_title(f"{STUDY_AREA_LABEL} — Transit-Dependent but Poorly Served Tracts")
        ax.axis("off")
        plt.tight_layout()
        fig.savefig(os.path.join(OUT_EQUITY, "map_poorly_served_tracts.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {OUT_EQUITY}/map_poorly_served_tracts.png")

    # 8d. TOD opportunity stations map
    if "tod_opportunity" in tod_opp.columns:
        fig, ax = plt.subplots(1, 1, figsize=(12, 12))
        census_gdf.to_crs(CRS_WGS84).plot(ax=ax, facecolor="lightgrey", edgecolor="none", alpha=0.4)
        opp = tod_opp[tod_opp["tod_opportunity"]].to_crs(CRS_WGS84)
        other = tod_opp[~tod_opp["tod_opportunity"]].to_crs(CRS_WGS84)
        other.plot(ax=ax, color="grey", markersize=8, label="Other stations")
        opp.plot(ax=ax, color="green", markersize=20, label="TOD opportunity (high need, low coverage)")
        if ctx:
            try:
                ctx.add_basemap(ax, crs=CRS_WGS84, source=ctx.providers.CartoDB.Positron)
            except Exception:
                pass
        ax.legend(loc="upper right")
        ax.set_title(f"{STUDY_AREA_LABEL}\nTOD Opportunity Stations (~0.5 mi buffer, high need + underdevelopment)")
        ax.axis("off")
        plt.tight_layout()
        fig.savefig(os.path.join(OUT_EQUITY, "map_tod_opportunity.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {OUT_EQUITY}/map_tod_opportunity.png")

print("\n" + "=" * 60)
print(f"Equity analysis ({STUDY_AREA_LABEL}) complete. Outputs:", os.path.abspath(OUT_EQUITY))
print("=" * 60)

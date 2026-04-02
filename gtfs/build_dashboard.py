"""
Build an interactive HTML dashboard from MBTA GTFS analysis outputs.

Reads the GeoJSON / CSV files produced by mbta_gtfs_analysis.py and generates
a single self-contained HTML file with:
  - Leaflet map (typology choropleth, rail lines, station markers)
  - D3 scatter / bar / histogram charts
  - Summary KPI cards
  - Cross-linked filtering

Run from fp1/:
    python3 gtfs/build_dashboard.py

Output:  outputs/gtfs/dashboard.html
"""

import json
import csv
import math
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
REPO_DIR = SCRIPT_DIR.parent
OUT_DIR = REPO_DIR / "outputs" / "gtfs"

# ── helpers ───────────────────────────────────────────────────────────────────

def load_geojson(path):
    with open(path) as f:
        return json.load(f)


def round_coords(coords, precision=4):
    """Recursively round coordinate arrays to save space."""
    if isinstance(coords, (int, float)):
        return round(coords, precision)
    return [round_coords(c, precision) for c in coords]


def simplify_geojson(data, keep_props, coord_precision=4):
    """Strip unwanted properties and round coordinates."""
    out_features = []
    for feat in data.get("features", []):
        props = {k: feat["properties"].get(k) for k in keep_props if k in feat["properties"]}
        geom = feat.get("geometry")
        if geom and "coordinates" in geom:
            geom = {**geom, "coordinates": round_coords(geom["coordinates"], coord_precision)}
        out_features.append({"type": "Feature", "properties": props, "geometry": geom})
    return {"type": "FeatureCollection", "features": out_features}


def simplify_lines(data, keep_props, coord_precision=4, nth=3):
    """Thin line coordinates by keeping every nth point."""
    out_features = []
    for feat in data.get("features", []):
        props = {k: feat["properties"].get(k) for k in keep_props if k in feat["properties"]}
        geom = feat.get("geometry")
        if geom:
            gtype = geom["type"]
            coords = geom["coordinates"]
            if gtype == "LineString":
                coords = coords[::nth] + [coords[-1]]
            elif gtype == "MultiLineString":
                coords = [line[::nth] + [line[-1]] for line in coords]
            geom = {"type": gtype, "coordinates": round_coords(coords, coord_precision)}
        out_features.append({"type": "Feature", "properties": props, "geometry": geom})
    return {"type": "FeatureCollection", "features": out_features}


# ── load data ─────────────────────────────────────────────────────────────────

print("Loading data …")

census_raw = load_geojson(OUT_DIR / "census_typology.geojson")
stops_raw = load_geojson(OUT_DIR / "stops_with_frequency.geojson")
routes_raw = load_geojson(OUT_DIR / "routes.geojson")

with open(OUT_DIR / "typology_summary.csv") as f:
    typology_summary = list(csv.DictReader(f))

with open(OUT_DIR / "routes.csv") as f:
    routes_meta = list(csv.DictReader(f))

# ── trim data for embedding ───────────────────────────────────────────────────

print("Optimising data for embedding …")

census_props = [
    "GEOID", "NAMELSAD", "county_name",
    "total_population", "median_household_income", "poverty_rate",
    "transit_commute_pct", "pct_white", "pct_black", "pct_hispanic", "pct_asian",
    "n_rail_stops", "total_trips_day", "area_km2",
    "transit_score", "access_quintile", "typology", "need_score",
]
census_data = simplify_geojson(census_raw, census_props, coord_precision=4)

stop_props = [
    "stop_id", "stop_name", "stop_lat", "stop_lon",
    "municipality", "weekday_trips", "primary_line",
]
stops_data = simplify_geojson(stops_raw, stop_props, coord_precision=5)

route_props = ["route_id", "route_name", "line_family", "route_type"]
routes_data = simplify_lines(routes_raw, route_props, coord_precision=4, nth=3)

census_json = json.dumps(census_data, separators=(",", ":"))
stops_json = json.dumps(stops_data, separators=(",", ":"))
routes_json = json.dumps(routes_data, separators=(",", ":"))
typology_json = json.dumps(typology_summary, separators=(",", ":"))
routes_meta_json = json.dumps(routes_meta, separators=(",", ":"))

print(f"  census: {len(census_json)//1024} KB  stops: {len(stops_json)//1024} KB  routes: {len(routes_json)//1024} KB")

# ── build HTML ────────────────────────────────────────────────────────────────

print("Building dashboard HTML …")

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MBTA Transit &amp; Equity Explorer</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://d3js.org/d3.v7.min.js"></script>
<style>
:root {{
  --bg: #0f1117;
  --surface: #1a1d27;
  --surface2: #242836;
  --border: #2e3345;
  --text: #e4e6ef;
  --text2: #9ca0b0;
  --accent: #6c8aff;
  --red: #E63946;
  --orange: #F4A261;
  --blue: #457B9D;
  --teal: #A8DADC;
  --green: #2a9d8f;
}}
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: var(--bg); color: var(--text); }}
a {{ color: var(--accent); }}

/* layout */
.header {{ background: var(--surface); border-bottom: 1px solid var(--border); padding: 16px 24px; display: flex; align-items: center; gap: 16px; }}
.header h1 {{ font-size: 20px; font-weight: 700; letter-spacing: -0.3px; }}
.header .subtitle {{ color: var(--text2); font-size: 13px; }}
.container {{ display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: auto auto auto; gap: 16px; padding: 16px; max-width: 1600px; margin: 0 auto; }}

/* cards */
.kpi-row {{ grid-column: 1 / -1; display: flex; gap: 12px; flex-wrap: wrap; }}
.kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px 20px; flex: 1; min-width: 160px; }}
.kpi .value {{ font-size: 28px; font-weight: 700; color: var(--accent); }}
.kpi .label {{ font-size: 12px; color: var(--text2); margin-top: 4px; text-transform: uppercase; letter-spacing: 0.5px; }}

.panel {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
.panel-header {{ padding: 14px 18px; border-bottom: 1px solid var(--border); font-size: 14px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; }}
.panel-header select {{ background: var(--surface2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 12px; }}
.panel-body {{ flex: 1; position: relative; }}

/* map */
#map {{ height: 520px; width: 100%; background: #1a1d27; }}
.leaflet-container {{ background: #1a1d27 !important; }}
.info-popup {{ font-size: 12px; line-height: 1.5; color: #333; }}
.info-popup b {{ color: #111; }}

/* map legend */
.map-legend {{ position: absolute; bottom: 24px; left: 12px; background: rgba(26,29,39,.92); border: 1px solid var(--border); border-radius: 8px; padding: 10px 14px; z-index: 800; font-size: 11px; pointer-events: auto; }}
.map-legend h4 {{ margin-bottom: 6px; font-size: 12px; color: var(--text); }}
.map-legend .item {{ display: flex; align-items: center; gap: 6px; margin: 3px 0; color: var(--text2); }}
.map-legend .swatch {{ width: 14px; height: 14px; border-radius: 3px; flex-shrink: 0; }}

/* charts */
.chart-container {{ padding: 12px; }}
.chart-container svg {{ width: 100%; overflow: visible; }}
.axis text {{ fill: var(--text2); font-size: 11px; }}
.axis line, .axis path {{ stroke: var(--border); }}
.tooltip-chart {{ position: absolute; background: var(--surface2); color: var(--text); padding: 8px 12px; border-radius: 6px; font-size: 12px; pointer-events: none; border: 1px solid var(--border); z-index: 1000; white-space: nowrap; box-shadow: 0 4px 12px rgba(0,0,0,.4); }}

/* typology table */
.typ-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
.typ-table th {{ text-align: left; padding: 8px 12px; border-bottom: 1px solid var(--border); color: var(--text2); font-weight: 500; font-size: 11px; text-transform: uppercase; }}
.typ-table td {{ padding: 8px 12px; border-bottom: 1px solid var(--border); }}
.typ-table tr:hover {{ background: var(--surface2); }}
.typ-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}

/* full-width panels */
.full {{ grid-column: 1 / -1; }}
.three-col {{ grid-column: 1 / -1; display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}

/* filters */
.filter-bar {{ grid-column: 1 / -1; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 18px; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }}
.filter-bar label {{ font-size: 12px; color: var(--text2); display: flex; align-items: center; gap: 6px; }}
.filter-bar select, .filter-bar input {{ background: var(--surface2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; font-size: 12px; }}
.filter-bar .reset-btn {{ background: var(--accent); color: #fff; border: none; border-radius: 6px; padding: 5px 14px; font-size: 12px; cursor: pointer; }}
.filter-bar .reset-btn:hover {{ opacity: .85; }}

/* methodology box */
.methodology {{ grid-column: 1 / -1; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 0; }}
.methodology summary {{ cursor: pointer; padding: 14px 18px; font-size: 13px; font-weight: 600; color: var(--text); list-style: none; display: flex; align-items: center; gap: 8px; }}
.methodology summary::-webkit-details-marker {{ display: none; }}
.methodology summary::before {{ content: "\\25B6"; font-size: 10px; transition: transform .2s; color: var(--accent); }}
.methodology[open] summary::before {{ transform: rotate(90deg); }}
.methodology .meth-body {{ padding: 0 18px 16px 18px; font-size: 13px; line-height: 1.65; color: var(--text2); }}
.methodology .meth-body h4 {{ color: var(--text); margin: 10px 0 4px; font-size: 13px; }}
.methodology .meth-body code {{ background: var(--surface2); padding: 1px 5px; border-radius: 3px; font-size: 12px; color: var(--accent); }}
.methodology .meth-body ul {{ margin: 4px 0 8px 18px; }}

/* scrollbar */
::-webkit-scrollbar {{ width: 6px; }}
::-webkit-scrollbar-track {{ background: var(--bg); }}
::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 3px; }}

@media (max-width: 900px) {{
  .container {{ grid-template-columns: 1fr; }}
  .three-col {{ grid-template-columns: 1fr; }}
}}
</style>
</head>
<body>

<div class="header">
  <div>
    <h1>MBTA Transit &amp; Equity Explorer</h1>
    <div class="subtitle">Greater Boston &mdash; Rail network, census demographics, and affordability analysis</div>
  </div>
</div>

<div class="container">
  <!-- KPIs -->
  <div class="kpi-row" id="kpi-row"></div>

  <!-- Filters -->
  <div class="filter-bar" id="filter-bar">
    <label>Typology:
      <select id="filter-typology"><option value="all">All</option></select>
    </label>
    <label>Line:
      <select id="filter-line"><option value="all">All lines</option></select>
    </label>
    <label>Access quintile &ge;
      <input type="range" id="filter-quintile" min="0" max="5" value="0" style="width:100px">
      <span id="quintile-val">0</span>
    </label>
    <label>Min trips/day:
      <input type="number" id="filter-trips" min="0" value="0" style="width:70px">
    </label>
    <button class="reset-btn" id="btn-reset">Reset</button>
  </div>

  <!-- Methodology -->
  <details class="methodology">
    <summary>How is the Transit Score calculated? (click to expand)</summary>
    <div class="meth-body">
      <h4>Transit Score (trips / km&sup2;)</h4>
      <p>Each census tract receives a <b>transit score</b> that captures both the <em>presence</em> and <em>intensity</em> of rail service within its boundaries:</p>
      <ol>
        <li><b>Count weekday trips per stop.</b> For every rail stop (subway + commuter rail), we count the number of unique trips that serve it on a typical weekday, using the GTFS <code>stop_times</code> and <code>calendar</code> tables.</li>
        <li><b>Aggregate to tract.</b> Stops are spatially joined to census tracts. For each tract we sum the weekday trip counts of all rail stops that fall inside it, giving <code>total_trips_day</code>.</li>
        <li><b>Normalise by area.</b> To make tracts of different sizes comparable, we divide by the tract&rsquo;s land area: <code>transit_score = total_trips_day / area_km&sup2;</code>. A compact downtown tract with a busy subway station scores much higher than a sprawling suburban tract with the same raw trip count.</li>
      </ol>

      <h4>Access Quintile</h4>
      <p>Tracts with a transit score &gt; 0 are ranked and divided into five equal-sized groups (quintiles). <b>Q5</b> = best-served 20&percnt; of tracts; <b>Q1</b> = least-served. Tracts with no rail stops at all receive quintile 0.</p>

      <h4>Need Score</h4>
      <p>A composite indicator combining poverty rate and (inverse) median household income: <code>need_score = poverty_rate/100 &minus; median_income/200k</code>. Higher values signal neighborhoods where residents are more likely to depend on public transit.</p>

      <h4>Typology</h4>
      <p>Each tract is classified into one of four categories by comparing its transit score and need score to the metro-area median:</p>
      <ul>
        <li><b style="color:#E63946">Displacement Risk</b> &mdash; transit-rich + high need (above-median access <em>and</em> above-median need)</li>
        <li><b style="color:#457B9D">High Income</b> &mdash; transit-rich + low need</li>
        <li><b style="color:#F4A261">Underserved</b> &mdash; transit desert + high need (the equity gap)</li>
        <li><b style="color:#A8DADC">Suburban</b> &mdash; transit desert + low need</li>
      </ul>
    </div>
  </details>

  <!-- Map -->
  <div class="panel" style="grid-column: 1 / -1;">
    <div class="panel-header">
      Interactive Map
      <select id="map-color-by">
        <option value="typology">Color by Typology</option>
        <option value="transit_score">Color by Transit Score</option>
        <option value="median_household_income">Color by Median Income</option>
        <option value="poverty_rate">Color by Poverty Rate</option>
        <option value="transit_commute_pct">Color by Transit Commute %</option>
        <option value="access_quintile">Color by Access Quintile</option>
      </select>
    </div>
    <div class="panel-body">
      <div id="map"></div>
    </div>
  </div>

  <!-- Typology summary table -->
  <div class="panel">
    <div class="panel-header">Typology Summary</div>
    <div class="panel-body" style="padding: 8px 12px; overflow: auto;">
      <table class="typ-table" id="typ-table"></table>
    </div>
  </div>

  <!-- Scatter: transit score vs income -->
  <div class="panel">
    <div class="panel-header">
      Transit Score vs. Income
      <select id="scatter-y">
        <option value="median_household_income">Median Income</option>
        <option value="poverty_rate">Poverty Rate</option>
        <option value="transit_commute_pct">Transit Commute %</option>
        <option value="total_population">Population</option>
      </select>
    </div>
    <div class="panel-body chart-container" id="scatter-container"></div>
  </div>

  <!-- 3-col row: bar charts -->
  <div class="three-col">
    <div class="panel">
      <div class="panel-header">Stations by Line</div>
      <div class="panel-body chart-container" id="bar-lines"></div>
    </div>
    <div class="panel">
      <div class="panel-header">Trip Frequency Distribution</div>
      <div class="panel-body chart-container" id="hist-trips"></div>
    </div>
    <div class="panel">
      <div class="panel-header">Income by Access Quintile</div>
      <div class="panel-body chart-container" id="box-quintile"></div>
    </div>
  </div>

  <!-- second row charts -->
  <div class="panel">
    <div class="panel-header">
      Demographic Breakdown by Typology
    </div>
    <div class="panel-body chart-container" id="stacked-demo"></div>
  </div>

  <div class="panel">
    <div class="panel-header">
      Transit Score Distribution
      <select id="hist-group">
        <option value="all">All tracts</option>
        <option value="typology">By Typology</option>
      </select>
    </div>
    <div class="panel-body chart-container" id="hist-score"></div>
  </div>

  <!-- Top stations table -->
  <div class="panel full">
    <div class="panel-header">Top 30 Busiest Stations (weekday trips)</div>
    <div class="panel-body" style="padding: 8px 12px; overflow: auto; max-height: 360px;">
      <table class="typ-table" id="top-stations"></table>
    </div>
  </div>
</div>

<div class="tooltip-chart" id="tip" style="display:none;"></div>

<script>
// ── DATA ─────────────────────────────────────────────────────────────────────
const censusGeo = {census_json};
const stopsGeo = {stops_json};
const routesGeo = {routes_json};
const typologySummary = {typology_json};
const routesMeta = {routes_meta_json};

const LINE_COLORS = {{
  Red:     "#DA291C",
  Orange:  "#ED8B00",
  Blue:    "#003DA5",
  Green:   "#00843D",
  Silver:  "#7C878E",
  "Commuter Rail": "#80276C",
  Ferry:   "#008EAA",
  Unknown: "#888888",
}};

const TYPOLOGY_COLORS = {{
  "Transit-Rich + High Need\\n(Displacement Risk)": "#E63946",
  "Transit-Rich + Low Need\\n(High Income Area)": "#457B9D",
  "Transit Desert + High Need\\n(Underserved)": "#F4A261",
  "Transit Desert + Low Need\\n(Suburban)": "#A8DADC",
}};

const TYPOLOGY_SHORT = {{
  "Transit-Rich + High Need\\n(Displacement Risk)": "Displacement Risk",
  "Transit-Rich + Low Need\\n(High Income Area)": "High Income",
  "Transit Desert + High Need\\n(Underserved)": "Underserved",
  "Transit Desert + Low Need\\n(Suburban)": "Suburban",
}};

const fmt = d3.format(",");
const fmtk = d => d >= 1000 ? d3.format(",.0f")(d/1000) + "k" : d3.format(",.0f")(d);
const fmtPct = d3.format(".1f");

const tip = document.getElementById("tip");
function showTip(evt, html) {{
  tip.style.display = "block";
  tip.innerHTML = html;
  tip.style.left = (evt.pageX + 12) + "px";
  tip.style.top = (evt.pageY - 10) + "px";
}}
function hideTip() {{ tip.style.display = "none"; }}
function moveTip(evt) {{
  tip.style.left = (evt.pageX + 12) + "px";
  tip.style.top = (evt.pageY - 10) + "px";
}}

// ── extract flat arrays ──────────────────────────────────────────────────────
const tracts = censusGeo.features.map(f => ({{ ...f.properties, _feat: f }}));
const stops = stopsGeo.features.map(f => f.properties).filter(s => s.weekday_trips > 0);
const allStops = stopsGeo.features.map(f => f.properties);

// ── state ────────────────────────────────────────────────────────────────────
let filterState = {{ typology: "all", line: "all", quintile: 0, minTrips: 0 }};

function filteredTracts() {{
  return tracts.filter(t => {{
    if (filterState.typology !== "all" && t.typology !== filterState.typology) return false;
    if (filterState.quintile > 0 && (t.access_quintile || 0) < filterState.quintile) return false;
    return true;
  }});
}}

function filteredStops() {{
  return stops.filter(s => {{
    if (filterState.line !== "all" && s.primary_line !== filterState.line) return false;
    if (s.weekday_trips < filterState.minTrips) return false;
    return true;
  }});
}}

// ── KPIs ─────────────────────────────────────────────────────────────────────
function renderKPIs() {{
  const ft = filteredTracts();
  const fs = filteredStops();
  const totalPop = d3.sum(ft, d => +d.total_population || 0);
  const medIncome = d3.median(ft.filter(d => d.median_household_income > 0), d => +d.median_household_income);
  const avgPoverty = d3.mean(ft.filter(d => d.poverty_rate != null), d => +d.poverty_rate);
  const avgTransit = d3.mean(ft.filter(d => d.transit_score > 0), d => +d.transit_score);
  const totalTrips = d3.sum(fs, d => +d.weekday_trips);

  document.getElementById("kpi-row").innerHTML = [
    ["<b>" + fmt(ft.length) + "</b>", "Census Tracts"],
    ["<b>" + fmtk(totalPop) + "</b>", "Population"],
    ["$<b>" + fmtk(medIncome || 0) + "</b>", "Median Income"],
    ["<b>" + fmtPct(avgPoverty || 0) + "%</b>", "Avg Poverty Rate"],
    ["<b>" + fmt(fs.length) + "</b>", "Rail Stations"],
    ["<b>" + fmt(totalTrips) + "</b>", "Weekday Trips"],
    ["<b>" + fmtPct(avgTransit || 0) + "</b>", "Avg Transit Score"],
  ].map(([v, l]) => `<div class="kpi"><div class="value">${{v}}</div><div class="label">${{l}}</div></div>`).join("");
}}

// ── Populate filters ─────────────────────────────────────────────────────────
(function initFilters() {{
  const typSel = document.getElementById("filter-typology");
  Object.keys(TYPOLOGY_COLORS).forEach(t => {{
    const o = document.createElement("option");
    o.value = t; o.textContent = TYPOLOGY_SHORT[t] || t;
    typSel.appendChild(o);
  }});
  const lineSel = document.getElementById("filter-line");
  [...new Set(stops.map(s => s.primary_line))].sort().forEach(l => {{
    const o = document.createElement("option");
    o.value = l; o.textContent = l;
    lineSel.appendChild(o);
  }});

  typSel.onchange = () => {{ filterState.typology = typSel.value; applyFilters(); }};
  lineSel.onchange = () => {{ filterState.line = lineSel.value; applyFilters(); }};
  const qSlider = document.getElementById("filter-quintile");
  qSlider.oninput = () => {{ document.getElementById("quintile-val").textContent = qSlider.value; filterState.quintile = +qSlider.value; applyFilters(); }};
  document.getElementById("filter-trips").onchange = function() {{ filterState.minTrips = +this.value; applyFilters(); }};
  document.getElementById("btn-reset").onclick = () => {{
    filterState = {{ typology:"all", line:"all", quintile:0, minTrips:0 }};
    typSel.value="all"; lineSel.value="all"; qSlider.value=0;
    document.getElementById("quintile-val").textContent="0";
    document.getElementById("filter-trips").value=0;
    applyFilters();
  }};
}})();

function applyFilters() {{
  renderKPIs();
  renderScatter();
  renderBarLines();
  renderHistTrips();
  renderBoxQuintile();
  renderStackedDemo();
  renderHistScore();
  renderTopStations();
  updateMapFilter();
}}

// ── MAP ──────────────────────────────────────────────────────────────────────

const map = L.map("map", {{ zoomControl: true }}).setView([42.36, -71.06], 11);
L.tileLayer("https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}@2x.png", {{
  attribution: '&copy; <a href="https://carto.com/">CARTO</a>',
  maxZoom: 18,
}}).addTo(map);

let censusLayer, stopsLayer;
let mapColorBy = "typology";

function tractStyle(feature) {{
  const p = feature.properties;
  let fillColor = "#333";
  if (mapColorBy === "typology") {{
    fillColor = TYPOLOGY_COLORS[p.typology] || "#333";
  }} else {{
    const val = +p[mapColorBy] || 0;
    const scales = {{
      transit_score: d3.scaleSequential(d3.interpolateViridis).domain([0, d3.quantile(tracts.map(t=>+t.transit_score||0).sort(d3.ascending), 0.95)]),
      median_household_income: d3.scaleSequential(d3.interpolateGnBu).domain([20000, 200000]),
      poverty_rate: d3.scaleSequential(d3.interpolateOrRd).domain([0, 40]),
      transit_commute_pct: d3.scaleSequential(d3.interpolatePuBu).domain([0, 50]),
      access_quintile: d3.scaleSequential(d3.interpolateYlOrRd).domain([0, 5]),
    }};
    const sc = scales[mapColorBy];
    fillColor = sc ? sc(val) : "#666";
  }}
  return {{ fillColor, weight: 0.4, color: "#555", fillOpacity: 0.72 }};
}}

function onEachTract(feature, layer) {{
  const p = feature.properties;
  layer.bindPopup(`
    <div class="info-popup">
      <b>${{p.NAMELSAD || ""}}</b><br>
      ${{p.county_name || ""}} County<br><br>
      <b>Population:</b> ${{fmt(+p.total_population || 0)}}<br>
      <b>Median Income:</b> $${{fmt(+p.median_household_income || 0)}}<br>
      <b>Poverty Rate:</b> ${{fmtPct(+p.poverty_rate || 0)}}%<br>
      <b>Transit Commute:</b> ${{fmtPct(+p.transit_commute_pct || 0)}}%<br><br>
      <b>Rail Stops:</b> ${{p.n_rail_stops || 0}}<br>
      <b>Trips/day:</b> ${{fmt(+p.total_trips_day || 0)}}<br>
      <b>Transit Score:</b> ${{fmtPct(+p.transit_score || 0)}}<br>
      <b>Access Quintile:</b> ${{p.access_quintile || 0}}<br>
      <b>Typology:</b> ${{(TYPOLOGY_SHORT[p.typology] || p.typology || "").replace("\\n"," ")}}
    </div>
  `, {{ maxWidth: 260 }});
}}

censusLayer = L.geoJSON(censusGeo, {{ style: tractStyle, onEachFeature: onEachTract }}).addTo(map);

// Routes
const routeLayer = L.geoJSON(routesGeo, {{
  style: feature => ({{
    color: LINE_COLORS[feature.properties.line_family] || "#888",
    weight: feature.properties.line_family === "Commuter Rail" ? 1.8 : 3,
    opacity: 0.85,
  }}),
  onEachFeature: (f, layer) => layer.bindPopup(`<div class="info-popup"><b>${{f.properties.route_name}}</b><br>${{f.properties.line_family}}</div>`),
}}).addTo(map);

// Stops
function renderMapStops() {{
  if (stopsLayer) map.removeLayer(stopsLayer);
  const fs = filteredStops();
  const maxT = d3.max(fs, d => +d.weekday_trips) || 1;
  stopsLayer = L.layerGroup();
  stopsGeo.features.forEach(f => {{
    const p = f.properties;
    if (p.weekday_trips <= 0) return;
    if (filterState.line !== "all" && p.primary_line !== filterState.line) return;
    if (p.weekday_trips < filterState.minTrips) return;
    const r = 4 + 10 * Math.sqrt((+p.weekday_trips) / maxT);
    L.circleMarker([+p.stop_lat, +p.stop_lon], {{
      radius: r,
      fillColor: LINE_COLORS[p.primary_line] || "#888",
      color: "#fff",
      weight: 1,
      fillOpacity: 0.85,
    }}).bindPopup(`<div class="info-popup"><b>${{p.stop_name}}</b><br>${{p.primary_line}}<br>${{p.municipality || ""}}<br><b>${{fmt(+p.weekday_trips)}} trips/day</b></div>`)
      .addTo(stopsLayer);
  }});
  stopsLayer.addTo(map);
}}
renderMapStops();

function updateMapFilter() {{
  censusLayer.setStyle(tractStyle);
  renderMapStops();
}}

document.getElementById("map-color-by").onchange = function() {{
  mapColorBy = this.value;
  censusLayer.setStyle(tractStyle);
}};

// ── TYPOLOGY TABLE ───────────────────────────────────────────────────────────
(function renderTypTable() {{
  const tbl = document.getElementById("typ-table");
  let html = "<thead><tr><th>Typology</th><th>Tracts</th><th>Population</th><th>Med. Income</th><th>Poverty %</th><th>Transit Commute %</th></tr></thead><tbody>";
  typologySummary.forEach(r => {{
    const color = TYPOLOGY_COLORS[r.typology] || "#888";
    const short = TYPOLOGY_SHORT[r.typology] || r.typology;
    html += `<tr>
      <td><span class="typ-dot" style="background:${{color}}"></span>${{short}}</td>
      <td>${{r.n_tracts}}</td>
      <td>${{fmt(+r.population)}}</td>
      <td>$${{fmt(+r.median_income)}}</td>
      <td>${{fmtPct(+r.poverty_pct)}}%</td>
      <td>${{fmtPct(+r.transit_commute_pct)}}%</td>
    </tr>`;
  }});
  tbl.innerHTML = html + "</tbody>";
}})();

// ── SCATTER: transit score vs Y ──────────────────────────────────────────────
function renderScatter() {{
  const container = document.getElementById("scatter-container");
  container.innerHTML = "";
  const yField = document.getElementById("scatter-y").value;
  const ft = filteredTracts().filter(d => +d.transit_score > 0 && d[yField] != null && +d[yField] > 0);

  const margin = {{top:20, right:20, bottom:44, left:56}};
  const width = container.clientWidth - margin.left - margin.right;
  const height = 320 - margin.top - margin.bottom;

  const svg = d3.select(container).append("svg")
    .attr("viewBox", `0 0 ${{width+margin.left+margin.right}} ${{height+margin.top+margin.bottom}}`);
  const g = svg.append("g").attr("transform", `translate(${{margin.left}},${{margin.top}})`);

  const x = d3.scaleLog().domain([1, d3.quantile(ft.map(d=>+d.transit_score).sort(d3.ascending), 0.98) || 100]).range([0, width]).clamp(true);
  const y = d3.scaleLinear().domain([0, d3.quantile(ft.map(d=>+d[yField]).sort(d3.ascending), 0.98)]).range([height, 0]).nice().clamp(true);

  g.append("g").attr("class","axis").attr("transform",`translate(0,${{height}})`).call(d3.axisBottom(x).ticks(6, ",.0f"));
  g.append("g").attr("class","axis").call(d3.axisLeft(y).ticks(6, yField.includes("pct") || yField.includes("rate") ? ".0f" : ",.0s"));

  g.append("text").attr("x", width/2).attr("y", height+36).attr("text-anchor","middle").attr("fill","var(--text2)").attr("font-size","11px").text("Transit Score (log)");
  const yLabels = {{ median_household_income:"Median Income ($)", poverty_rate:"Poverty Rate (%)", transit_commute_pct:"Transit Commute (%)", total_population:"Population" }};
  g.append("text").attr("transform","rotate(-90)").attr("y",-44).attr("x",-height/2).attr("text-anchor","middle").attr("fill","var(--text2)").attr("font-size","11px").text(yLabels[yField]||yField);

  g.selectAll("circle").data(ft).join("circle")
    .attr("cx", d => x(+d.transit_score))
    .attr("cy", d => y(+d[yField]))
    .attr("r", 3.5)
    .attr("fill", d => TYPOLOGY_COLORS[d.typology] || "#666")
    .attr("opacity", 0.65)
    .attr("stroke", "none")
    .on("mousemove", (evt, d) => showTip(evt, `<b>${{d.NAMELSAD}}</b><br>Score: ${{fmtPct(+d.transit_score)}}<br>${{yLabels[yField]}}: ${{yField.includes("income") ? "$"+fmt(+d[yField]) : fmtPct(+d[yField])}}<br>${{TYPOLOGY_SHORT[d.typology]||""}}`))
    .on("mouseleave", hideTip);
}}
document.getElementById("scatter-y").onchange = renderScatter;

// ── BAR: stations by line ────────────────────────────────────────────────────
function renderBarLines() {{
  const container = document.getElementById("bar-lines");
  container.innerHTML = "";
  const fs = filteredStops();
  const grouped = d3.rollups(fs, v => v.length, d => d.primary_line).sort((a,b) => b[1]-a[1]);

  const margin = {{top:16, right:12, bottom:60, left:40}};
  const width = container.clientWidth - margin.left - margin.right;
  const height = 260 - margin.top - margin.bottom;

  const svg = d3.select(container).append("svg")
    .attr("viewBox", `0 0 ${{width+margin.left+margin.right}} ${{height+margin.top+margin.bottom}}`);
  const g = svg.append("g").attr("transform", `translate(${{margin.left}},${{margin.top}})`);

  const x = d3.scaleBand().domain(grouped.map(d=>d[0])).range([0,width]).padding(0.3);
  const y = d3.scaleLinear().domain([0, d3.max(grouped, d=>d[1])]).range([height,0]).nice();

  g.append("g").attr("class","axis").attr("transform",`translate(0,${{height}})`).call(d3.axisBottom(x)).selectAll("text").attr("transform","rotate(-35)").attr("text-anchor","end").attr("font-size","10px");
  g.append("g").attr("class","axis").call(d3.axisLeft(y).ticks(5));

  g.selectAll("rect").data(grouped).join("rect")
    .attr("x", d => x(d[0]))
    .attr("y", d => y(d[1]))
    .attr("width", x.bandwidth())
    .attr("height", d => height - y(d[1]))
    .attr("rx", 3)
    .attr("fill", d => LINE_COLORS[d[0]] || "#888")
    .attr("opacity", 0.85)
    .on("mousemove", (evt, d) => showTip(evt, `<b>${{d[0]}}</b><br>${{d[1]}} stations`))
    .on("mouseleave", hideTip);
}}

// ── HISTOGRAM: trip frequency ────────────────────────────────────────────────
function renderHistTrips() {{
  const container = document.getElementById("hist-trips");
  container.innerHTML = "";
  const fs = filteredStops().map(d => +d.weekday_trips).filter(d => d > 0);

  const margin = {{top:16, right:12, bottom:40, left:40}};
  const width = container.clientWidth - margin.left - margin.right;
  const height = 260 - margin.top - margin.bottom;

  const svg = d3.select(container).append("svg")
    .attr("viewBox", `0 0 ${{width+margin.left+margin.right}} ${{height+margin.top+margin.bottom}}`);
  const g = svg.append("g").attr("transform", `translate(${{margin.left}},${{margin.top}})`);

  const x = d3.scaleLinear().domain([0, d3.quantile(fs.sort(d3.ascending), 0.95) || 100]).range([0,width]).clamp(true);
  const bins = d3.bin().domain(x.domain()).thresholds(20)(fs);
  const y = d3.scaleLinear().domain([0, d3.max(bins, d => d.length)]).range([height,0]).nice();

  g.append("g").attr("class","axis").attr("transform",`translate(0,${{height}})`).call(d3.axisBottom(x).ticks(6));
  g.append("g").attr("class","axis").call(d3.axisLeft(y).ticks(5));
  g.append("text").attr("x", width/2).attr("y", height+34).attr("text-anchor","middle").attr("fill","var(--text2)").attr("font-size","11px").text("Weekday trips");

  g.selectAll("rect").data(bins).join("rect")
    .attr("x", d => x(d.x0) + 1)
    .attr("y", d => y(d.length))
    .attr("width", d => Math.max(0, x(d.x1) - x(d.x0) - 2))
    .attr("height", d => height - y(d.length))
    .attr("rx", 2)
    .attr("fill", "var(--accent)")
    .attr("opacity", 0.75)
    .on("mousemove", (evt, d) => showTip(evt, `${{d.x0}}&ndash;${{d.x1}} trips<br>${{d.length}} stations`))
    .on("mouseleave", hideTip);
}}

// ── BOX/STRIP: income by access quintile ─────────────────────────────────────
function renderBoxQuintile() {{
  const container = document.getElementById("box-quintile");
  container.innerHTML = "";
  const ft = filteredTracts().filter(d => d.access_quintile >= 1 && d.median_household_income > 0);
  const groups = d3.groups(ft, d => +d.access_quintile).sort((a,b) => a[0]-b[0]);

  const margin = {{top:16, right:12, bottom:40, left:50}};
  const width = container.clientWidth - margin.left - margin.right;
  const height = 260 - margin.top - margin.bottom;

  const svg = d3.select(container).append("svg")
    .attr("viewBox", `0 0 ${{width+margin.left+margin.right}} ${{height+margin.top+margin.bottom}}`);
  const g = svg.append("g").attr("transform", `translate(${{margin.left}},${{margin.top}})`);

  const x = d3.scaleBand().domain(groups.map(d=>"Q"+d[0])).range([0,width]).padding(0.25);
  const yMax = d3.quantile(ft.map(d=>+d.median_household_income).sort(d3.ascending), 0.95) || 200000;
  const y = d3.scaleLinear().domain([0, yMax]).range([height,0]).nice();
  const colors = ["#FFEDA0","#FEB24C","#FD8D3C","#FC4E2A","#E31A1C"];

  g.append("g").attr("class","axis").attr("transform",`translate(0,${{height}})`).call(d3.axisBottom(x));
  g.append("g").attr("class","axis").call(d3.axisLeft(y).ticks(5, "$,.0s"));
  g.append("text").attr("x", width/2).attr("y", height+34).attr("text-anchor","middle").attr("fill","var(--text2)").attr("font-size","11px").text("Access Quintile (5 = best)");

  groups.forEach(([q, vals], i) => {{
    const incomes = vals.map(d => +d.median_household_income).sort(d3.ascending);
    const q1 = d3.quantile(incomes, 0.25);
    const med = d3.quantile(incomes, 0.5);
    const q3 = d3.quantile(incomes, 0.75);
    const iqr = q3 - q1;
    const lo = Math.max(d3.min(incomes), q1 - 1.5*iqr);
    const hi = Math.min(d3.max(incomes), q3 + 1.5*iqr);
    const cx = x("Q"+q) + x.bandwidth()/2;
    const bw = x.bandwidth() * 0.6;

    g.append("line").attr("x1",cx).attr("x2",cx).attr("y1",y(lo)).attr("y2",y(hi)).attr("stroke",colors[i]||"#888").attr("stroke-width",1.5);
    g.append("rect").attr("x",cx-bw/2).attr("y",y(q3)).attr("width",bw).attr("height",y(q1)-y(q3)).attr("fill",colors[i]||"#888").attr("opacity",0.7).attr("rx",3);
    g.append("line").attr("x1",cx-bw/2).attr("x2",cx+bw/2).attr("y1",y(med)).attr("y2",y(med)).attr("stroke","#fff").attr("stroke-width",2);
  }});
}}

// ── STACKED BAR: demographics by typology ────────────────────────────────────
function renderStackedDemo() {{
  const container = document.getElementById("stacked-demo");
  container.innerHTML = "";
  const ft = filteredTracts();
  const groups = d3.groups(ft, d => TYPOLOGY_SHORT[d.typology] || d.typology).filter(d => d[0]);

  const demoKeys = ["pct_white", "pct_black", "pct_hispanic", "pct_asian"];
  const demoLabels = {{ pct_white:"White", pct_black:"Black", pct_hispanic:"Hispanic", pct_asian:"Asian" }};
  const demoColors = {{ pct_white:"#8da0cb", pct_black:"#fc8d62", pct_hispanic:"#66c2a5", pct_asian:"#e78ac3" }};

  const rows = groups.map(([label, vals]) => {{
    const row = {{ label }};
    demoKeys.forEach(k => {{ row[k] = d3.mean(vals, d => +d[k] || 0); }});
    return row;
  }});

  const margin = {{top:16, right:120, bottom:40, left:120}};
  const width = container.clientWidth - margin.left - margin.right;
  const height = 260 - margin.top - margin.bottom;

  const svg = d3.select(container).append("svg")
    .attr("viewBox", `0 0 ${{width+margin.left+margin.right}} ${{height+margin.top+margin.bottom}}`);
  const g = svg.append("g").attr("transform", `translate(${{margin.left}},${{margin.top}})`);

  const stack = d3.stack().keys(demoKeys)(rows);
  const y = d3.scaleBand().domain(rows.map(d=>d.label)).range([0,height]).padding(0.3);
  const x = d3.scaleLinear().domain([0, 100]).range([0,width]);

  g.append("g").attr("class","axis").attr("transform",`translate(0,${{height}})`).call(d3.axisBottom(x).ticks(5).tickFormat(d=>d+"%"));
  g.append("g").attr("class","axis").call(d3.axisLeft(y));

  stack.forEach(series => {{
    g.selectAll(`.bar-${{series.key}}`).data(series).join("rect")
      .attr("y", d => y(d.data.label))
      .attr("x", d => x(d[0]))
      .attr("width", d => x(d[1]) - x(d[0]))
      .attr("height", y.bandwidth())
      .attr("fill", demoColors[series.key])
      .attr("opacity", 0.8)
      .attr("rx", 2)
      .on("mousemove", (evt, d) => showTip(evt, `${{demoLabels[series.key]}}: ${{fmtPct(d[1]-d[0])}}%`))
      .on("mouseleave", hideTip);
  }});

  const legend = svg.append("g").attr("transform", `translate(${{width+margin.left+10}},${{margin.top}})`);
  demoKeys.forEach((k, i) => {{
    legend.append("rect").attr("x",0).attr("y",i*20).attr("width",12).attr("height",12).attr("rx",2).attr("fill",demoColors[k]);
    legend.append("text").attr("x",18).attr("y",i*20+10).attr("fill","var(--text2)").attr("font-size","11px").text(demoLabels[k]);
  }});
}}

// ── HISTOGRAM: transit score distribution ────────────────────────────────────
function renderHistScore() {{
  const container = document.getElementById("hist-score");
  container.innerHTML = "";
  const mode = document.getElementById("hist-group").value;
  const ft = filteredTracts().filter(d => +d.transit_score > 0);
  const topVal = d3.quantile(ft.map(d=>+d.transit_score).sort(d3.ascending), 0.95) || 500;

  const margin = {{top:16, right:12, bottom:40, left:40}};
  const width = container.clientWidth - margin.left - margin.right;
  const height = 280 - margin.top - margin.bottom;

  const svg = d3.select(container).append("svg")
    .attr("viewBox", `0 0 ${{width+margin.left+margin.right}} ${{height+margin.top+margin.bottom}}`);
  const g = svg.append("g").attr("transform", `translate(${{margin.left}},${{margin.top}})`);

  const x = d3.scaleLinear().domain([0, topVal]).range([0,width]).clamp(true);

  if (mode === "all") {{
    const bins = d3.bin().domain(x.domain()).thresholds(25)(ft.map(d=>+d.transit_score));
    const y = d3.scaleLinear().domain([0, d3.max(bins, d=>d.length)]).range([height,0]).nice();
    g.append("g").attr("class","axis").attr("transform",`translate(0,${{height}})`).call(d3.axisBottom(x).ticks(6));
    g.append("g").attr("class","axis").call(d3.axisLeft(y).ticks(5));
    g.selectAll("rect").data(bins).join("rect")
      .attr("x",d=>x(d.x0)+1).attr("y",d=>y(d.length))
      .attr("width",d=>Math.max(0,x(d.x1)-x(d.x0)-2)).attr("height",d=>height-y(d.length))
      .attr("rx",2).attr("fill","var(--green)").attr("opacity",.7);
  }} else {{
    const typGroups = d3.groups(ft, d => TYPOLOGY_SHORT[d.typology]||d.typology).filter(d=>d[0]);
    const allBins = typGroups.map(([label, vals]) => ({{ label, bins: d3.bin().domain(x.domain()).thresholds(25)(vals.map(d=>+d.transit_score)) }}));
    const yMax = d3.max(allBins.flatMap(g=>g.bins), d=>d.length);
    const y = d3.scaleLinear().domain([0, yMax]).range([height,0]).nice();
    g.append("g").attr("class","axis").attr("transform",`translate(0,${{height}})`).call(d3.axisBottom(x).ticks(6));
    g.append("g").attr("class","axis").call(d3.axisLeft(y).ticks(5));
    const typColorMap = {{}};
    Object.entries(TYPOLOGY_SHORT).forEach(([k,v]) => typColorMap[v] = TYPOLOGY_COLORS[k]);
    allBins.forEach(({{label, bins}}) => {{
      g.selectAll(`.h-${{label}}`).data(bins).join("rect")
        .attr("x",d=>x(d.x0)+1).attr("y",d=>y(d.length))
        .attr("width",d=>Math.max(0,x(d.x1)-x(d.x0)-2)).attr("height",d=>height-y(d.length))
        .attr("rx",1).attr("fill",typColorMap[label]||"#888").attr("opacity",.5);
    }});
  }}
  g.append("text").attr("x",width/2).attr("y",height+34).attr("text-anchor","middle").attr("fill","var(--text2)").attr("font-size","11px").text("Transit Score");
}}
document.getElementById("hist-group").onchange = renderHistScore;

// ── TOP STATIONS TABLE ───────────────────────────────────────────────────────
function renderTopStations() {{
  const fs = filteredStops().sort((a,b) => b.weekday_trips - a.weekday_trips).slice(0, 30);
  const tbl = document.getElementById("top-stations");
  let html = "<thead><tr><th>#</th><th>Station</th><th>Line</th><th>Municipality</th><th>Weekday Trips</th></tr></thead><tbody>";
  fs.forEach((s, i) => {{
    const color = LINE_COLORS[s.primary_line] || "#888";
    html += `<tr>
      <td>${{i+1}}</td>
      <td>${{s.stop_name}}</td>
      <td><span class="typ-dot" style="background:${{color}}"></span>${{s.primary_line}}</td>
      <td>${{s.municipality || ""}}</td>
      <td><b>${{fmt(+s.weekday_trips)}}</b></td>
    </tr>`;
  }});
  tbl.innerHTML = html + "</tbody>";
}}

// ── initial render ───────────────────────────────────────────────────────────
function onResize() {{
  renderScatter(); renderBarLines(); renderHistTrips(); renderBoxQuintile();
  renderStackedDemo(); renderHistScore();
}}
let resizeTimer;
window.addEventListener("resize", function() {{ clearTimeout(resizeTimer); resizeTimer = setTimeout(onResize, 250); }});

renderKPIs();
renderScatter();
renderBarLines();
renderHistTrips();
renderBoxQuintile();
renderStackedDemo();
renderHistScore();
renderTopStations();

</script>
</body>
</html>
"""

# ── write out ─────────────────────────────────────────────────────────────────

out_path = OUT_DIR / "dashboard.html"
out_path.write_text(html, encoding="utf-8")
size_mb = out_path.stat().st_size / 1e6
print(f"\n✓ Dashboard written to {out_path.relative_to(REPO_DIR)}  ({size_mb:.1f} MB)")
print(f"  Open in a browser:  file://{out_path.resolve()}")

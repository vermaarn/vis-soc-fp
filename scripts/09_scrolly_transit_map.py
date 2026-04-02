"""
Scrollytelling Section 1: The Promise of the "Transit Life"
Generates a styled map of the MBTA transit system with the 6 transit-dependent
communities highlighted. Output: static PNG for the scrolly exposition.

Data: MBTA GTFS (routes, shapes, stops) for transit lines + station locations.
      ACS DP03 at county subdivision level for community stats.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from pathlib import Path
from math import radians, sin, cos, sqrt, atan2

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load MBTA routes and shapes for rail lines
# ---------------------------------------------------------------------------
routes = pd.read_csv(DATA / "MBTA_GTFS" / "routes.txt")
rail_routes = routes[routes["route_type"].isin([0, 1, 2])].copy()

shapes = pd.read_csv(DATA / "MBTA_GTFS" / "shapes.txt")
trips = pd.read_csv(DATA / "MBTA_GTFS" / "trips.txt", usecols=["route_id", "trip_id", "shape_id"])
rail_trips = trips[trips["route_id"].isin(rail_routes["route_id"])]
rail_shapes = rail_trips["shape_id"].unique()

shape_data = shapes[shapes["shape_id"].isin(rail_shapes)].copy()
shape_data = shape_data.merge(
    rail_trips[["route_id", "shape_id"]].drop_duplicates(),
    on="shape_id", how="left",
)
shape_data = shape_data.merge(
    rail_routes[["route_id", "route_color", "route_long_name"]],
    on="route_id", how="left",
)
shape_data["color"] = "#" + shape_data["route_color"].fillna("888888")

# ---------------------------------------------------------------------------
# 2. Load stops — rail parent stations
# ---------------------------------------------------------------------------
stops = pd.read_csv(DATA / "MBTA_GTFS" / "stops.txt")
stop_times = pd.read_csv(
    DATA / "MBTA_GTFS" / "stop_times.txt",
    usecols=["trip_id", "stop_id"], dtype={"stop_id": str},
)
rail_stop_ids = stop_times[stop_times["trip_id"].isin(rail_trips["trip_id"])]["stop_id"].unique()
rail_stops = stops[stops["stop_id"].isin(rail_stop_ids)].copy()
rail_stops = rail_stops.dropna(subset=["stop_lat", "stop_lon"])
rail_stops = rail_stops.drop_duplicates(subset=["stop_name"])

# ---------------------------------------------------------------------------
# 3. Transit-dependent community locations (approximate centroids)
# ---------------------------------------------------------------------------
communities = {
    "Chelsea":    {"lat": 42.3918, "lon": -71.0328, "type": "MBTA"},
    "Everett":    {"lat": 42.4084, "lon": -71.0536, "type": "MBTA"},
    "Lynn":       {"lat": 42.4668, "lon": -70.9495, "type": "MBTA"},
    "Sunderland": {"lat": 42.4593, "lon": -72.5735, "type": "PVTA"},
    "Amherst":    {"lat": 42.3732, "lon": -72.5199, "type": "PVTA"},
    "Cheshire":   {"lat": 42.5614, "lon": -73.1631, "type": "Other"},
}

# ---------------------------------------------------------------------------
# 4. Visualization — dark background transit map
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 10))
DARK = "#1a1a2e"
fig.patch.set_facecolor(DARK)
ax.set_facecolor(DARK)

# Draw rail lines by shape
for shape_id in shape_data["shape_id"].unique():
    seg = shape_data[shape_data["shape_id"] == shape_id].sort_values("shape_pt_sequence")
    color = seg.iloc[0]["color"]
    ax.plot(
        seg["shape_pt_lon"], seg["shape_pt_lat"],
        color=color, linewidth=2.5, alpha=0.7, zorder=2,
    )

# Draw stations
ax.scatter(
    rail_stops["stop_lon"], rail_stops["stop_lat"],
    s=15, color="white", alpha=0.6, zorder=3, edgecolors="none",
)

# Highlight transit-dependent communities
for name, info in communities.items():
    if info["type"] == "MBTA":
        color = "#e74c3c"
        marker = "D"
    elif info["type"] == "PVTA":
        color = "#9b59b6"
        marker = "s"
    else:
        color = "#3498db"
        marker = "^"

    ax.scatter(
        info["lon"], info["lat"],
        s=250, color=color, marker=marker,
        edgecolors="white", linewidths=2, zorder=6,
    )
    ax.annotate(
        name,
        xy=(info["lon"], info["lat"]),
        xytext=(12, 8), textcoords="offset points",
        fontsize=10, fontweight="bold", color=color,
        path_effects=[pe.withStroke(linewidth=3, foreground=DARK)],
        zorder=7,
    )

# Focus on Greater Boston area for the main view
ax.set_xlim(-71.25, -70.85)
ax.set_ylim(42.22, 42.52)

ax.set_title(
    "The Promise of the \"Transit Life\"\n"
    "These 6 communities depend on the system — but it's failing them",
    fontsize=16, fontweight="bold", color="white", pad=20, loc="left",
)

# Legend
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker="D", color="w", markerfacecolor="#e74c3c",
           markersize=10, label="MBTA-dependent (Chelsea, Everett, Lynn)", linestyle="None"),
    Line2D([0], [0], marker="s", color="w", markerfacecolor="#9b59b6",
           markersize=10, label="PVTA-dependent (Sunderland, Amherst)", linestyle="None"),
    Line2D([0], [0], color="#DA291C", linewidth=2.5, label="Red Line"),
    Line2D([0], [0], color="#ED8B00", linewidth=2.5, label="Orange Line"),
    Line2D([0], [0], color="#00843D", linewidth=2.5, label="Green Line"),
    Line2D([0], [0], color="#003DA5", linewidth=2.5, label="Blue Line"),
    Line2D([0], [0], color="#80276C", linewidth=2.5, label="Commuter Rail"),
]
ax.legend(
    handles=legend_elements, loc="lower right", fontsize=8.5,
    frameon=True, fancybox=True, edgecolor="#444",
    facecolor="#2a2a4a", labelcolor="white",
)

ax.set_axis_off()

fig.text(
    0.02, 0.02,
    "Source: MBTA GTFS (March 2026) · ACS DP03 (2019–2023)\n"
    "Rail lines: subway, light rail, commuter rail. Greater Boston view.",
    fontsize=7.5, color="#666", style="italic",
)

outpath = OUT / "09_scrolly_transit_map.png"
fig.savefig(outpath, dpi=200, bbox_inches="tight", facecolor=DARK)
print(f"Saved → {outpath}")
plt.close()

import base64
import csv
import json
import os
import sys
import time
from datetime import datetime

from branca.element import MacroElement
import folium
from folium.plugins import HeatMap
from jinja2 import Template
import pandas as pd
from flask import Flask, jsonify, send_file

OUTPUT_DIR = "output"
CSV_PATH = os.path.join(OUTPUT_DIR, "survey_report.csv")
MAP_PATH = os.path.join(OUTPUT_DIR, "waste_hotspots_map.html")

_last_log_time = 0.0


class CleanupController(MacroElement):
    """Injects interactive Mark-as-Cleaned, live ring, and summary updates natively into Folium."""

    def __init__(self, pin_layers_json: str, spot_meta_json: str, heat_points_json: str, heat_ids_json: str, markers_group_name: str, heat_layer_name: str):
        super().__init__()
        self._name = "CleanupController"
        self.pin_layers_json = pin_layers_json
        self.spot_meta_json = spot_meta_json
        self.heat_points_json = heat_points_json
        self.heat_ids_json = heat_ids_json
        self.markers_group_name = markers_group_name
        self.heat_layer_name = heat_layer_name
        self._template = Template(
            """
            {% macro script(this, kwargs) %}
            var PIN_LAYERS = {{ this.pin_layers_json }};
            var SPOT_META = {{ this.spot_meta_json }};
            var HEAT_POINTS = {{ this.heat_points_json }};
            var HEAT_IDS = {{ this.heat_ids_json }};
            var activePeakRing = null;

            function removePinFromPage(id) {
                var group = window["{{ this.markers_group_name }}"];
                (PIN_LAYERS[id] || []).forEach(function (name) {
                    var layer = window[name];
                    if (layer && group) group.removeLayer(layer);
                });

                delete SPOT_META[id];

                if (activePeakRing && group) {
                    group.removeLayer(activePeakRing);
                    activePeakRing = null;
                }

                var bestSpot = null;
                var keys = Object.keys(SPOT_META);
                var total = keys.length;
                var high = 0;
                var sum = 0;
                var peak = 0;

                keys.forEach(function (k) {
                    var s = SPOT_META[k];
                    if (!bestSpot || s.cov > bestSpot.cov) bestSpot = s;
                    if (s.cov >= 15.0) high++;
                    if (s.cov > peak) peak = s.cov;
                    sum += s.cov;
                });

                if (bestSpot && group && typeof L !== "undefined") {
                    activePeakRing = L.circleMarker([bestSpot.lat, bestSpot.lon], {
                        radius: 24,
                        color: "#dc2626",
                        fill: true,
                        fillColor: "#dc2626",
                        fillOpacity: 0.2
                    }).addTo(group);
                }

                var avg = total ? (sum / total).toFixed(2) : "0.00";
                var countEl = document.getElementById("summary-count");
                var covEl = document.getElementById("summary-cov");
                if (countEl) {
                    countEl.innerHTML = "<b>Active Hotspots:</b> " + total + " (" + high + " High)";
                }
                if (covEl) {
                    covEl.innerHTML = "<b>Avg Coverage:</b> " + avg + "% | <b>Peak:</b> " + peak.toFixed(2) + "%";
                }

                var heat = window["{{ this.heat_layer_name }}"];
                if (heat) {
                    var remaining = [];
                    for (var i = 0; i < HEAT_POINTS.length; i++) {
                        if (HEAT_IDS[i] !== id) remaining.push(HEAT_POINTS[i]);
                    }
                    heat.setLatLngs(remaining);
                }
            }

            window.markCleaned = function(id) {
                if (!confirm("Mark spot #" + id + " as cleaned and remove this pin?")) return;
                fetch("/clean/" + id, { method: "POST" })
                    .then(function (r) {
                        if (!r.ok) throw new Error("failed");
                        removePinFromPage(id);
                    })
                    .catch(function () {
                        alert("Could not save. Open the map at http://localhost:5001 while map_generator.py is running.");
                    });
            };
            {% endmacro %}
            """
        )


def _get_next_spot_id(csv_path: str = CSV_PATH) -> int:
    """Return the next sequential spot_id based on existing CSV rows."""
    if not os.path.isfile(csv_path):
        return 1
    try:
        df = pd.read_csv(csv_path)
        if df.empty or "spot_id" not in df.columns:
            return 1
        return int(df["spot_id"].max()) + 1
    except Exception:
        return 1


def log_detection(
    lat: float,
    lon: float,
    coverage_pct: float,
    image_path: str = "",
    timestamp: datetime | None = None,
    throttle_sec: float = 1.0,
) -> bool:
    """Append a numbered garbage detection row to output/survey_report.csv."""
    global _last_log_time
    now = time.time()
    if now - _last_log_time < throttle_sec:
        return False

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dt = timestamp or datetime.now()
    file_exists = os.path.isfile(CSV_PATH)
    spot_id = _get_next_spot_id(CSV_PATH)

    with open(CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                ["spot_id", "date", "time", "latitude", "longitude", "coverage_pct", "image_path"]
            )
        writer.writerow([
            spot_id,
            dt.strftime("%Y-%m-%d"),
            dt.strftime("%H:%M:%S"),
            round(lat, 6),
            round(lon, 6),
            round(coverage_pct, 2),
            image_path,
        ])

    _last_log_time = now
    return True


def remove_spot(spot_id: int, csv_path: str = CSV_PATH, map_path: str = MAP_PATH) -> bool:
    """Remove a cleaned hotspot by its spot_id and refresh the map."""
    if not os.path.isfile(csv_path):
        print(f"No CSV found at {csv_path}")
        return False

    df = pd.read_csv(csv_path)
    if "spot_id" not in df.columns or spot_id not in df["spot_id"].values:
        print(f"Spot #{spot_id} not found.")
        return False

    df = df[df["spot_id"] != spot_id]
    df.to_csv(csv_path, index=False)
    print(f"Spot #{spot_id} marked cleaned and removed.")
    generate_map(csv_path=csv_path, map_path=map_path)
    return True


def _encode_image_base64(image_path: str) -> str:
    """Embed snapshot image directly into HTML so sharing the HTML file keeps images intact."""
    if not image_path or not os.path.isfile(image_path):
        return ""
    try:
        with open(image_path, "rb") as img_file:
            encoded = base64.b64encode(img_file.read()).decode("utf-8")
        ext = os.path.splitext(image_path)[1].lower().lstrip(".") or "jpeg"
        return (
            f'<br><img src="data:image/{ext};base64,{encoded}" '
            f'style="width:220px; border-radius:6px; margin-top:6px;">'
        )
    except OSError:
        return ""


def generate_map(csv_path: str = CSV_PATH, map_path: str = MAP_PATH) -> str | None:
    """Generate an interactive Folium map with numbered pins, live peak highlight, heatmap, and legend."""
    if not os.path.isfile(csv_path):
        print(f"No CSV found at {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    if df.empty:
        print("CSV is empty; nothing to plot.")
        return None

    center_lat = df["latitude"].mean()
    center_lon = df["longitude"].mean()

    waste_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=17,
        tiles="OpenStreetMap",
    )

    markers_group = folium.FeatureGroup(name="Waste Hotspots", show=True)
    path_group = folium.FeatureGroup(name="Drone Flight Path", show=True)

    coords = []
    heat_data = []
    heat_ids = []
    pin_layers = {}
    spot_meta = {}
    peak_idx = int(df["coverage_pct"].idxmax())

    for idx, row in df.iterrows():
        spot_id = int(row["spot_id"]) if "spot_id" in df.columns else idx + 1
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        cov = float(row["coverage_pct"])
        coords.append([lat, lon])
        heat_data.append([lat, lon, cov])
        heat_ids.append(spot_id)
        pin_layers[spot_id] = []
        spot_meta[spot_id] = {"lat": lat, "lon": lon, "cov": cov}

        if cov >= 15.0:
            hex_color, severity = "#dc2626", "High"
        elif cov >= 5.0:
            hex_color, severity = "#f97316", "Moderate"
        else:
            hex_color, severity = "#16a34a", "Low"

        gmaps_url = f"https://www.google.com/maps?q={lat},{lon}"
        img_html = _encode_image_base64(str(row.get("image_path", "")).strip())
        worst_badge = (
            "<span style='background:#dc2626;color:#fff;padding:2px 6px;"
            "border-radius:4px;font-size:11px;margin-left:4px;'>PEAK</span>"
            if idx == peak_idx
            else ""
        )

        popup_html = (
            f"<div style='font-family: sans-serif; font-size: 13px; line-height: 1.45;'>"
            f"<b>Spot #{spot_id} &mdash; {severity}</b>{worst_badge}<br>"
            f"<b>Waste Coverage:</b> {cov}%<br>"
            f"<b>Timestamp:</b> {row['date']} {row['time']}<br>"
            f"<b>GPS:</b> {lat}, {lon}<br>"
            f"<a href='{gmaps_url}' target='_blank' style='color:#2563eb;font-weight:600;'>"
            f"Navigate in Google Maps &rarr;</a><br>"
            f"<button onclick='markCleaned({spot_id})' "
            f"style='margin-top:8px;padding:6px 10px;background:#16a34a;color:#fff;"
            f"border:none;border-radius:6px;font-weight:600;cursor:pointer;'>"
            f"&#10004; Mark as Cleaned</button>"
            f"{img_html}</div>"
        )

        if idx == peak_idx:
            ring = folium.CircleMarker(
                location=[lat, lon],
                radius=24,
                color="#dc2626",
                fill=True,
                fill_color="#dc2626",
                fill_opacity=0.2,
                tooltip=f"Peak Spot #{spot_id} ({cov}%)",
            )
            ring.add_to(markers_group)
            pin_layers[spot_id].append(ring.get_name())

        numbered_icon = folium.DivIcon(
            icon_size=(30, 30),
            icon_anchor=(15, 15),
            html=(
                f'<div style="'
                f"width: 30px; height: 30px; border-radius: 50%; "
                f"background-color: {hex_color}; color: #ffffff; "
                f"border: 2.5px solid #ffffff; "
                f"box-shadow: 0 2px 6px rgba(0,0,0,0.4); "
                f"display: flex; align-items: center; justify-content: center; "
                f'font-family: sans-serif; font-weight: 700; font-size: 13px;">'
                f"{spot_id}</div>"
            ),
        )

        marker = folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"Spot #{spot_id} | {severity} ({cov}%)",
            icon=numbered_icon,
        )
        marker.add_to(markers_group)
        pin_layers[spot_id].append(marker.get_name())

    if len(coords) >= 2:
        folium.PolyLine(
            locations=coords,
            color="#2563eb",
            weight=3,
            opacity=0.85,
            dash_array="6, 6",
            tooltip="Drone Detection Path",
        ).add_to(path_group)

    markers_group.add_to(waste_map)
    path_group.add_to(waste_map)

    heat_layer = HeatMap(
        heat_data,
        name="Waste Density Heatmap",
        radius=25,
        blur=18,
        max_zoom=19,
        show=False,
    )
    heat_layer.add_to(waste_map)

    folium.LayerControl(collapsed=False).add_to(waste_map)

    total_spots = len(df)
    avg_cov = round(df["coverage_pct"].mean(), 2)
    max_cov = round(df["coverage_pct"].max(), 2)
    high_count = int((df["coverage_pct"] >= 15.0).sum())

    summary_html = f"""
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 9999;
                background: #ffffff; padding: 10px 14px; border-radius: 8px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.3);
                font-family: sans-serif; font-size: 13px; line-height: 1.5;">
        <div style="font-weight: 700; margin-bottom: 4px;">Eco-Drone Survey Summary</div>
        <div id="summary-count"><b>Active Hotspots:</b> {total_spots} ({high_count} High)</div>
        <div id="summary-cov"><b>Avg Coverage:</b> {avg_cov}% | <b>Peak:</b> {max_cov}%</div>
    </div>
    """

    legend_html = """
    <div style="position: fixed; bottom: 30px; right: 30px; z-index: 9999;
                background: #ffffff; padding: 10px 14px; border-radius: 8px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.3);
                font-family: sans-serif; font-size: 13px; line-height: 1.5;">
        <div style="font-weight: 700; margin-bottom: 4px;">Severity Legend</div>
        <div><span style="color:#dc2626;">&#9679;</span> High (&ge; 15%)</div>
        <div><span style="color:#f97316;">&#9679;</span> Moderate (5% &ndash; 15%)</div>
        <div><span style="color:#16a34a;">&#9679;</span> Low (&lt; 5%)</div>
    </div>
    """

    waste_map.get_root().html.add_child(folium.Element(summary_html))
    waste_map.get_root().html.add_child(folium.Element(legend_html))

    waste_map.get_root().add_child(
        CleanupController(
            pin_layers_json=json.dumps(pin_layers),
            spot_meta_json=json.dumps(spot_meta),
            heat_points_json=json.dumps(heat_data),
            heat_ids_json=json.dumps(heat_ids),
            markers_group_name=markers_group.get_name(),
            heat_layer_name=heat_layer.get_name(),
        )
    )

    os.makedirs(os.path.dirname(map_path), exist_ok=True)
    waste_map.save(map_path)
    print(f"Map saved to {map_path}")
    return map_path


app = Flask(__name__)


@app.route("/")
def show_map():
    result = generate_map()
    if result is None:
        return "No hotspots left. Everything is clean!"
    return send_file(os.path.abspath(MAP_PATH))


@app.route("/clean/<int:spot_id>", methods=["POST"])
def clean_spot(spot_id):
    if remove_spot(spot_id):
        return jsonify(ok=True)
    return jsonify(ok=False), 404


def create_sample_data():
    """Delete the old CSV and add 5 sample spots (testing only)."""
    if os.path.isfile(CSV_PATH):
        os.remove(CSV_PATH)

    sample_points = [
        (13.08270, 80.27070, 18.4),
        (13.08295, 80.27095, 22.1),
        (13.08320, 80.27130, 8.5),
        (13.08345, 80.27165, 3.2),
        (13.08370, 80.27200, 16.0),
    ]
    for lat, lon, cov in sample_points:
        log_detection(lat, lon, cov, throttle_sec=0)
    generate_map()


if __name__ == "__main__":
    if "--demo" in sys.argv:
        create_sample_data()
    app.run(host="0.0.0.0", port=5001)
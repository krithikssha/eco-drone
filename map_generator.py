import base64
import csv
import os
import time
from datetime import datetime

import folium
from folium.plugins import HeatMap
import pandas as pd

OUTPUT_DIR = "output"
CSV_PATH = os.path.join(OUTPUT_DIR, "survey_report.csv")
MAP_PATH = os.path.join(OUTPUT_DIR, "waste_hotspots_map.html")

_last_log_time = 0.0


def log_detection(
    lat: float,
    lon: float,
    coverage_pct: float,
    image_path: str = "",
    timestamp: datetime | None = None,
    throttle_sec: float = 1.0,
) -> bool:
    """Append a garbage detection row to output/survey_report.csv (max once per throttle_sec)."""
    global _last_log_time
    now = time.time()
    if now - _last_log_time < throttle_sec:
        return False

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dt = timestamp or datetime.now()
    file_exists = os.path.isfile(CSV_PATH)

    with open(CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                ["date", "time", "latitude", "longitude", "coverage_pct", "image_path"]
            )
        writer.writerow([
            dt.strftime("%Y-%m-%d"),
            dt.strftime("%H:%M:%S"),
            round(lat, 6),
            round(lon, 6),
            round(coverage_pct, 2),
            image_path,
        ])

    _last_log_time = now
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
    """Generate an interactive Folium map with markers, flight path, heatmap, and summary card."""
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
        zoom_start=18,
        tiles="OpenStreetMap",
        name="Street Map",
    )

    # Add Satellite View layer
    folium.TileLayer(
        tiles="https://arcgisonline.com{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite View",
        overlay=False,
        control=True,
    ).add_to(waste_map)

    # Feature groups so users can toggle layers on/off
    markers_group = folium.FeatureGroup(name="Waste Hotspots", show=True)
    path_group = folium.FeatureGroup(name="Drone Flight Path", show=True)

    coords = []
    heat_data = []

    for idx, row in df.iterrows():
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        cov = float(row["coverage_pct"])
        coords.append([lat, lon])
        heat_data.append([lat, lon, cov])

        if cov >= 15.0:
            color, severity = "red", "High"
        elif cov >= 5.0:
            color, severity = "orange", "Moderate"
        else:
            color, severity = "green", "Low"

        img_html = _encode_image_base64(str(row.get("image_path", "")).strip())
        popup_html = (
            f"<div style='font-family: sans-serif; font-size: 13px;'>"
            f"<b>Hotspot #{idx + 1} ({severity})</b><br>"
            f"<b>Waste Coverage:</b> {cov}%<br>"
            f"<b>Timestamp:</b> {row['date']} {row['time']}<br>"
            f"<b>GPS:</b> {lat}, {lon}"
            f"{img_html}</div>"
        )

        folium.Marker(
            location=[lat, lon],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"#{idx + 1} | {severity} ({cov}%)",
            icon=folium.Icon(color=color, icon="trash", prefix="fa"),
        ).add_to(markers_group)

    # Draw dashed flight path connecting detections
    if len(coords) >= 2:
        folium.PolyLine(
            locations=coords,
            color="#2563eb",
            weight=3,
            opacity=0.8,
            dash_array="6, 6",
            tooltip="Drone Detection Path",
        ).add_to(path_group)

    markers_group.add_to(waste_map)
    path_group.add_to(waste_map)

    # Add toggleable Heatmap layer
    HeatMap(
        heat_data,
        name="Waste Density Heatmap",
        radius=25,
        blur=18,
        max_zoom=19,
        show=False,
    ).add_to(waste_map)

    # Add Layer Control (top right)
    folium.LayerControl(collapsed=False).add_to(waste_map)

    # Add Floating Summary Card (bottom left)
    total_spots = len(df)
    avg_cov = round(df["coverage_pct"].mean(), 2)
    max_cov = round(df["coverage_pct"].max(), 2)
    high_count = int((df["coverage_pct"] >= 15.0).sum())

    summary_html = f"""
    <div style="
        position: fixed; bottom: 24px; left: 24px; z-index: 9999;
        background: rgba(255, 255, 255, 0.95); padding: 12px 16px;
        border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.2);
        font-family: sans-serif; font-size: 13px; line-height: 1.5;
        border-left: 4px solid #dc2626;">
        <div style="font-weight: 700; font-size: 14px; margin-bottom: 4px;">
            Eco-Drone Survey Summary
        </div>
        <div><b>Total Hotspots:</b> {total_spots} ({high_count} High)</div>
        <div><b>Avg Coverage:</b> {avg_cov}%</div>
        <div><b>Peak Coverage:</b> {max_cov}%</div>
    </div>
    """
    waste_map.get_root().html.add_child(folium.Element(summary_html))

    os.makedirs(os.path.dirname(map_path), exist_ok=True)
    waste_map.save(map_path)
    print(f"Enhanced map saved to {map_path}")
    return map_path


if __name__ == "__main__":
    # Reset sample CSV so each test run produces clean demo points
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

"""
main.py - Connects the four Eco-Drone modules.

video -> detector.py -> telemetry.py + map_generator.py (CSV) -> HTML map

Run:  python main.py --source data/input/survey.mp4
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from config import (
    BASE_DIR,
    OUTPUT_DIR,
    MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    IMAGE_SIZE,
    DEFAULT_ALTITUDE_METERS,
    DEFAULT_LATITUDE,
    DEFAULT_LONGITUDE,
    DEFAULT_YAW_DEG,
    ensure_directories,
)
from telemetry import create_telemetry_record, save_telemetry
from detector import DetectorConfig, DetectorError, WasteDetector
from map_generator import generate_map, log_detection_from_drone


def get_location():
    """Simulated drone GPS. Replace this when a real drone is connected."""
    return DEFAULT_LATITUDE, DEFAULT_LONGITUDE


def handle_detection(record):
    """Called by the detector for every new waste detection."""
    # The detector gives a path relative to the project folder.
    image_path = BASE_DIR / record["snapshot_path"]
    latitude = record["latitude"]
    longitude = record["longitude"]

    if latitude is None or longitude is None:
        logging.warning("No GPS for this detection, so it is not mapped.")
        return

    # 1. Save where the DRONE was.
    save_telemetry(create_telemetry_record(
        image_name=image_path.name,
        latitude=latitude,
        longitude=longitude,
        altitude=DEFAULT_ALTITUDE_METERS,
    ))

    # 2. Work out where the WASTE is and save it for the map.
    drone = {
        "lat": latitude,
        "lon": longitude,
        "altitude_m": DEFAULT_ALTITUDE_METERS,
        "yaw_deg": DEFAULT_YAW_DEG,
        "frame_w": record["frame_w"],
        "frame_h": record["frame_h"],
        "timestamp": datetime.fromisoformat(record["timestamp"]),
    }
    waste = {
        "pixel_x": record["pixel_x"],
        "pixel_y": record["pixel_y"],
        "coverage_pct": record["coverage_percent"],  # names differ between modules
        "image_path": str(image_path),
    }
    log_detection_from_drone(drone, waste)


def main():
    parser = argparse.ArgumentParser(description="Eco-Drone waste survey")
    parser.add_argument("--source", required=True, help="video file, rtsp:// or udp:// URL")
    parser.add_argument("--no-show", action="store_true", help="hide the preview window")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ensure_directories()

    try:
        detector = WasteDetector(DetectorConfig(
            model_path=MODEL_PATH,
            output_dir=OUTPUT_DIR / "detected_hotspots",
            confidence=CONFIDENCE_THRESHOLD,
            iou_threshold=IOU_THRESHOLD,
            imgsz=IMAGE_SIZE,
            show=not args.no_show,
        ))
        detector.run(
            args.source,
            mode="simulation",  # GPS is simulated until a drone is connected
            location_provider=get_location,
            on_detection=handle_detection,
        )
    except DetectorError as error:
        logging.error("%s", error)
        return 2
    except KeyboardInterrupt:
        logging.info("Stopped by user")

    if generate_map() is None:
        print("No waste spots to put on the map.")
    else:
        print("To use 'Mark as Cleaned', run: python map_generator.py")
        print("Then open http://localhost:5001")
    return 0


if __name__ == "__main__":
    sys.exit(main())
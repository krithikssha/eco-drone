"""
telemetry.py - Create, save and read drone telemetry records.

A telemetry record says WHERE the drone was and WHEN, so that a waste
detection in an image can later be placed on a map.

Settings come from config.py. This file does not need detector.py or
map_generator.py.
"""

import csv
from datetime import datetime

from config import (
    TELEMETRY_LOG_FILE,
    DEFAULT_ALTITUDE_METERS,
    DEFAULT_LATITUDE,
    DEFAULT_LONGITUDE,
)

# Column names of the CSV file, in order. Every record uses these keys.
TELEMETRY_FIELDS = ["timestamp", "image_name", "latitude", "longitude", "altitude_m"]


def create_telemetry_record(image_name="", latitude=None, longitude=None, altitude=None):
    """Build one telemetry record (a dictionary).

    Any value left as None falls back to the default from config.py.
    Raises ValueError if a value is outside its allowed range.
    """
    if latitude is None:
        latitude = DEFAULT_LATITUDE
    if longitude is None:
        longitude = DEFAULT_LONGITUDE
    if altitude is None:
        altitude = DEFAULT_ALTITUDE_METERS

    # Validate: reject impossible values early.
    if not -90 <= latitude <= 90:
        raise ValueError(f"Latitude must be between -90 and 90, got {latitude}")
    if not -180 <= longitude <= 180:
        raise ValueError(f"Longitude must be between -180 and 180, got {longitude}")
    if altitude < 0:
        raise ValueError(f"Altitude cannot be negative, got {altitude}")

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "image_name": image_name,
        "latitude": latitude,
        "longitude": longitude,
        "altitude_m": altitude,
    }


def save_telemetry(record):
    """Append one record to the CSV log, creating the file if needed."""
    # Make sure the folder exists, so this works even if main.py
    # hasn't called ensure_directories() yet.
    TELEMETRY_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Check BEFORE opening: opening in "a" mode would create the file.
    file_is_new = not TELEMETRY_LOG_FILE.exists()

    # "a" = append (add to the end, never erase old rows).
    # newline="" stops Windows from inserting blank lines between rows.
    with open(TELEMETRY_LOG_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TELEMETRY_FIELDS)
        if file_is_new:
            writer.writeheader()  # column names only once, at the top
        writer.writerow(record)


def read_telemetry():
    """Return all saved records as a list of dictionaries.

    Returns an empty list if nothing has been saved yet.
    Note: CSV stores everything as text, so values come back as strings
    (convert with float(...) when you need numbers).
    """
    if not TELEMETRY_LOG_FILE.exists():
        return []

    with open(TELEMETRY_LOG_FILE, "r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


# Quick self-test: runs only with `python telemetry.py`, not on import.
if __name__ == "__main__":
    # 1. A record using all defaults from config.py
    save_telemetry(create_telemetry_record(image_name="test_image_1.jpg"))

    # 2. A record with custom values
    save_telemetry(
        create_telemetry_record(
            image_name="test_image_2.jpg",
            latitude=12.9800,
            longitude=77.6000,
            altitude=45.5,
        )
    )

    print(f"Saved 2 records to: {TELEMETRY_LOG_FILE}")
    print("Records now in the log:")
    for row in read_telemetry():
        print(row)
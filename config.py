"""
config.py - Central settings for the Eco-Drone project.

Every other module imports its settings from here, e.g.:
    from config import MODEL_PATH, CONFIDENCE_THRESHOLD

Rule: change a setting HERE, never inside another file.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# 1. FOLDER PATHS
# ---------------------------------------------------------------------------
# __file__ is the location of this config.py file.
# .resolve() turns it into a full absolute path.
# .parent gives the folder that contains it, i.e. the project root.
# Using this means the paths work no matter where the project is saved
# or which folder you run Python from.
BASE_DIR = Path(__file__).resolve().parent

# The "/" operator joins path pieces safely on Windows, Mac and Linux.
DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "input"      # drone images/videos to analyse
OUTPUT_DIR = DATA_DIR / "output"    # results: logs, annotated images, maps
MODELS_DIR = BASE_DIR / "models"    # trained YOLO model lives here

# ---------------------------------------------------------------------------
# 2. MODEL SETTINGS (used by detector.py)
# ---------------------------------------------------------------------------
# Where the trained weights file should be. Nithish will place best.pt here.
# This only stores the path; it does NOT check that the file exists yet.
MODEL_PATH = MODELS_DIR / "best.pt"

# Minimum confidence (0.0 - 1.0) for a detection to be kept.
# Lower = more detections but more false alarms. Higher = stricter.
CONFIDENCE_THRESHOLD = 0.25

# IoU threshold for removing duplicate overlapping boxes around the same
# object (non-maximum suppression). 0.45 is a common default.
IOU_THRESHOLD = 0.45

# Images are resized to this square size (pixels) before detection.
# 640 is the standard YOLO size.
IMAGE_SIZE = 640

# ---------------------------------------------------------------------------
# 3. SUPPORTED FILE TYPES (used by main.py / detector.py)
# ---------------------------------------------------------------------------
# Lowercase extensions, so we can reject unsupported files early.
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")

# ---------------------------------------------------------------------------
# 4. TELEMETRY SETTINGS (used by telemetry.py)
# ---------------------------------------------------------------------------
# CSV file where telemetry records will be saved.
TELEMETRY_LOG_FILE = OUTPUT_DIR / "telemetry_log.csv"

# Default drone altitude in metres, used when no real value is available.
DEFAULT_ALTITUDE_METERS = 30.0

# Default GPS position (latitude, longitude) used when a real drone is not
# connected. PLACEHOLDER VALUES (Bengaluru): replace with your survey area.
DEFAULT_LATITUDE = 12.9716
DEFAULT_LONGITUDE = 77.5946

# Direction the drone faces, in degrees (0 = north). Simulated for now.
DEFAULT_YAW_DEG = 0.0

# ---------------------------------------------------------------------------
# 5. MAP SETTINGS (used by map_generator.py)
# ---------------------------------------------------------------------------
# HTML file the GIS module will write the waste map to.
MAP_OUTPUT_FILE = OUTPUT_DIR / "waste_map.html"

# Starting zoom level of the map (higher number = closer in).
MAP_ZOOM_START = 16


# ---------------------------------------------------------------------------
# HELPER FUNCTION
# ---------------------------------------------------------------------------
def ensure_directories():
    """Create the data/output/models folders if they don't exist yet.

    main.py will call this once at startup.
    parents=True  -> also create missing parent folders (e.g. data/)
    exist_ok=True -> no error if the folder is already there
    """
    for folder in (INPUT_DIR, OUTPUT_DIR, MODELS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


# This block runs ONLY when you type `python config.py` directly,
# not when another file imports config. We use it for a quick self-test.
if __name__ == "__main__":
    print("BASE_DIR           :", BASE_DIR)
    print("INPUT_DIR          :", INPUT_DIR)
    print("OUTPUT_DIR         :", OUTPUT_DIR)
    print("MODEL_PATH         :", MODEL_PATH)
    print("Model file exists? :", MODEL_PATH.exists())
    print("CONFIDENCE         :", CONFIDENCE_THRESHOLD)
    print("TELEMETRY_LOG_FILE :", TELEMETRY_LOG_FILE)
    print("MAP_OUTPUT_FILE    :", MAP_OUTPUT_FILE)
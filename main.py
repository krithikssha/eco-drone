"""
main.py - Entry point of the Eco-Drone application.

Run it from the project root with:
    python main.py

It connects the modules together. Right now it connects config.py and
telemetry.py. The detector (detector.py) and map (map_generator.py)
will be plugged in later, once those files exist.
"""

from config import (
    BASE_DIR,
    INPUT_DIR,
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    MODEL_PATH,
    TELEMETRY_LOG_FILE,
    ensure_directories,
)
from telemetry import create_telemetry_record, save_telemetry


def find_input_files():
    """Return a sorted list of supported image/video files in INPUT_DIR."""
    if not INPUT_DIR.exists():
        return []

    # Two tuples joined with + make one tuple of all allowed extensions.
    supported = IMAGE_EXTENSIONS + VIDEO_EXTENSIONS

    # .iterdir() lists everything in the folder.
    # .is_file() skips sub-folders.
    # .suffix is the extension (".JPG"); .lower() makes the check case-insensitive.
    return sorted(
        path
        for path in INPUT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in supported
    )


def detector_is_ready():
    """True only if detector.py AND the trained model both exist.

    We only check that the files are there; we do not import or run them.
    """
    return (BASE_DIR / "detector.py").exists() and MODEL_PATH.exists()


def main():
    print("=== Eco-Drone: waste detection and monitoring ===")

    # Step 1: make sure all project folders exist.
    ensure_directories()

    # Step 2: find the drone images/videos to process.
    files = find_input_files()
    if not files:
        print(f"No supported files found in: {INPUT_DIR}")
        print(f"Supported types: {IMAGE_EXTENSIONS + VIDEO_EXTENSIONS}")
        return  # nothing to do, so stop here

    print(f"Found {len(files)} file(s) to process.")

    # Step 3: report whether the detector side is ready.
    if detector_is_ready():
        print("detector.py and best.pt found (not connected to main.py yet).")
    else:
        print("detector.py or models/best.pt not found yet - skipping detection.")

    # Step 4: save one telemetry record for each file.
    for file_path in files:
        kind = "image" if file_path.suffix.lower() in IMAGE_EXTENSIONS else "video"

        record = create_telemetry_record(image_name=file_path.name)
        save_telemetry(record)
        print(f"  [{kind}] {file_path.name} -> telemetry saved")

        # FUTURE: once detector.py exists and Nithish confirms the function
        # name, the detection call for this file goes here.

    # Step 5: summary.
    print(f"Done. Telemetry log: {TELEMETRY_LOG_FILE}")


# Run main() only when this file is executed directly (python main.py),
# not when it is imported by another file.
if __name__ == "__main__":
    main()
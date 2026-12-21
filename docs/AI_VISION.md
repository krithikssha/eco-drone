# AI vision module: interface contract

## Main application -> detector
```python
import threading
from detector import WasteDetector, DetectorConfig, DetectorError

stop = threading.Event()                      # call stop.set() to end a run
try:
    detector = WasteDetector(DetectorConfig())
    detector.run("videos/street.mp4",         # MP4 path, rtsp:// or udp:// URL
                 mode="simulation",           # "simulation" or "live"
                 location_provider=get_gps,   # returns (lat, lon) or None
                 on_detection=save_to_map,    # receives one dict per detection
                 stop_event=stop)
except DetectorError as error:
    print(error)
```
`get_gps` and `save_to_map` are written by the other modules.

## Detector -> mapping module
```json
{"timestamp": "ISO 8601 with time zone", "latitude": 0.0, "longitude": 0.0,
 "confidence": 0.0, "coverage_percent": 0.0, "snapshot_path": "..."}
```
- `confidence` is 0 to 1. `coverage_percent` is 0 to 100, for one box.
- `latitude` / `longitude` are `null` when no GPS is available (never 0,0 as a placeholder).
- `snapshot_path` is relative to the project folder when inside it. Records from one frame share a snapshot.
- `timestamp` is the processing time, not when a recorded video was filmed.
- The record does not say whether GPS is simulated. The mapping module must take `mode` from the main application and label simulated points. Snapshot names also start with `sim_` or `live_`.
- The same area is reported again after the cooldown (default 5 s), or if the camera moves so much that the boxes stop overlapping. This is not permanent de-duplication.
- Callbacks run inside the video loop, so they should return quickly.
- With `show=True`, call `run()` from the main thread (needed on macOS).

## Labelling rule
One class, `0 = waste_accumulation`. Draw one box around a whole pile or dumping area, not around each bottle or wrapper. Leave scattered single litter unlabelled. Clean or look-alike scenes (rubble-free streets, leaves, parked vehicles, market stalls) get an empty `.txt` file.

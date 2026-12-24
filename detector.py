"""AI vision module: detect large waste accumulation areas in video with YOLO11.

Public interface (used by the main application):
    DetectorConfig, WasteDetector.run(), DetectorError
See docs/AI_VISION.md for the contract.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Union

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
CLASS_NAME = "waste_accumulation"
STREAM_PREFIXES = ("rtsp://", "rtsps://", "udp://")
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi"}
MODES = ("simulation", "live")
RED = (0, 0, 255)  # OpenCV uses blue, green, red

log = logging.getLogger("detector")

Location = Optional[tuple[float, float]]
LocationProvider = Callable[[], Location]
DetectionHandler = Callable[[dict], None]


class DetectorError(Exception):
    """Any expected failure (bad model, bad video, bad settings)."""


@dataclass
class DetectorConfig:
    model_path: Path = Path("models/best.pt")
    output_dir: Path = Path("output/detected_hotspots")
    confidence: float = 0.35
    iou_threshold: float = 0.45
    min_coverage_percent: float = 10.0
    imgsz: int = 640
    cooldown_seconds: float = 5.0   # minimum gap before re-reporting the same area
    match_iou: float = 0.3          # overlap needed to treat two boxes as the same area
    device: Optional[str] = None    # None = automatic, "cpu", "0" (NVIDIA), "mps" (Apple)
    show: bool = False              # preview window; call run() from the main thread
    save_video: Optional[Path] = None
    max_reconnects: int = 5         # live streams only

    def __post_init__(self) -> None:
        # Relative model/output paths are relative to the project folder.
        self.model_path = self._resolve(self.model_path)
        self.output_dir = self._resolve(self.output_dir)
        if not 0.0 < self.confidence <= 1.0:
            raise DetectorError("confidence must be between 0 and 1")
        if not 0.0 <= self.min_coverage_percent <= 100.0:
            raise DetectorError("min_coverage_percent must be between 0 and 100")

    @staticmethod
    def _resolve(path: Union[str, Path]) -> Path:
        path = Path(path).expanduser()
        return path if path.is_absolute() else PROJECT_ROOT / path


def coverage_percent(box, width: int, height: int) -> float:
    x1, y1, x2, y2 = box
    w = max(0.0, min(x2, width) - max(x1, 0.0))
    h = max(0.0, min(y2, height) - max(y1, 0.0))
    return 100.0 * w * h / (width * height)


def iou(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def draw_text(frame, text: str, x: int, y: int, color=(255, 255, 255)) -> None:
    scale = max(0.45, frame.shape[1] / 1600)
    thick = max(1, int(round(scale * 2)))
    for c, t in (((0, 0, 0), thick + 3), (color, thick)):
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, c, t, cv2.LINE_AA)


class _StreamReader:
    """Reads a live stream in the background and keeps only the newest frame,
    so slow AI processing does not build up delay."""

    def __init__(self, url: str, max_reconnects: int) -> None:
        self.url, self.max_reconnects = url, max_reconnects
        self._frame, self._count, self._last = None, 0, 0
        self._done = False
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _open(self):
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
                  cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000]
        return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params)

    def _loop(self) -> None:
        failures, cap = 0, None
        try:
            while not self._stop.is_set() and failures <= self.max_reconnects:
                if cap is None:
                    cap = self._open()
                ok, frame = cap.read()
                if ok:
                    failures = 0
                    with self._cond:
                        self._frame, self._count = frame, self._count + 1
                        self._cond.notify_all()
                else:
                    failures += 1
                    log.warning("Stream read failed (%d/%d)", failures, self.max_reconnects)
                    cap.release()
                    cap = None
                    self._stop.wait(2.0)
        finally:
            if cap is not None:
                cap.release()
            with self._cond:
                self._done = True
                self._cond.notify_all()

    def read(self, stop_event: threading.Event):
        with self._cond:
            while self._count == self._last and not self._done:
                if stop_event.is_set():
                    return None
                self._cond.wait(0.2)
            if self._count == self._last:
                return None
            self._last = self._count
            return self._frame

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=15)


class WasteDetector:
    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        self.config = config or DetectorConfig()
        path = self.config.model_path
        if not path.is_file():
            raise DetectorError(f"Model file not found: {path}\n"
                                "Train the model, then copy best.pt into the models folder.")
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(path))
            names = self.model.names
        except ImportError as exc:
            raise DetectorError("Run: pip install -r requirements-ai.txt") from exc
        except Exception as exc:
            raise DetectorError(f"Could not load model {path}: {exc}") from exc
        ids = [i for i, n in names.items() if n == CLASS_NAME]
        if not ids:
            raise DetectorError(f"Model has no '{CLASS_NAME}' class. Classes: {list(names.values())[:5]}")
        self.class_id = ids[0]

    # ---------- public ----------
    def run(self, source: Union[str, Path], mode: str = "simulation",
            location_provider: Optional[LocationProvider] = None,
            on_detection: Optional[DetectionHandler] = None,
            stop_event: Optional[threading.Event] = None) -> list[dict]:
        """Process a video file or RTSP/UDP stream. Returns all detection records."""
        if mode not in MODES:
            raise DetectorError(f"mode must be one of {MODES}")
        stop_event = stop_event or threading.Event()
        source = str(source)
        live_source = source.lower().startswith(STREAM_PREFIXES)
        cap = reader = writer = None
        detections: list[dict] = []
        tracks: list[dict] = []
        frames = 0
        try:
            if live_source:
                reader, fps = _StreamReader(source, self.config.max_reconnects), 20.0
            else:
                cap, fps = self._open_file(Path(source).expanduser())
            while not stop_event.is_set():
                if reader:
                    frame = reader.read(stop_event)
                else:
                    ok, frame = cap.read()
                    frame = frame if ok else None
                if frame is None:
                    break
                # Video time for files, clock time for streams (used by the cooldown).
                now = time.monotonic() if live_source else frames / fps
                frames += 1
                records = self._process(frame, now, tracks, mode, location_provider)
                for record in records:
                    detections.append(record)
                    if on_detection:
                        try:
                            on_detection(dict(record))
                        except Exception:
                            log.exception("on_detection handler failed; continuing")
                if self.config.save_video:
                    if writer is None:
                        writer = self._open_writer(frame, fps)
                    writer.write(frame)
                if self.config.show:
                    cv2.imshow("Waste detection (press q to quit)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if frames == 0 and not stop_event.is_set():
                raise DetectorError(f"No frames could be read from: {source}")
        finally:
            if cap:
                cap.release()
            if reader:
                reader.close()
            if writer:
                writer.release()
            if self.config.show:
                cv2.destroyAllWindows()
        log.info("Processed %d frames, %d detection records", frames, len(detections))
        return detections

    # ---------- internal ----------
    @staticmethod
    def _open_file(path: Path):
        if not path.is_file():
            raise DetectorError(f"Video file not found: {path}")
        if path.suffix.lower() not in VIDEO_SUFFIXES:
            raise DetectorError(f"Unsupported video type '{path.suffix}'. Use an MP4 file.")
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise DetectorError(f"Cannot open video (corrupt or unsupported): {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        return cap, fps if math.isfinite(fps) and 0 < fps <= 240 else 30.0

    def _open_writer(self, frame, fps: float):
        path = Path(self.config.save_video)
        path.parent.mkdir(parents=True, exist_ok=True)
        size = (frame.shape[1], frame.shape[0])
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise DetectorError(f"Cannot write output video: {path}")
        return writer

    @staticmethod
    def _location(provider: Optional[LocationProvider]) -> Location:
        if provider is None:
            return None
        try:
            value = provider()
            if value is None:
                return None
            lat, lon = float(value[0]), float(value[1])
        except Exception:
            log.exception("Location provider failed")
            return None
        # NaN fails these comparisons too.
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            log.warning("Ignoring invalid GPS value: %s, %s", lat, lon)
            return None
        return lat, lon

    def _find_boxes(self, frame) -> list[tuple[tuple, float, float]]:
        cfg = self.config
        extra = {"device": cfg.device} if cfg.device else {}
        result = self.model.predict(frame, conf=cfg.confidence, iou=cfg.iou_threshold,
                                    imgsz=cfg.imgsz, classes=[self.class_id],
                                    verbose=False, **extra)[0]
        height, width = frame.shape[:2]
        found = []
        for xyxy, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
            cover = coverage_percent(xyxy, width, height)
            if cover >= cfg.min_coverage_percent:
                found.append((tuple(xyxy), float(conf), cover))
        return found

    def _is_due(self, box, now: float, tracks: list[dict], claimed: set) -> bool:
        """True if this area is new, or was last reported long enough ago."""
        best = max((t for t in tracks if id(t) not in claimed),
                   key=lambda t: iou(box, t["box"]), default=None)
        if best is None or iou(box, best["box"]) < self.config.match_iou:
            best = {"box": box, "seen": now, "reported": None}
            tracks.append(best)
        best.update(box=box, seen=now)
        claimed.add(id(best))
        if best["reported"] is None or now - best["reported"] >= self.config.cooldown_seconds:
            best["reported"] = now
            return True
        return False

    def _process(self, frame, now, tracks, mode, provider) -> list[dict]:
        found = self._find_boxes(frame)
        location = self._location(provider)
        stamp = datetime.now().astimezone()
        line = max(2, frame.shape[1] // 400)
        for (x1, y1, x2, y2), conf, cover in found:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), RED, line)
            draw_text(frame, f"waste {conf:.0%} | {cover:.1f}% of frame",
                      int(x1) + 4, max(int(y1) - 8, 20), RED)

        step = max(24, frame.shape[1] // 40)
        draw_text(frame, stamp.strftime("%Y-%m-%d %H:%M:%S"), 10, step)
        label = "SIMULATED GPS" if mode == "simulation" else "GPS"
        where = f"{location[0]:.6f}, {location[1]:.6f}" if location else "unavailable"
        draw_text(frame, f"{label}: {where}", 10, step * 2)

        tracks[:] = [t for t in tracks if now - t["seen"] <= self.config.cooldown_seconds]
        claimed: set = set()
        due = [item for item in found if self._is_due(item[0], now, tracks, claimed)]
        if not due:
            return []
        snapshot = self._save_snapshot(frame, stamp, mode)
        return [{
            "timestamp": stamp.isoformat(timespec="seconds"),
            "latitude": location[0] if location else None,
            "longitude": location[1] if location else None,
            "confidence": round(conf, 4),
            "coverage_percent": round(cover, 2),
            "snapshot_path": snapshot,
            "pixel_x": (x1 + x2) / 2,   # centre of the box
            "pixel_y": (y1 + y2) / 2,
            "frame_w": frame.shape[1],
            "frame_h": frame.shape[0],
        } for (x1, y1, x2, y2), conf, cover in due]

    def _save_snapshot(self, frame, stamp: datetime, mode: str) -> str:
        prefix = "sim" if mode == "simulation" else "live"
        path = self.config.output_dir / f"{prefix}_{stamp:%Y%m%d_%H%M%S_%f}.jpg"
        ok, data = cv2.imencode(".jpg", frame)
        if not ok:
            raise DetectorError("Could not encode snapshot")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data.tobytes())  # also works with non-English folder names
        except OSError as exc:
            raise DetectorError(f"Could not save snapshot {path}: {exc}") from exc
        if path.is_relative_to(PROJECT_ROOT):
            return path.relative_to(PROJECT_ROOT).as_posix()
        return path.as_posix()


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Detect waste accumulation in a video or stream")
    p.add_argument("--source", required=True, help="MP4 file, rtsp:// or udp:// URL")
    p.add_argument("--model", type=Path, default=Path("models/best.pt"))
    p.add_argument("--mode", choices=MODES, default="simulation")
    p.add_argument("--lat", type=float, help="simulated latitude (testing only)")
    p.add_argument("--lon", type=float, help="simulated longitude (testing only)")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--min-coverage", type=float, default=10.0)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--cooldown", type=float, default=5.0)
    p.add_argument("--device", help="cpu, 0 or mps")
    p.add_argument("--output-dir", type=Path, default=Path("output/detected_hotspots"))
    p.add_argument("--save-video", type=Path)
    p.add_argument("--show", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if (args.lat is None) != (args.lon is None):
        p.error("give both --lat and --lon, or neither")
    if args.lat is not None and args.mode != "simulation":
        p.error("--lat/--lon are simulated values; live GPS must come from the main application")
    location = None if args.lat is None else (lambda: (args.lat, args.lon))

    try:
        detector = WasteDetector(DetectorConfig(
            model_path=args.model, output_dir=args.output_dir, confidence=args.conf,
            min_coverage_percent=args.min_coverage, imgsz=args.imgsz,
            cooldown_seconds=args.cooldown, device=args.device, show=args.show,
            save_video=args.save_video))
        detector.run(args.source, mode=args.mode, location_provider=location,
                     on_detection=lambda d: print(json.dumps(d), flush=True))
    except DetectorError as exc:
        log.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        log.info("Stopped by user")
    return 0


if __name__ == "__main__":
    sys.exit(main())
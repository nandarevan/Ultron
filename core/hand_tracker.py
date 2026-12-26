"""100% Local Real-Time Webcam & MediaPipe 21-Landmark Two-Hand Gesture Tracker."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core.config_loader import resolve_project_path

logger = logging.getLogger("ultron.hand_tracker")

# Standard MediaPipe 21-point hand skeleton connections
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (0, 17),                                 # Palm base
]


@dataclass
class TrackedHand:
    handedness: str  # "Left" or "Right"
    landmarks: list[tuple[float, float, float]]  # 21 normalized (x, y, z) in [0..1]
    index_tip: tuple[float, float]
    thumb_tip: tuple[float, float]
    pinch_point: tuple[float, float]
    palm_center: tuple[float, float]
    pinch_distance: float
    is_pinching: bool
    is_open_palm: bool
    is_pointing: bool


@dataclass
class HandFrame:
    rgb_frame: np.ndarray | None  # (H, W, 3) uint8 RGB mirrored webcam frame
    hands: list[TrackedHand] = field(default_factory=list)
    fps: float = 0.0
    camera_ok: bool = False
    status_message: str = ""


class HandTracker:
    """Runs local OpenCV webcam capture + MediaPipe HandLandmarker in a background thread."""

    def __init__(
        self,
        config: dict[str, Any],
        on_frame: Callable[[HandFrame], None] | None = None,
    ) -> None:
        self._config = config
        holo_cfg = config.get("holodesk", {})
        self.camera_index: int = int(holo_cfg.get("camera_index", 0))
        self.cam_width: int = int(holo_cfg.get("camera_width", 960))
        self.cam_height: int = int(holo_cfg.get("camera_height", 540))
        self.pinch_threshold: float = float(holo_cfg.get("pinch_threshold", 0.058))
        self.model_path: Path = resolve_project_path("models/mediapipe/hand_landmarker.task")
        self._on_frame = on_frame

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._smooth_pts: dict[str, tuple[float, float]] = {}
        self._prev_pinch: dict[str, bool] = {}

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._running = True
        self._smooth_pts.clear()
        self._prev_pinch.clear()
        self._thread = threading.Thread(target=self._loop, name="UltronHandTracker", daemon=True)
        self._thread.start()
        logger.info("Holo-Desk HandTracker started (camera=%d).", self.camera_index)

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        logger.info("Holo-Desk HandTracker stopped.")

    def _emit(self, hf: HandFrame) -> None:
        if self._on_frame:
            try:
                self._on_frame(hf)
            except Exception:
                pass

    def _create_landmarker(self) -> Any | None:
        if not self.model_path.is_file():
            logger.warning("MediaPipe hand model not found at %s", self.model_path)
            return None
        try:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            return HandLandmarker.create_from_options(options)
        except Exception as exc:
            logger.error("Failed to initialize MediaPipe HandLandmarker: %s", exc)
            return None

    def _open_camera(self) -> Any | None:
        import cv2

        # Try DirectShow first on Windows for fast capture open
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cam_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cam_height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self) -> None:
        try:
            import cv2
            import mediapipe as mp
        except Exception as exc:
            self._emit(HandFrame(None, [], 0.0, False, f"OpenCV/MediaPipe unavailable: {exc}"))
            self._running = False
            return

        cap = self._open_camera()
        if cap is None:
            self._emit(
                HandFrame(
                    None,
                    [],
                    0.0,
                    False,
                    "Webcam offline/unavailable — Mouse Holo-Desk mode active (drag to trace/rotate, scroll to zoom).",
                )
            )
            self._running = False
            return

        landmarker = self._create_landmarker()
        t_prev = time.monotonic()
        fps_smooth = 30.0
        start_ms = int(time.monotonic() * 1000)
        last_ts_ms = -1

        try:
            while not self._stop_event.is_set():
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    time.sleep(0.02)
                    continue

                # Mirror horizontally for natural AR desk feel (right hand moves right on screen)
                bgr = cv2.flip(bgr, 1)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = np.ascontiguousarray(rgb)

                tracked: list[TrackedHand] = []
                if landmarker is not None:
                    ts_ms = max(last_ts_ms + 1, int(time.monotonic() * 1000) - start_ms)
                    last_ts_ms = ts_ms
                    # Downscale input to 320x180 for fast XNNPACK hand inference (landmarks stay normalized [0..1])
                    if rgb.shape[1] > 320:
                        mp_rgb = np.ascontiguousarray(cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_LINEAR))
                    else:
                        mp_rgb = rgb
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=mp_rgb)
                    res = landmarker.detect_for_video(mp_img, ts_ms)
                    tracked = self._parse_hands(res)

                now = time.monotonic()
                dt = max(1e-3, now - t_prev)
                t_prev = now
                fps_smooth = 0.85 * fps_smooth + 0.15 * (1.0 / dt)

                status = "AR HAND TRACKING ONLINE" if landmarker is not None else "WEBCAM LIVE (Hand model missing)"
                self._emit(HandFrame(rgb_frame=rgb, hands=tracked, fps=fps_smooth, camera_ok=True, status_message=status))
                # Yield GIL briefly so Qt 3D rendering stays silky smooth without thread starvation
                time.sleep(0.005)
        except Exception as exc:
            logger.error("HandTracker loop error: %s", exc)
            self._emit(HandFrame(None, [], 0.0, False, f"Camera stream interrupted: {exc}"))
        finally:
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
            try:
                cap.release()
            except Exception:
                pass
            self._running = False

    def _parse_hands(self, result: Any) -> list[TrackedHand]:
        out: list[TrackedHand] = []
        hand_lms_list = getattr(result, "hand_landmarks", None) or []
        handedness_list = getattr(result, "handedness", None) or []

        for idx, lms in enumerate(hand_lms_list):
            if len(lms) < 21:
                continue
            # Frame is horizontally mirrored (cv2.flip(bgr, 1)) so MediaPipe's label is inverted
            # relative to the user's real physical hands: MP "Left" == user's real Right hand!
            mp_label = "Left"
            if idx < len(handedness_list) and handedness_list[idx]:
                mp_label = str(getattr(handedness_list[idx][0], "category_name", "Left"))
            label = "Right" if mp_label.lower() == "left" else "Left"

            pts = [(float(p.x), float(p.y), float(p.z)) for p in lms]
            thumb_tip = (pts[4][0], pts[4][1])
            index_tip = (pts[8][0], pts[8][1])
            raw_pinch = ((thumb_tip[0] + index_tip[0]) * 0.5, (thumb_tip[1] + index_tip[1]) * 0.5)

            # Smooth pinch cursor to eliminate micro-jitter while air-tracing
            prev = self._smooth_pts.get(label, raw_pinch)
            sx = prev[0] + 0.45 * (raw_pinch[0] - prev[0])
            sy = prev[1] + 0.45 * (raw_pinch[1] - prev[1])
            self._smooth_pts[label] = (sx, sy)

            # Normalize pinch distance relative to hand size (wrist 0 to middle MCP 9) for depth invariance
            hand_scale = max(0.08, math.hypot(pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]))
            raw_dist = math.hypot(thumb_tip[0] - index_tip[0], thumb_tip[1] - index_tip[1])
            norm_dist = raw_dist / hand_scale

            # Hysteresis so pinching stays rock-steady while sculpting
            was_pinching = self._prev_pinch.get(label, False)
            pinch_thresh = 0.44 if was_pinching else 0.34
            is_pinching = norm_dist < pinch_thresh
            self._prev_pinch[label] = is_pinching

            # Finger extension checks (y decreases upward in image coords)
            idx_ext = pts[8][1] < pts[6][1] - 0.02
            mid_ext = pts[12][1] < pts[10][1] - 0.02
            ring_ext = pts[16][1] < pts[14][1] - 0.02
            pinky_ext = pts[20][1] < pts[18][1] - 0.02

            is_open_palm = (not is_pinching) and idx_ext and mid_ext and ring_ext and pinky_ext
            is_pointing = (not is_pinching) and idx_ext and (not mid_ext) and (not ring_ext)

            palm_x = (pts[0][0] + pts[5][0] + pts[9][0] + pts[13][0] + pts[17][0]) / 5.0
            palm_y = (pts[0][1] + pts[5][1] + pts[9][1] + pts[13][1] + pts[17][1]) / 5.0

            out.append(
                TrackedHand(
                    handedness=label,
                    landmarks=pts,
                    index_tip=index_tip,
                    thumb_tip=thumb_tip,
                    pinch_point=(sx, sy),
                    palm_center=(palm_x, palm_y),
                    pinch_distance=raw_dist,
                    is_pinching=is_pinching,
                    is_open_palm=is_open_palm,
                    is_pointing=is_pointing,
                )
            )
        # If both hands are detected with duplicate labels, disambiguate reliably by mirrored screen X:
        # user's real Left hand is on screen-left (smaller X), real Right hand is on screen-right (larger X).
        if len(out) == 2 and out[0].handedness == out[1].handedness:
            if out[0].palm_center[0] <= out[1].palm_center[0]:
                out[0].handedness = "Left"
                out[1].handedness = "Right"
            else:
                out[0].handedness = "Right"
                out[1].handedness = "Left"
        return out

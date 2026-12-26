"""Fullscreen Electric Blue AR 3D Holo-Desk:
Stage 1: Touchless Blueprint Selector Gallery
Stage 2: Hand Grab-and-Snap Modular 3D Assembly + Ultron Co-Pilot Assist
Stage 3: Magnetic Fusion & Virtual 3D Laser Printing
Stage 4: Shaded 3D Holographic Showcase (Rotate / Zoom / Switch Anytime)
"""

from __future__ import annotations

import math
import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget

from core.hand_tracker import HAND_CONNECTIONS, HandFrame, HandTracker, TrackedHand
from core.holo_blueprints import (
    FLIGHT_OPTIONS,
    POSE_OPTIONS,
    POSEABLE_KEYS,
    HoloBlueprint,
    HoloPart,
    create_free_block_part,
    export_parts_to_3d_files,
    get_preset_blueprint,
)

HEAD_ASSET_PATH = Path(__file__).resolve().parent / "assets" / "ultron_head.jpg"
LIGHT_KEY = np.array([0.42, 0.72, 0.56], dtype=np.float32)
LIGHT_KEY = LIGHT_KEY / float(np.linalg.norm(LIGHT_KEY))
LIGHT_RIM = np.array([-0.60, 0.35, -0.70], dtype=np.float32)
LIGHT_RIM = LIGHT_RIM / float(np.linalg.norm(LIGHT_RIM))
VIEW_DIR = np.array([0.0, 0.0, 1.0], dtype=np.float32)
HALF_VEC = LIGHT_KEY + VIEW_DIR
HALF_VEC = HALF_VEC / float(np.linalg.norm(HALF_VEC))

_READY_PHRASES = {
    "house": "Ready to design your Modern House, Boss.",
    "ultron_suit": "Ready to build the Ultron Armor, Boss.",
    "batman_suit": "Ready to build the Batman Armor, Boss.",
    "reactor": "Ready to assemble the Arc Reactor, Boss.",
    "drone": "Ready to engineer the Cyber Jet, Boss.",
    "car": "Ready to build your Cyber Supercar, Boss.",
}

_FRIENDLY_NAMES = {
    "house": "Modern House",
    "ultron_suit": "Ultron Armor",
    "batman_suit": "Batman Armor",
    "reactor": "Arc Reactor",
    "drone": "Cyber Jet",
    "car": "Cyber Supercar",
}

_HOLODESK_WELCOME_LINE = "Welcome, Boss. Wanna try something new?"


@dataclass
class _Spark:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    color: QColor


@dataclass
class _Shockwave:
    x: float
    y: float
    radius: float
    max_radius: float
    life: float
    color: QColor


@dataclass
class _HoloPad:
    key: str
    label: str
    subtitle: str = ""
    rect: QRectF = field(default_factory=QRectF)
    accent: str = "blue"  # "blue", "cyan", "emerald", "gold"
    preview_bp: HoloBlueprint | None = None


@dataclass
class _PartState:
    part: HoloPart
    attached: bool = False
    tray_rect: QRectF = field(default_factory=QRectF)
    # Animated Ultron Assist flying state
    flying: bool = False
    fly_t: float = 0.0
    fly_start: tuple[float, float] = (0.0, 0.0)
    # Pre-centered reusable HoloPart variants for tray pod & grabbed/flying display (zero per-frame alloc)
    mini_part: HoloPart | None = field(default=None, init=False, repr=False)
    centered_part: HoloPart | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        centered_verts = (self.part.vertices - self.part.center).astype(np.float32)
        span = max(0.35, float(np.max(np.abs(centered_verts))) * 2.0) if len(centered_verts) else 1.0
        self.mini_part = HoloPart(
            part_id=self.part.part_id,
            name=self.part.name,
            vertices=centered_verts * (1.3 / span),
            faces=self.part.faces,
            edges=self.part.edges,
            accent=self.part.accent,
            face_materials=self.part.face_materials,
        )
        self.centered_part = HoloPart(
            part_id=self.part.part_id,
            name=self.part.name,
            vertices=centered_verts,
            faces=self.part.faces,
            edges=self.part.edges,
            accent=self.part.accent,
            face_materials=self.part.face_materials,
        )


_MATERIAL_PALETTE: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], float, float, int, bool]] = {
    # mat_name: (dark_rgb, lit_rgb, spec_strength, spec_power, base_alpha, is_emissive)
    "titanium": ((68, 82, 102), (206, 224, 244), 1.15, 16.0, 244, False),
    "chrome": ((118, 134, 154), (244, 250, 255), 1.45, 22.0, 250, False),
    "gunmetal": ((28, 36, 48), (104, 122, 148), 0.90, 14.0, 246, False),
    "carbon": ((14, 18, 25), (56, 66, 82), 0.45, 10.0, 248, False),
    "stealth": ((24, 30, 40), (88, 102, 124), 0.65, 12.0, 246, False),
    "bat_kevlar": ((28, 36, 52), (102, 118, 146), 0.80, 14.0, 248, False),
    "bat_obsidian": ((12, 16, 24), (58, 68, 90), 0.92, 16.0, 250, False),
    "bat_cape": ((14, 18, 32), (62, 76, 116), 0.65, 12.0, 242, False),
    "bat_gold": ((144, 102, 14), (255, 220, 74), 1.45, 22.0, 250, False),
    "pearl": ((148, 158, 174), (244, 248, 254), 0.55, 12.0, 246, False),
    "warm_wood": ((96, 56, 28), (218, 148, 86), 0.30, 8.0, 246, False),
    "pool_water": ((12, 138, 178), (64, 238, 255), 1.25, 18.0, 224, False),
    "solar": ((12, 34, 96), (48, 118, 236), 1.05, 18.0, 244, False),
    "emerald": ((20, 92, 52), (76, 212, 124), 0.28, 8.0, 242, False),
    "copper": ((118, 56, 24), (244, 154, 86), 1.25, 18.0, 248, False),
    "gold_metal": ((136, 96, 20), (255, 216, 98), 1.35, 20.0, 248, False),
    "hyper_crimson": ((112, 10, 24), (244, 42, 68), 1.35, 20.0, 248, False),
    "tire": ((14, 16, 20), (46, 50, 58), 0.22, 6.0, 250, False),
    "glass": ((48, 152, 212), (168, 236, 255), 1.35, 20.0, 150, False),
    "glass_warm": ((186, 128, 42), (255, 226, 146), 0.95, 14.0, 232, True),
    "glass_dark": ((16, 30, 48), (78, 124, 166), 1.30, 20.0, 206, False),
    "glass_gold": ((132, 86, 16), (255, 206, 78), 1.40, 22.0, 222, False),
    "emissive_crimson": ((218, 20, 36), (255, 96, 78), 0.85, 12.0, 252, True),
    "emissive_cyan": ((22, 196, 244), (146, 252, 255), 0.90, 12.0, 252, True),
    "emissive_amber": ((228, 124, 18), (255, 218, 108), 0.85, 12.0, 252, True),
    "emissive_white": ((200, 234, 255), (255, 255, 255), 1.00, 14.0, 254, True),
    "emissive_emerald": ((22, 198, 118), (118, 255, 192), 0.85, 12.0, 252, True),
    "blue": ((16, 86, 178), (82, 206, 255), 0.95, 14.0, 220, False),
    "cyan": ((12, 134, 196), (104, 240, 255), 1.00, 14.0, 220, False),
    "ice": ((68, 168, 218), (206, 246, 255), 1.10, 16.0, 224, False),
    "gold": ((126, 98, 30), (255, 222, 116), 1.20, 16.0, 236, False),
}


def _shade_material(
    material: str,
    shade: float,
    spec_dot: float,
    fresnel: float,
    pulse: float = 0.5,
    held_highlight: bool = False,
) -> tuple[QColor, QColor, float]:
    """Fast pure-Python multi-material shader (zero np.clip overhead) with metallic specular & living emissive pulse."""
    dark_rgb, lit_rgb, spec_str, spec_pow, base_alpha, is_emissive = _MATERIAL_PALETTE.get(
        material, _MATERIAL_PALETTE["titanium"]
    )
    s = 0.14 if shade < 0.14 else (1.0 if shade > 1.0 else shade)
    fr = 0.0 if fresnel < 0.0 else (1.0 if fresnel > 1.0 else fresnel)
    sp = (spec_dot ** spec_pow) * spec_str if spec_dot > 0.0 else 0.0

    if is_emissive:
        p = 0.0 if pulse < 0.0 else (1.4 if pulse > 1.4 else pulse)
        energy = 0.62 + 0.38 * p
        t = 0.45 + 0.55 * energy
        if t > 1.0:
            t = 1.0
        r = dark_rgb[0] + (lit_rgb[0] - dark_rgb[0]) * t + sp * 45.0
        g = dark_rgb[1] + (lit_rgb[1] - dark_rgb[1]) * t + sp * 45.0
        b = dark_rgb[2] + (lit_rgb[2] - dark_rgb[2]) * t + sp * 45.0
        fill = QColor(255 if r > 255 else int(r), 255 if g > 255 else int(g), 255 if b > 255 else int(b), base_alpha)
        er = lit_rgb[0] + 35
        eg = lit_rgb[1] + 35
        eb = lit_rgb[2] + 35
        edge = QColor(255 if er > 255 else er, 255 if eg > 255 else eg, 255 if eb > 255 else eb, 240)
        return fill, edge, 1.25

    r = dark_rgb[0] + (lit_rgb[0] - dark_rgb[0]) * s
    g = dark_rgb[1] + (lit_rgb[1] - dark_rgb[1]) * s
    b = dark_rgb[2] + (lit_rgb[2] - dark_rgb[2]) * s

    if material == "pool_water":
        shimmer = 18.0 * math.sin(pulse * 3.2)
        g += shimmer * 0.7
        b += shimmer

    boost = sp * 110.0 + fr * 26.0
    ri = int(r + boost * 0.90)
    gi = int(g + boost * 0.96)
    bi = int(b + boost * 1.04)
    ri = 0 if ri < 0 else (255 if ri > 255 else ri)
    gi = 0 if gi < 0 else (255 if gi > 255 else gi)
    bi = 0 if bi < 0 else (255 if bi > 255 else bi)
    alpha = int(base_alpha + fr * 18.0 + sp * 20.0)
    if alpha > 255:
        alpha = 255
    fill = QColor(ri, gi, bi, alpha)

    if held_highlight:
        return fill, QColor(72, 255, 206, 225), 1.45

    er = int(ri * 0.72 + 48)
    eg = int(gi * 0.76 + 56)
    eb = int(bi * 0.82 + 68)
    edge = QColor(
        255 if er > 255 else er,
        255 if eg > 255 else eg,
        255 if eb > 255 else eb,
        125 if base_alpha > 200 else 170,
    )
    return fill, edge, 0.80


def _make_glow_sprite(color: QColor, size: int = 64) -> QPixmap:
    """Pre-render a soft radial bloom sprite once at startup (20x faster than per-frame QRadialGradient)."""
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    half = size * 0.5
    grad = QRadialGradient(QPointF(half, half), half)
    c0 = QColor(color.red(), color.green(), color.blue(), 125)
    c1 = QColor(color.red(), color.green(), color.blue(), 42)
    c2 = QColor(color.red(), color.green(), color.blue(), 0)
    grad.setColorAt(0.0, c0)
    grad.setColorAt(0.45, c1)
    grad.setColorAt(1.0, c2)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(grad))
    p.drawEllipse(QPointF(half, half), half, half)
    p.end()
    return QPixmap.fromImage(img)


class HoloDeskWidget(QWidget):
    """4-Stage Electric Blue AR Holo-Desk with Shaded 3D Mesh Rendering & Ultron Co-Pilot."""

    exit_requested = Signal()
    voice_toggle_requested = Signal()
    speak_requested = Signal(str)
    speak_queued = Signal(str)
    status_event = Signal(str)

    def __init__(self, config: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self.setMouseTracking(True)

        self._tracker = HandTracker(config, on_frame=self._on_hand_frame_from_thread)
        self._latest_frame: HandFrame | None = None
        self._last_frame_id: int = 0
        self._cam_qimage: QImage | None = None
        self._cam_status = "AR HAND OPTICS READY"

        # Pre-rendered GPU/pixmap caches for smooth 30+ FPS rendering on 1080p
        self._bg_cache_size: tuple[int, int] = (0, 0)
        self._bg_fallback_pix: QPixmap | None = None
        self._vig_overlay_pix: QPixmap | None = None
        self._layout_sig: tuple[Any, ...] | None = None
        self._grab_lost_ts: float = 0.0
        self._bloom_sprites: dict[str, QPixmap] = {
            "emissive_crimson": _make_glow_sprite(QColor(255, 48, 62)),
            "emissive_cyan": _make_glow_sprite(QColor(46, 232, 255)),
            "emissive_amber": _make_glow_sprite(QColor(255, 178, 48)),
            "emissive_white": _make_glow_sprite(QColor(220, 245, 255)),
            "emissive_emerald": _make_glow_sprite(QColor(48, 255, 168)),
        }
        self._aura_sprites: dict[str, QPixmap] = {
            "ultron_suit": _make_glow_sprite(QColor(255, 42, 66), size=160),
            "batman_suit": _make_glow_sprite(QColor(248, 198, 42), size=160),
            "house": _make_glow_sprite(QColor(56, 224, 255), size=160),
            "reactor": _make_glow_sprite(QColor(42, 232, 255), size=160),
            "drone": _make_glow_sprite(QColor(255, 168, 48), size=160),
            "car": _make_glow_sprite(QColor(244, 48, 76), size=160),
        }

        # Stage: "select" | "assemble" | "fuse_print" | "showcase"
        self._stage: str = "select"
        self._phase: float = 0.0
        self._last_tick_ts: float = 0.0
        self._voice_mode: str = "idle"
        self._ultron_audio_level: float = 0.0
        self._ultron_message: str = "Welcome, Boss. Wanna try something new?"
        self._ultron_head_pix = self._load_ultron_avatar()

        # Prebuilt gallery blueprints for live 3D rotating previews on Stage 1 cards
        self._gallery_keys = ["house", "ultron_suit", "batman_suit", "reactor", "drone", "car"]
        self._gallery_bps: dict[str, HoloBlueprint] = {k: get_preset_blueprint(k) for k in self._gallery_keys}
        self._gallery_cards: list[_HoloPad] = [
            _HoloPad("house", "MODERN HOUSE", "5 Blocks • Luxury Villa", accent="cyan", preview_bp=self._gallery_bps["house"]),
            _HoloPad("ultron_suit", "ULTRON ARMOR", "6 Blocks • 5 Poses & Flight", accent="blue", preview_bp=self._gallery_bps["ultron_suit"]),
            _HoloPad("batman_suit", "BATMAN ARMOR", "6 Blocks • 5 Poses & Flight", accent="gold", preview_bp=self._gallery_bps["batman_suit"]),
            _HoloPad("reactor", "ARC REACTOR", "4 Blocks • Plasma Core", accent="cyan", preview_bp=self._gallery_bps["reactor"]),
            _HoloPad("drone", "CYBER JET", "5 Blocks • Stealth Fighter", accent="blue", preview_bp=self._gallery_bps["drone"]),
            _HoloPad("car", "SUPERCAR 3D", "5 Blocks • Cyber Hypercar", accent="cyan", preview_bp=self._gallery_bps["car"]),
        ]

        # Active project & modular parts state
        self._blueprint: HoloBlueprint = self._gallery_bps["house"]
        self._part_states: list[_PartState] = []
        self._free_block_counter = 0

        # Active grabbed component (by hand pinch or mouse drag)
        self._grabbed_part: _PartState | None = None
        self._grab_screen_pos: tuple[float, float] = (0.0, 0.0)

        # 3D Transform state (Right Hand rotates & pans smoothly)
        self._yaw = 0.42
        self._pitch = 0.20
        self._scale = 1.15
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._auto_spin = True

        # Stage 3 Fusion & Virtual 3D Printing state
        self._print_progress = 0.0
        self._fusion_beams: list[tuple[QPointF, QPointF, float]] = []

        # Holographic Save Animation & Saved-Location Receipt Card state
        self._save_anim_active: bool = False
        self._save_anim_progress: float = 0.0  # 0.0 -> 1.0 during encoding sweep
        self._save_receipt_until: float = 0.0  # monotonic timestamp to keep receipt visible
        self._return_to_menu_after_save: bool = False
        self._return_menu_at: float = 0.0
        self._saved_folder_path: Path | None = None
        self._saved_filenames: list[str] = []
        self._open_folder_rect: QRectF = QRectF()

        # Dedicated Two-Hand tracking state (Right = Move/Rotate, Left = Grab/Place)
        self._prev_right_palm: tuple[float, float] | None = None
        self._prev_right_pinch: tuple[float, float] | None = None
        self._prev_two_hand_dist: float | None = None
        self._hover_key: str | None = None
        self._hover_start_ts: float = 0.0
        self._hover_dwell_sec: float = 0.70
        self._last_trigger_ts: float = 0.0

        # Mouse fallback state
        self._mouse_dragging = False
        self._mouse_rotating = False
        self._last_mouse_pos: QPointF | None = None

        # Visual FX
        self._sparks: list[_Spark] = []
        self._shockwaves: list[_Shockwave] = []

        # Dynamic action pads & Armor Pose/Flight selector pads (never auto-selected!)
        self._action_pads: list[_HoloPad] = []
        self._pose_pads: list[_HoloPad] = []
        self._flight_pads: list[_HoloPad] = []
        self._selected_pose: str | None = None
        self._selected_flight: str | None = None
        self._flight_lock_rect: QRectF = QRectF()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    @staticmethod
    def _load_ultron_avatar() -> QPixmap | None:
        if not HEAD_ASSET_PATH.is_file():
            return None
        img = QImage(str(HEAD_ASSET_PATH))
        return QPixmap.fromImage(img) if not img.isNull() else None

    # ---- PUBLIC LIFECYCLE & VOICE HOOKS ----

    def activate(self, blueprint: HoloBlueprint | None = None, speak_welcome: bool = True) -> None:
        """Open Holo-Desk. Speaks 'Welcome, Boss' on gallery open, or 'Ready to ...' if opening a project directly."""
        if blueprint is not None:
            self.load_project(blueprint, speak=speak_welcome)
        else:
            self.enter_selector_stage(speak=speak_welcome, is_welcome=True)
        self._timer.start(33)
        self._tracker.start()
        self.update()

    def deactivate(self) -> None:
        self._timer.stop()
        self._tracker.stop()
        self._latest_frame = None
        self._cam_qimage = None
        self._grabbed_part = None
        self._prev_right_palm = None
        self._prev_right_pinch = None
        self._prev_two_hand_dist = None

    def enter_selector_stage(self, speak: bool = True, is_welcome: bool = False) -> None:
        self._stage = "select"
        self._grabbed_part = None
        self._hover_key = None
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._ultron_message = "Welcome, Boss. Wanna try something new?"
        if speak:
            self.speak_requested.emit(_HOLODESK_WELCOME_LINE)
        self.status_event.emit("Holo-Desk: Blueprint Selector active.")
        self.update()

    def load_project(self, blueprint: HoloBlueprint, speak: bool = True) -> None:
        """Load a modular 3D project into Stage 2 (Grab & Assemble) and speak 'Ready to ...'."""
        self._blueprint = blueprint
        self._part_states = [_PartState(part=p, attached=False) for p in blueprint.parts]
        self._free_block_counter = 0
        self._grabbed_part = None
        self._stage = "assemble"
        self._yaw = 0.42
        self._pitch = 0.20
        self._scale = 1.15
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._auto_spin = True
        self._print_progress = 0.0
        self._hover_key = None
        self._selected_pose = None
        self._selected_flight = None
        self._pose_pads = []
        self._flight_pads = []

        ready_line = _READY_PHRASES.get(blueprint.key, f"Ready to design {blueprint.title}, Boss.")
        self._ultron_message = f"{ready_line}\nLeft: grab parts. Right: rotate 3D."
        if speak:
            self.speak_requested.emit(ready_line)
        self.status_event.emit(f"Holo-Desk loaded: {blueprint.title} ({len(self._part_states)} modular parts)")
        self.update()

    def ultron_assist_next_part(self, assemble_all: bool = False) -> None:
        """Ultron Co-Pilot flies the next component (or all remaining parts) into place via tractor beam."""
        if self._stage == "select":
            self.load_project(self._gallery_bps["house"])
            return
        if self._stage != "assemble":
            return

        remaining = [ps for ps in self._part_states if not ps.attached and not ps.flying]
        if not remaining:
            self.start_fuse_and_print()
            return

        targets = remaining if assemble_all else [remaining[0]]
        for idx, nxt in enumerate(targets):
            cx = nxt.tray_rect.center().x() if not nxt.tray_rect.isEmpty() else self.width() * 0.14
            cy = nxt.tray_rect.center().y() if not nxt.tray_rect.isEmpty() else self.height() * 0.45
            nxt.flying = True
            nxt.fly_t = max(0.0, -idx * 0.18)  # staggered cascade if assembling all
            nxt.fly_start = (cx, cy)

        if assemble_all:
            self._ultron_message = f"Assembling all {len(targets)} parts, Boss."
            self.speak_requested.emit("Assembling all remaining components now, Boss.")
        else:
            self._ultron_message = f"Aligning {targets[0].part.name}..."
            self.speak_requested.emit(f"Aligning {targets[0].part.name}, Boss.")

    def is_saving_or_transitioning(self) -> bool:
        """True while holographic save animation or post-save return-to-menu transition is active."""
        return self._save_anim_active or self._return_to_menu_after_save or self._stage == "fuse_print"

    def save_current_3d(self, return_to_menu: bool = True) -> tuple[bool, str]:
        """Export current 3D build asynchronously (.OBJ/.STL/.PNG) so animation & voice never lag or clip."""
        if self._stage == "select":
            msg = "Open a 3D project first, Boss."
            self._ultron_message = msg
            self.speak_requested.emit("Please open a 3D project first before saving, Boss.")
            return False, msg

        attached_parts = [ps.part for ps in self._part_states if ps.attached]
        parts_to_save = list(attached_parts if attached_parts else [ps.part for ps in self._part_states])
        title = self._blueprint.title
        friendly = _FRIENDLY_NAMES.get(self._blueprint.key, title.title())
        snapshot_img = self.grab().toImage()

        # Trigger animation & speech immediately without blocking UI/audio threads on disk PNG compression
        self._save_anim_active = True
        self._save_anim_progress = 0.0
        self._save_receipt_until = 0.0
        self._return_to_menu_after_save = return_to_menu
        self._return_menu_at = 0.0
        self._ultron_message = f"{friendly} is finished! Saving to your computer..."
        self.speak_requested.emit(f"{friendly} is finished. Saving to your computer, Boss.")

        def _bg_export() -> None:
            try:
                obj_path, stl_path = export_parts_to_3d_files(title, parts_to_save)
                png_path = obj_path.with_suffix(".png")
                snapshot_img.save(str(png_path))
                self._saved_folder_path = obj_path.parent
                self._saved_filenames = [obj_path.name, stl_path.name, png_path.name]
                self.status_event.emit(
                    f"Saved 3D files in {obj_path.parent}: {obj_path.name}, {stl_path.name}, {png_path.name}"
                )
            except Exception as exc:
                self._ultron_message = f"Save error: {exc}"
                self.status_event.emit(f"Failed to save 3D files: {exc}")

        threading.Thread(target=_bg_export, name="Ultron3DExport", daemon=True).start()
        self.update()
        return True, f"Saving {title} in background..."

    def _open_exports_folder(self) -> None:
        if self._saved_folder_path and self._saved_folder_path.exists():
            try:
                os.startfile(str(self._saved_folder_path))  # type: ignore[attr-defined]
            except Exception:
                pass

    def add_free_block(self) -> None:
        """Spawn an additional grabbable 3D block into the assembly tray."""
        if self._stage not in ("assemble", "showcase"):
            return
        if self._stage == "showcase":
            self._stage = "assemble"
        self._free_block_counter += 1
        shapes = ("box", "cylinder", "pyramid")
        shape = shapes[(self._free_block_counter - 1) % len(shapes)]
        offset_x = ((self._free_block_counter % 3) - 1) * 0.42
        offset_y = 0.55 + (self._free_block_counter // 3) * 0.25
        part = create_free_block_part(self._free_block_counter, shape=shape, pos=(offset_x, offset_y, 0.0))
        self._part_states.append(_PartState(part=part, attached=False))
        self._ultron_message = f"Added {shape} block. Pinch to place."
        self.speak_requested.emit(f"Added extra {shape} block, Boss.")

    def start_fuse_and_print(self) -> None:
        """Snap remaining parts, fuse all seams, and run layer-by-layer holographic 3D printing."""
        if self._stage == "select":
            self.load_project(self._gallery_bps["house"], speak=False)
        for ps in self._part_states:
            ps.attached = True
            ps.flying = False
        self._grabbed_part = None
        self._stage = "fuse_print"
        self._print_progress = 0.0
        self._auto_spin = True
        self._ultron_message = f"Fusing & printing {self._blueprint.title}..."
        self.status_event.emit(f"Holo-Desk fusing & 3D printing: {self._blueprint.title}")
        self.update()

    def set_voice_mode(self, mode: str) -> None:
        self._voice_mode = mode
        self.update()

    def set_audio_level(self, level: float) -> None:
        self._ultron_audio_level = max(0.0, min(1.0, float(level)))

    def set_copilot_message(self, message: str) -> None:
        if message:
            self._ultron_message = message[:220]
            self.update()

    # ---- THREAD-SAFE HAND FRAME INGESTION ----

    def _on_hand_frame_from_thread(self, frame: HandFrame) -> None:
        self._latest_frame = frame

    # ---- FRAME TICK & ANIMATIONS ----

    def _tick(self) -> None:
        now_ts = time.monotonic()
        if self._last_tick_ts <= 0.0:
            dt = 0.033
        else:
            dt = min(0.08, max(0.008, now_ts - self._last_tick_ts))
        self._last_tick_ts = now_ts
        dt_scale = dt / 0.033

        self._phase = (self._phase + 0.036 * dt_scale) % (2.0 * math.pi * 1000.0)
        w, h = float(self.width()), float(self.height())
        if w > 100 and h > 100:
            self._layout_ui_regions(w, h)

        frame = self._latest_frame
        if frame is not None:
            self._cam_status = frame.status_message
            fid = id(frame)
            if fid != self._last_frame_id and frame.rgb_frame is not None:
                self._last_frame_id = fid
                fh, fw, ch = frame.rgb_frame.shape
                # Zero full-screen software scaling: wrap frame once per new webcam frame only
                self._cam_qimage = QImage(frame.rgb_frame.data, fw, fh, ch * fw, QImage.Format.Format_RGB888).copy()
            self._process_hand_gestures(frame.hands, w, h)
        else:
            self._prev_right_palm = None
            self._prev_right_pinch = None
            self._prev_two_hand_dist = None

        # Time-consistent smooth turntable spin when idle or showcasing
        if self._stage in ("showcase", "fuse_print") or (self._auto_spin and not self._grabbed_part and not self._mouse_rotating):
            self._yaw += (0.014 if self._stage == "fuse_print" else 0.009) * dt_scale

        # Animate Ultron Co-Pilot flying parts (supports staggered negative fly_t)
        cx, cy = w * 0.5 + self._pan_x, h * 0.52 + self._pan_y
        for ps in self._part_states:
            if ps.flying:
                ps.fly_t = min(1.0, ps.fly_t + 0.055 * dt_scale)
                if ps.fly_t >= 1.0:
                    ps.flying = False
                    self._snap_part_into_place(ps, cx, cy)

        # Advance Stage 3 Fusion & Virtual 3D Printing -> showcase (NEVER auto-save; user says 'save to my computer'!)
        if self._stage == "fuse_print":
            self._print_progress = min(1.0, self._print_progress + 0.018 * dt_scale)
            if self._print_progress >= 1.0:
                self._stage = "showcase"
                self._spawn_shockwave(cx, cy, max_radius=min(w, h) * 0.36, color=QColor("#3CFFB8"))
                self._spawn_sparks(cx, cy, count=22, color=QColor("#7AEFFF"))
                friendly = _FRIENDLY_NAMES.get(self._blueprint.key, self._blueprint.title)
                self._ultron_message = f"{friendly} complete! Say 'Save to my computer' to save."
                self.speak_requested.emit(f"{friendly} is ready, Boss. Say save to my computer whenever you want to save it.")

        # Advance Holographic 3D Save Encoding Animation -> Receipt Banner -> Return to Main Holo-Desk Menu
        if self._save_anim_active:
            self._save_anim_progress = min(1.0, self._save_anim_progress + 0.028)
            if random.random() < 0.75:
                sx = cx + random.uniform(-110.0, 110.0)
                sy = cy + random.uniform(-90.0, 90.0)
                self._sparks.append(_Spark(sx, sy, random.uniform(-0.6, 0.6), random.uniform(-4.5, -2.0), 1.0, QColor("#3CFFB8")))
            if self._save_anim_progress >= 1.0:
                self._save_anim_active = False
                now_ts = time.monotonic()
                self._save_receipt_until = now_ts + 7.5
                if self._return_to_menu_after_save:
                    self._return_menu_at = now_ts + 2.8
                self._spawn_shockwave(cx, cy, max_radius=min(w, h) * 0.34, color=QColor("#3CFFB8"))
                self._spawn_sparks(cx, cy, count=22, color=QColor("#3CFFB8"))
                if self._saved_folder_path:
                    self._ultron_message = f"SAVED! Folder: {self._saved_folder_path}"

        # Auto-transition back to Holo-Desk Main Menu & greet "Welcome, Boss. Wanna try something new?"
        if self._return_to_menu_after_save and self._return_menu_at > 0.0 and time.monotonic() >= self._return_menu_at:
            self._return_to_menu_after_save = False
            self._return_menu_at = 0.0
            self.enter_selector_stage(speak=False, is_welcome=True)
            self.speak_queued.emit(_HOLODESK_WELCOME_LINE)

        # Update sparks & shockwaves
        self._sparks = [
            _Spark(s.x + s.vx, s.y + s.vy, s.vx * 0.96, s.vy + 0.12, s.life - 0.05, s.color)
            for s in self._sparks
            if s.life > 0.05
        ][-140:]
        self._shockwaves = [
            _Shockwave(sw.x, sw.y, sw.radius + (sw.max_radius - sw.radius) * 0.18, sw.max_radius, sw.life - 0.045, sw.color)
            for sw in self._shockwaves
            if sw.life > 0.045
        ]

        self.update()

    def is_poseable_armor(self) -> bool:
        return self._blueprint.key in POSEABLE_KEYS

    def enter_pose_studio(self, speak: bool = True) -> None:
        """Assemble armor parts and open the 5-Pose selector (NEVER auto-selecting a pose!)."""
        if not self.is_poseable_armor():
            return
        for ps in self._part_states:
            ps.attached = True
            ps.flying = False
        self._grabbed_part = None
        self._stage = "showcase"
        self._selected_pose = None
        self._selected_flight = None
        self._auto_spin = True
        friendly = _FRIENDLY_NAMES.get(self._blueprint.key, self._blueprint.title)
        self._ultron_message = f"{friendly} ready! Pick 1 of 5 poses on left.\nThen choose flight motion."
        if speak:
            self.speak_requested.emit(f"{friendly} assembled, Boss. Choose one of the five poses.")
        self.status_event.emit(f"Holo-Desk Pose Studio active for {self._blueprint.title} (awaiting user pose selection).")
        self.update()

    def select_pose(self, pose_key: str, speak: bool = True) -> bool:
        """Apply one of the 5 user-chosen armor poses and unlock the Flight Motion selector."""
        if not self.is_poseable_armor():
            return False
        valid_poses = {k: lbl for k, lbl, _ in POSE_OPTIONS}
        norm = (pose_key or "").strip().lower()
        if norm not in valid_poses:
            return False

        was_first = self._selected_pose is None
        self._selected_pose = norm
        self._stage = "showcase"
        self._grabbed_part = None
        rebuilt = get_preset_blueprint(
            self._blueprint.key,
            pose=norm,
            flight_mode=self._selected_flight or "none",
        )
        self._blueprint = rebuilt
        self._part_states = [_PartState(part=p, attached=True) for p in rebuilt.parts]
        self._auto_spin = True
        cx, cy = self.width() * 0.5 + self._pan_x, self.height() * 0.53 + self._pan_y
        self._spawn_shockwave(cx, cy, max_radius=170.0, color=QColor("#5CEBFF"))
        self._spawn_sparks(cx, cy, count=20, color=QColor("#3CFFB8"))

        pose_name = valid_poses[norm].split(". ", 1)[-1].title()
        if was_first and self._selected_flight is None:
            self._ultron_message = f"Pose: {pose_name}.\nFlight motions unlocked on right!"
            if speak:
                self.speak_requested.emit(f"{pose_name} pose locked, Boss. Now choose a flight motion.")
        else:
            self._ultron_message = f"Pose updated: {pose_name}."
            if speak:
                self.speak_requested.emit(f"Switched to {pose_name} pose, Boss.")
        self.status_event.emit(f"Armor pose selected: {norm}")
        self.update()
        return True

    def select_flight_motion(self, flight_key: str, speak: bool = True) -> bool:
        """Apply a live 3D flight motion ONLY AFTER the user has selected 1 of the 5 poses."""
        if not self.is_poseable_armor():
            return False
        if self._selected_pose is None:
            self._ultron_message = "Pick 1 of 5 poses first, Boss!\nFlight unlocks right after."
            if speak:
                self.speak_requested.emit("Please choose one of the five poses first, Boss.")
            self.update()
            return False

        valid_flights = {k: lbl for k, lbl, _ in FLIGHT_OPTIONS}
        norm = (flight_key or "").strip().lower()
        if norm not in valid_flights:
            return False

        self._selected_flight = norm
        self._stage = "showcase"
        rebuilt = get_preset_blueprint(
            self._blueprint.key,
            pose=self._selected_pose,
            flight_mode=norm,
        )
        self._blueprint = rebuilt
        self._part_states = [_PartState(part=p, attached=True) for p in rebuilt.parts]
        cx, cy = self.width() * 0.5 + self._pan_x, self.height() * 0.53 + self._pan_y
        glow_col = QColor("#FF4D5E") if self._blueprint.key == "ultron_suit" else QColor("#38E8FF")
        self._spawn_shockwave(cx, cy, max_radius=190.0, color=glow_col)
        self._spawn_sparks(cx, cy, count=24, color=glow_col)

        flight_name = valid_flights[norm].split(". ", 1)[-1].title()
        if norm == "none":
            self._ultron_message = "Grounded stance active.\nSay 'Save to my computer' to save."
            if speak:
                self.speak_requested.emit("Grounded stance locked, Boss.")
        else:
            self._ultron_message = f"Flight: {flight_name} active!\nSay 'Save to my computer' to save."
            if speak:
                self.speak_requested.emit(f"{flight_name} flight motion engaged, Boss.")
        self.status_event.emit(f"Armor flight motion selected: {norm}")
        self.update()
        return True

    def _snap_part_into_place(self, ps: _PartState, fx: float, fy: float) -> None:
        ps.attached = True
        self._spawn_shockwave(fx, fy, max_radius=120.0, color=QColor("#3CFFB8"))
        self._spawn_sparks(fx, fy, count=16, color=QColor("#5CEBFF"))

        remaining = [p for p in self._part_states if not p.attached]
        if not remaining:
            if self.is_poseable_armor():
                # For Ultron & Batman armors: open the 5-Pose selector (NEVER auto-select!) before flight/saving
                self.enter_pose_studio(speak=True)
            else:
                # For non-armor builds: auto-fuse, weld, save to computer, and return to main Holo-Desk menu
                self.start_fuse_and_print()
        else:
            nxt = remaining[0].part.name
            self._ultron_message = f"{ps.part.name} locked. Next: {nxt} ({len(remaining)} left)."

    # ---- DEDICATED TWO-HAND ENGINE: RIGHT HAND = MOVE/ROTATE 3D, LEFT HAND = GRAB & PLACE OBJECTS ----

    def _is_pad_already_selected(self, key: str) -> bool:
        if key.startswith("pose:") and self._selected_pose == key.split(":", 1)[1]:
            return True
        if key.startswith("flight:") and self._selected_flight == key.split(":", 1)[1]:
            return True
        return False

    def _process_hand_gestures(self, hands: list[TrackedHand], w: float, h: float) -> None:
        now = time.monotonic()
        if not hands or w < 100 or h < 100:
            if self._grabbed_part is not None:
                if self._grab_lost_ts <= 0.0:
                    self._grab_lost_ts = now
                elif (now - self._grab_lost_ts) >= 0.24:
                    self._grab_lost_ts = 0.0
                    self._release_grabbed_part(w, h)
            self._hover_key = None
            self._prev_right_palm = None
            self._prev_right_pinch = None
            self._prev_two_hand_dist = None
            return

        right_hand = next((hd for hd in hands if hd.handedness == "Right"), None)
        left_hand = next((hd for hd in hands if hd.handedness == "Left"), None)
        center_x = w * 0.5 + self._pan_x
        center_y = h * 0.52 + self._pan_y

        # Stage 1 (Blueprint Gallery): either hand can effortlessly point-dwell (0.7s) or pinch any card/pad
        if self._stage == "select":
            pointer = right_hand or left_hand
            if pointer is None:
                return
            cur_nx, cur_ny = pointer.pinch_point if pointer.is_pinching else pointer.index_tip
            px, py = cur_nx * w, cur_ny * h
            pads = list(self._gallery_cards) + list(self._action_pads)
            hit_pad = next((p for p in pads if p.rect.contains(px, py)), None)
            if hit_pad is not None:
                if pointer.is_pinching and (now - self._last_trigger_ts) > 0.75:
                    self._last_trigger_ts = now
                    self._hover_key = None
                    self._trigger_pad(hit_pad.key)
                    return
                if self._hover_key != hit_pad.key:
                    self._hover_key = hit_pad.key
                    self._hover_start_ts = now
                elif (now - self._hover_start_ts) >= self._hover_dwell_sec and (now - self._last_trigger_ts) > 0.9:
                    self._last_trigger_ts = now
                    self._hover_key = None
                    self._trigger_pad(hit_pad.key)
            else:
                self._hover_key = None
            return

        # ---- STAGE 2 / 3 / 4: SIMULTANEOUS TWO-HAND DEDICATED ROLES ----

        # A. Optional Two-Hand Open-Palm Zoom (only when Left Hand is NOT holding a block and both palms are open)
        if right_hand and left_hand and right_hand.is_open_palm and left_hand.is_open_palm and self._grabbed_part is None:
            p0, p1 = left_hand.palm_center, right_hand.palm_center
            dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if self._prev_two_hand_dist is not None and self._prev_two_hand_dist > 0.05:
                self._scale = float(np.clip(self._scale + (dist - self._prev_two_hand_dist) * 2.2, 0.55, 2.2))
            self._prev_two_hand_dist = dist
            self._auto_spin = False
        else:
            self._prev_two_hand_dist = None

        # B. RIGHT HAND: Dedicated 3D Move & Rotate Controller (plus top action & pose/flight pads)
        hover_handled = False
        interactive_pads = list(self._action_pads) + list(self._pose_pads) + list(self._flight_pads)
        if right_hand is not None:
            r_nx, r_ny = right_hand.pinch_point if right_hand.is_pinching else right_hand.index_tip
            rx, ry = r_nx * w, r_ny * h

            hit_pad = next((p for p in interactive_pads if p.rect.contains(rx, ry)), None)
            if hit_pad is not None:
                hover_handled = True
                self._prev_right_palm = None
                self._prev_right_pinch = None
                if self._is_pad_already_selected(hit_pad.key):
                    self._hover_key = None
                elif right_hand.is_pinching and (now - self._last_trigger_ts) > 0.75:
                    self._last_trigger_ts = now
                    self._hover_key = None
                    self._trigger_pad(hit_pad.key)
                elif self._hover_key != hit_pad.key:
                    self._hover_key = hit_pad.key
                    self._hover_start_ts = now
                elif (now - self._hover_start_ts) >= self._hover_dwell_sec and (now - self._last_trigger_ts) > 0.9:
                    self._last_trigger_ts = now
                    self._hover_key = None
                    self._trigger_pad(hit_pad.key)
            elif right_hand.is_pinching:
                # Right-hand PINCH + MOVE -> translate / move the 3D hologram smoothly across the workspace
                self._auto_spin = False
                self._prev_right_palm = None
                cur_p = right_hand.pinch_point
                if self._prev_right_pinch is not None:
                    self._pan_x = float(np.clip(self._pan_x + (cur_p[0] - self._prev_right_pinch[0]) * w * 0.9, -w * 0.25, w * 0.25))
                    self._pan_y = float(np.clip(self._pan_y + (cur_p[1] - self._prev_right_pinch[1]) * h * 0.9, -h * 0.20, h * 0.20))
                self._prev_right_pinch = cur_p
            elif self._prev_two_hand_dist is None:
                # Right-hand FREE/PALM MOVE -> smoothly rotate 3D hologram (yaw & pitch)
                self._auto_spin = False
                self._prev_right_pinch = None
                palm = right_hand.palm_center
                if self._prev_right_palm is not None:
                    self._yaw += (palm[0] - self._prev_right_palm[0]) * 4.8
                    self._pitch = float(np.clip(self._pitch + (palm[1] - self._prev_right_palm[1]) * 3.3, -1.05, 1.05))
                self._prev_right_palm = palm
        else:
            self._prev_right_palm = None
            self._prev_right_pinch = None

        # C. LEFT HAND: Dedicated 3D Object Grab & Place Controller (works simultaneously with Right Hand!)
        if left_hand is not None:
            l_nx, l_ny = left_hand.pinch_point if left_hand.is_pinching else left_hand.index_tip
            lx, ly = l_nx * w, l_ny * h

            # 1. Currently carrying a 3D block in Left Hand -> drag to center hologram & SNAP-LOCK!
            if self._grabbed_part is not None:
                self._grab_screen_pos = (lx, ly)
                if math.hypot(lx - center_x, ly - center_y) < min(w, h) * 0.17:
                    part_to_snap = self._grabbed_part
                    self._grabbed_part = None
                    self._grab_lost_ts = 0.0
                    self._snap_part_into_place(part_to_snap, center_x, center_y)
                elif left_hand.is_pinching:
                    self._grab_lost_ts = 0.0
                else:
                    # 220ms grace period so brief 1-4 frame webcam pinch jitter NEVER drops or flickers the block!
                    if self._grab_lost_ts <= 0.0:
                        self._grab_lost_ts = now
                    elif (now - self._grab_lost_ts) >= 0.22:
                        self._grab_lost_ts = 0.0
                        self._release_grabbed_part(w, h)
                return

            # 2. Check Pose/Flight pads with Left Hand too
            if not hover_handled:
                hit_lpad = next((p for p in interactive_pads if p.rect.contains(lx, ly)), None)
                if hit_lpad is not None:
                    hover_handled = True
                    if self._is_pad_already_selected(hit_lpad.key):
                        self._hover_key = None
                    elif left_hand.is_pinching and (now - self._last_trigger_ts) > 0.75:
                        self._last_trigger_ts = now
                        self._hover_key = None
                        self._trigger_pad(hit_lpad.key)
                    elif self._hover_key != hit_lpad.key:
                        self._hover_key = hit_lpad.key
                        self._hover_start_ts = now
                    elif (now - self._hover_start_ts) >= self._hover_dwell_sec and (now - self._last_trigger_ts) > 0.9:
                        self._last_trigger_ts = now
                        self._hover_key = None
                        self._trigger_pad(hit_lpad.key)
                    return

            # 3. Stage 2 (ASSEMBLE): Grab any unattached 3D component block from the Left bay!
            if self._stage == "assemble":
                hit_part = next(
                    (ps for ps in self._part_states if not ps.attached and not ps.flying and ps.tray_rect.contains(lx, ly)),
                    None,
                )
                if hit_part is not None:
                    hover_handled = True
                    if left_hand.is_pinching:
                        self._grabbed_part = hit_part
                        self._grab_lost_ts = 0.0
                        self._grab_screen_pos = (lx, ly)
                        self._hover_key = None
                        self._ultron_message = f"Holding {hit_part.part.name}. Drag to center."
                        return
                    hkey = f"part:{hit_part.part.part_id}"
                    if self._hover_key != hkey:
                        self._hover_key = hkey
                        self._hover_start_ts = now
                    elif (now - self._hover_start_ts) >= 0.85 and (now - self._last_trigger_ts) > 0.8:
                        self._last_trigger_ts = now
                        self._hover_key = None
                        hit_part.flying = True
                        hit_part.fly_t = 0.0
                        hit_part.fly_start = (hit_part.tray_rect.center().x(), hit_part.tray_rect.center().y())
                        self._ultron_message = f"Placing {hit_part.part.name}..."
        elif self._grabbed_part is not None:
            if self._grab_lost_ts <= 0.0:
                self._grab_lost_ts = now
            elif (now - self._grab_lost_ts) >= 0.24:
                self._grab_lost_ts = 0.0
                self._release_grabbed_part(w, h)

        if not hover_handled:
            self._hover_key = None

    def _release_grabbed_part(self, w: float, h: float) -> None:
        if self._grabbed_part is None:
            return
        cx, cy = w * 0.5 + self._pan_x, h * 0.52 + self._pan_y
        gx, gy = self._grab_screen_pos
        if math.hypot(gx - cx, gy - cy) < min(w, h) * 0.25:
            self._snap_part_into_place(self._grabbed_part, cx, cy)
        self._grabbed_part = None

    # ---- MOUSE FALLBACK (CLICK CARDS, DRAG-SNAP BLOCKS, RIGHT-DRAG ROTATE, SCROLL ZOOM) ----

    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        x, y = pos.x(), pos.y()
        self._last_mouse_pos = pos

        if event.button() == Qt.MouseButton.LeftButton:
            if not self._open_folder_rect.isEmpty() and self._open_folder_rect.contains(x, y):
                self._open_exports_folder()
                return

            pads = (
                list(self._gallery_cards) + list(self._action_pads)
                if self._stage == "select"
                else list(self._action_pads) + list(self._pose_pads) + list(self._flight_pads)
            )
            for pad in pads:
                if pad.rect.contains(x, y):
                    self._trigger_pad(pad.key)
                    return

            if self._stage == "assemble":
                for ps in self._part_states:
                    if not ps.attached and not ps.flying and ps.tray_rect.contains(x, y):
                        self._grabbed_part = ps
                        self._grab_screen_pos = (x, y)
                        self._mouse_dragging = True
                        self._ultron_message = f"Holding {ps.part.name}. Drag to center."
                        return

            if self._stage in ("assemble", "showcase"):
                self._mouse_rotating = True
                self._auto_spin = False
        elif event.button() == Qt.MouseButton.RightButton:
            self._mouse_rotating = True
            self._auto_spin = False

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._mouse_dragging and self._grabbed_part is not None:
            self._grab_screen_pos = (pos.x(), pos.y())
            cx, cy = self.width() * 0.5, self.height() * 0.50
            if math.hypot(pos.x() - cx, pos.y() - cy) < min(self.width(), self.height()) * 0.14:
                self._snap_part_into_place(self._grabbed_part, cx, cy)
                self._grabbed_part = None
                self._mouse_dragging = False
        elif self._mouse_rotating and self._last_mouse_pos is not None:
            dx = (pos.x() - self._last_mouse_pos.x()) / max(1.0, float(self.width()))
            dy = (pos.y() - self._last_mouse_pos.y()) / max(1.0, float(self.height()))
            self._yaw += dx * 5.0
            self._pitch = float(np.clip(self._pitch + dy * 3.8, -1.05, 1.05))
        self._last_mouse_pos = pos

    def mouseReleaseEvent(self, _event) -> None:  # noqa: N802
        if self._mouse_dragging and self._grabbed_part is not None:
            self._release_grabbed_part(float(self.width()), float(self.height()))
        self._mouse_dragging = False
        self._mouse_rotating = False

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        self._scale = float(np.clip(self._scale + (0.09 if delta > 0 else -0.09), 0.55, 2.2))

    # ---- PAD ACTIONS & LAYOUT ----

    def _trigger_pad(self, key: str) -> None:
        if key in self._gallery_bps:
            self.load_project(self._gallery_bps[key], speak=True)
        elif key.startswith("pose:"):
            self.select_pose(key.split(":", 1)[1], speak=True)
        elif key.startswith("flight:"):
            self.select_flight_motion(key.split(":", 1)[1], speak=True)
        elif key == "pose_studio":
            self.enter_pose_studio(speak=True)
        elif key == "voice_custom":
            self._ultron_message = "Listening... Say any 3D object to design."
            self.voice_toggle_requested.emit()
        elif key == "projects":
            self.enter_selector_stage(speak=True)
        elif key == "assist":
            self.ultron_assist_next_part()
        elif key == "add_block":
            self.add_free_block()
        elif key == "fuse":
            self.start_fuse_and_print()
        elif key == "save":
            self.save_current_3d()
        elif key == "rebuild":
            self.load_project(get_preset_blueprint(self._blueprint.key), speak=False)
        elif key == "voice":
            self.voice_toggle_requested.emit()
        elif key == "exit":
            self.exit_requested.emit()

    def _layout_ui_regions(self, w: float, h: float) -> None:
        # Clean voice-first HUD: NO top action buttons or menus (only interactive 3D cards/pods/pose/flight components)
        unattached = [ps for ps in self._part_states if not ps.attached and not ps.flying]
        sig = (int(w), int(h), self._stage, self._blueprint.key, self._selected_pose, self._selected_flight, len(unattached))
        if sig == self._layout_sig:
            return
        self._layout_sig = sig
        self._action_pads = []

        if self._stage == "select":
            # Stage 1: Clean symmetrical 3x2 Blueprint Cards (Modern House -> Supercar 3D)
            card_w = min(280.0, (w - 140.0) / 3.4)
            card_h = min(214.0, (h - 210.0) / 2.35)
            gap_x, gap_y = 26.0, 24.0
            grid_w = 3 * card_w + 2 * gap_x
            grid_h = 2 * card_h + gap_y
            sx = (w - grid_w) * 0.5
            sy = max(122.0, (h - grid_h) * 0.52)

            for idx, card in enumerate(self._gallery_cards):
                row, col = divmod(idx, 3)
                card.rect = QRectF(sx + col * (card_w + gap_x), sy + row * (card_h + gap_y), card_w, card_h)

            self._pose_pads = []
            self._flight_pads = []
            self._flight_lock_rect = QRectF()
        else:
            pod_w, pod_h = 186.0, 108.0
            start_x = 22.0
            start_y = max(92.0, h * 0.13)
            max_rows = max(1, int((h - start_y - 24.0) // 118))
            for idx, ps in enumerate(unattached):
                col = idx // max_rows
                row = idx % max_rows
                px = start_x + col * (pod_w + 12.0)
                py = start_y + row * 118.0
                ps.tray_rect = QRectF(px, py, pod_w, pod_h)

            # Pose & Flight Component Bays (ONLY in showcase stage for Ultron & Batman armors!)
            if self._stage == "showcase" and self.is_poseable_armor():
                panel_w = 216.0
                card_h = min(70.0, max(54.0, (h - 210.0) / 5.4))
                card_gap = 10.0
                bay_y = max(156.0, h * 0.21)
                self._pose_pads = [
                    _HoloPad(
                        f"pose:{pk}",
                        plbl,
                        psub,
                        QRectF(22.0, bay_y + idx * (card_h + card_gap), panel_w, card_h),
                        accent="gold" if self._selected_pose == pk else "cyan",
                    )
                    for idx, (pk, plbl, psub) in enumerate(POSE_OPTIONS)
                ]
                rx = w - panel_w - 22.0
                if self._selected_pose is not None:
                    self._flight_lock_rect = QRectF()
                    self._flight_pads = [
                        _HoloPad(
                            f"flight:{fk}",
                            flbl,
                            fsub,
                            QRectF(rx, bay_y + idx * (card_h + card_gap), panel_w, card_h),
                            accent="emerald" if self._selected_flight == fk else "blue",
                        )
                        for idx, (fk, flbl, fsub) in enumerate(FLIGHT_OPTIONS)
                    ]
                else:
                    self._flight_pads = []
                    self._flight_lock_rect = QRectF(rx, bay_y, panel_w, 128.0)
            else:
                self._pose_pads = []
                self._flight_pads = []
                self._flight_lock_rect = QRectF()

    # ---- VECTORIZED 3D SHADED PROJECTION ENGINE ----

    @staticmethod
    def _rot_mat(yaw: float, pitch: float) -> np.ndarray:
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
        return rx @ ry

    def _draw_shaded_parts(
        self,
        painter: QPainter,
        parts_with_mode: list[tuple[HoloPart, str]],  # mode: "solid" | "ghost" | "held"
        cx: float,
        cy: float,
        focal: float,
        scale: float,
        yaw: float,
        pitch: float,
        print_cutoff_y: float | None = None,
    ) -> list[QPointF]:
        """Vectorized NumPy + Painter's Z-sorted 3D multi-material shader with cached pixmap glow blooms."""
        rot = self._rot_mat(yaw, pitch)
        cam_dist = 3.55
        laser_hits: list[QPointF] = []
        pulse = 0.55 + 0.45 * math.sin(self._phase * 2.5) + self._ultron_audio_level * 0.42

        render_faces: list[tuple[float, QPolygonF, QColor, QColor, float, bool]] = []
        bloom_cells: dict[tuple[int, int], tuple[float, float, float, str]] = {}
        ghost_fill = QColor(12, 88, 172, 24)
        ghost_edge = QColor(42, 192, 255, 86)

        for part, mode in parts_with_mode:
            valid_faces = part.valid_faces
            if not valid_faces:
                continue
            i0_arr, i1_arr, i2_arr = part.face_i0, part.face_i1, part.face_i2

            v_rot = (part.vertices * scale) @ rot.T
            z = np.maximum(0.45, cam_dist - v_rot[:, 2])
            f = focal / z
            px_arr = (cx + v_rot[:, 0] * f).tolist()
            py_arr = (cy - v_rot[:, 1] * f).tolist()
            vz_arr = v_rot[:, 2].tolist()
            orig_y_arr = part.vertices[:, 1].tolist()

            # Vectorized per-face normal, diffuse, rim, specular & Fresnel in ONE NumPy pass (<0.2ms!)
            p0 = v_rot[i0_arr]
            normals = np.cross(v_rot[i1_arr] - p0, v_rot[i2_arr] - p0)
            n_lens = np.linalg.norm(normals, axis=1, keepdims=True)
            normals = np.divide(normals, np.maximum(n_lens, 1e-6))
            normals = np.where(normals[:, 2:3] < 0.0, -normals, normals)
            key_diff = np.maximum(0.0, normals @ LIGHT_KEY)
            rim_diff = np.maximum(0.0, normals @ LIGHT_RIM) * 0.36
            shades_list = np.clip(0.22 + 0.78 * np.minimum(1.0, key_diff + rim_diff), 0.14, 1.0).tolist()
            specs_list = np.maximum(0.0, normals @ HALF_VEC).tolist()
            fresnels_list = ((1.0 - np.maximum(0.0, normals[:, 2])) ** 2.1).tolist()

            mats = part.face_materials if len(part.face_materials) == len(valid_faces) else None
            default_mat = part.accent
            use_cutoff = print_cutoff_y is not None

            for fi, face in enumerate(valid_faces):
                n_idx = len(face)
                i0, i1, i2 = face[0], face[1], face[2]
                if n_idx == 4:
                    i3 = face[3]
                    avg_z = (vz_arr[i0] + vz_arr[i1] + vz_arr[i2] + vz_arr[i3]) * 0.25
                    poly = QPolygonF(
                        (
                            QPointF(px_arr[i0], py_arr[i0]),
                            QPointF(px_arr[i1], py_arr[i1]),
                            QPointF(px_arr[i2], py_arr[i2]),
                            QPointF(px_arr[i3], py_arr[i3]),
                        )
                    )
                elif n_idx == 3:
                    avg_z = (vz_arr[i0] + vz_arr[i1] + vz_arr[i2]) * 0.333333
                    poly = QPolygonF(
                        (
                            QPointF(px_arr[i0], py_arr[i0]),
                            QPointF(px_arr[i1], py_arr[i1]),
                            QPointF(px_arr[i2], py_arr[i2]),
                        )
                    )
                else:
                    avg_z = sum(vz_arr[idx] for idx in face) / n_idx
                    poly = QPolygonF([QPointF(px_arr[idx], py_arr[idx]) for idx in face])

                effective_mode = mode
                if use_cutoff:
                    avg_y_orig = (orig_y_arr[i0] + orig_y_arr[i1] + orig_y_arr[i2]) * 0.333333
                    if avg_y_orig > print_cutoff_y:  # type: ignore[operator]
                        effective_mode = "ghost"
                    elif abs(avg_y_orig - print_cutoff_y) < 0.09:  # type: ignore[operator]
                        laser_hits.append(QPointF(px_arr[i0], py_arr[i0]))

                if effective_mode == "ghost":
                    render_faces.append((avg_z, poly, ghost_fill, ghost_edge, 0.85, True))
                else:
                    mat_name = mats[fi] if mats is not None else default_mat
                    fill, edge, pen_w = _shade_material(
                        mat_name,
                        shades_list[fi],
                        specs_list[fi],
                        fresnels_list[fi],
                        pulse=pulse,
                        held_highlight=(effective_mode == "held"),
                    )
                    render_faces.append((avg_z, poly, fill, edge, pen_w, False))
                    if mat_name in self._bloom_sprites and avg_z > -0.15:
                        bcx = (px_arr[i0] + px_arr[i2]) * 0.5
                        bcy = (py_arr[i0] + py_arr[i2]) * 0.5
                        cell = (int(bcx // 24), int(bcy // 24))
                        prev = bloom_cells.get(cell)
                        if prev is None or avg_z > prev[2]:
                            bloom_cells[cell] = (bcx, bcy, avg_z, mat_name)

        # Back-to-front Painter's sort
        render_faces.sort(key=lambda item: item[0])

        # Fast raster pass: solid opaque polygons use NoPen (2.5x faster than stroking 900 antialiased QPens/frame!)
        no_pen = Qt.PenStyle.NoPen
        solid_style = Qt.PenStyle.SolidLine
        dash_style = Qt.PenStyle.DashLine
        ghost_pen = QPen(ghost_edge, 0.85, dash_style)
        for _z, poly, fill, edge, pen_w, is_ghost in render_faces:
            painter.setBrush(fill)
            if is_ghost:
                painter.setPen(ghost_pen)
            elif pen_w > 1.0:
                painter.setPen(QPen(edge, pen_w, solid_style))
            else:
                painter.setPen(no_pen)
            painter.drawPolygon(poly)

        # Ultra-fast pre-rendered pixmap glow blooms (<0.2ms vs 12ms for QRadialGradient!)
        if bloom_cells and focal > 220.0:
            bloom_r = max(14.0, min(32.0, focal * 0.044 * (0.92 + 0.16 * pulse)))
            diam = bloom_r * 2.0
            hotspots = sorted(bloom_cells.values(), key=lambda item: item[2], reverse=True)[:16]
            for bcx, bcy, _bz, mat_name in hotspots:
                sprite = self._bloom_sprites.get(mat_name)
                if sprite is not None:
                    painter.drawPixmap(QRectF(bcx - bloom_r, bcy - bloom_r, diam, diam), sprite, QRectF(sprite.rect()))

        return laser_hits

    def _ensure_bg_caches(self, iw: int, ih: int) -> None:
        if self._bg_cache_size == (iw, ih) and self._vig_overlay_pix is not None and self._bg_fallback_pix is not None:
            return
        self._bg_cache_size = (iw, ih)
        wf, hf = float(iw), float(ih)
        rad = max(wf, hf) * 0.65

        bg_img = QImage(iw, ih, QImage.Format.Format_ARGB32_Premultiplied)
        p1 = QPainter(bg_img)
        bg = QRadialGradient(QPointF(wf * 0.5, hf * 0.5), rad)
        bg.setColorAt(0.0, QColor("#071B36"))
        bg.setColorAt(0.6, QColor("#040D1C"))
        bg.setColorAt(1.0, QColor("#02060E"))
        p1.fillRect(0, 0, iw, ih, bg)
        p1.end()
        self._bg_fallback_pix = QPixmap.fromImage(bg_img)

        vig_img = QImage(iw, ih, QImage.Format.Format_ARGB32_Premultiplied)
        vig_img.fill(Qt.GlobalColor.transparent)
        p2 = QPainter(vig_img)
        vig = QRadialGradient(QPointF(wf * 0.5, hf * 0.5), rad)
        vig.setColorAt(0.0, QColor(4, 18, 38, 138))
        vig.setColorAt(0.72, QColor(3, 12, 26, 175))
        vig.setColorAt(1.0, QColor(2, 6, 14, 224))
        p2.fillRect(0, 0, iw, ih, vig)
        p2.end()
        self._vig_overlay_pix = QPixmap.fromImage(vig_img)

    # ---- MAIN PAINT EVENT ----

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        iw, ih = max(1, self.width()), max(1, self.height())
        w, h = float(iw), float(ih)
        self._layout_ui_regions(w, h)
        self._ensure_bg_caches(iw, ih)

        # 1. Zero-Copy Aspect-Fill Webcam Feed + Pre-Cached Vignette (<1ms at 1080p!)
        if self._cam_qimage is not None and not self._cam_qimage.isNull():
            cw, ch = float(self._cam_qimage.width()), float(self._cam_qimage.height())
            scale_fill = max(w / max(1.0, cw), h / max(1.0, ch))
            sw, sh = w / scale_fill, h / scale_fill
            sx, sy = (cw - sw) * 0.5, (ch - sh) * 0.5
            painter.drawImage(QRectF(0.0, 0.0, w, h), self._cam_qimage, QRectF(sx, sy, sw, sh))
            if self._vig_overlay_pix is not None:
                painter.drawPixmap(0, 0, self._vig_overlay_pix)
        elif self._bg_fallback_pix is not None:
            painter.drawPixmap(0, 0, self._bg_fallback_pix)

        # 2. Stage-Specific Centerpiece (Voice-first — zero cluttering top buttons!)
        if self._stage == "select":
            self._draw_stage_selector(painter, w, h)
        else:
            self._draw_stage_workshop(painter, w, h)

        # 3. Live ULTRON Co-Pilot Assistant Widget (Upper-Right)
        self._draw_ultron_copilot(painter, w, h)

        # 4b. Holographic Save Animation Sweep & Saved-Location Receipt Card
        self._draw_save_overlay(painter, w, h)

        # 4c. Subtle Author Watermark (bottom-right margin)
        self._draw_watermark(painter, w, h)

        # 5. Shockwaves & Sparks
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for sw in self._shockwaves:
            c = QColor(sw.color)
            c.setAlpha(int(max(0, min(255, sw.life * 230))))
            painter.setPen(QPen(c, 2.6))
            painter.drawEllipse(QPointF(sw.x, sw.y), sw.radius, sw.radius)

        painter.setPen(Qt.PenStyle.NoPen)
        for sp in self._sparks:
            c = QColor(sp.color)
            c.setAlpha(int(max(0, min(255, sp.life * 255))))
            painter.setBrush(QBrush(c))
            painter.drawEllipse(QPointF(sp.x, sp.y), 2.4 * sp.life + 1.0, 2.4 * sp.life + 1.0)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        # 6. Live AR Hand Skeletons, Pinch Reticle & Dwell Charge Ring
        if self._latest_frame and self._latest_frame.hands:
            self._draw_hands_ar(painter, self._latest_frame.hands, w, h)

    def _draw_stage_selector(self, painter: QPainter, w: float, h: float) -> None:
        # Top Center Header
        painter.setFont(QFont("Consolas", 16, QFont.Weight.Bold))
        painter.setPen(QColor("#5CEBFF"))
        painter.drawText(QRectF(0, 16, w, 26), Qt.AlignmentFlag.AlignCenter, "◈  ULTRON HOLO-DESK  //  SELECT 3D PROJECT  ◈")
        painter.setFont(QFont("Consolas", 9))
        painter.setPen(QColor("#8EC8E8"))
        painter.drawText(
            QRectF(0, 44, w, 18),
            Qt.AlignmentFlag.AlignCenter,
            f"Point & hold (0.7s), Pinch any hologram card, or speak the project name   •   {self._cam_status}",
        )

        now = time.monotonic()
        for card in self._gallery_cards:
            is_hover = self._hover_key == card.key
            fill = QColor(8, 36, 72, 205 if is_hover else 165)
            border = QColor("#6BFFDF") if is_hover else (QColor("#2FFFD0") if card.accent == "emerald" else QColor("#00B8FF"))

            painter.fillRect(card.rect, fill)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(border, 2.4 if is_hover else 1.3))
            painter.drawRect(card.rect)

            # Live rotating shaded 3D preview right inside the card!
            if card.preview_bp is not None:
                preview_parts = [(p, "solid") for p in card.preview_bp.parts]
                self._draw_shaded_parts(
                    painter,
                    preview_parts,
                    cx=card.rect.center().x(),
                    cy=card.rect.top() + card.rect.height() * 0.43,
                    focal=min(card.rect.width(), card.rect.height()) * 1.12,
                    scale=0.96,
                    yaw=self._phase * 0.65,
                    pitch=0.25,
                )
            else:
                # Custom Voice Blueprint holographic icon
                icx, icy = card.rect.center().x(), card.rect.top() + card.rect.height() * 0.42
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor("#2FFFD0"), 2.0, Qt.PenStyle.DashLine))
                painter.drawEllipse(QPointF(icx, icy), 34, 34)
                painter.setFont(QFont("Consolas", 22, QFont.Weight.Bold))
                painter.setPen(QColor("#7DFFE4"))
                painter.drawText(QRectF(icx - 30, icy - 24, 60, 48), Qt.AlignmentFlag.AlignCenter, "+")

            # Card Title & Subtitle
            painter.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
            painter.setPen(QColor("#E8FAFF"))
            painter.drawText(
                QRectF(card.rect.left() + 8, card.rect.bottom() - 48, card.rect.width() - 16, 22),
                Qt.AlignmentFlag.AlignCenter,
                card.label,
            )
            painter.setFont(QFont("Consolas", 8))
            painter.setPen(QColor("#78D2FF"))
            painter.drawText(
                QRectF(card.rect.left() + 8, card.rect.bottom() - 26, card.rect.width() - 16, 18),
                Qt.AlignmentFlag.AlignCenter,
                card.subtitle,
            )

            # Hover Dwell Charging Bar along bottom edge of card
            if is_hover:
                prog = min(1.0, (now - self._hover_start_ts) / self._hover_dwell_sec)
                painter.fillRect(QRectF(card.rect.left(), card.rect.bottom() - 5, card.rect.width() * prog, 5), QColor("#3CFFB8"))

    def _draw_stage_workshop(self, painter: QPainter, w: float, h: float) -> None:
        cx, cy = w * 0.5 + self._pan_x, h * 0.53 + self._pan_y
        focal = min(w, h) * 0.72

        # Top Center Project Title
        attached_cnt = sum(1 for ps in self._part_states if ps.attached)
        total_cnt = max(1, len(self._part_states))
        if self._stage == "showcase" and self.is_poseable_armor():
            if self._selected_pose is None:
                stage_tag = "STEP 1: PICK 1 OF 5 POSES ON LEFT   •   FLIGHT UNLOCKS NEXT"
            elif self._selected_flight is None:
                stage_tag = f"POSE: {self._selected_pose.upper()}   •   STEP 2: PICK FLIGHT MOTION ON RIGHT"
            else:
                stage_tag = f"POSE: {self._selected_pose.upper()}   •   FLIGHT: {self._selected_flight.upper()}   •   SAY 'SAVE TO MY COMPUTER'"
        else:
            stage_tag = {
                "assemble": f"LEFT HAND: GRAB & PLACE ({attached_cnt}/{total_cnt})   •   RIGHT HAND: MOVE & ROTATE 3D",
                "fuse_print": f"HOLOGRAPHIC 3D PRINTING // LAYER {int(self._print_progress * 100):03d} / 100",
                "showcase": "3D HOLOGRAM READY   •   SAY 'SAVE TO MY COMPUTER' TO SAVE",
            }.get(self._stage, "HOLO-DESK")

        painter.setFont(QFont("Consolas", 14, QFont.Weight.Bold))
        painter.setPen(QColor("#5CEBFF"))
        painter.drawText(QRectF(0, 12, w, 24), Qt.AlignmentFlag.AlignCenter, f"◈  {self._blueprint.title}  ◈")
        painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        painter.setPen(QColor("#3CFFB8") if self._stage == "showcase" else QColor("#8ED8FF"))
        painter.drawText(QRectF(0, 38, w, 18), Qt.AlignmentFlag.AlignCenter, stage_tag)

        # Compute live 3D flight motion offsets & aerodynamic speed streaks when active!
        flight_dx, flight_dy = 0.0, 0.0
        flight_yaw_off, flight_pitch_off = 0.0, 0.0
        fm = self._selected_flight if (self._stage == "showcase" and self.is_poseable_armor()) else None
        if fm == "hover":
            flight_dy = -24.0 - 18.0 * math.sin(self._phase * 2.4)
            flight_pitch_off = -0.06 * math.cos(self._phase * 2.4)
            if random.random() < 0.35:
                sc = QColor("#FF5264") if self._blueprint.key == "ultron_suit" else QColor("#45F0FF")
                self._sparks.append(_Spark(cx + random.uniform(-28, 28), cy + 105 + flight_dy, random.uniform(-0.8, 0.8), random.uniform(2.0, 4.2), 0.75, sc))
        elif fm == "boost_up":
            flight_dy = -46.0 - 12.0 * math.sin(self._phase * 5.2)
            flight_dx = 3.5 * math.sin(self._phase * 14.0)
            flight_pitch_off = -0.14
            # Fast vertical supersonic plasma streaks rushing downward past the launching armor!
            streak_col = QColor(255, 86, 102, 130) if self._blueprint.key == "ultron_suit" else QColor(68, 232, 255, 135)
            painter.setPen(QPen(streak_col, 1.8))
            for k in range(12):
                sx = cx + math.sin(k * 1.9) * 195.0
                sy = 140.0 + ((self._phase * 260.0 + k * 77.0) % max(220.0, h - 180.0))
                painter.drawLine(QPointF(sx, sy), QPointF(sx, sy + 48.0))
            if random.random() < 0.75:
                sc = QColor("#FF784E") if self._blueprint.key == "ultron_suit" else QColor("#5CEBFF")
                self._sparks.append(_Spark(cx + random.uniform(-24, 24), cy + 120 + flight_dy, random.uniform(-1.4, 1.4), random.uniform(5.0, 8.5), 0.85, sc))
        elif fm == "cruise":
            flight_dx = 46.0 * math.sin(self._phase * 1.35)
            flight_dy = -32.0 + 16.0 * math.sin(self._phase * 2.7)
            flight_pitch_off = 0.88  # dramatic horizontal supersonic flight glide!
            flight_yaw_off = 0.22 * math.cos(self._phase * 1.35)
            # Sweeping diagonal wind/plasma air streams!
            streak_col = QColor(255, 92, 110, 120) if self._blueprint.key == "ultron_suit" else QColor(88, 224, 255, 125)
            painter.setPen(QPen(streak_col, 1.7))
            for k in range(10):
                sy = cy - 170.0 + k * 36.0
                sx = cx - 260.0 + ((self._phase * 310.0 + k * 89.0) % 520.0)
                painter.drawLine(QPointF(sx, sy), QPointF(sx + 68.0, sy + 16.0))
            if random.random() < 0.65:
                sc = QColor("#FF5868") if self._blueprint.key == "ultron_suit" else QColor("#45F0FF")
                self._sparks.append(_Spark(cx + flight_dx - 25.0, cy + flight_dy + 15.0, random.uniform(-5.5, -2.5), random.uniform(-1.0, 1.5), 0.80, sc))
        elif fm == "spiral":
            flight_dx = 96.0 * math.cos(self._phase * 1.45)
            flight_dy = -34.0 + 38.0 * math.sin(self._phase * 1.45)
            flight_yaw_off = self._phase * 0.9
            flight_pitch_off = 0.36
            if random.random() < 0.70:
                sc = QColor("#FF5C70") if self._blueprint.key == "ultron_suit" else QColor("#5CEBFF")
                self._sparks.append(_Spark(cx + flight_dx, cy + flight_dy + 40.0, random.uniform(-1.5, 1.5), random.uniform(-1.5, 1.5), 0.85, sc))

        # 1. Holographic Glowing Pedestal Build Plate beneath the 3D object
        self._draw_hologram_pedestal(painter, cx, cy, focal)

        # 2. Central 3D Model (Attached = solid shaded 3D; Unattached = dashed holographic blue target slots)
        parts_list: list[tuple[HoloPart, str]] = []
        for ps in self._part_states:
            if self._stage in ("fuse_print", "showcase") or ps.attached:
                parts_list.append((ps.part, "solid"))
            else:
                parts_list.append((ps.part, "ghost"))

        print_cutoff_y = None
        if self._stage == "fuse_print":
            y_min = float(self._blueprint.vertices[:, 1].min())
            y_max = float(self._blueprint.vertices[:, 1].max())
            print_cutoff_y = y_min + (y_max - y_min) * self._print_progress

        laser_hits = self._draw_shaded_parts(
            painter,
            parts_list,
            cx=cx + flight_dx,
            cy=cy + flight_dy,
            focal=focal,
            scale=self._scale,
            yaw=self._yaw + flight_yaw_off,
            pitch=float(np.clip(self._pitch + flight_pitch_off, -1.2, 1.35)),
            print_cutoff_y=print_cutoff_y,
        )

        # 2b. Pose & Flight Selector Side Bays (ONLY for Ultron & Batman Armors in showcase!)
        if self._stage == "showcase" and self.is_poseable_armor():
            self._draw_pose_and_flight_bays(painter)

        # 3. Stage 3 Virtual 3D Laser Print Slicing Ring & Overhead Beams
        if self._stage == "fuse_print" and print_cutoff_y is not None:
            rot = self._rot_mat(self._yaw, self._pitch)
            ring_pts = np.array(
                [[math.cos(2 * math.pi * k / 28) * 1.15, print_cutoff_y, math.sin(2 * math.pi * k / 28) * 1.15] for k in range(28)],
                dtype=np.float32,
            )
            vr = (ring_pts * self._scale) @ rot.T
            z = np.maximum(0.45, 3.55 - vr[:, 2])
            f = focal / z
            rx = cx + vr[:, 0] * f
            ry = cy - vr[:, 1] * f
            painter.setPen(QPen(QColor("#3CFFB8"), 2.2))
            for k in range(28):
                nk = (k + 1) % 28
                painter.drawLine(QPointF(float(rx[k]), float(ry[k])), QPointF(float(rx[nk]), float(ry[nk])))

            if laser_hits:
                tgt = laser_hits[int(self._phase * 14) % len(laser_hits)]
                for ex in (cx - 210.0, cx + 210.0):
                    painter.setPen(QPen(QColor(0, 210, 255, 130), 4.5))
                    painter.drawLine(QPointF(ex, 128.0), tgt)
                    painter.setPen(QPen(QColor(210, 252, 255, 240), 1.5))
                    painter.drawLine(QPointF(ex, 128.0), tgt)
                self._spawn_sparks(tgt.x(), tgt.y(), count=2, color=QColor("#7AEFFF"))

        # 4. Stage 2: Left & Right Mid-Air Component Pods (Grabbable 3D Blocks!)
        if self._stage == "assemble":
            now = time.monotonic()
            for ps in self._part_states:
                if ps.attached or ps.flying or ps is self._grabbed_part:
                    continue
                r = ps.tray_rect
                is_hover = self._hover_key == f"part:{ps.part.part_id}"
                painter.fillRect(r, QColor(7, 30, 62, 200 if is_hover else 160))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor("#3CFFB8") if is_hover else QColor("#00B4FF"), 2.2 if is_hover else 1.2))
                painter.drawRect(r)

                # Render the pre-built mini 3D component block spinning cleanly inside the containment pod!
                if ps.mini_part is not None:
                    self._draw_shaded_parts(
                        painter,
                        [(ps.mini_part, "solid")],
                        cx=r.center().x(),
                        cy=r.top() + r.height() * 0.42,
                        focal=r.height() * 1.45,
                        scale=1.12,
                        yaw=self._phase * 0.9,
                        pitch=0.28,
                    )

                painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
                painter.setPen(QColor("#E2F8FF"))
                painter.drawText(QRectF(r.left() + 4, r.bottom() - 28, r.width() - 8, 16), Qt.AlignmentFlag.AlignCenter, ps.part.name)
                painter.setFont(QFont("Consolas", 7))
                painter.setPen(QColor("#6CD4FF"))
                painter.drawText(QRectF(r.left() + 4, r.bottom() - 14, r.width() - 8, 13), Qt.AlignmentFlag.AlignCenter, "PINCH OR HOLD TO GRAB")

                if is_hover:
                    prog = min(1.0, (now - self._hover_start_ts) / 0.85)
                    painter.fillRect(QRectF(r.left(), r.bottom() - 4, r.width() * prog, 4), QColor("#3CFFB8"))

        # 5. Flying Ultron Co-Pilot Parts (Tractor Beam Animation!)
        for ps in self._part_states:
            if not ps.flying or ps.fly_t < 0.0:
                continue
            t = 1.0 - (1.0 - ps.fly_t) ** 3  # smooth ease-out
            fx = ps.fly_start[0] + (cx - ps.fly_start[0]) * t
            fy = ps.fly_start[1] + (cy - ps.fly_start[1]) * t
            painter.setPen(QPen(QColor(0, 220, 255, 165), 2.2, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(w - 165.0, 135.0), QPointF(fx, fy))
            if ps.centered_part is not None:
                self._draw_shaded_parts(painter, [(ps.centered_part, "held")], fx, fy, focal * 0.72, self._scale, self._yaw, self._pitch)

        # 6. Currently Grabbed 3D Component Attached to User's Pinched Hand!
        if self._grabbed_part is not None:
            gx, gy = self._grab_screen_pos
            painter.setPen(QPen(QColor("#3CFFB8"), 2.0, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(gx, gy), QPointF(cx, cy))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(60, 255, 184, 150), 2.0))
            painter.drawEllipse(QPointF(cx, cy), 46.0 + 6.0 * math.sin(self._phase * 4), 46.0 + 6.0 * math.sin(self._phase * 4))
            if self._grabbed_part.centered_part is not None:
                self._draw_shaded_parts(painter, [(self._grabbed_part.centered_part, "held")], gx, gy, focal * 0.75, self._scale, self._yaw, self._pitch)

    def _draw_hologram_pedestal(self, painter: QPainter, cx: float, cy: float, focal: float) -> None:
        """Fast pre-cached aura sprite + 3-polygon glowing holographic pedestal."""
        aura_sprite = self._aura_sprites.get(self._blueprint.key, self._aura_sprites["house"])
        aura_r = focal * 0.42
        painter.drawPixmap(QRectF(cx - aura_r, cy - aura_r, aura_r * 2.0, aura_r * 2.0), aura_sprite, QRectF(aura_sprite.rect()))

        rot = self._rot_mat(self._yaw, self._pitch)
        ped_y = -1.06
        inner_col = QColor(255, 76, 94, 150) if self._blueprint.key in ("ultron_suit", "car") else QColor(60, 255, 210, 130)
        angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False, dtype=np.float32)
        ca, sa = np.cos(angles), np.sin(angles)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for radius, width, col in (
            (1.22, 1.7, QColor(0, 200, 255, 165)),
            (0.85, 1.2, QColor(42, 224, 255, 125)),
            (0.48, 1.1, inner_col),
        ):
            pts = np.stack([ca * radius, np.full_like(ca, ped_y), sa * radius], axis=1)
            vr = (pts * self._scale) @ rot.T
            z = np.maximum(0.45, 3.55 - vr[:, 2])
            f = focal / z
            rx = (cx + vr[:, 0] * f).tolist()
            ry = (cy - vr[:, 1] * f).tolist()
            painter.setPen(QPen(col, width))
            painter.drawPolygon(QPolygonF([QPointF(rx[k], ry[k]) for k in range(24)]))

    def _draw_pose_and_flight_bays(self, painter: QPainter) -> None:
        """Render Left Bay (5 selectable Armor Poses) and Right Bay (Flight Motions, unlocked after Pose)."""
        now = time.monotonic()
        painter.setBrush(Qt.BrushStyle.NoBrush)

        # Left Header: 5 POSE COMPONENTS
        if self._pose_pads:
            first_r = self._pose_pads[0].rect
            painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
            painter.setPen(QColor("#5CEBFF"))
            painter.drawText(
                QRectF(first_r.left(), first_r.top() - 24, first_r.width(), 18),
                Qt.AlignmentFlag.AlignLeft,
                "◈ STEP 1: CHOOSE POSE (5)",
            )
            for pad in self._pose_pads:
                pk = pad.key.split(":", 1)[1]
                is_selected = self._selected_pose == pk
                is_hover = self._hover_key == pad.key
                fill = QColor(12, 54, 88, 232) if is_selected else QColor(6, 26, 54, 212 if is_hover else 172)
                border = QColor("#FFD84D") if is_selected else (QColor("#3CFFB8") if is_hover else QColor("#00B8FF"))
                painter.fillRect(pad.rect, fill)
                painter.setPen(QPen(border, 2.4 if (is_selected or is_hover) else 1.25))
                painter.drawRect(pad.rect)

                painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
                painter.setPen(QColor("#FFF0A6") if is_selected else QColor("#E8FAFF"))
                prefix = "✓ " if is_selected else ""
                painter.drawText(
                    QRectF(pad.rect.left() + 10, pad.rect.top() + 8, pad.rect.width() - 20, 20),
                    Qt.AlignmentFlag.AlignLeft,
                    f"{prefix}{pad.label}",
                )
                painter.setFont(QFont("Consolas", 8))
                painter.setPen(QColor("#8AE2FF"))
                painter.drawText(
                    QRectF(pad.rect.left() + 10, pad.rect.top() + 30, pad.rect.width() - 20, 18),
                    Qt.AlignmentFlag.AlignLeft,
                    pad.subtitle,
                )
                if is_hover:
                    prog = min(1.0, (now - self._hover_start_ts) / self._hover_dwell_sec)
                    painter.fillRect(QRectF(pad.rect.left(), pad.rect.bottom() - 4, pad.rect.width() * prog, 4), QColor("#3CFFB8"))

        # Right Header & Cards: FLIGHT MOTION COMPONENTS (unlocked ONLY after pose selected!)
        if self._flight_pads:
            first_f = self._flight_pads[0].rect
            painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
            painter.setPen(QColor("#3CFFB8"))
            painter.drawText(
                QRectF(first_f.left(), first_f.top() - 24, first_f.width(), 18),
                Qt.AlignmentFlag.AlignLeft,
                "◈ STEP 2: FLIGHT MOTION",
            )
            for pad in self._flight_pads:
                fk = pad.key.split(":", 1)[1]
                is_selected = self._selected_flight == fk
                is_hover = self._hover_key == pad.key
                fill = QColor(10, 62, 66, 232) if is_selected else QColor(6, 26, 54, 212 if is_hover else 172)
                border = QColor("#3CFFB8") if (is_selected or is_hover) else QColor("#38B8FF")
                painter.fillRect(pad.rect, fill)
                painter.setPen(QPen(border, 2.4 if (is_selected or is_hover) else 1.25))
                painter.drawRect(pad.rect)

                painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
                painter.setPen(QColor("#A8FFDC") if is_selected else QColor("#E8FAFF"))
                prefix = "✓ " if is_selected else ""
                painter.drawText(
                    QRectF(pad.rect.left() + 10, pad.rect.top() + 8, pad.rect.width() - 20, 20),
                    Qt.AlignmentFlag.AlignLeft,
                    f"{prefix}{pad.label}",
                )
                painter.setFont(QFont("Consolas", 8))
                painter.setPen(QColor("#8AE2FF"))
                painter.drawText(
                    QRectF(pad.rect.left() + 10, pad.rect.top() + 30, pad.rect.width() - 20, 18),
                    Qt.AlignmentFlag.AlignLeft,
                    pad.subtitle,
                )
                if is_hover:
                    prog = min(1.0, (now - self._hover_start_ts) / self._hover_dwell_sec)
                    painter.fillRect(QRectF(pad.rect.left(), pad.rect.bottom() - 4, pad.rect.width() * prog, 4), QColor("#3CFFB8"))
        elif not self._flight_lock_rect.isEmpty():
            r = self._flight_lock_rect
            painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
            painter.setPen(QColor("#6E9EC0"))
            painter.drawText(QRectF(r.left(), r.top() - 24, r.width(), 18), Qt.AlignmentFlag.AlignLeft, "◈ STEP 2: FLIGHT MOTION")
            painter.fillRect(r, QColor(5, 18, 38, 175))
            painter.setPen(QPen(QColor(72, 132, 176, 150), 1.3, Qt.PenStyle.DashLine))
            painter.drawRect(r)
            painter.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
            painter.setPen(QColor("#8EC4E8"))
            painter.drawText(QRectF(r.left() + 10, r.top() + 26, r.width() - 20, 22), Qt.AlignmentFlag.AlignCenter, "LOCKED")
            painter.setFont(QFont("Consolas", 8))
            painter.setPen(QColor("#78B2D8"))
            painter.drawText(
                QRectF(r.left() + 12, r.top() + 56, r.width() - 24, 54),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                "Choose 1 of the 5 poses on the left first to unlock flight.",
            )

    def _draw_action_pads(self, painter: QPainter) -> None:
        now = time.monotonic()
        acc_map = {
            "blue": QColor("#00B4FF"),
            "cyan": QColor("#45F0FF"),
            "emerald": QColor("#2FFFD0"),
            "gold": QColor("#3CFFB8"),
        }
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for pad in self._action_pads:
            is_hover = self._hover_key == pad.key
            col = acc_map.get(pad.accent, QColor("#00B4FF"))
            if pad.key == "voice" and self._voice_mode == "listening":
                col = QColor("#3CFFB8")

            painter.fillRect(pad.rect, QColor(6, 26, 54, 215 if is_hover else 165))
            painter.setPen(QPen(col, 2.2 if is_hover else 1.2))
            painter.drawRect(pad.rect)

            painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
            painter.setPen(QColor("#FFFFFF") if is_hover else col)
            painter.drawText(QRectF(pad.rect.left() + 4, pad.rect.top() + 7, pad.rect.width() - 8, 18), Qt.AlignmentFlag.AlignCenter, pad.label)
            if pad.subtitle:
                painter.setFont(QFont("Consolas", 7))
                painter.setPen(QColor("#8EC8E8"))
                painter.drawText(QRectF(pad.rect.left() + 4, pad.rect.top() + 27, pad.rect.width() - 8, 15), Qt.AlignmentFlag.AlignCenter, pad.subtitle)

            if is_hover:
                prog = min(1.0, (now - self._hover_start_ts) / self._hover_dwell_sec)
                painter.fillRect(QRectF(pad.rect.left(), pad.rect.bottom() - 4, pad.rect.width() * prog, 4), QColor("#3CFFB8"))

    def _draw_ultron_copilot(self, painter: QPainter, w: float, _h: float) -> None:
        """Floating Holographic Ultron AI Co-Pilot Avatar + Live Design Guidance Banner."""
        box = QRectF(w - 330.0, 12.0, 312.0, 114.0)
        painter.fillRect(box, QColor(5, 20, 44, 215))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#00C8FF"), 1.4))
        painter.drawRect(box)

        # Mini animated Ultron Holographic Avatar on left of box
        av_cx, av_cy, av_r = box.left() + 44.0, box.center().y(), 32.0
        if self._ultron_head_pix is not None:
            painter.save()
            clip = QPainterPath()
            clip.addEllipse(QPointF(av_cx, av_cy), av_r, av_r)
            painter.setClipPath(clip)
            painter.drawPixmap(QRectF(av_cx - av_r, av_cy - av_r, av_r * 2, av_r * 2).toRect(), self._ultron_head_pix)
            # Cool blue hologram tint over avatar
            painter.fillRect(QRectF(av_cx - av_r, av_cy - av_r, av_r * 2, av_r * 2), QColor(0, 160, 255, 58))
            painter.restore()

        ring_r = av_r + 3.0 + self._ultron_audio_level * 5.0
        painter.setPen(QPen(QColor("#38E8FF"), 1.8))
        painter.drawEllipse(QPointF(av_cx, av_cy), ring_r, ring_r)

        # Title + compact live mic badge (voice-only HUD) & guidance text
        mic_tag = {
            "listening": "● MIC LIVE",
            "speaking": "■ SPEAKING",
            "thinking": "◌ THINKING",
            "muted": "✕ MUTED",
        }.get(self._voice_mode, "● VOICE READY")
        painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#3CFFB8") if self._voice_mode in ("listening", "speaking") else QColor("#5CEBFF"))
        painter.drawText(QPointF(box.left() + 88, box.top() + 22), f"ULTRON AI  •  {mic_tag}")

        painter.setFont(QFont("Consolas", 8))
        painter.setPen(QColor("#D6F2FF"))
        text_rect = QRectF(box.left() + 88, box.top() + 28, box.width() - 98, box.height() - 34)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap, self._ultron_message)

    def _draw_save_overlay(self, painter: QPainter, w: float, h: float) -> None:
        """Draw the animated holographic 3D save scanline and saved-folder receipt banner."""
        now = time.monotonic()
        self._open_folder_rect = QRectF()
        show_receipt = (not self._save_anim_active) and (now < self._save_receipt_until) and (self._saved_folder_path is not None)
        if not self._save_anim_active and not show_receipt:
            return

        cx = w * 0.5 + self._pan_x
        cy = h * 0.53 + self._pan_y

        # Phase 1: Vertical emerald-cyan holographic capture scanline sweeping across the 3D object
        if self._save_anim_active:
            scan_y = (cy - 220.0) + 440.0 * self._save_anim_progress
            painter.setPen(QPen(QColor(60, 255, 184, 90), 10.0))
            painter.drawLine(QPointF(cx - 240.0, scan_y), QPointF(cx + 240.0, scan_y))
            painter.setPen(QPen(QColor("#7DFFE4"), 2.2))
            painter.drawLine(QPointF(cx - 250.0, scan_y), QPointF(cx + 250.0, scan_y))

            # Animated Progress Card at bottom-center
            card = QRectF(w * 0.5 - 260.0, h - 134.0, 520.0, 96.0)
            painter.fillRect(card, QColor(5, 24, 42, 232))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#3CFFB8"), 1.8))
            painter.drawRect(card)

            pct = int(round(self._save_anim_progress * 100))
            painter.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
            painter.setPen(QColor("#3CFFB8"))
            painter.drawText(
                QRectF(card.left() + 16, card.top() + 12, card.width() - 32, 22),
                Qt.AlignmentFlag.AlignLeft,
                f"◈  SAVING 3D HOLOGRAM TO FILE...  {pct}%",
            )
            painter.setFont(QFont("Consolas", 8))
            painter.setPen(QColor("#96E6FF"))
            painter.drawText(
                QRectF(card.left() + 16, card.top() + 36, card.width() - 32, 18),
                Qt.AlignmentFlag.AlignLeft,
                "Compiling Wavefront .OBJ  •  3D-Printable .STL  •  HD Snapshot .PNG",
            )
            bar_bg = QRectF(card.left() + 16, card.top() + 62, card.width() - 32, 12)
            painter.fillRect(bar_bg, QColor("#0B2034"))
            painter.fillRect(QRectF(bar_bg.left(), bar_bg.top(), bar_bg.width() * self._save_anim_progress, 12), QColor("#3CFFB8"))
            return

        # Phase 2: Saved Location Receipt Card showing exact Windows folder & filenames + Open Folder button
        card = QRectF(w * 0.5 - 350.0, h - 146.0, 700.0, 112.0)
        painter.fillRect(card, QColor(5, 28, 36, 238))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#3CFFB8"), 2.0))
        painter.drawRect(card)

        painter.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
        painter.setPen(QColor("#3CFFB8"))
        painter.drawText(
            QRectF(card.left() + 16, card.top() + 10, card.width() - 180, 22),
            Qt.AlignmentFlag.AlignLeft,
            "✓  3D DESIGN SAVED SUCCESSFULLY",
        )

        folder_str = str(self._saved_folder_path)
        files_str = "  |  ".join(self._saved_filenames) if self._saved_filenames else ""

        painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        painter.setPen(QColor("#E8FAFF"))
        painter.drawText(
            QRectF(card.left() + 16, card.top() + 38, card.width() - 185, 22),
            Qt.AlignmentFlag.AlignLeft,
            f"SAVED FOLDER : {folder_str}",
        )

        painter.setFont(QFont("Consolas", 8))
        painter.setPen(QColor("#7CE8FF"))
        painter.drawText(
            QRectF(card.left() + 16, card.top() + 64, card.width() - 32, 36),
            Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap,
            f"FILES : {files_str}",
        )

        # Clickable OPEN FOLDER button right on the receipt card
        open_btn = QRectF(card.right() - 156.0, card.top() + 14.0, 140.0, 36.0)
        self._open_folder_rect = open_btn
        painter.fillRect(open_btn, QColor(12, 74, 58, 220))
        painter.setPen(QPen(QColor("#3CFFB8"), 1.5))
        painter.drawRect(open_btn)
        painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(open_btn, Qt.AlignmentFlag.AlignCenter, "OPEN FOLDER ▸")

    @staticmethod
    def _draw_watermark(painter: QPainter, w: float, h: float) -> None:
        """Render a discreet bottom-right author watermark without obstructing Holo-Desk elements."""
        painter.setFont(QFont("Consolas", 8))
        painter.setPen(QColor(126, 206, 245, 135))
        painter.drawText(
            QRectF(w - 300.0, h - 24.0, 282.0, 18.0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            "© 2026 Nanda Revan Saputro",
        )

    def _draw_hands_ar(self, painter: QPainter, hands: list[TrackedHand], w: float, h: float) -> None:
        if len(hands) >= 2:
            p0 = QPointF(hands[0].palm_center[0] * w, hands[0].palm_center[1] * h)
            p1 = QPointF(hands[1].palm_center[0] * w, hands[1].palm_center[1] * h)
            painter.setPen(QPen(QColor("#38E8FF"), 1.8, Qt.PenStyle.DashLine))
            painter.drawLine(p0, p1)
            painter.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
            painter.setPen(QColor("#9CF5FF"))
            painter.drawText(QPointF((p0.x() + p1.x()) * 0.5 - 30, (p0.y() + p1.y()) * 0.5 - 12), f"ZOOM {self._scale:.2f}x")

        now = time.monotonic()
        for hand in hands:
            is_right = hand.handedness == "Right"
            pts = [QPointF(x * w, y * h) for x, y, _ in hand.landmarks]
            skel_col = QColor(48, 200, 255, 185) if is_right else QColor(60, 255, 184, 195)
            painter.setPen(QPen(skel_col, 1.8))
            for a, b in HAND_CONNECTIONS:
                painter.drawLine(pts[a], pts[b])

            painter.setPen(Qt.PenStyle.NoPen)
            for idx, pt in enumerate(pts):
                r = 4.6 if idx in (4, 8) else 2.4
                painter.setBrush(QBrush(QColor("#38E4FF") if is_right else QColor("#3CFFB8")))
                painter.drawEllipse(pt, r, r)

            # Clear role label & fingertip reticle on each hand
            cur_x, cur_y = hand.pinch_point if hand.is_pinching else hand.index_tip
            px, py = cur_x * w, cur_y * h
            painter.setBrush(Qt.BrushStyle.NoBrush)

            if is_right:
                role_txt = "RIGHT // MOVE 3D" if hand.is_pinching else "RIGHT // ROTATE 3D"
                ret_col = QColor("#5CEBFF")
            else:
                role_txt = f"LEFT // {self._grabbed_part.part.name}" if self._grabbed_part else (
                    "LEFT // PINCH GRAB" if hand.is_pinching else "LEFT // GRAB OBJECT"
                )
                ret_col = QColor("#3CFFB8")

            painter.setPen(QPen(ret_col, 2.2 if hand.is_pinching else 1.6))
            painter.drawEllipse(QPointF(px, py), 15.0 if hand.is_pinching else 12.0, 15.0 if hand.is_pinching else 12.0)
            painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
            painter.setPen(ret_col)
            painter.drawText(QPointF(px + 20, py + 4), role_txt)

            if not hand.is_pinching and self._hover_key is not None:
                prog = min(1.0, (now - self._hover_start_ts) / self._hover_dwell_sec)
                arc_rect = QRectF(px - 20, py - 20, 40, 40)
                painter.setPen(QPen(QColor("#3CFFB8"), 3.2))
                painter.drawArc(arc_rect, 90 * 16, int(-prog * 360 * 16))
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def _spawn_sparks(self, x: float, y: float, count: int = 8, color: QColor | None = None) -> None:
        col = color or QColor("#5CEBFF")
        for _ in range(count):
            ang = random.uniform(0, 2.0 * math.pi)
            spd = random.uniform(1.6, 5.2)
            self._sparks.append(_Spark(x, y, math.cos(ang) * spd, math.sin(ang) * spd - 1.2, 1.0, col))

    def _spawn_shockwave(self, x: float, y: float, max_radius: float = 120.0, color: QColor | None = None) -> None:
        self._shockwaves.append(_Shockwave(x, y, 14.0, max_radius, 1.0, color or QColor("#3CFFB8")))

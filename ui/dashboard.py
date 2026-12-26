"""Fullscreen Sci-Fi Ultron Neural HUD Dashboard (Voice-First, Obsidian/Crimson/Cyan)."""

from __future__ import annotations

import html
import math
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
    QShortcut,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.holo_blueprints import HoloBlueprint
from core.llm_router import OllamaHealth
from core.safety_guard import PendingConfirmation
from core.stt_engine import STTStatus
from tools.system_tools import SystemMetrics
from ui.holodesk import HoloDeskWidget

UI_DIR = Path(__file__).resolve().parent
STYLES_PATH = UI_DIR / "styles.qss"
HEAD_ASSET_PATH = UI_DIR / "assets" / "ultron_head.jpg"


class UltronHeroWidget(QWidget):
    """Fullscreen holographic Ultron centerpiece with metallic head, orbital rings, and live waveform."""

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._state = "STANDBY"
        self._phase = 0.0
        self._target_level = 0.0
        self._smooth_level = 0.0
        self._start_ts = time.monotonic()
        self._wave_samples = [0.0] * 72
        self._head_pixmap = self._load_masked_head()
        self._model_label = "LOCAL OLLAMA"
        self._cpu_val = 0.0
        self._gpu_val = 0.0

        # Precomputed constellation orbital angles for deterministic clean sci-fi geometry
        self._nodes = [
            (0.95, 0.35),
            (0.92, 1.15),
            (1.04, 2.05),
            (0.88, 2.75),
            (1.02, 3.65),
            (0.90, 4.40),
            (1.06, 5.20),
            (0.86, 5.95),
        ]

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)  # ~30 FPS ultra-low CPU

    @staticmethod
    def _load_masked_head() -> QPixmap | None:
        if not HEAD_ASSET_PATH.is_file():
            return None
        img = QImage(str(HEAD_ASSET_PATH))
        if img.isNull():
            return None
        return QPixmap.fromImage(img)

    def set_state(self, state: str) -> None:
        self._state = state.upper()
        self.update()

    def set_audio_level(self, level: float) -> None:
        self._target_level = max(0.0, min(1.0, float(level)))

    def set_telemetry_hints(self, model_name: str | None = None, cpu: float | None = None, gpu: float | None = None) -> None:
        if model_name:
            self._model_label = model_name.upper()
        if cpu is not None:
            self._cpu_val = cpu
        if gpu is not None:
            self._gpu_val = gpu

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def _tick(self) -> None:
        speed = {
            "STANDBY": 0.022,
            "ONLINE": 0.025,
            "LISTENING": 0.075,
            "THINKING": 0.11,
            "SPEAKING": 0.07,
            "SOFT SLEEP": 0.008,
            "CONFIRM": 0.055,
        }.get(self._state, 0.025)

        self._phase = (self._phase + speed) % (2.0 * math.pi * 1000.0)
        alpha = 0.48 if self._target_level > self._smooth_level else 0.18
        self._smooth_level += alpha * (self._target_level - self._smooth_level)

        idle_amp = 0.06 + 0.03 * math.sin(self._phase * 1.5)
        if self._state == "THINKING":
            energy = max(0.28, self._smooth_level)
        elif self._state == "SOFT SLEEP":
            energy = 0.02
        else:
            energy = max(idle_amp, self._smooth_level)

        n = len(self._wave_samples)
        for i in range(n):
            u = i / float(n - 1)
            envelope = math.sin(math.pi * u) ** 1.4
            w = (
                math.sin(u * 16.0 + self._phase * 3.1) * 0.55
                + math.cos(u * 29.0 - self._phase * 2.2) * 0.45
            )
            self._wave_samples[i] = envelope * energy * w

        self.update()

    def _state_banner_and_colors(self) -> tuple[str, QColor, QColor]:
        if self._state == "LISTENING":
            return "VOICE ACQUISITION // LISTENING", QColor("#00C8FF"), QColor("#3CFFB8")
        if self._state == "THINKING":
            return "NEURAL COGNITION // ANALYZING DIRECTIVE", QColor("#29B6FF"), QColor("#7CF0FF")
        if self._state == "SPEAKING":
            return "VOCAL SYNTHESIS // ULTRON SPEAKING", QColor("#00D8FF"), QColor("#8AF2FF")
        if self._state == "CONFIRM":
            return "HITL PROTOCOL // AWAITING CONFIRMATION", QColor("#FFB830"), QColor("#5CEBFF")
        if self._state == "SOFT SLEEP":
            return "LOW-POWER STANDBY // CLAP + WAKE PHRASE", QColor("#124270"), QColor("#0A2542")
        return "NEURAL COGNITION // STANDBY READY", QColor("#00B4FF"), QColor("#3CFFB8")

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        w, h = float(self.width()), float(self.height())
        cx, cy = w * 0.5, h * 0.49
        base_r = min(w, h) * 0.365
        banner_text, crimson, cyan = self._state_banner_and_colors()

        # 1. Deep midnight-blue obsidian backdrop with electric blue holographic aura
        bg = QRadialGradient(QPointF(cx, cy), max(w, h) * 0.55)
        aura_alpha = int(30 + 42 * self._smooth_level) if self._state != "SOFT SLEEP" else 10
        bg.setColorAt(0.0, QColor(crimson.red(), crimson.green(), crimson.blue(), aura_alpha))
        bg.setColorAt(0.48, QColor(5, 13, 28, 255))
        bg.setColorAt(1.0, QColor(4, 8, 18, 255))
        painter.fillRect(self.rect(), bg)

        # 2. Corner HUD framing brackets
        self._draw_corner_brackets(painter, w, h, crimson)

        # 3. Top status directive banner
        self._draw_status_banner(painter, w, banner_text, crimson)

        # 4. Metallic Ultron Head centerpiece blended cleanly into pitch black
        head_size = int(base_r * 1.48)
        if self._head_pixmap is not None and head_size > 40:
            head_rect = QRectF(cx - head_size * 0.5, cy - head_size * 0.50, head_size, head_size)
            painter.save()
            clip_path = QPainterPath()
            clip_path.addEllipse(QPointF(cx, cy), base_r * 0.78, base_r * 0.78)
            painter.setClipPath(clip_path)
            if self._state == "SOFT SLEEP":
                painter.setOpacity(0.32)
            else:
                painter.setOpacity(0.95)
            painter.drawPixmap(head_rect.toRect(), self._head_pixmap)

            # Subtle blue hologram tint + soft radial midnight-blue vignette
            painter.fillRect(head_rect, QColor(0, 140, 255, 42))
            vig = QRadialGradient(QPointF(cx, cy), base_r * 0.80)
            vig.setColorAt(0.0, QColor(0, 0, 0, 0))
            vig.setColorAt(0.68, QColor(4, 10, 22, 35))
            vig.setColorAt(0.92, QColor(4, 8, 18, 220))
            vig.setColorAt(1.0, QColor(4, 8, 18, 255))
            painter.setOpacity(1.0)
            painter.fillRect(head_rect, vig)

            # Reactive electric-blue holographic pulse overlay during speech/listening
            if self._smooth_level > 0.05 and self._state != "SOFT SLEEP":
                glow_alpha = int(min(135, self._smooth_level * 150))
                eye_glow = QRadialGradient(QPointF(cx + head_size * 0.04, cy - head_size * 0.08), head_size * 0.36)
                eye_glow.setColorAt(0.0, QColor(40, 220, 255, glow_alpha))
                eye_glow.setColorAt(0.5, QColor(0, 150, 255, glow_alpha // 3))
                eye_glow.setColorAt(1.0, QColor(0, 0, 0, 0))
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
                painter.fillRect(head_rect, eye_glow)
            painter.restore()

        # 5. Holographic concentric crimson & cyan orbital rings
        self._draw_orbital_rings(painter, cx, cy, base_r, crimson, cyan)

        # 6. Neural constellation nodes & connecting vectors
        self._draw_constellation_nodes(painter, cx, cy, base_r, crimson, cyan)

        # 7. Subtle side technical callouts (just like Image 3)
        self._draw_side_callouts(painter, w, h, cx, cy, base_r, crimson, cyan)

        # 8. Bottom live reactive dual audio waveform
        self._draw_bottom_waveform(painter, w, h, crimson, cyan)

    @staticmethod
    def _draw_corner_brackets(painter: QPainter, w: float, h: float, crimson: QColor) -> None:
        m = 14.0
        ln = 18.0
        pen = QPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 110), 1.3)
        painter.setPen(pen)
        # Top-left
        painter.drawLine(QPointF(m, m), QPointF(m + ln, m))
        painter.drawLine(QPointF(m, m), QPointF(m, m + ln))
        # Top-right
        painter.drawLine(QPointF(w - m, m), QPointF(w - m - ln, m))
        painter.drawLine(QPointF(w - m, m), QPointF(w - m, m + ln))
        # Bottom-left
        painter.drawLine(QPointF(m, h - m), QPointF(m + ln, h - m))
        painter.drawLine(QPointF(m, h - m), QPointF(m, h - m - ln))
        # Bottom-right
        painter.drawLine(QPointF(w - m, h - m), QPointF(w - m - ln, h - m))
        painter.drawLine(QPointF(w - m, h - m), QPointF(w - m, h - m - ln))

    @staticmethod
    def _draw_status_banner(painter: QPainter, w: float, text: str, accent: QColor) -> None:
        font = QFont("Consolas", 9, QFont.Weight.Bold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2.5)
        painter.setFont(font)
        painter.setPen(QColor(accent.red(), accent.green(), accent.blue(), 220))
        painter.drawText(QRectF(0, 14, w, 20), Qt.AlignmentFlag.AlignCenter, f"●  {text}  ●")

        line_w = min(380.0, w * 0.42)
        pen = QPen(QColor(accent.red(), accent.green(), accent.blue(), 95), 1.0)
        painter.setPen(pen)
        painter.drawLine(QPointF(w * 0.5 - line_w * 0.5, 36), QPointF(w * 0.5 + line_w * 0.5, 36))

    def _draw_orbital_rings(
        self, painter: QPainter, cx: float, cy: float, r: float, crimson: QColor, cyan: QColor
    ) -> None:
        pulse = 1.0 + 0.03 * self._smooth_level

        # Outer fine crimson hairline circle
        r_outer = r * 1.16 * pulse
        painter.setPen(QPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 65), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), r_outer, r_outer)

        # Outer rotating segmented tactical crimson arcs
        rect_outer = QRectF(cx - r_outer, cy - r_outer, r_outer * 2.0, r_outer * 2.0)
        painter.setPen(QPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 195), 1.8))
        deg1 = (self._phase * 18.0) % 360.0
        for seg in range(3):
            painter.drawArc(rect_outer, int((deg1 + seg * 120.0) * 16), 54 * 16)

        # Mid counter-rotating cyan holographic ring (Image 3 signature contrast)
        r_cyan = r * 0.99
        rect_cyan = QRectF(cx - r_cyan, cy - r_cyan, r_cyan * 2.0, r_cyan * 2.0)
        painter.setPen(QPen(QColor(cyan.red(), cyan.green(), cyan.blue(), 90), 1.1))
        painter.drawEllipse(QPointF(cx, cy), r_cyan, r_cyan)

        cyan_arc_pen = QPen(QColor(cyan.red(), cyan.green(), cyan.blue(), 185), 1.8)
        painter.setPen(cyan_arc_pen)
        deg2 = (-self._phase * 26.0) % 360.0
        for seg in range(2):
            painter.drawArc(rect_cyan, int((deg2 + seg * 180.0) * 16), 68 * 16)

        # Inner fine dashed crimson target ring
        r_inner = r * 0.84
        dash_pen = QPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 110), 1.0, Qt.PenStyle.DashLine)
        painter.setPen(dash_pen)
        painter.drawEllipse(QPointF(cx, cy), r_inner, r_inner)

        # Subtle compass tick marks around outer ring
        tick_pen = QPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 95), 1.0)
        painter.setPen(tick_pen)
        for i in range(36):
            ang = (2.0 * math.pi * i) / 36.0 + self._phase * 0.08
            c_a, s_a = math.cos(ang), math.sin(ang)
            t_len = 8.0 if i % 3 == 0 else 4.0
            painter.drawLine(
                QPointF(cx + c_a * (r_outer + 2), cy + s_a * (r_outer + 2)),
                QPointF(cx + c_a * (r_outer + 2 + t_len), cy + s_a * (r_outer + 2 + t_len)),
            )

    def _draw_constellation_nodes(
        self, painter: QPainter, cx: float, cy: float, r: float, crimson: QColor, cyan: QColor
    ) -> None:
        pts: list[QPointF] = []
        for idx, (rad_mul, base_ang) in enumerate(self._nodes):
            ang = base_ang + self._phase * (0.14 if idx % 2 == 0 else -0.10)
            dist = r * rad_mul
            pts.append(QPointF(cx + math.cos(ang) * dist, cy + math.sin(ang) * dist))

        # Faint vector links between neighboring orbital nodes
        link_pen = QPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 42), 0.9)
        painter.setPen(link_pen)
        for i in range(len(pts)):
            painter.drawLine(pts[i], pts[(i + 1) % len(pts)])

        for idx, pt in enumerate(pts):
            col = cyan if idx % 3 == 0 else crimson
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor(col.red(), col.green(), col.blue(), 220)))
            painter.drawEllipse(pt, 2.6, 2.6)

    def _draw_side_callouts(
        self, painter: QPainter, w: float, h: float, cx: float, cy: float, r: float, crimson: QColor, cyan: QColor
    ) -> None:
        if w < 540:
            return
        font_hdr = QFont("Consolas", 8, QFont.Weight.Bold)
        font_val = QFont("Consolas", 8)
        left_x = max(24.0, cx - r * 1.48)
        right_x = min(w - 150.0, cx + r * 1.18)

        # Left micro-callout: Engine Core & Neural Load
        painter.setFont(font_hdr)
        painter.setPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 190))
        painter.drawText(QPointF(left_x, cy - r * 0.42), "ENGINE CORE")
        painter.setFont(font_val)
        painter.setPen(QColor(150, 155, 175, 195))
        painter.drawText(QPointF(left_x, cy - r * 0.42 + 14), self._model_label[:18])

        painter.setFont(font_hdr)
        painter.setPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 190))
        painter.drawText(QPointF(left_x, cy + r * 0.24), "CORE TELEMETRY")
        # 3 compact horizontal signal bars
        for i, val in enumerate((self._cpu_val / 100.0, self._gpu_val / 100.0, max(0.18, self._smooth_level))):
            by = cy + r * 0.24 + 10 + i * 9
            painter.fillRect(QRectF(left_x, by, 76, 4), QColor(24, 26, 36, 200))
            bar_col = cyan if i == 0 else crimson
            painter.fillRect(QRectF(left_x, by, max(6.0, 76.0 * min(1.0, val)), 4), bar_col)

        # Right micro-callout: Session Clock & Audio Link
        elapsed = int(time.monotonic() - self._start_ts)
        hrs, rem = divmod(elapsed, 3600)
        mins, secs = divmod(rem, 60)
        session_str = f"{hrs:02d}:{mins:02d}:{secs:02d}"

        painter.setFont(font_hdr)
        painter.setPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 190))
        painter.drawText(QPointF(right_x, cy - r * 0.42), "VOICE LINK")
        painter.setFont(font_val)
        painter.setPen(QColor(cyan.red(), cyan.green(), cyan.blue(), 200))
        painter.drawText(QPointF(right_x, cy - r * 0.42 + 14), "LOCAL WHISPER + DSP")

        painter.setFont(font_hdr)
        painter.setPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 190))
        painter.drawText(QPointF(right_x, cy + r * 0.24), "SESSION CLOCK")
        painter.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
        painter.setPen(QColor(225, 228, 240, 215))
        painter.drawText(QPointF(right_x, cy + r * 0.24 + 16), session_str)

    def _draw_bottom_waveform(
        self, painter: QPainter, w: float, h: float, crimson: QColor, cyan: QColor
    ) -> None:
        base_y = h - 38.0
        wave_w = min(w * 0.72, 620.0)
        start_x = (w - wave_w) * 0.5
        max_amp = 22.0

        # Faint baseline
        painter.setPen(QPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 45), 1.0))
        painter.drawLine(QPointF(start_x, base_y), QPointF(start_x + wave_w, base_y))

        n = len(self._wave_samples)
        if n < 2:
            return

        path_primary = QPainterPath()
        path_secondary = QPainterPath()
        for i, val in enumerate(self._wave_samples):
            x = start_x + (wave_w * i) / float(n - 1)
            y1 = base_y - val * max_amp
            y2 = base_y + val * max_amp * 0.65
            if i == 0:
                path_primary.moveTo(x, y1)
                path_secondary.moveTo(x, y2)
            else:
                path_primary.lineTo(x, y1)
                path_secondary.lineTo(x, y2)

        painter.setPen(QPen(QColor(cyan.red(), cyan.green(), cyan.blue(), 150), 1.4))
        painter.drawPath(path_secondary)
        painter.setPen(QPen(QColor(crimson.red(), crimson.green(), crimson.blue(), 220), 1.8))
        painter.drawPath(path_primary)


class UltronDashboard(QMainWindow):
    """Fullscreen Voice-First Ultron HUD (no top status pills, no text/send bar)."""

    command_submitted = Signal(str, str)  # kept for compatibility / programmatic tests
    voice_toggle_requested = Signal()
    stop_speech_requested = Signal()
    soft_sleep_toggle_requested = Signal()
    download_stt_requested = Signal()
    refresh_ollama_requested = Signal()
    model_selected = Signal(str)
    confirmation_decided = Signal(str, bool)  # (action_id, approved)
    holodesk_toggle_requested = Signal()
    holodesk_state_changed = Signal(bool)  # True when opened, False when closed

    def __init__(self, config: dict) -> None:
        super().__init__()
        self._config = config
        self._active_action_id: str | None = None
        self._sleeping = False
        self._listening = False
        self._speaking = False

        self.setWindowTitle("ULTRON // Local Neural HUD")
        self.setMinimumSize(960, 600)

        self._load_stylesheet()
        self._build_ui()
        self._bind_shortcuts()

        # Live digital clock ticker (1s)
        self._clock_timer = QTimer(self)
        self._clock_timer.timeout.connect(self._update_clock)
        self._clock_timer.start(1000)
        self._update_clock()

    def _load_stylesheet(self) -> None:
        if STYLES_PATH.is_file():
            self.setStyleSheet(STYLES_PATH.read_text(encoding="utf-8"))

    def _build_ui(self) -> None:
        self._stack = QStackedWidget(self)
        self.setCentralWidget(self._stack)

        root = QWidget(self)
        root.setObjectName("RootWidget")
        self._stack.addWidget(root)

        # Page 1: Fullscreen AR 3D Holo-Desk
        self.holodesk = HoloDeskWidget(self._config, self)
        self.holodesk.exit_requested.connect(self.close_holodesk)
        self.holodesk.voice_toggle_requested.connect(self.voice_toggle_requested.emit)
        self._stack.addWidget(self.holodesk)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- SLIM TOP HEADER (NO STATUS PILLS, NO MODEL DROPDOWN) ----
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(50)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(16, 4, 16, 4)
        top_layout.setSpacing(12)

        self.live_dot = QLabel("● ULTRON // LOCAL")
        self.live_dot.setObjectName("LiveDot")
        top_layout.addWidget(self.live_dot)

        top_layout.addStretch()

        center_hdr = QVBoxLayout()
        center_hdr.setSpacing(0)
        title = QLabel("U L T R O N")
        title.setObjectName("HeroTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub = QLabel("NEURAL AI INTERFACE // 100% LOCAL CORE")
        sub.setObjectName("HeroSubtitle")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        center_hdr.addWidget(title)
        center_hdr.addWidget(sub)
        top_layout.addLayout(center_hdr)

        top_layout.addStretch()

        clock_col = QVBoxLayout()
        clock_col.setSpacing(0)
        self.clock_time = QLabel("00:00:00")
        self.clock_time.setObjectName("ClockTime")
        self.clock_time.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.clock_date = QLabel("")
        self.clock_date.setObjectName("ClockDate")
        self.clock_date.setAlignment(Qt.AlignmentFlag.AlignRight)
        clock_col.addWidget(self.clock_time)
        clock_col.addWidget(self.clock_date)
        top_layout.addLayout(clock_col)

        self.holo_btn = QPushButton("◈ HOLO")
        self.holo_btn.setObjectName("WindowIconBtn")
        self.holo_btn.setToolTip("Open AR 3D Holo-Desk (H)")
        self.holo_btn.clicked.connect(self.holodesk_toggle_requested.emit)
        top_layout.addWidget(self.holo_btn)

        self.fs_btn = QPushButton("[]")
        self.fs_btn.setObjectName("WindowIconBtn")
        self.fs_btn.setToolTip("Toggle Fullscreen (F11)")
        self.fs_btn.clicked.connect(self.toggle_fullscreen)
        top_layout.addWidget(self.fs_btn)

        self.close_btn = QPushButton("X")
        self.close_btn.setObjectName("WindowIconBtn")
        self.close_btn.setToolTip("Exit ULTRON")
        self.close_btn.clicked.connect(self.close)
        top_layout.addWidget(self.close_btn)

        outer.addWidget(top_bar)

        # ---- 3-COLUMN FULLSCREEN BODY ----
        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        # 1. LEFT SLIM TELEMETRY RAIL (Image 3 style)
        left_rail = QFrame()
        left_rail.setObjectName("TelemetryRail")
        left_rail.setFixedWidth(168)
        left_layout = QVBoxLayout(left_rail)
        left_layout.setContentsMargins(10, 12, 10, 12)
        left_layout.setSpacing(8)

        tel_hdr = QLabel("● SYS TELEMETRY")
        tel_hdr.setObjectName("SectionTag")
        left_layout.addWidget(tel_hdr)

        self.cpu_val, self.cpu_bar = self._add_compact_metric(left_layout, "CPU", cyan=False)
        self.ram_val, self.ram_bar = self._add_compact_metric(left_layout, "MEM", cyan=False)
        self.net_val, self.net_bar = self._add_compact_metric(left_layout, "NET", cyan=True)
        self.gpu_val, self.gpu_bar = self._add_compact_metric(left_layout, "GPU", cyan=False)
        self.tmp_val, self.tmp_bar = self._add_compact_metric(left_layout, "TMP", cyan=False)

        mini_box = QFrame()
        mini_box.setObjectName("MetricBox")
        mini_layout = QVBoxLayout(mini_box)
        mini_layout.setContentsMargins(8, 7, 8, 7)
        mini_layout.setSpacing(3)
        self.up_lbl = QLabel("UP    00:00:00")
        self.up_lbl.setObjectName("MiniStat")
        self.proc_lbl = QLabel("PROC  --")
        self.proc_lbl.setObjectName("MiniStat")
        self.vram_lbl = QLabel("VRAM  --")
        self.vram_lbl.setObjectName("MiniStat")
        mini_layout.addWidget(self.up_lbl)
        mini_layout.addWidget(self.proc_lbl)
        mini_layout.addWidget(self.vram_lbl)
        left_layout.addWidget(mini_box)

        left_layout.addStretch()

        self.core_plate_val = self._add_protocol_plate(left_layout, "AI CORE", "CHECKING", state="warn")
        self.shield_plate_val = self._add_protocol_plate(left_layout, "SHIELD", "HITL LOCK", state="ok")
        self.proto_plate_val = self._add_protocol_plate(left_layout, "PROTOCOL", "ULTRON", state="crimson")

        body_layout.addWidget(left_rail)

        # 2. CENTER MASSIVE HOLOGRAPHIC HERO
        self.core_widget = UltronHeroWidget()
        self.core_widget.clicked.connect(self.voice_toggle_requested.emit)
        body_layout.addWidget(self.core_widget, stretch=1)

        # 3. RIGHT ACTIVITY LOG + SINGLE VOICE LISTEN CONTROL
        right_panel = QFrame()
        right_panel.setObjectName("RightPanel")
        right_panel.setFixedWidth(320)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(10)

        log_hdr = QLabel("● ACTIVITY LOG")
        log_hdr.setObjectName("SectionTag")
        right_layout.addWidget(log_hdr)

        self.transcript = QTextEdit()
        self.transcript.setObjectName("ActivityLog")
        self.transcript.setReadOnly(True)
        right_layout.addWidget(self.transcript, stretch=1)

        # Dynamic HITL Confirmation Card (hidden unless sensitive action needs approval)
        self.confirm_banner = QFrame()
        self.confirm_banner.setObjectName("ConfirmBanner")
        self.confirm_banner.setVisible(False)
        cb_layout = QVBoxLayout(self.confirm_banner)
        cb_layout.setContentsMargins(10, 8, 10, 8)
        cb_layout.setSpacing(6)

        self.confirm_title = QLabel("⚠ CONFIRMATION REQUIRED")
        self.confirm_title.setObjectName("ConfirmTitle")
        cb_layout.addWidget(self.confirm_title)

        self.confirm_details = QLabel("")
        self.confirm_details.setObjectName("ConfirmDetails")
        self.confirm_details.setWordWrap(True)
        cb_layout.addWidget(self.confirm_details)

        cb_btns = QHBoxLayout()
        cb_btns.setSpacing(6)
        self.deny_btn = QPushButton("✕ CANCEL")
        self.deny_btn.setObjectName("DenyBtn")
        self.deny_btn.clicked.connect(self._on_deny_clicked)
        self.approve_btn = QPushButton("✓ APPROVE")
        self.approve_btn.setObjectName("ApproveBtn")
        self.approve_btn.clicked.connect(self._on_approve_clicked)
        cb_btns.addWidget(self.deny_btn)
        cb_btns.addWidget(self.approve_btn)
        cb_layout.addLayout(cb_btns)
        right_layout.addWidget(self.confirm_banner)

        # Discreet one-time download button ONLY shown if Whisper model is not cached yet
        self.download_stt_btn = QPushButton("⬇  DOWNLOAD LOCAL STT MODEL")
        self.download_stt_btn.setObjectName("SubtleActionBtn")
        self.download_stt_btn.setVisible(False)
        self.download_stt_btn.clicked.connect(self.download_stt_requested.emit)
        right_layout.addWidget(self.download_stt_btn)

        # SINGLE MAIN VOICE TOGGLE BUTTON (starts ON / Live by default; click toggles OFF <-> ON)
        self.voice_btn = QPushButton("●  MIC LIVE (CLICK TO MUTE)")
        self.voice_btn.setObjectName("VoiceListenBtn")
        self.voice_btn.setProperty("mode", "listening")
        self.voice_btn.clicked.connect(self.voice_toggle_requested.emit)
        right_layout.addWidget(self.voice_btn)

        body_layout.addWidget(right_panel)
        outer.addWidget(body, stretch=1)

        # ---- SLIM FOOTER ----
        footer = QFrame()
        footer.setObjectName("FooterBar")
        footer.setFixedHeight(24)
        f_layout = QHBoxLayout(footer)
        f_layout.setContentsMargins(14, 2, 14, 2)
        left_f = QLabel("SPACE  Listen Voice    •    H  Holo-Desk    •    F11  Fullscreen    •    ESC  Stop / Back")
        left_f.setObjectName("FooterText")
        self.watermark_lbl = QLabel("© 2026 Nanda Revan Saputro")
        self.watermark_lbl.setObjectName("FooterText")
        right_f = QLabel("100% LOCAL & PRIVATE // ZERO CLOUD")
        right_f.setObjectName("FooterText")
        f_layout.addWidget(left_f)
        f_layout.addStretch()
        f_layout.addWidget(self.watermark_lbl)
        f_layout.addStretch()
        f_layout.addWidget(right_f)
        outer.addWidget(footer)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Space"), self, activated=self.voice_toggle_requested.emit)
        QShortcut(QKeySequence("H"), self, activated=self.holodesk_toggle_requested.emit)
        QShortcut(QKeySequence("P"), self, activated=self._on_print_shortcut)
        QShortcut(QKeySequence("S"), self, activated=self._on_save_shortcut)
        QShortcut(QKeySequence("F11"), self, activated=self.toggle_fullscreen)
        QShortcut(QKeySequence("Escape"), self, activated=self._on_escape_pressed)

    def _on_print_shortcut(self) -> None:
        if self.is_holodesk_open():
            self.holodesk.start_fuse_and_print()

    def _on_save_shortcut(self) -> None:
        if self.is_holodesk_open():
            self.holodesk.save_current_3d()

    def is_holodesk_open(self) -> bool:
        return self._stack.currentWidget() is self.holodesk

    def open_holodesk(self, blueprint: HoloBlueprint | None = None, speak_welcome: bool = True) -> None:
        was_open = self.is_holodesk_open()
        self._stack.setCurrentWidget(self.holodesk)
        if was_open and blueprint is not None:
            self.holodesk.load_project(blueprint, speak=speak_welcome)
        elif was_open and blueprint is None:
            self.holodesk.enter_selector_stage(speak=speak_welcome, is_welcome=False)
        else:
            self.holodesk.activate(blueprint, speak_welcome=speak_welcome)
            self.holodesk_state_changed.emit(True)

    def close_holodesk(self) -> None:
        if self.is_holodesk_open():
            self.holodesk.deactivate()
            self._stack.setCurrentIndex(0)
            self.holodesk_state_changed.emit(False)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.holodesk.deactivate()
        super().closeEvent(event)

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _on_escape_pressed(self) -> None:
        if self.is_holodesk_open():
            self.close_holodesk()
            return
        if self._speaking or self._listening:
            self.stop_speech_requested.emit()
            if self._listening:
                self.voice_toggle_requested.emit()
        elif self.isFullScreen():
            self.showNormal()

    def _update_clock(self) -> None:
        now = datetime.now()
        self.clock_time.setText(now.strftime("%H:%M:%S"))
        self.clock_date.setText(now.strftime("%a, %d %b %Y"))

    @staticmethod
    def _add_compact_metric(layout: QVBoxLayout, label: str, cyan: bool = False) -> tuple[QLabel, QProgressBar]:
        box = QFrame()
        box.setObjectName("MetricBox")
        box_l = QVBoxLayout(box)
        box_l.setContentsMargins(8, 6, 8, 6)
        box_l.setSpacing(4)

        row = QHBoxLayout()
        key = QLabel(label)
        key.setObjectName("MetricKey")
        val = QLabel("--")
        val.setObjectName("MetricNumCyan" if cyan else "MetricNum")
        row.addWidget(key)
        row.addStretch()
        row.addWidget(val)
        box_l.addLayout(row)

        bar = QProgressBar()
        bar.setObjectName("CyanThinBar" if cyan else "CrimsonThinBar")
        bar.setRange(0, 100)
        bar.setValue(0)
        box_l.addWidget(bar)

        layout.addWidget(box)
        return val, bar

    @staticmethod
    def _add_protocol_plate(layout: QVBoxLayout, title: str, value: str, state: str = "crimson") -> QLabel:
        plate = QFrame()
        plate.setObjectName("ProtocolPlate")
        pl = QVBoxLayout(plate)
        pl.setContentsMargins(8, 6, 8, 6)
        pl.setSpacing(1)

        t_lbl = QLabel(title)
        t_lbl.setObjectName("PlateTitle")
        t_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v_lbl = QLabel(value)
        v_lbl.setObjectName("PlateValue")
        v_lbl.setProperty("state", state)
        v_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        pl.addWidget(t_lbl)
        pl.addWidget(v_lbl)
        layout.addWidget(plate)
        return v_lbl

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    # ---- PUBLIC HUD UPDATE SLOTS ----

    def append_log(self, sender: str, message: str) -> None:
        key = sender.upper()
        prefix_map = {
            "USER": ("You:", "#F5FAFF"),
            "ULTRON": ("Ultron:", "#38E4FF"),
            "TOOL": ("Tool:", "#3CFFB8"),
            "GUARD": ("Guard:", "#FFB830"),
            "SYSTEM": ("SYS:", "#6A94B8"),
            "ERROR": ("ERR:", "#FF5E6C"),
        }
        prefix, color = prefix_map.get(key, (f"{key}:", "#B8DCFF"))
        safe_msg = html.escape(message).replace("\n", "<br>")
        msg_color = "#7EEEFF" if key == "ULTRON" else ("#FFFFFF" if key == "USER" else "#B2D2EC")
        block = (
            f'<div style="margin-bottom:7px; line-height:1.35;">'
            f'<span style="color:{color}; font-weight:bold;">{prefix}</span> '
            f'<span style="color:{msg_color};">{safe_msg}</span>'
            f"</div>"
        )
        self.transcript.append(block)
        sb = self.transcript.verticalScrollBar()
        sb.setValue(sb.maximum())

    def update_metrics(self, m: SystemMetrics) -> None:
        self.cpu_val.setText(f"{m.cpu_percent:.0f}%")
        self.cpu_bar.setValue(int(round(min(100.0, m.cpu_percent))))

        self.ram_val.setText(f"{m.ram_percent:.0f}%")
        self.ram_bar.setValue(int(round(min(100.0, m.ram_percent))))

        if m.net_kbps >= 1024.0:
            self.net_val.setText(f"{m.net_kbps / 1024.0:.1f}MB/s")
        else:
            self.net_val.setText(f"{m.net_kbps:.0f}KB/s")
        self.net_bar.setValue(int(round(min(100.0, (m.net_kbps / 500.0) * 100.0))))

        if m.gpu_util_percent is not None:
            self.gpu_val.setText(f"{m.gpu_util_percent:.0f}%")
            self.gpu_bar.setValue(int(round(min(100.0, m.gpu_util_percent))))
        else:
            self.gpu_val.setText("N/A")
            self.gpu_bar.setValue(0)

        if m.gpu_temp_c is not None:
            self.tmp_val.setText(f"{m.gpu_temp_c:.0f}°C")
            self.tmp_bar.setValue(int(round(min(100.0, (m.gpu_temp_c / 95.0) * 100.0))))
        else:
            self.tmp_val.setText("N/A")
            self.tmp_bar.setValue(0)

        hrs, rem = divmod(m.uptime_seconds, 3600)
        mins, secs = divmod(rem, 60)
        self.up_lbl.setText(f"UP    {hrs:02d}:{mins:02d}:{secs:02d}")
        self.proc_lbl.setText(f"PROC  {m.process_count}")
        if m.vram_used_mb is not None and m.vram_total_mb:
            self.vram_lbl.setText(f"VRAM  {m.vram_used_mb / 1024:.1f}/{m.vram_total_mb / 1024:.1f}G")
        else:
            self.vram_lbl.setText("VRAM  N/A")

        self.core_widget.set_telemetry_hints(cpu=m.cpu_percent, gpu=m.gpu_util_percent or 0.0)

    def update_ollama_health(self, health: OllamaHealth) -> None:
        if health.online and health.available_models:
            self.core_plate_val.setText("ONLINE")
            self.core_plate_val.setProperty("state", "ok")
            self.core_widget.set_telemetry_hints(model_name=health.active_model)
        elif health.online:
            self.core_plate_val.setText("NO MODEL")
            self.core_plate_val.setProperty("state", "warn")
        else:
            self.core_plate_val.setText("OFFLINE")
            self.core_plate_val.setProperty("state", "crimson")
        self._repolish(self.core_plate_val)

    def update_stt_status(self, status: STTStatus) -> None:
        if status.available:
            self.download_stt_btn.setVisible(False)
        elif status.mic_available and not status.model_cached:
            self.download_stt_btn.setText(f"⬇  DOWNLOAD LOCAL STT ({status.model_size})")
            self.download_stt_btn.setVisible(True)
        else:
            self.download_stt_btn.setVisible(False)

    def set_voice_button_mode(self, mode: str) -> None:
        """Update single voice button styling for listening / muted / thinking / speaking / sleep / idle."""
        labels = {
            "idle": "●  MIC READY",
            "listening": "●  MIC LIVE (CLICK TO MUTE)",
            "muted": "✕  MIC OFF (CLICK TO ENABLE)",
            "thinking": "◌  ANALYZING...",
            "speaking": "■  ULTRON SPEAKING",
            "sleep": "☾  SOFT SLEEP — WAKE UP",
        }
        self._speaking = mode == "speaking"
        self.voice_btn.setText(labels.get(mode, "●  MIC LIVE (CLICK TO MUTE)"))
        self.voice_btn.setProperty("mode", mode)
        self._repolish(self.voice_btn)
        self.holodesk.set_voice_mode(mode)

    def set_listening_state(self, listening: bool) -> None:
        self._listening = listening
        if listening:
            self.set_voice_button_mode("listening")
            self.core_widget.set_state("LISTENING")
        elif not self._sleeping:
            self.set_voice_button_mode("idle")
            self.core_widget.set_state("STANDBY")

    def restore_main_ui_fullscreen(self) -> None:
        """Return to the Main ULTRON HUD fullscreen and bring it cleanly to foreground on Windows."""
        if self.is_holodesk_open():
            self.close_holodesk()
        self._stack.setCurrentIndex(0)
        self.setWindowState((self.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowFullScreen)
        self.showFullScreen()
        self.raise_()
        self.activateWindow()

        # On Windows desktop, reliably raise ULTRON above other apps without keeping it permanently topmost
        import os
        import sys

        if sys.platform == "win32" and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            try:
                import ctypes

                hwnd = int(self.winId())
                user32 = ctypes.windll.user32
                SW_RESTORE = 9
                HWND_TOPMOST = -1
                HWND_NOTOPMOST = -2
                SWP_NOMOVE = 0x0002
                SWP_NOSIZE = 0x0001
                SWP_SHOWWINDOW = 0x0040
                if user32.IsIconic(hwnd):
                    user32.ShowWindow(hwnd, SW_RESTORE)
                user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
                user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
                user32.SetForegroundWindow(hwnd)
            except Exception:
                pass

    def set_soft_sleep_state(self, sleeping: bool) -> None:
        self._sleeping = sleeping
        if sleeping:
            if self.is_holodesk_open():
                self.close_holodesk()
            self.set_voice_button_mode("sleep")
            self.core_widget.set_state("SOFT SLEEP")
            self.showMinimized()
        else:
            self.set_voice_button_mode("speaking")
            self.core_widget.set_state("SPEAKING")
            self.restore_main_ui_fullscreen()

    def show_confirmation(self, pending: PendingConfirmation) -> None:
        self._active_action_id = pending.action_id
        self.confirm_details.setText(pending.summary)
        self.confirm_banner.setVisible(True)
        self.core_widget.set_state("CONFIRM")

    def clear_confirmation(self) -> None:
        self._active_action_id = None
        self.confirm_banner.setVisible(False)
        if not self._sleeping:
            self.core_widget.set_state("STANDBY")

    def _on_approve_clicked(self) -> None:
        if self._active_action_id:
            aid = self._active_action_id
            self.clear_confirmation()
            self.confirmation_decided.emit(aid, True)

    def _on_deny_clicked(self) -> None:
        if self._active_action_id:
            aid = self._active_action_id
            self.clear_confirmation()
            self.confirmation_decided.emit(aid, False)

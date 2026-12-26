"""Soft Sleep Mode, Windows display power control, clap detector, and wake-phrase listener."""

from __future__ import annotations

import ctypes
import logging
import re
import threading
import time
from typing import Any, Callable

import numpy as np

from core.stt_engine import STTEngine

logger = logging.getLogger("ultron.sleep_wake")

HWND_BROADCAST = 0xFFFF
WM_SYSCOMMAND = 0x0112
SC_MONITORPOWER = 0xF170
MONITOR_ON = -1
MONITOR_OFF = 2
ES_DISPLAY_REQUIRED = 0x00000002
MOUSEEVENTF_MOVE = 0x0001

_ULTRON_ALIASES = frozenset(
    {
        "ultron",
        "altron",
        "oltron",
        "ultran",
        "ultro",
        "ultra",
        "otron",
        "autron",
        "elton",
        "neutron",
        "electron",
        "tron",
    }
)
_WAKE_TOKENS = frozenset(
    {
        "wake",
        "up",
        "bangun",
        "come",
        "cmon",
        "hey",
        "hai",
        "ayo",
        "online",
        "nyala",
        "aktifkan",
        "ready",
        "back",
    }
)


def turn_off_display() -> bool:
    """Turn off Windows display monitors safely without locking or suspending the OS."""
    try:
        ctypes.windll.user32.SendMessageW(HWND_BROADCAST, WM_SYSCOMMAND, SC_MONITORPOWER, MONITOR_OFF)
        logger.info("Display turned off via SC_MONITORPOWER.")
        return True
    except Exception as exc:
        logger.error("Failed to turn off display: %s", exc)
        return False


def wake_display() -> bool:
    """Wake Windows display monitors safely."""
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_DISPLAY_REQUIRED)
        ctypes.windll.user32.SendMessageW(HWND_BROADCAST, WM_SYSCOMMAND, SC_MONITORPOWER, MONITOR_ON)
        ctypes.windll.user32.mouse_event(MOUSEEVENTF_MOVE, 0, 0, 0, 0)
        logger.info("Display wake signal sent.")
        return True
    except Exception as exc:
        logger.error("Failed to wake display: %s", exc)
        return False


def trigger_windows_os_sleep() -> tuple[bool, str]:
    """Trigger full Windows OS Sleep safely (respects Windows lock screen password on resume)."""
    try:
        # SetSuspendState(Hibernate=False, ForceCritical=False, DisableWakeEvent=False)
        ok = bool(ctypes.windll.powrprof.SetSuspendState(False, False, False))
        if ok:
            logger.info("Windows OS sleep initiated.")
            return True, "Windows OS sleep initiated."
        return False, "Windows SetSuspendState returned False."
    except Exception as exc:
        logger.error("Failed to initiate Windows OS sleep: %s", exc)
        return False, f"Failed to initiate Windows OS sleep: {exc}"


def matches_wake_phrase(text: str, wake_phrases: list[str] | None = None) -> bool:
    """Check whether transcribed speech matches a configured bilingual wake phrase."""
    raw = (text or "").lower().replace("c'mon", "come on").replace("ultron's", "ultron")
    cleaned = re.sub(r"[^\w\s]", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return False

    for phrase in wake_phrases or []:
        norm_phrase = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", phrase.lower().replace("c'mon", "come on"))).strip()
        if norm_phrase and norm_phrase in cleaned:
            return True

    tokens = set(cleaned.split())
    if (tokens & _ULTRON_ALIASES) and (tokens & _WAKE_TOKENS):
        return True
    # Right after a hand clap, clear "come on wake up" / "wake up" / "bangun" phrases also wake reliably
    if {"wake", "up"} <= tokens or {"come", "wake"} <= tokens:
        return True
    if "bangun" in tokens and len(tokens) <= 4:
        return True
    # Also accept direct "come ultron" or standalone clear "ultron" right after a clap
    if tokens & {"ultron", "altron", "oltron"} and len(tokens) <= 4:
        return True
    return False


class ClapDetector:
    """Lightweight acoustic impulse detector distinguishing hand claps from steady background noise."""

    def __init__(
        self,
        sample_rate: int = 16000,
        peak_threshold: float = 0.25,
        energy_ratio: float = 6.0,
        highfreq_ratio: float = 0.35,
        clap_mode: str = "single_or_double",
        double_clap_window_sec: float = 0.85,
        refractory_sec: float = 0.18,
    ) -> None:
        self.sample_rate = sample_rate
        self.peak_threshold = peak_threshold
        self.energy_ratio = energy_ratio
        self.highfreq_ratio = highfreq_ratio
        self.clap_mode = clap_mode
        self.double_clap_window_sec = double_clap_window_sec
        self.refractory_sec = refractory_sec

        self._noise_floor_rms = 0.012
        self._last_clap_time = -10.0
        self._clap_timestamps: list[float] = []

    def reset(self) -> None:
        self._noise_floor_rms = 0.012
        self._last_clap_time = -10.0
        self._clap_timestamps.clear()

    def process_frame(self, frame: np.ndarray, timestamp: float | None = None) -> tuple[bool, int]:
        """Process one audio frame. Returns (triggered, clap_count_in_window)."""
        now = time.monotonic() if timestamp is None else timestamp
        x = np.asarray(frame, dtype=np.float32)
        if x.ndim > 1:
            x = x[:, 0]
        if len(x) < 16:
            return False, 0

        peak = float(np.max(np.abs(x)))
        energy = float(np.mean(x * x))
        rms = float(np.sqrt(energy))

        # First-difference energy ratio approximates high-frequency broadband snap of a hand clap
        diff = np.diff(x)
        hf_energy = float(np.mean(diff * diff)) if len(diff) else 0.0
        hf_ratio = hf_energy / (energy + 1e-10)

        is_impulse = (
            peak >= self.peak_threshold
            and rms >= max(self._noise_floor_rms * self.energy_ratio, 0.045)
            and hf_ratio >= self.highfreq_ratio
            and (now - self._last_clap_time) >= self.refractory_sec
        )

        if not is_impulse:
            # Slow exponential adaptation to ambient room noise
            self._noise_floor_rms = 0.96 * self._noise_floor_rms + 0.04 * max(rms, 0.004)
            return False, 0

        self._last_clap_time = now
        self._clap_timestamps = [t for t in self._clap_timestamps if (now - t) <= self.double_clap_window_sec]
        self._clap_timestamps.append(now)
        count = len(self._clap_timestamps)

        if self.clap_mode == "double":
            if count >= 2:
                self._clap_timestamps.clear()
                return True, count
            return False, count

        # "single" or "single_or_double"
        return True, count


class SleepWakeController:
    """Runs the low-CPU Soft Sleep listener: clap trigger -> 3s wake-phrase check -> wake HUD."""

    def __init__(
        self,
        config: dict[str, Any],
        stt_engine: STTEngine,
        on_clap_detected: Callable[[int], None] | None = None,
        on_wake_triggered: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self._config = config
        self._cfg = config.get("sleep_wake", {})
        self._stt = stt_engine
        self._on_clap_detected = on_clap_detected
        self._on_wake_triggered = on_wake_triggered
        self._on_status = on_status

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sleeping = False

        self._detector = ClapDetector(
            sample_rate=int(config.get("stt", {}).get("sample_rate", 16000)),
            peak_threshold=float(self._cfg.get("clap_peak_threshold", 0.25)),
            energy_ratio=float(self._cfg.get("clap_energy_ratio", 6.0)),
            highfreq_ratio=float(self._cfg.get("clap_highfreq_ratio", 0.35)),
            clap_mode=str(self._cfg.get("clap_mode", "single_or_double")),
            double_clap_window_sec=float(self._cfg.get("double_clap_window_sec", 0.85)),
        )

    @property
    def is_sleeping(self) -> bool:
        return self._sleeping

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def prepare_soft_sleep(self) -> None:
        """Mark sleep state immediately so hands-free mic pauses while goodbye speech finishes."""
        self._sleeping = True
        self._stop_event.clear()
        self._detector.reset()

    def start_soft_sleep_listener(self, turn_off_now: bool = True) -> None:
        """Start the low-CPU clap + wake-phrase listener (and optionally turn off display now)."""
        if not self._sleeping or self._stop_event.is_set():
            return
        if turn_off_now and bool(self._cfg.get("turn_off_display", True)):
            turn_off_display()
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._listen_loop, name="UltronSoftSleepListener", daemon=True)
        self._thread.start()
        logger.info("ULTRON Soft Sleep acoustic listener active.")

    def enter_soft_sleep(self) -> None:
        """Enter Soft Sleep Mode: turn off display (if enabled) and listen for clap + wake phrase."""
        if self._sleeping and self._thread is not None and self._thread.is_alive():
            return
        self.prepare_soft_sleep()

        if bool(self._cfg.get("turn_off_display", True)):
            # Slight delay so any TTS confirmation finishes cleanly before monitor turns off
            threading.Timer(1.2, self._turn_off_if_still_sleeping).start()

        self.start_soft_sleep_listener(turn_off_now=False)
        logger.info("Entered ULTRON Soft Sleep Mode.")

    def _turn_off_if_still_sleeping(self) -> None:
        if self._sleeping and not self._stop_event.is_set():
            turn_off_display()

    def exit_soft_sleep(self, reason: str = "manual") -> None:
        """Stop Soft Sleep listener and wake display."""
        was_sleeping = self._sleeping
        self._sleeping = False
        self._stop_event.set()
        if was_sleeping:
            wake_display()
            logger.info("Exited ULTRON Soft Sleep Mode (%s).", reason)

    def _emit_status(self, msg: str) -> None:
        if self._on_status:
            try:
                self._on_status(msg)
            except Exception:
                pass

    def _listen_loop(self) -> None:
        try:
            import sounddevice as sd
        except Exception as exc:
            self._emit_status(f"Soft Sleep mic listener unavailable: {exc}")
            return

        sr = self._detector.sample_rate
        block_frames = 512  # 32ms low-CPU frames
        wake_sec = float(self._cfg.get("wake_listen_seconds", 3.5))
        wake_phrases = list(self._cfg.get("wake_phrases", []))
        input_device = self._config.get("stt", {}).get("input_device")
        stream_error_logged = False

        while not self._stop_event.is_set():
            clap_triggered = False
            clap_count = 0
            stt_ready = self._stt.is_model_cached()
            try:
                with sd.InputStream(
                    samplerate=sr,
                    channels=1,
                    dtype="float32",
                    blocksize=block_frames,
                    device=input_device,
                ) as stream:
                    stream_error_logged = False
                    while not self._stop_event.is_set():
                        data, _ = stream.read(block_frames)
                        triggered, count = self._detector.process_frame(data[:, 0])
                        if triggered:
                            if stt_ready or count >= 2:
                                clap_triggered = True
                                clap_count = count
                                break
            except Exception as exc:
                # Recover cleanly if Windows suspends/resumes audio endpoints when laptop wakes up
                if not stream_error_logged:
                    logger.warning("Soft Sleep audio stream interrupted (%s); waiting to reconnect...", exc)
                    stream_error_logged = True
                if self._stop_event.wait(1.0):
                    break
                continue

            if not clap_triggered or self._stop_event.is_set():
                break

            logger.info("Clap detected in Soft Sleep Mode (count=%d). Listening up to %.1fs for wake phrase...", clap_count, wake_sec)
            if self._on_clap_detected:
                try:
                    self._on_clap_detected(clap_count)
                except Exception:
                    pass

            # Brief settle so clap reverb finishes before speech capture begins
            if self._stop_event.wait(0.12):
                break

            # If local STT model is cached, capture wake phrase with smart VAD (tolerates single or double clap)
            if stt_ready:
                audio = self._stt.record_utterance(
                    max_seconds=max(4.5, wake_sec + 1.0),
                    wait_for_speech_timeout=wake_sec,
                    silence_duration_override=0.65,
                    min_voiced_sec=0.35,
                    calibrate_noise=False,
                )
                if self._stop_event.is_set():
                    break
                if audio is not None:
                    result = self._stt.transcribe_audio(audio)
                    heard = result.text if result else ""
                    logger.info("Post-clap heard: %r", heard)
                    if matches_wake_phrase(heard, wake_phrases):
                        self._trigger_wake(heard)
                        return
                    self._emit_status(f"Clap heard, but wake phrase not matched ({heard or 'silence'}). Staying in Soft Sleep.")
            else:
                # Fallback when user hasn't downloaded Whisper weights yet: double clap wakes directly
                self._trigger_wake("double-clap (STT model not cached)")
                return

    def _trigger_wake(self, heard_phrase: str) -> None:
        self._stop_event.set()
        wake_display()
        logger.info("Exited ULTRON Soft Sleep Mode (wake phrase: %s).", heard_phrase)
        # Invoke callback BEFORE clearing _sleeping so wake transition guard engages with zero race window
        if self._on_wake_triggered:
            try:
                self._on_wake_triggered(heard_phrase)
            except Exception as exc:
                logger.error("Wake callback failed: %s", exc)
        self._sleeping = False

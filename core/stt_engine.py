"""100% Local Bilingual (ID/EN) Speech-to-Text engine using faster-whisper (optimized CPU int8)."""

from __future__ import annotations

import collections
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from core.config_loader import resolve_project_path

logger = logging.getLogger("ultron.stt")

BILINGUAL_INITIAL_PROMPT = (
    "Ultron, hello, open holo desk, activate holodesk, close holo desk, start 3D print, "
    "open Chrome, documents, security audit, sleep, wake up, "
    "buka holo desk, desain kostum Ultron, desain rumah, mulai 3D print, "
    "buka dokumen, skripsi, cek keamanan, kirim WhatsApp, email, mode tidur, bangun."
)


@dataclass
class TranscriptionResult:
    text: str
    language: str
    probability: float
    duration_sec: float


@dataclass
class STTStatus:
    available: bool
    model_cached: bool
    mic_available: bool
    model_size: str
    detail: str


class STTEngine:
    """Fast local faster-whisper STT engine with adaptive noise floor, pre-roll buffer, and zero silent downloads."""

    def __init__(
        self,
        config: dict[str, Any],
        level_callback: Callable[[float], None] | None = None,
    ) -> None:
        self._config = config
        self._stt_cfg = config.get("stt", {})
        self._level_callback = level_callback

        self.model_size: str = str(self._stt_cfg.get("model_size", "small"))
        self.device: str = str(self._stt_cfg.get("device", "cpu"))
        self.compute_type: str = str(self._stt_cfg.get("compute_type", "int8"))
        default_threads = max(4, min(8, (os.cpu_count() or 8) // 2))
        self.cpu_threads: int = int(self._stt_cfg.get("cpu_threads", default_threads))
        self.beam_size: int = int(self._stt_cfg.get("beam_size", 1))
        self.default_language: str | None = self._stt_cfg.get("language")
        self.local_files_only: bool = bool(self._stt_cfg.get("local_files_only", True))
        self.sample_rate: int = int(self._stt_cfg.get("sample_rate", 16000))
        self.silence_threshold: float = float(self._stt_cfg.get("silence_threshold", 0.011))
        self.silence_duration_sec: float = float(self._stt_cfg.get("silence_duration_sec", 0.45))
        self.max_record_seconds: float = float(self._stt_cfg.get("max_record_seconds", 9.0))
        self.input_device = self._stt_cfg.get("input_device")
        self.cache_dir: Path = resolve_project_path(self._stt_cfg.get("model_cache_dir", "models/whisper"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._model = None
        self._model_lock = threading.Lock()
        self._cancel_record = threading.Event()

    def is_microphone_available(self) -> bool:
        try:
            import sounddevice as sd

            devices = sd.query_devices()
            if isinstance(devices, dict):
                return devices.get("max_input_channels", 0) > 0
            return any(d.get("max_input_channels", 0) > 0 for d in devices)
        except Exception as exc:
            logger.warning("Microphone check failed: %s", exc)
            return False

    def is_model_cached(self) -> bool:
        """Check whether the configured faster-whisper model exists locally inside cache_dir."""
        model_dir = self.cache_dir / f"faster-whisper-{self.model_size}"
        if (model_dir / "model.bin").is_file():
            return True
        for candidate in self.cache_dir.rglob("model.bin"):
            if self.model_size.lower() in str(candidate).lower():
                return True
        return False

    def get_status(self) -> STTStatus:
        mic_ok = self.is_microphone_available()
        cached = self.is_model_cached()
        try:
            import faster_whisper  # noqa: F401

            pkg_ok = True
        except Exception:
            pkg_ok = False

        if not pkg_ok:
            return STTStatus(False, False, mic_ok, self.model_size, "faster-whisper not installed")
        if not mic_ok:
            return STTStatus(False, cached, False, self.model_size, "No microphone detected")
        if not cached:
            return STTStatus(
                False,
                False,
                True,
                self.model_size,
                f"Model '{self.model_size}' not cached locally (run --download-stt-model)",
            )
        return STTStatus(True, True, True, self.model_size, f"Ready ({self.model_size}, CPU int8)")

    def _resolve_local_model_path(self) -> str | None:
        direct_dir = self.cache_dir / f"faster-whisper-{self.model_size}"
        if (direct_dir / "model.bin").is_file():
            return str(direct_dir)
        for candidate in self.cache_dir.rglob("model.bin"):
            if self.model_size.lower() in str(candidate).lower():
                return str(candidate.parent)
        return None

    def load_model(self) -> bool:
        """Load the local faster-whisper model into RAM (strictly offline when local_files_only=True)."""
        with self._model_lock:
            if self._model is not None:
                return True
            try:
                from faster_whisper import WhisperModel

                local_path = self._resolve_local_model_path()
                if self.local_files_only and local_path is None:
                    logger.info(
                        "Whisper model '%s' not found in %s (local_files_only=True).",
                        self.model_size,
                        self.cache_dir,
                    )
                    return False

                model_arg = local_path if local_path else self.model_size
                logger.info(
                    "Loading local faster-whisper '%s' (device=%s, compute=%s, threads=%d)...",
                    model_arg,
                    self.device,
                    self.compute_type,
                    self.cpu_threads,
                )
                self._model = WhisperModel(
                    model_arg,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads,
                    download_root=str(self.cache_dir),
                    local_files_only=self.local_files_only,
                )
                logger.info("Local faster-whisper model preloaded and ready.")
                return True
            except Exception as exc:
                logger.error("Failed to load faster-whisper model: %s", exc)
                self._model = None
                return False

    def download_model_explicit(self) -> tuple[bool, str]:
        """Explicitly download the local faster-whisper model into models/whisper/ on user request."""
        try:
            from faster_whisper import download_model

            target_dir = self.cache_dir / f"faster-whisper-{self.model_size}"
            target_dir.mkdir(parents=True, exist_ok=True)
            logger.info("User triggered explicit download of faster-whisper '%s' to %s", self.model_size, target_dir)
            downloaded_path = download_model(self.model_size, output_dir=str(target_dir))
            logger.info("Downloaded faster-whisper model to %s", downloaded_path)
            with self._model_lock:
                self._model = None
            loaded = self.load_model()
            if loaded:
                return True, f"Local STT model '{self.model_size}' downloaded and ready."
            return False, f"Model downloaded to {downloaded_path}, but failed to load."
        except Exception as exc:
            logger.error("Explicit STT model download failed: %s", exc)
            return False, f"Failed to download STT model '{self.model_size}': {exc}"

    def cancel_recording(self) -> None:
        self._cancel_record.set()

    def record_utterance(
        self,
        max_seconds: float | None = None,
        wait_for_speech_timeout: float = 5.5,
        silence_duration_override: float | None = None,
        min_voiced_sec: float = 0.0,
        calibrate_noise: bool = True,
    ) -> np.ndarray | None:
        """Capture mono 16kHz speech with adaptive noise calibration, pre-roll buffer, and fast end-of-speech."""
        import sounddevice as sd

        self._cancel_record.clear()
        max_sec = float(max_seconds or self.max_record_seconds)
        silence_stop_sec = float(
            self.silence_duration_sec if silence_duration_override is None else silence_duration_override
        )
        block_frames = int(self.sample_rate * 0.04)  # 40ms responsive frames
        chunk_sec = block_frames / float(self.sample_rate)

        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=7)  # ~280ms pre-roll
        speech_chunks: list[np.ndarray] = []

        speech_started = False
        silence_elapsed = 0.0
        total_elapsed = 0.0
        speech_elapsed = 0.0
        voiced_elapsed = 0.0

        # Adaptive ambient noise calibration over first 3 frames (~120ms) when enabled
        calib_rms: list[float] = []
        dynamic_threshold = self.silence_threshold

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_frames,
                device=self.input_device,
            ) as stream:
                while not self._cancel_record.is_set() and total_elapsed < max_sec:
                    data, _overflowed = stream.read(block_frames)
                    mono = data[:, 0].copy()
                    rms = float(np.sqrt(np.mean(mono * mono))) if len(mono) else 0.0
                    self._emit_level(min(1.0, rms * 14.0))
                    total_elapsed += chunk_sec

                    if not speech_started:
                        pre_roll.append(mono)
                        if calibrate_noise and len(calib_rms) < 3:
                            calib_rms.append(rms)
                            if len(calib_rms) == 3:
                                ambient = float(np.median(calib_rms))
                                dynamic_threshold = max(self.silence_threshold * 0.8, min(0.035, ambient * 2.4 + 0.004))
                            continue

                        if rms >= dynamic_threshold:
                            speech_started = True
                            silence_elapsed = 0.0
                            speech_chunks.extend(pre_roll)
                            speech_elapsed += len(pre_roll) * chunk_sec
                            voiced_elapsed += chunk_sec
                        elif total_elapsed >= wait_for_speech_timeout:
                            break
                    else:
                        speech_chunks.append(mono)
                        speech_elapsed += chunk_sec
                        if rms >= dynamic_threshold * 0.75:
                            silence_elapsed = 0.0
                            voiced_elapsed += chunk_sec
                        else:
                            silence_elapsed += chunk_sec
                            if (
                                silence_elapsed >= silence_stop_sec
                                and speech_elapsed >= 0.35
                                and voiced_elapsed >= min_voiced_sec
                            ):
                                break
        except Exception as exc:
            logger.error("Microphone recording failed: %s", exc)
            self._emit_level(0.0)
            return None
        finally:
            self._emit_level(0.0)

        if self._cancel_record.is_set() or not speech_chunks or not speech_started:
            return None

        # Trim excess trailing silence (leave ~160ms padding so final consonants stay crisp)
        keep_tail = max(1, int(0.16 / chunk_sec))
        silent_tail_chunks = int(silence_elapsed / chunk_sec)
        trim_count = max(0, silent_tail_chunks - keep_tail)
        if trim_count > 0 and len(speech_chunks) > trim_count + 4:
            speech_chunks = speech_chunks[:-trim_count]

        return np.concatenate(speech_chunks).astype(np.float32)

    def record_fixed_window(self, duration_sec: float) -> np.ndarray | None:
        """Capture a fixed-duration audio window (used after clap detection for wake phrases)."""
        import sounddevice as sd

        self._cancel_record.clear()
        total_frames = max(1600, int(self.sample_rate * duration_sec))
        block_frames = int(self.sample_rate * 0.04)
        chunks: list[np.ndarray] = []
        captured = 0
        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_frames,
                device=self.input_device,
            ) as stream:
                while captured < total_frames and not self._cancel_record.is_set():
                    data, _ = stream.read(block_frames)
                    mono = data[:, 0].copy()
                    rms = float(np.sqrt(np.mean(mono * mono)))
                    self._emit_level(min(1.0, rms * 14.0))
                    chunks.append(mono)
                    captured += len(mono)
        except Exception as exc:
            logger.error("Fixed-window capture failed: %s", exc)
            return None
        finally:
            self._emit_level(0.0)

        if not chunks:
            return None
        return np.concatenate(chunks).astype(np.float32)

    def transcribe_audio(
        self,
        audio: np.ndarray,
        language: str | None = None,
    ) -> TranscriptionResult | None:
        """Fast single-pass local faster-whisper transcription (beam=1, temp=0, no fallback loops)."""
        if audio is None or len(audio) < int(self.sample_rate * 0.2):
            return None

        if not self.load_model() or self._model is None:
            return None

        t0 = time.monotonic()
        lang_arg = language if language is not None else self.default_language
        try:
            segments, info = self._model.transcribe(
                audio,
                language=lang_arg,
                beam_size=self.beam_size,
                best_of=1,
                temperature=0.0,
                without_timestamps=True,
                condition_on_previous_text=False,
                max_new_tokens=64,
                vad_filter=False,
                initial_prompt=BILINGUAL_INITIAL_PROMPT,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
            detected_lang = getattr(info, "language", None) or "en"
            prob = float(getattr(info, "language_probability", 0.0) or 0.0)
            elapsed = time.monotonic() - t0
            logger.info("STT transcribed in %.2fs [%s %.0f%%]: %s", elapsed, detected_lang, prob * 100, text)
            return TranscriptionResult(
                text=text,
                language=detected_lang,
                probability=prob,
                duration_sec=elapsed,
            )
        except Exception as exc:
            logger.error("STT transcription error: %s", exc)
            return None

    def listen_and_transcribe(self, language: str | None = None) -> TranscriptionResult | None:
        audio = self.record_utterance()
        if audio is None:
            return None
        return self.transcribe_audio(audio, language=language)

    def _emit_level(self, level: float) -> None:
        if self._level_callback:
            try:
                self._level_callback(float(np.clip(level, 0.0, 1.0)))
            except Exception:
                pass

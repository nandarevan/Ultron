"""100% Local Offline Text-to-Speech (TTS) with fast vectorized Ultron Robotic DSP Filter."""

from __future__ import annotations

import io
import logging
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import signal

logger = logging.getLogger("ultron.tts")


def _tighten_speech_pauses(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Trim dead leading/trailing SAPI5 silence and shorten long intra-sentence pauses."""
    if len(audio) < 512:
        return audio
    frame = max(64, int(sample_rate * 0.015))  # 15ms frames
    n_frames = len(audio) // frame
    if n_frames < 4:
        return audio

    reshaped = audio[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(reshaped * reshaped, axis=1))
    peak = float(np.max(rms)) if len(rms) else 0.0
    if peak < 1e-5:
        return audio

    thresh = max(0.008, peak * 0.045)
    active = rms >= thresh
    active_idx = np.flatnonzero(active)
    if len(active_idx) == 0:
        return audio

    # Trim dead leading/trailing SAPI5 padding (keep ~25ms margin)
    start_f = max(0, int(active_idx[0]) - 2)
    end_f = min(n_frames, int(active_idx[-1]) + 2)

    # Cap long internal pauses to ~150ms (10 frames) for natural, unhurried cadence
    max_gap_frames = 10
    kept_frames: list[np.ndarray] = []
    silent_run = 0
    for f_idx in range(start_f, end_f):
        if active[f_idx]:
            silent_run = 0
            kept_frames.append(reshaped[f_idx])
        else:
            silent_run += 1
            if silent_run <= max_gap_frames:
                kept_frames.append(reshaped[f_idx])

    if not kept_frames:
        return audio
    return np.concatenate(kept_frames).astype(np.float32)


def _phase_vocoder_time_stretch(audio: np.ndarray, rate: float, sample_rate: int) -> np.ndarray:
    """Vectorized STFT phase vocoder time-stretch without altering pitch (crisp 512-pt window)."""
    if abs(rate - 1.0) < 1e-3 or len(audio) < 512:
        return audio

    n_fft = 512
    hop = n_fft // 4
    _, _, stft_mat = signal.stft(audio, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)

    n_bins, n_frames = stft_mat.shape
    if n_frames < 3:
        return audio

    time_steps = np.arange(0.0, n_frames - 1, rate, dtype=np.float64)
    if len(time_steps) < 2:
        return audio

    idx = np.floor(time_steps).astype(np.int64)
    idx_next = np.minimum(idx + 1, n_frames - 1)
    frac = (time_steps - idx)[np.newaxis, :]

    c0 = stft_mat[:, idx]
    c1 = stft_mat[:, idx_next]

    mag = (1.0 - frac) * np.abs(c0) + frac * np.abs(c1)
    phase_advance = (2.0 * np.pi * hop * np.arange(n_bins, dtype=np.float64) / n_fft)[:, np.newaxis]

    dphi = np.angle(c1) - np.angle(c0) - phase_advance
    dphi -= 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
    true_freq = phase_advance + dphi

    # Vectorized cumulative phase accumulation (replaces Python per-frame loop)
    phase_acc = np.empty_like(true_freq)
    phase_acc[:, 0] = np.angle(stft_mat[:, 0])
    if true_freq.shape[1] > 1:
        phase_acc[:, 1:] = phase_acc[:, 0:1] + np.cumsum(true_freq[:, :-1], axis=1)

    stretched = mag * np.exp(1j * phase_acc)
    _, reconstructed = signal.istft(stretched, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
    return reconstructed.astype(np.float32)


def apply_ultron_dsp(
    samples: np.ndarray,
    sample_rate: int,
    dsp_cfg: dict[str, Any] | None = None,
    volume: float = 0.95,
) -> np.ndarray:
    """Apply pitch-down, metallic comb resonance, and subtle robotic modulation for Ultron voice."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) < 64:
        return audio

    cfg = dsp_cfg or {}
    if not cfg.get("enabled", True):
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            audio = audio * (min(max(volume, 0.1), 1.0) / peak) * 0.9
        return np.clip(audio, -1.0, 1.0).astype(np.float32)

    semitones = float(cfg.get("pitch_shift_semitones", -2.2))
    tempo_mult = float(np.clip(cfg.get("tempo_multiplier", 1.0), 0.85, 1.35))
    metallic_mix = float(np.clip(cfg.get("metallic_mix", 0.26), 0.0, 0.7))
    comb_delay_ms = float(np.clip(cfg.get("comb_delay_ms", 4.8), 2.0, 18.0))
    comb_feedback = float(np.clip(cfg.get("comb_feedback", 0.34), 0.0, 0.75))
    ring_hz = float(np.clip(cfg.get("ring_mod_hz", 56.0), 20.0, 140.0))
    ring_mix = float(np.clip(cfg.get("ring_mod_mix", 0.10), 0.0, 0.35))

    # 1. Pitch shift down + brisk tempo tightening in a single vectorized phase-vocoder + resample pass
    if abs(semitones) >= 0.25 or abs(tempo_mult - 1.0) >= 0.02:
        orig_len = len(audio)
        pitch_factor = float(2.0 ** (semitones / 12.0))
        target_len = max(64, int(round(orig_len / tempo_mult)))
        stretch_rate = tempo_mult / pitch_factor
        stretched = _phase_vocoder_time_stretch(audio, rate=stretch_rate, sample_rate=sample_rate)
        x_old = np.linspace(0.0, 1.0, num=len(stretched), dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num=target_len, dtype=np.float64)
        audio = np.interp(x_new, x_old, stretched).astype(np.float32)

    # 2. Subtle metallic comb-filter resonance
    delay_samples = max(16, int(sample_rate * comb_delay_ms / 1000.0))
    if metallic_mix > 0.0 and delay_samples < len(audio):
        a_coeffs = np.zeros(delay_samples + 1, dtype=np.float64)
        a_coeffs[0] = 1.0
        a_coeffs[delay_samples] = -comb_feedback
        comb_out = signal.lfilter([1.0], a_coeffs, audio.astype(np.float64)).astype(np.float32)
        comb_peak = float(np.max(np.abs(comb_out))) + 1e-6
        dry_peak = float(np.max(np.abs(audio))) + 1e-6
        comb_out = comb_out * (dry_peak / comb_peak)
        audio = (1.0 - metallic_mix) * audio + metallic_mix * comb_out

    # 3. Subtle low-frequency synthetic harmonic ring modulation
    if ring_mix > 0.0:
        t = np.arange(len(audio), dtype=np.float32) / float(sample_rate)
        mod = np.sin(2.0 * np.pi * ring_hz * t)
        audio = (1.0 - ring_mix) * audio + ring_mix * (audio * mod)

    # 4. Clean high-pass at 70Hz + gentle saturation warmth + peak normalization
    if sample_rate >= 8000:
        nyq = sample_rate * 0.5
        hp_norm = min(70.0 / nyq, 0.45)
        b_hp, a_hp = signal.butter(2, hp_norm, btype="highpass")
        audio = signal.lfilter(b_hp, a_hp, audio).astype(np.float32)

    peak = float(np.max(np.abs(audio)))
    if peak > 1e-6:
        audio = audio / peak
        audio = np.tanh(audio * 1.25) / np.tanh(1.25)
        audio *= float(np.clip(volume, 0.1, 1.0)) * 0.92

    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def _read_wav_as_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, framerate


def _write_float32_wav(wav_path: Path, samples: np.ndarray, sample_rate: int) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _split_sentences(text: str) -> list[str]:
    """Keep normal replies as one continuous audio clip (zero inter-sentence gap); only split long paragraphs."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= 420:
        return [cleaned]
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [p.strip() for p in parts if p.strip()]


class TTSEngine:
    """Low-latency local TTS engine reusing a persistent SAPI5 voice with vectorized Ultron DSP."""

    def __init__(
        self,
        config: dict[str, Any],
        level_callback: Callable[[float], None] | None = None,
        state_callback: Callable[[bool], None] | None = None,
    ) -> None:
        self._config = config
        self._tts_cfg = config.get("tts", {})
        self._dsp_cfg = self._tts_cfg.get("ultron_dsp", {})
        self._level_callback = level_callback
        self._state_callback = state_callback

        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_playback = threading.Event()
        self._shutdown_event = threading.Event()
        self._speaking = False
        self._active_wav_buf: bytes | None = None
        self._backend_name = self._detect_backend()
        self._worker_voice = None
        self._worker = threading.Thread(target=self._worker_loop, name="UltronTTSWorker", daemon=True)
        self._worker.start()

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def is_busy(self) -> bool:
        """True if audio is currently playing OR utterances are queued/in-flight."""
        return self._speaking or self._queue.unfinished_tasks > 0

    def wait_until_idle(self, timeout: float = 8.0, stop_event: threading.Event | None = None) -> bool:
        """Block until all queued/active speech finishes or timeout/stop_event fires."""
        deadline = time.monotonic() + max(0.1, float(timeout))
        while self.is_busy and time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                return False
            time.sleep(0.05)
        return not self.is_busy

    def _detect_backend(self) -> str:
        requested = str(self._tts_cfg.get("engine", "auto")).lower()
        piper_model = str(self._tts_cfg.get("piper_model_path", "")).strip()
        if requested in ("piper", "auto") and piper_model and Path(piper_model).is_file():
            return "piper+dsp"
        return "sapi5+dsp"

    def speak(self, text: str, interrupt: bool = False) -> None:
        """Queue text to be spoken asynchronously by ULTRON."""
        clean = (text or "").strip()
        if not clean:
            return
        if interrupt:
            self.stop()
        for sentence in _split_sentences(clean):
            self._queue.put(sentence)

    def stop(self) -> None:
        """Stop current speech playback and clear queued utterances."""
        self._stop_playback.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

    def shutdown(self) -> None:
        self._shutdown_event.set()
        self.stop()
        self._queue.put(None)

    def _init_persistent_sapi_voice(self) -> Any | None:
        try:
            import comtypes.client

            voice = comtypes.client.CreateObject("SAPI.SpVoice")
            prefs = [p.lower() for p in self._tts_cfg.get("voice_preference", ["david", "mark"])]
            try:
                voices = voice.GetVoices()
                selected_voice = None
                for pref in prefs:
                    for i in range(voices.Count):
                        v = voices.Item(i)
                        desc = str(v.GetDescription()).lower()
                        if pref in desc:
                            selected_voice = v
                            break
                    if selected_voice is not None:
                        break
                if selected_voice is not None:
                    voice.Voice = selected_voice
            except Exception as voice_exc:
                logger.debug("SAPI5 voice enumeration skipped (%s); using default voice.", voice_exc)

            wpm = int(self._tts_cfg.get("rate", 170))
            sapi_rate = int(np.clip(round((wpm - 175) / 20.0), -6, 6))
            voice.Rate = sapi_rate
            voice.Volume = int(np.clip(float(self._tts_cfg.get("volume", 0.95)) * 100, 10, 100))
            return voice
        except Exception as exc:
            logger.debug("Persistent SAPI5 voice init deferred: %s", exc)
            return None

    def _worker_loop(self) -> None:
        com_initialized = False
        try:
            import comtypes

            comtypes.CoInitialize()
            com_initialized = True
            self._worker_voice = self._init_persistent_sapi_voice()
        except Exception as exc:
            logger.debug("COM initialization skipped/failed: %s", exc)

        try:
            while not self._shutdown_event.is_set():
                text = self._queue.get()
                if text is None:
                    self._queue.task_done()
                    break
                self._stop_playback.clear()
                try:
                    self._speak_blocking(text)
                except Exception as exc:
                    logger.error("TTS synthesis/playback failed: %s", exc)
                finally:
                    if self._queue.empty() or self._stop_playback.is_set():
                        self._set_speaking(False)
                        self._emit_level(0.0)
                    self._queue.task_done()
        finally:
            self._worker_voice = None
            if com_initialized:
                try:
                    import comtypes

                    comtypes.CoUninitialize()
                except Exception:
                    pass

    def _set_speaking(self, speaking: bool) -> None:
        self._speaking = speaking
        if self._state_callback:
            try:
                self._state_callback(speaking)
            except Exception:
                pass

    def _emit_level(self, level: float) -> None:
        if self._level_callback:
            try:
                self._level_callback(float(np.clip(level, 0.0, 1.0)))
            except Exception:
                pass

    def _speak_blocking(self, text: str) -> None:
        self._set_speaking(True)
        with tempfile.TemporaryDirectory(prefix="ultron_tts_") as tmpdir:
            raw_wav = Path(tmpdir) / "raw.wav"
            synthesized = False

            if self._backend_name.startswith("piper"):
                synthesized = self._synthesize_piper(text, raw_wav)

            if not synthesized:
                synthesized = self._synthesize_sapi5(text, raw_wav, reuse_voice=self._worker_voice)

            if not synthesized or not raw_wav.exists() or raw_wav.stat().st_size < 100:
                logger.warning("Local TTS failed to generate audio file.")
                return

            if self._stop_playback.is_set():
                return

            samples, sr = _read_wav_as_float32(raw_wav)
            samples = _tighten_speech_pauses(samples, sr)
            processed = apply_ultron_dsp(
                samples,
                sr,
                dsp_cfg=self._dsp_cfg,
                volume=float(self._tts_cfg.get("volume", 0.95)),
            )
            self._play_audio_samples(processed, sr, Path(tmpdir) / "ultron.wav")

    def _synthesize_piper(self, text: str, output_wav: Path) -> bool:
        model_path = str(self._tts_cfg.get("piper_model_path", "")).strip()
        if not model_path or not Path(model_path).is_file():
            return False
        try:
            proc = subprocess.run(
                ["piper", "--model", model_path, "--output_file", str(output_wav)],
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=20,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return proc.returncode == 0 and output_wav.exists()
        except Exception as exc:
            logger.warning("Piper TTS unavailable (%s); falling back to Windows SAPI5.", exc)
            return False

    def _synthesize_sapi5(self, text: str, output_wav: Path, reuse_voice: Any | None = None) -> bool:
        """Synthesize offline speech via native Windows SAPI5 COM directly to a WAV file."""
        com_init = False
        try:
            import comtypes
            import comtypes.client

            if reuse_voice is None:
                comtypes.CoInitialize()
                com_init = True
                voice = self._init_persistent_sapi_voice()
                if voice is None:
                    raise RuntimeError("Could not create SAPI.SpVoice")
            else:
                voice = reuse_voice

            stream = comtypes.client.CreateObject("SAPI.SpFileStream")
            stream.Open(str(output_wav), 3, False)
            try:
                voice.AudioOutputStream = stream
                voice.Speak(text, 0)
            finally:
                stream.Close()
            return output_wav.exists()
        except Exception as exc:
            logger.warning("Direct SAPI5 synthesis failed (%s); attempting pyttsx3 fallback.", exc)
            return self._synthesize_pyttsx3(text, output_wav)
        finally:
            if com_init:
                try:
                    import comtypes

                    comtypes.CoUninitialize()
                except Exception:
                    pass

    def _synthesize_pyttsx3(self, text: str, output_wav: Path) -> bool:
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", int(self._tts_cfg.get("rate", 170)))
            engine.setProperty("volume", float(self._tts_cfg.get("volume", 0.95)))
            engine.save_to_file(text, str(output_wav))
            engine.runAndWait()
            return output_wav.exists()
        except Exception as exc:
            logger.error("pyttsx3 fallback also failed: %s", exc)
            return False

    def _play_audio_samples(self, samples: np.ndarray, sample_rate: int, fallback_wav: Path) -> None:
        # Add brief lead-in + drain tail silence so hardware never clips start/end syllables
        lead = np.zeros(int(sample_rate * 0.02), dtype=np.float32)
        tail = np.zeros(int(sample_rate * 0.16), dtype=np.float32)
        padded = np.concatenate([lead, samples, tail]).astype(np.float32)

        # On Windows, play the entire PCM WAV directly via native Windows kernel audio mixer (winsound SND_MEMORY).
        # Playback runs 100% outside Python's GIL, so 3D rendering / MediaPipe / Whisper NEVER stutter the voice!
        if os.name == "nt":
            try:
                import winsound

                pcm = (np.clip(padded, -1.0, 1.0) * 32767.0).astype(np.int16)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sample_rate)
                    wf.writeframes(pcm.tobytes())
                wav_bytes = buf.getvalue()
                # Keep explicit reference alive on self while OS async kernel audio reads buffer
                self._active_wav_buf = wav_bytes

                step = max(1, int(sample_rate * 0.04))
                env: list[float] = []
                for idx in range(0, len(padded), step):
                    seg = padded[idx : idx + step]
                    env.append(min(1.0, float(np.sqrt(np.mean(seg * seg))) * 3.8))

                duration = len(padded) / float(sample_rate)
                winsound.PlaySound(wav_bytes, winsound.SND_MEMORY | winsound.SND_ASYNC)
                t0 = time.monotonic()
                while not self._stop_playback.is_set():
                    elapsed = time.monotonic() - t0
                    if elapsed >= duration + 0.04:
                        break
                    if env:
                        self._emit_level(env[min(len(env) - 1, int(elapsed / 0.04))])
                    time.sleep(0.035)
                if self._stop_playback.is_set():
                    winsound.PlaySound(None, winsound.SND_PURGE)
                self._emit_level(0.0)
                return
            except Exception as exc:
                logger.warning("Native winsound memory playback failed (%s); falling back to sounddevice.", exc)

        try:
            import sounddevice as sd

            block_size = max(512, int(sample_rate * 0.075))
            with sd.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                latency="high",
            ) as stream:
                for start in range(0, len(padded), block_size):
                    if self._stop_playback.is_set():
                        break
                    chunk = padded[start : start + block_size]
                    rms = float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0
                    self._emit_level(min(1.0, rms * 3.8))
                    stream.write(chunk.reshape(-1, 1))
            return
        except Exception as exc:
            logger.warning("sounddevice playback failed (%s); falling back to winsound file.", exc)

        try:
            import winsound

            _write_float32_wav(fallback_wav, samples, sample_rate)
            self._emit_level(0.55)
            winsound.PlaySound(str(fallback_wav), winsound.SND_FILENAME)
        except Exception as exc:
            logger.error("winsound fallback failed: %s", exc)

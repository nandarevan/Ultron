"""ULTRON Local AI Assistant — Main Entry Point & Thread-Safe Orchestrator."""

from __future__ import annotations

import argparse
import logging
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QApplication

from core.config_loader import load_config, setup_logging
from core.holo_blueprints import generate_custom_blueprint_via_ollama, get_preset_blueprint
from core.llm_router import LLMRouter, OllamaHealth
from core.safety_guard import PendingConfirmation, SafetyGuard
from core.sleep_wake import SleepWakeController, trigger_windows_os_sleep, wake_display
from core.stt_engine import STTEngine, STTStatus
from core.tts_engine import TTSEngine
from tools.browser_tools import get_active_chrome_url, open_url, web_search
from tools.email_tools import EmailTools
from tools.security_audit import (
    create_bug_bounty_report_draft,
    format_audit_report,
    run_passive_security_audit,
    save_audit_report_markdown,
)
from tools.system_tools import (
    SystemMetrics,
    format_metrics_summary,
    get_system_metrics,
    hide_acer_quickpanel,
    launch_application,
    open_resolved_path,
    resolve_application,
    resolve_file_or_folder,
    restore_acer_quickpanel,
)
from tools.whatsapp_tools import WhatsAppTools
from ui.dashboard import UltronDashboard

logger = logging.getLogger("ultron.main")

_WHISPER_NOISE_PHRASES = frozenset(
    {
        "thank you",
        "thanks for watching",
        "thank you for watching",
        "subscribe",
        "you",
        "bye",
        "terima kasih",
        "terima kasih sudah menonton",
        "subtitles by",
    }
)


def is_valid_handsfree_utterance(text: str) -> bool:
    """Filter empty noise or common Whisper silence hallucinations during hands-free Holo-Desk listening."""
    cleaned = re.sub(r"[^\w\s]", "", (text or "").lower()).strip()
    if len(cleaned) < 2:
        return False
    if cleaned in _WHISPER_NOISE_PHRASES:
        return False
    return True


class UltronController(QObject):
    """Coordinates HUD events, local Ollama intent routing, Voice I/O, SafetyGuard, and tools."""

    sig_log = Signal(str, str)
    sig_core_state = Signal(str)
    sig_voice_mode = Signal(str)
    sig_audio_level = Signal(float)
    sig_metrics = Signal(object)
    sig_ollama_health = Signal(object)
    sig_stt_status = Signal(object)
    sig_listening = Signal(bool)
    sig_soft_sleep = Signal(bool)
    sig_show_confirm = Signal(object)
    sig_clear_confirm = Signal()
    sig_holodesk_open = Signal(object)
    sig_holodesk_assist = Signal(str)
    sig_holodesk_pose_studio = Signal()
    sig_holodesk_pose = Signal(str)
    sig_holodesk_flight = Signal(str)
    sig_holodesk_print = Signal()
    sig_holodesk_save = Signal()
    sig_holodesk_msg = Signal(str)
    sig_holodesk_close = Signal()

    def __init__(self, config: dict[str, Any], dashboard: UltronDashboard, no_greeting: bool = False) -> None:
        super().__init__()
        self.config = config
        self.dashboard = dashboard
        self._no_greeting = no_greeting

        self.guard = SafetyGuard(config)
        self.router = LLMRouter(config)
        self.email_tools = EmailTools(config)
        self.whatsapp_tools = WhatsAppTools(config)

        self.tts = TTSEngine(
            config,
            level_callback=lambda lvl: self.sig_audio_level.emit(lvl),
            state_callback=self._on_tts_state_changed,
        )
        self.stt = STTEngine(
            config,
            level_callback=lambda lvl: self.sig_audio_level.emit(lvl),
        )
        self.sleep_wake = SleepWakeController(
            config,
            stt_engine=self.stt,
            on_clap_detected=self._on_clap_detected,
            on_wake_triggered=self._on_wake_triggered,
            on_status=lambda msg: self.sig_log.emit("SYSTEM", msg),
        )

        self._busy_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._listening_active = False
        self._downloading_stt = False
        self._last_ollama_health: OllamaHealth | None = None

        # Hands-free always-on microphone state
        self._handsfree_stop = threading.Event()
        self._handsfree_muted = False
        self._handsfree_thread: threading.Thread | None = None
        self._wake_transition_active = False

        self._connect_signals()

        # Lightweight local telemetry timer (CPU/RAM/GPU display only — executes zero tasks)
        self._metrics_timer = QTimer(self)
        self._metrics_timer.timeout.connect(self._poll_metrics_async)
        self._metrics_timer.start(2500)

    def _connect_signals(self) -> None:
        # Controller -> HUD
        self.sig_log.connect(self.dashboard.append_log)
        self.sig_core_state.connect(self.dashboard.core_widget.set_state)
        self.sig_voice_mode.connect(self.dashboard.set_voice_button_mode)
        self.sig_audio_level.connect(self.dashboard.core_widget.set_audio_level)
        self.sig_audio_level.connect(self.dashboard.holodesk.set_audio_level)
        self.sig_metrics.connect(self.dashboard.update_metrics)
        self.sig_ollama_health.connect(self.dashboard.update_ollama_health)
        self.sig_stt_status.connect(self.dashboard.update_stt_status)
        self.sig_listening.connect(self.dashboard.set_listening_state)
        self.sig_soft_sleep.connect(self.dashboard.set_soft_sleep_state)
        self.sig_show_confirm.connect(self.dashboard.show_confirmation)
        self.sig_clear_confirm.connect(self.dashboard.clear_confirmation)
        self.sig_holodesk_open.connect(self.dashboard.open_holodesk)
        self.sig_holodesk_assist.connect(self._on_holodesk_assist_slot)
        self.sig_holodesk_pose_studio.connect(self.dashboard.holodesk.enter_pose_studio)
        self.sig_holodesk_pose.connect(self.dashboard.holodesk.select_pose)
        self.sig_holodesk_flight.connect(self.dashboard.holodesk.select_flight_motion)
        self.sig_holodesk_print.connect(self._on_holodesk_print_slot)
        self.sig_holodesk_save.connect(self._on_holodesk_save_slot)
        self.sig_holodesk_msg.connect(self.dashboard.holodesk.set_copilot_message)
        self.sig_holodesk_close.connect(self.dashboard.close_holodesk)

        # HUD -> Controller
        self.dashboard.command_submitted.connect(self.handle_user_command)
        self.dashboard.voice_toggle_requested.connect(self.toggle_voice_listening)
        self.dashboard.stop_speech_requested.connect(self.tts.stop)
        self.dashboard.soft_sleep_toggle_requested.connect(self.toggle_soft_sleep)
        self.dashboard.download_stt_requested.connect(self.start_stt_download)
        self.dashboard.refresh_ollama_requested.connect(self.refresh_status_async)
        self.dashboard.model_selected.connect(self._on_model_selected)
        self.dashboard.confirmation_decided.connect(self.handle_confirmation_decision)
        self.dashboard.holodesk_toggle_requested.connect(self.toggle_holodesk)
        self.dashboard.holodesk_state_changed.connect(self._on_holodesk_state_changed)
        self.dashboard.holodesk.status_event.connect(lambda m: self.sig_log.emit("TOOL", m))
        self.dashboard.holodesk.speak_requested.connect(lambda s: self.tts.speak(s, interrupt=True))
        self.dashboard.holodesk.speak_queued.connect(lambda s: self.tts.speak(s, interrupt=False))

    def start(self) -> None:
        """Run startup local checks, preload local STT + Ollama in background, and speak greeting."""
        greeting = str(
            self.config.get("assistant", {}).get(
                "startup_greeting",
                "Welcome, Boss. Ultron is online and ready to conquer the world.",
            )
        )
        self.sig_log.emit("SYSTEM", f"Ultron online with local Ollama ({self.router.active_model}).")
        self.sig_log.emit("ULTRON", greeting)
        self.refresh_status_async(warmup=True)
        self._poll_metrics_async()
        if not self._no_greeting:
            self.tts.speak(greeting)

    def shutdown(self) -> None:
        self._metrics_timer.stop()
        self._stop_handsfree_mic()
        self.dashboard.close_holodesk()
        self.sleep_wake.exit_soft_sleep(reason="shutdown")
        self.stt.cancel_recording()
        self.tts.shutdown()
        # Cleanly restore Acer QuickPanel overlay when ULTRON closes
        restore_acer_quickpanel()

    def _on_holodesk_state_changed(self, opened: bool) -> None:
        if opened:
            if self.config.get("holodesk", {}).get("hide_acer_quickpanel", True):
                for delay_ms in (400, 1200, 2500):
                    QTimer.singleShot(delay_ms, hide_acer_quickpanel)
            if not self._handsfree_muted:
                self._start_handsfree_mic()

    def _start_handsfree_mic(self) -> None:
        """Start unified always-on hands-free voice listening across Main HUD and Holo-Desk."""
        status = self.stt.get_status()
        if not status.available:
            self.sig_voice_mode.emit("muted")
            return
        if self._handsfree_thread is not None and self._handsfree_thread.is_alive():
            return

        self._handsfree_stop.clear()
        self._handsfree_thread = threading.Thread(
            target=self._handsfree_mic_loop,
            name="UltronHandsFreeMic",
            daemon=True,
        )
        self._handsfree_thread.start()
        logger.info("ULTRON always-on hands-free microphone started.")

    def _stop_handsfree_mic(self) -> None:
        self._handsfree_stop.set()
        self.stt.cancel_recording()
        self._listening_active = False

    def _handsfree_mic_loop(self) -> None:
        """Continuously listen across Main HUD and Holo-Desk; pauses during Ultron speech, mute, or Soft Sleep."""
        # Preload local Whisper weights cleanly before entering listen loop
        self.stt.load_model()
        time.sleep(0.35)

        while not self._handsfree_stop.is_set():
            if self._handsfree_muted:
                self.sig_voice_mode.emit("muted")
                self.sig_core_state.emit("STANDBY")
                time.sleep(0.15)
                continue

            if self.sleep_wake.is_sleeping or self._wake_transition_active:
                time.sleep(0.15)
                continue

            # Pause mic during active 3D print/save animation & menu return so Whisper never competes with TTS audio
            if self.dashboard.is_holodesk_open() and self.dashboard.holodesk.is_saving_or_transitioning():
                time.sleep(0.15)
                continue

            # Pause listening while Ultron is speaking/queued + 400ms acoustic decay so Ultron never hears himself!
            if self.tts.is_busy:
                self.sig_voice_mode.emit("speaking")
                self.sig_core_state.emit("SPEAKING")
                while self.tts.is_busy and not self._handsfree_stop.is_set():
                    time.sleep(0.08)
                for _ in range(5):
                    if self._handsfree_stop.is_set() or self.tts.is_busy:
                        break
                    time.sleep(0.08)
                continue

            if self._busy_lock.locked():
                time.sleep(0.1)
                continue

            self._listening_active = True
            self.sig_voice_mode.emit("listening")
            self.sig_core_state.emit("LISTENING")
            audio = self.stt.record_utterance(
                max_seconds=8.0,
                wait_for_speech_timeout=2.5,
                min_voiced_sec=0.12,
            )
            self._listening_active = False

            if self._handsfree_stop.is_set() or self._handsfree_muted or self.sleep_wake.is_sleeping:
                continue
            if audio is None or self.tts.is_busy:
                continue

            self.sig_voice_mode.emit("thinking")
            self.sig_core_state.emit("THINKING")
            result = self.stt.transcribe_audio(audio)
            if self._handsfree_stop.is_set() or self._handsfree_muted:
                continue

            if result is None or not is_valid_handsfree_utterance(result.text):
                continue

            self.sig_log.emit("USER", result.text)
            self._process_command_worker(result.text, "user_voice")
            time.sleep(0.25)

        self._listening_active = False
        if not self.sleep_wake.is_sleeping:
            self.sig_voice_mode.emit("muted")

    def toggle_holodesk(self) -> None:
        if self.dashboard.is_holodesk_open():
            self.dashboard.close_holodesk()
            self.sig_log.emit("SYSTEM", "Holo-Desk deactivated.")
        else:
            self.dashboard.open_holodesk(None, speak_welcome=True)
            self.sig_log.emit("ULTRON", "Welcome, Boss. Holo-Desk online.")

    def _on_holodesk_assist_slot(self, action: str) -> None:
        if not self.dashboard.is_holodesk_open():
            self.dashboard.open_holodesk(None, speak_welcome=False)
        if action == "add_block":
            self.dashboard.holodesk.add_free_block()
        elif action == "assist_all":
            self.dashboard.holodesk.ultron_assist_next_part(assemble_all=True)
        else:
            self.dashboard.holodesk.ultron_assist_next_part(assemble_all=False)

    def _on_holodesk_print_slot(self) -> None:
        if not self.dashboard.is_holodesk_open():
            self.dashboard.open_holodesk(None, speak_welcome=False)
        self.dashboard.holodesk.start_fuse_and_print()

    def _on_holodesk_save_slot(self) -> None:
        if not self.dashboard.is_holodesk_open():
            self.sig_log.emit("SYSTEM", "Open a 3D project in Holo-Desk before saving.")
            self.tts.speak("Please open a 3D design in Holo-Desk first, Boss.", interrupt=True)
            return
        self.dashboard.holodesk.save_current_3d()

    def _on_tts_state_changed(self, speaking: bool) -> None:
        if self.sleep_wake.is_sleeping:
            return
        if speaking:
            self.sig_core_state.emit("SPEAKING")
            self.sig_voice_mode.emit("speaking")
        elif self._handsfree_muted:
            self.sig_core_state.emit("CONFIRM" if self.guard.has_pending() else "STANDBY")
            self.sig_voice_mode.emit("muted")
        elif self.guard.has_pending():
            self.sig_core_state.emit("CONFIRM")
            self.sig_voice_mode.emit("listening")
        elif self._listening_active:
            self.sig_core_state.emit("LISTENING")
            self.sig_voice_mode.emit("listening")
        else:
            self.sig_core_state.emit("STANDBY")
            self.sig_voice_mode.emit("listening")

    def _on_model_selected(self, model_name: str) -> None:
        self.router.set_model(model_name)
        self.sig_log.emit("SYSTEM", f"Switched active local Ollama model to: {model_name}")
        if self._last_ollama_health:
            self._last_ollama_health.active_model = model_name
            self.sig_ollama_health.emit(self._last_ollama_health)

    def refresh_status_async(self, warmup: bool = False) -> None:
        def _worker() -> None:
            health = self.router.check_health()
            self._last_ollama_health = health
            self.sig_ollama_health.emit(health)
            if not health.online:
                self.sig_log.emit(
                    "ERROR",
                    f"Ollama offline at {health.base_url}. Start Ollama for AI routing.",
                )
            elif not health.available_models:
                self.sig_log.emit(
                    "ERROR",
                    "Ollama has no local models installed. Run: ollama pull llama3.1:8b",
                )
            elif warmup:
                # Keep local LLM hot in RTX 5060 VRAM so responses feel instant
                threading.Thread(target=self.router.warm_up_model, name="UltronOllamaWarmup", daemon=True).start()

            stt_status = self.stt.get_status()
            self.sig_stt_status.emit(stt_status)
            if stt_status.available and warmup:
                # Start hands-free microphone ON by default right at launch (preloads local Whisper model too!)
                self._start_handsfree_mic()
            elif not stt_status.available:
                self.sig_voice_mode.emit("muted")
                self.sig_log.emit("SYSTEM", f"Voice STT: {stt_status.detail}")

        threading.Thread(target=_worker, name="UltronHealthCheck", daemon=True).start()

    def _poll_metrics_async(self) -> None:
        # Pause nvidia-smi & process polling while Holo-Desk is fullscreen so 3D motion & audio never micro-stutter
        if self.dashboard.is_holodesk_open():
            return
        if not self._metrics_lock.acquire(blocking=False):
            return

        def _worker() -> None:
            try:
                metrics = get_system_metrics()
                self.sig_metrics.emit(metrics)
                if self.config.get("holodesk", {}).get("hide_acer_quickpanel", True):
                    hide_acer_quickpanel()
            finally:
                self._metrics_lock.release()

        threading.Thread(target=_worker, name="UltronMetricsPoll", daemon=True).start()

    # ---- VOICE CAPTURE & EXPLICIT STT DOWNLOAD ----

    def start_stt_download(self) -> None:
        if self._downloading_stt:
            return
        self._downloading_stt = True
        self.sig_log.emit(
            "SYSTEM",
            f"User-initiated download of local faster-whisper '{self.stt.model_size}' started (stored inside Ultron/models/whisper/)...",
        )

        def _worker() -> None:
            try:
                ok, msg = self.stt.download_model_explicit()
                self.sig_log.emit("SYSTEM" if ok else "ERROR", msg)
                self.sig_stt_status.emit(self.stt.get_status())
                if ok:
                    self._start_handsfree_mic()
                    self.tts.speak("Local voice recognition model is now installed and ready, Boss.")
            finally:
                self._downloading_stt = False

        threading.Thread(target=_worker, name="UltronSTTDownload", daemon=True).start()

    def toggle_voice_listening(self) -> None:
        if self.sleep_wake.is_sleeping:
            self.toggle_soft_sleep()
            return

        status = self.stt.get_status()
        if not status.mic_available:
            self.sig_log.emit("ERROR", "No microphone detected. Check Windows sound input settings.")
            return
        if not status.model_cached:
            self.sig_log.emit(
                "SYSTEM",
                f"Local Whisper model '{self.stt.model_size}' is not downloaded yet. Click 'DOWNLOAD STT' to enable voice.",
            )
            self.tts.speak("Local speech model is not downloaded yet, Boss.")
            return

        # Toggle always-on microphone cleanly between OFF (muted) and ON (live)
        self._handsfree_muted = not self._handsfree_muted
        if self._handsfree_muted:
            self.stt.cancel_recording()
            self._listening_active = False
            self.sig_voice_mode.emit("muted")
            self.sig_core_state.emit("STANDBY")
            self.sig_log.emit("SYSTEM", "Microphone OFF (muted). Click button or press Space to turn ON.")
        else:
            if self.tts.is_speaking:
                self.tts.stop()
            if self._handsfree_thread is None or not self._handsfree_thread.is_alive():
                self._start_handsfree_mic()
            self.sig_voice_mode.emit("listening")
            self.sig_core_state.emit("LISTENING")
            self.sig_log.emit("SYSTEM", "Microphone ON (live).")

    # ---- SOFT SLEEP & WAKE HANDLERS ----

    def toggle_soft_sleep(self) -> None:
        if self.sleep_wake.is_sleeping:
            self.sleep_wake.exit_soft_sleep(reason="user_button")
            self._start_wake_sequence("manual button")
        else:
            self._enter_soft_sleep("en")

    def _enter_soft_sleep(self, language: str) -> None:
        if self.sleep_wake.is_sleeping:
            return
        self.sleep_wake.prepare_soft_sleep()
        self.stt.cancel_recording()
        if self.dashboard.is_holodesk_open():
            self.sig_holodesk_close.emit()
        msg = (
            "Memasuki mode tidur ringan, Boss. Tepuk tangan dan bilang 'Come on Ultron, wake up' saat Anda butuh saya."
            if language == "id"
            else "Entering soft sleep mode, Boss. Clap and say 'Come on Ultron, wake up' whenever you need me."
        )
        self.sig_log.emit("ULTRON", msg)
        self.tts.speak(msg, interrupt=True)

        def _finish_enter() -> None:
            # Wait for goodbye speech to finish + brief acoustic settle so Ultron never triggers his own clap detector
            self.tts.wait_until_idle(timeout=7.0, stop_event=self.sleep_wake.stop_event)
            if self.sleep_wake.stop_event.wait(0.45) or not self.sleep_wake.is_sleeping:
                return
            self.sig_soft_sleep.emit(True)
            self.sleep_wake.start_soft_sleep_listener(turn_off_now=True)

        threading.Thread(target=_finish_enter, name="UltronEnterSoftSleep", daemon=True).start()

    def _on_clap_detected(self, clap_count: int) -> None:
        self.sig_log.emit("SYSTEM", f"Soft Sleep acoustic trigger: clap detected ({clap_count}). Listening for wake phrase...")

    def _on_wake_triggered(self, heard_phrase: str) -> None:
        self._start_wake_sequence(heard_phrase)

    def _start_wake_sequence(self, heard_phrase: str) -> None:
        """Cinematic wake sequence: 'Yes, Boss. Always ready.' -> restore Main UI -> 'Welcome back, Boss.'"""
        if self._wake_transition_active:
            return
        self._wake_transition_active = True
        threading.Thread(
            target=self._wake_sequence_worker,
            args=(heard_phrase,),
            name="UltronWakeSequence",
            daemon=True,
        ).start()

    def _wake_sequence_worker(self, heard_phrase: str) -> None:
        try:
            wake_display()
            if heard_phrase:
                self.sig_log.emit("SYSTEM", f"Wake trigger matched: '{heard_phrase}'")

            # 1. Speak immediate confirmation as the laptop wakes up
            first_line = "Yes, Boss. Always ready."
            self.sig_log.emit("ULTRON", first_line)
            self.tts.speak(first_line, interrupt=True)
            self.tts.wait_until_idle(timeout=5.0)

            # 2. Automatically restore Main ULTRON HUD fullscreen to foreground
            self.sig_soft_sleep.emit(False)
            time.sleep(0.28)

            # 3. Greet Boss back once the Main ULTRON UI is on screen
            second_line = "Welcome back, Boss."
            self.sig_log.emit("ULTRON", second_line)
            self.tts.speak(second_line, interrupt=False)
        finally:
            self._wake_transition_active = False

    # ---- COMMAND ROUTING & HUMAN-IN-THE-LOOP EXECUTION ----

    def handle_user_command(self, text: str, origin: str = "user_text") -> None:
        clean = (text or "").strip()
        if not clean:
            return
        self.sig_log.emit("USER", clean)
        threading.Thread(
            target=self._process_command_worker,
            args=(clean, origin),
            name="UltronCommandWorker",
            daemon=True,
        ).start()

    def handle_confirmation_decision(self, action_id: str, approved: bool) -> None:
        threading.Thread(
            target=self._resolve_confirmation_worker,
            args=(action_id, approved),
            name="UltronConfirmWorker",
            daemon=True,
        ).start()

    def _process_command_worker(self, user_text: str, origin: str) -> None:
        if not self._busy_lock.acquire(blocking=False):
            self.sig_log.emit("SYSTEM", "Still processing the previous command. Please wait a moment.")
            return

        try:
            # 1. If a confirmation is pending, check whether the user verbally/textually approved or denied it.
            active_pending = self.guard.get_active_pending()
            if active_pending is not None:
                verdict = self.guard.parse_verbal_confirmation(user_text)
                if verdict == "approve":
                    self.sig_clear_confirm.emit()
                    self._execute_confirmed_action(active_pending.action_id)
                    return
                if verdict == "deny":
                    self.sig_clear_confirm.emit()
                    self.guard.deny(active_pending.action_id)
                    msg = (
                        "Baik Boss, tindakan dibatalkan."
                        if active_pending.language == "id"
                        else "Understood Boss. Action cancelled."
                    )
                    self.sig_log.emit("GUARD", msg)
                    self.tts.speak(msg, interrupt=True)
                    return
                # Unclear response while pending -> NEVER execute!
                remind = (
                    "Konfirmasi masih menunggu. Jawab 'Ya/Kirim' untuk melanjutkan atau 'Batal' untuk membatalkan."
                    if active_pending.language == "id"
                    else "Confirmation is still pending. Please say 'Yes/Confirm' or 'Cancel', or click the HUD buttons."
                )
                self.sig_log.emit("GUARD", remind)
                self.tts.speak(remind, interrupt=True)
                return

            # 2. Route natural language via local Ollama (Holo-Desk aware for instant short commands)
            self.sig_core_state.emit("THINKING")
            self.sig_voice_mode.emit("thinking")
            intent = self.router.route(user_text, holodesk_active=self.dashboard.is_holodesk_open())
            logger.info("Intent routed [%s]: tool=%s params=%s", intent.source, intent.tool, intent.params)

            # 3. Handle pure chat directly (also shown in Holo-Desk Co-Pilot panel if open)
            if intent.tool == "chat":
                self.sig_log.emit("ULTRON", intent.reply)
                if self.dashboard.is_holodesk_open():
                    self.sig_holodesk_msg.emit(intent.reply)
                self.tts.speak(intent.reply, interrupt=True)
                self.sig_core_state.emit("STANDBY")
                return

            # 4. Pre-resolve paths/apps so SafetyGuard sees exact targets and risk flags
            params = dict(intent.params)
            extra_flags: set[str] = set()

            if intent.tool == "open_file_or_folder":
                res = resolve_file_or_folder(str(params.get("target", "")), self.config)
                if not res.found or res.resolved_path is None:
                    self.sig_log.emit("TOOL", res.message)
                    self.tts.speak(res.message, interrupt=True)
                    self.sig_core_state.emit("ONLINE")
                    return
                params["resolved_path"] = str(res.resolved_path)
                if res.outside_allowed_dirs:
                    extra_flags.add("outside_allowed_dirs")
                if res.is_executable:
                    extra_flags.add("open_executable")

            elif intent.tool == "open_application":
                app_res = resolve_application(str(params.get("app_name", "")), self.config)
                if not app_res.found or not app_res.executable:
                    self.sig_log.emit("TOOL", app_res.message)
                    self.tts.speak(app_res.message, interrupt=True)
                    self.sig_core_state.emit("ONLINE")
                    return
                params["executable"] = app_res.executable
                params["display_name"] = app_res.display_name
                if not app_res.is_allowlisted:
                    extra_flags.add("unlisted_app")

            # 5. Evaluate SafetyGuard (HITL confirmation gate & anti-autonomous invariant)
            decision = self.guard.assess_action(
                tool_name=intent.tool,
                params=params,
                origin=origin,
                language=intent.language,
                extra_flags=extra_flags,
            )

            if decision.requires_confirmation and decision.pending is not None:
                self.sig_log.emit("GUARD", f"Confirmation required:\n{decision.pending.summary}")
                self.sig_show_confirm.emit(decision.pending)
                self.tts.speak(decision.pending.spoken_prompt, interrupt=True)
                return

            if not decision.allowed:
                self.sig_log.emit("GUARD", f"Blocked: {decision.reason}")
                self.tts.speak(decision.reason, interrupt=True)
                self.sig_core_state.emit("ONLINE")
                return

            # 6. Execute approved/safe tool
            self._run_tool(intent.tool, params, intent.reply, intent.language, approved=False)
        except Exception as exc:
            logger.exception("Unhandled error while processing command")
            self.sig_log.emit("ERROR", f"Execution error: {exc}")
            self.sig_core_state.emit("ONLINE")
        finally:
            self._busy_lock.release()

    def _resolve_confirmation_worker(self, action_id: str, approved: bool) -> None:
        with self._busy_lock:
            if not approved:
                if self.guard.deny(action_id):
                    self.sig_log.emit("GUARD", "Action cancelled by user.")
                    self.tts.speak("Action cancelled, Boss.", interrupt=True)
                self.sig_core_state.emit("ONLINE")
                return
            self._execute_confirmed_action(action_id)

    def _execute_confirmed_action(self, action_id: str) -> None:
        pending = self.guard.approve(action_id)
        if pending is None:
            self.sig_log.emit("GUARD", "Confirmation expired or already processed.")
            self.sig_core_state.emit("ONLINE")
            return
        self.sig_log.emit("GUARD", f"Approved by Boss: executing {pending.tool_name}...")
        self._run_tool(pending.tool_name, pending.params, "", pending.language, approved=True)

    def _run_tool(
        self,
        tool_name: str,
        params: dict[str, Any],
        initial_reply: str,
        language: str,
        approved: bool,
    ) -> None:
        if tool_name in ("holodesk_open", "holodesk_design"):
            pat = str(params.get("pattern", "select")).strip().lower()
            prompt = str(params.get("prompt", "")).strip()
            if pat == "select" or (tool_name == "holodesk_open" and not pat):
                # open_holodesk speaks "Welcome, Boss..." automatically without duplicate speech
                self.sig_holodesk_open.emit(None)
                self.sig_log.emit("ULTRON", "Welcome, Boss. Holo-Desk online.")
            elif pat == "custom" and prompt:
                bp = generate_custom_blueprint_via_ollama(prompt, self.router)
                self.sig_holodesk_open.emit(bp)
                self.sig_log.emit("ULTRON", f"Ready to design {bp.title}, Boss.")
            else:
                bp = get_preset_blueprint(pat)
                self.sig_holodesk_open.emit(bp)
                self.sig_log.emit("ULTRON", f"Ready to build {bp.title}, Boss.")
            self.sig_core_state.emit("STANDBY")
            return

        if tool_name == "holodesk_assist":
            action = str(params.get("action", "assist"))
            self.sig_holodesk_assist.emit(action)
            self.sig_core_state.emit("STANDBY")
            return

        if tool_name == "holodesk_pose_studio":
            self.sig_holodesk_pose_studio.emit()
            self.sig_core_state.emit("STANDBY")
            return

        if tool_name == "holodesk_pose":
            self.sig_holodesk_pose.emit(str(params.get("pose", "")))
            self.sig_core_state.emit("STANDBY")
            return

        if tool_name == "holodesk_flight":
            self.sig_holodesk_flight.emit(str(params.get("flight", "")))
            self.sig_core_state.emit("STANDBY")
            return

        if tool_name == "holodesk_save":
            self.sig_holodesk_save.emit()
            self.sig_core_state.emit("STANDBY")
            return

        if tool_name == "holodesk_print":
            self.sig_holodesk_print.emit()
            spoken = initial_reply or (
                "Memulai simulasi 3D printing hologram, Boss."
                if language == "id"
                else "Initiating holographic 3D print sequence, Boss."
            )
            self.sig_log.emit("ULTRON", spoken)
            self.tts.speak(spoken, interrupt=True)
            self.sig_core_state.emit("STANDBY")
            return

        if tool_name == "holodesk_close":
            self.sig_holodesk_close.emit()
            spoken = initial_reply or (
                "Menutup Holo-Desk, kembali ke HUD utama, Boss."
                if language == "id"
                else "Closing Holo-Desk. Back to main HUD, Boss."
            )
            self.sig_log.emit("ULTRON", spoken)
            self.tts.speak(spoken, interrupt=True)
            self.sig_core_state.emit("STANDBY")
            return

        if tool_name == "soft_sleep":
            self._enter_soft_sleep(language)
            return

        if tool_name == "wake_up":
            self._start_wake_sequence(str(params.get("heard", "wake_up")))
            return

        if tool_name == "os_sleep":
            if not approved:
                self.sig_log.emit("GUARD", "Blocked unconfirmed OS sleep.")
                return
            self.sig_log.emit("ULTRON", "Initiating Windows OS sleep now, Boss.")
            ok, msg = trigger_windows_os_sleep()
            self.sig_log.emit("TOOL" if ok else "ERROR", msg)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "system_status":
            metrics = get_system_metrics()
            self.sig_metrics.emit(metrics)
            ollama_str = (
                f"Online ({self.router.active_model})"
                if self._last_ollama_health and self._last_ollama_health.online
                else "Offline"
            )
            summary = format_metrics_summary(metrics, ollama_str, language=language)
            self.sig_log.emit("TOOL", summary)
            self.tts.speak(summary, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "open_file_or_folder":
            path = Path(str(params.get("resolved_path", "")))
            ok, msg = open_resolved_path(path)
            self.sig_log.emit("TOOL" if ok else "ERROR", msg)
            spoken = initial_reply if ok and initial_reply else msg
            self.tts.speak(spoken, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "open_application":
            display_name = str(params.get("display_name", "app"))
            ok, msg = launch_application(str(params.get("executable", "")), display_name)
            self.sig_log.emit("TOOL" if ok else "ERROR", msg)
            if ok:
                spoken = f"This app {display_name} is open."
                self.sig_log.emit("ULTRON", spoken)
            else:
                spoken = msg
            self.tts.speak(spoken, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "open_url":
            ok, msg = open_url(str(params.get("url", "")), self.config)
            self.sig_log.emit("TOOL" if ok else "ERROR", msg)
            spoken = initial_reply if ok and initial_reply else msg
            self.tts.speak(spoken, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "web_search":
            ok, msg = web_search(str(params.get("query", "")), self.config)
            self.sig_log.emit("TOOL" if ok else "ERROR", msg)
            spoken = initial_reply if ok and initial_reply else msg
            self.tts.speak(spoken, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "security_audit":
            url = str(params.get("url", "")).strip()
            open_in_browser = bool(params.get("open_in_browser", False))
            from_active_chrome = bool(params.get("from_active_chrome", False))

            if not url:
                ok_tab, tab_url, tab_msg = get_active_chrome_url()
                if ok_tab and tab_url:
                    url = tab_url
                    open_in_browser = False
                    self.sig_log.emit(
                        "TOOL",
                        f"Tab Google Chrome aktif terdeteksi: {url}"
                        if language == "id"
                        else f"Active Google Chrome tab detected: {url}",
                    )
                else:
                    if from_active_chrome:
                        ask = (
                            f"Saya belum mendeteksi website publik aktif di Google Chrome ({tab_msg}). "
                            "Buka dulu situsnya di Chrome atau sebutkan alamat websitenya, Boss."
                            if language == "id"
                            else f"I could not detect an active public website in Google Chrome ({tab_msg}). "
                            "Open a website in Chrome or tell me the domain name, Boss."
                        )
                    else:
                        ask = (
                            "Sebutkan nama website yang ingin saya analisa, atau buka dulu websitenya di Google Chrome, Boss."
                            if language == "id"
                            else "Please specify which website to analyze, or open it in Google Chrome first, Boss."
                        )
                    self.sig_log.emit("ULTRON", ask)
                    self.tts.speak(ask, interrupt=True)
                    self.sig_core_state.emit("ONLINE")
                    return

            if initial_reply:
                self.sig_log.emit("ULTRON", initial_reply)
            if open_in_browser:
                b_ok, b_msg = open_url(url, self.config)
                self.sig_log.emit("TOOL" if b_ok else "ERROR", b_msg)

            report = run_passive_security_audit(url, self.config)
            hud_text, spoken_summary = format_audit_report(report, language=language)
            if report.error is None:
                try:
                    saved_md = save_audit_report_markdown(report, hud_text)
                    hud_text = (
                        f"{hud_text}\nLaporan lokal tersimpan: {saved_md}"
                        if language == "id"
                        else f"{hud_text}\nLocal report saved: {saved_md}"
                    )
                except Exception as exc:
                    logger.warning("Could not save local security report: %s", exc)
            self.sig_log.emit("TOOL", hud_text)
            self.tts.speak(spoken_summary, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "bounty_report_draft":
            url = str(params.get("url", "")).strip()
            vuln_type = str(params.get("vuln_type", "")).strip()
            notes = str(params.get("notes", "")).strip()

            if not url:
                ok_tab, tab_url, _tab_msg = get_active_chrome_url()
                if ok_tab and tab_url:
                    url = tab_url
                    self.sig_log.emit(
                        "TOOL",
                        f"Menautkan tab Google Chrome aktif ke draft laporan: {url}"
                        if language == "id"
                        else f"Linked active Google Chrome tab to report draft: {url}",
                    )

            if initial_reply:
                self.sig_log.emit("ULTRON", initial_reply)

            _md_path, hud_text, spoken_summary = create_bug_bounty_report_draft(
                target_url=url,
                vuln_type=vuln_type,
                notes=notes,
                config=self.config,
                language=language,
            )
            self.sig_log.emit("TOOL", hud_text)
            self.tts.speak(spoken_summary, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "email_draft":
            ok, msg = self.email_tools.draft_email(
                to=str(params.get("to", "")),
                subject=str(params.get("subject", "")),
                body=str(params.get("body", "")),
                language=language,
            )
            self.sig_log.emit("TOOL" if ok else "ERROR", msg)
            self.tts.speak(msg, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "email_read":
            ok, msg = self.email_tools.read_emails(
                limit=int(params.get("limit", 5) or 5),
                query=str(params.get("query", "")),
                language=language,
            )
            self.sig_log.emit("TOOL" if ok else "ERROR", msg)
            spoken = self.router.summarize_result("read emails", "email_read", msg, language) if ok else msg
            self.tts.speak(spoken, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "email_send":
            ok, msg = self.email_tools.send_email(
                to=str(params.get("to", "")),
                subject=str(params.get("subject", "")),
                body=str(params.get("body", "")),
                approved=approved,
                language=language,
            )
            self.sig_log.emit("TOOL" if ok else "ERROR", msg)
            self.tts.speak(msg, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "whatsapp_read":
            ok, msg = self.whatsapp_tools.read_messages(
                contact=str(params.get("contact", "")),
                limit=int(params.get("limit", 5) or 5),
                language=language,
            )
            self.sig_log.emit("TOOL" if ok else "ERROR", msg)
            spoken = self.router.summarize_result("read whatsapp", "whatsapp_read", msg, language) if ok else msg
            self.tts.speak(spoken, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        if tool_name == "whatsapp_send":
            ok, msg = self.whatsapp_tools.send_message(
                contact=str(params.get("contact", "")),
                message=str(params.get("message", "")),
                approved=approved,
                language=language,
            )
            self.sig_log.emit("TOOL" if ok else "ERROR", msg)
            self.tts.speak(msg, interrupt=True)
            self.sig_core_state.emit("ONLINE")
            return

        self.sig_log.emit("ERROR", f"Unhandled tool: {tool_name}")
        self.sig_core_state.emit("ONLINE")


def _run_health_check_cli(config: dict[str, Any]) -> int:
    router = LLMRouter(config)
    health = router.check_health()
    stt = STTEngine(config)
    stt_status = stt.get_status()
    metrics = get_system_metrics()

    print("=== ULTRON LOCAL HEALTH CHECK ===")
    print(f"Ollama   : {'ONLINE' if health.online else 'OFFLINE'} ({health.base_url})")
    print(f"Model    : active={health.active_model} | installed={len(health.available_models)}")
    print(f"STT      : {stt_status.detail} (mic={'OK' if stt_status.mic_available else 'NO'})")
    print(f"CPU/RAM  : CPU {metrics.cpu_percent:.0f}% | RAM {metrics.ram_used_gb:.1f}/{metrics.ram_total_gb:.1f} GB")
    print(f"GPU      : {metrics.gpu_name} | VRAM {metrics.vram_used_mb}/{metrics.vram_total_mb} MB")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ULTRON 100% Local AI Desktop Assistant")
    parser.add_argument("--config", type=str, default=None, help="Path to custom config.json")
    parser.add_argument("--check-health", action="store_true", help="Print local component health and exit")
    parser.add_argument(
        "--download-stt-model",
        action="store_true",
        help="Explicitly download the configured local faster-whisper model into models/whisper/ and exit",
    )
    parser.add_argument("--no-greeting", action="store_true", help="Launch HUD without spoken startup greeting")
    parser.add_argument("--windowed", action="store_true", help="Launch in windowed mode instead of fullscreen")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    if args.check_health:
        return _run_health_check_cli(config)

    if args.download_stt_model:
        stt = STTEngine(config)
        ok, msg = stt.download_model_explicit()
        print(msg)
        return 0 if ok else 1

    app = QApplication(sys.argv)
    app.setApplicationName("ULTRON")

    dashboard = UltronDashboard(config)
    controller = UltronController(config, dashboard, no_greeting=args.no_greeting)
    app.aboutToQuit.connect(controller.shutdown)

    if args.windowed:
        dashboard.showMaximized()
    else:
        dashboard.showFullScreen()
    QTimer.singleShot(150, controller.start)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

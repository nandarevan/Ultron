"""Configuration loader, path resolver, and privacy-safe logging for ULTRON."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

DEFAULT_CONFIG: dict[str, Any] = {
    "assistant": {
        "name": "ULTRON",
        "startup_greeting": "Welcome, Boss. Ultron is online and ready to conquer the world.",
        "default_language": "auto",
        "max_history_turns": 6,
    },
    "ollama": {
        "base_url": "http://localhost:11434",
        "model": "qwen2.5:7b",
        "fallback_models": ["llama3.1:8b", "qwen2.5:3b", "llama3.2:latest"],
        "timeout_seconds": 60,
        "temperature": 0.2,
    },
    "stt": {
        "engine": "faster-whisper",
        "model_size": "small",
        "device": "cpu",
        "compute_type": "int8",
        "language": None,
        "local_files_only": True,
        "model_cache_dir": "models/whisper",
        "sample_rate": 16000,
        "silence_threshold": 0.015,
        "silence_duration_sec": 1.4,
        "max_record_seconds": 12.0,
        "input_device": None,
    },
    "tts": {
        "engine": "auto",
        "piper_model_path": "",
        "voice_preference": ["David", "Mark", "George", "Zira", "Andika", "Gadis"],
        "rate": 170,
        "volume": 0.95,
        "ultron_dsp": {
            "enabled": True,
            "pitch_shift_semitones": -2.5,
            "metallic_mix": 0.24,
            "comb_delay_ms": 5.5,
            "comb_feedback": 0.38,
            "ring_mod_hz": 52.0,
            "ring_mod_mix": 0.08,
        },
    },
    "sleep_wake": {
        "turn_off_display": True,
        "clap_mode": "single_or_double",
        "clap_peak_threshold": 0.25,
        "clap_energy_ratio": 6.0,
        "clap_highfreq_ratio": 0.35,
        "double_clap_window_sec": 0.85,
        "wake_listen_seconds": 3.5,
        "wake_phrases": [
            "come ultron wake up",
            "ultron wake up",
            "wake up ultron",
            "ultron bangun",
            "bangun ultron",
            "ayo ultron bangun",
            "hey ultron",
            "hai ultron",
        ],
    },
    "safety": {
        "require_confirmation_for": [
            "email_send",
            "whatsapp_send",
            "os_sleep",
            "open_executable",
            "open_outside_allowed_dirs",
            "open_unlisted_app",
        ],
        "confirmation_timeout_seconds": 120,
        "allowed_directories": [
            "Documents",
            "Desktop",
            "Downloads",
            "Pictures",
            "Music",
            "Videos",
        ],
        "allowed_apps": {
            "chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "google chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "notepad": "notepad.exe",
            "calculator": "calc.exe",
            "kalkulator": "calc.exe",
            "explorer": "explorer.exe",
            "file explorer": "explorer.exe",
            "paint": "mspaint.exe",
            "terminal": "wt.exe",
            "vscode": "code",
            "vs code": "code",
        },
    },
    "browser": {
        "chrome_path": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "search_engine_url": "https://www.google.com/search?q={query}",
    },
    "email": {
        "mode": "playwright_web",
        "web_provider": "gmail",
        "profile_dir": "data/browser_profiles/email",
        "imap_host": "imap.gmail.com",
        "imap_port": 993,
        "smtp_host": "smtp.gmail.com",
        "smtp_port": 587,
    },
    "whatsapp": {
        "profile_dir": "data/browser_profiles/whatsapp",
        "headless": False,
    },
    "security_audit": {
        "timeout_seconds": 10,
        "max_redirects": 5,
        "block_private_ips": True,
        "user_agent": "ULTRON-Passive-Posture-Inspector/1.0 (Read-Only)",
    },
}


class SecretRedactingFilter(logging.Filter):
    """Redacts accidental credential patterns before writing to local logs."""

    _PATTERNS: list[tuple[re.Pattern[str], str]] = [
        (
            re.compile(r"(password|passwd|secret|token|api[_-]?key)\s*[:=]\s*\S+", re.IGNORECASE),
            r"\1=[REDACTED]",
        ),
        (
            re.compile(r"Bearer\s+[A-Za-z0-9._-]+", re.IGNORECASE),
            "Bearer [REDACTED]",
        ),
    ]

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        sanitized = msg
        for pattern, replacement in self._PATTERNS:
            sanitized = pattern.sub(replacement, sanitized)
        if sanitized != msg:
            record.msg = sanitized
            record.args = ()
        return True


def disable_external_telemetry() -> None:
    """Disable telemetry flags for local ML/Python libraries."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
    os.environ.setdefault("QT_LOGGING_RULES", "*.debug=false")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def validate_local_ollama_url(url: str) -> str:
    """Ensure Ollama URL strictly targets localhost/loopback to prevent cloud data leakage."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported Ollama URL scheme: {parsed.scheme!r}. Must be http/https.")
    host = (parsed.hostname or "").lower()
    if host not in LOCAL_HOSTS:
        raise ValueError(
            f"Privacy violation blocked: Ollama base_url host {host!r} is not localhost/127.0.0.1/::1."
        )
    return url.rstrip("/")


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load config.json merged over safe defaults and validate local-only constraints."""
    disable_external_telemetry()
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    user_data: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
            if isinstance(loaded, dict):
                user_data = loaded

    config = _deep_merge(DEFAULT_CONFIG, user_data)
    config["ollama"]["base_url"] = validate_local_ollama_url(config["ollama"]["base_url"])
    return config


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a relative path inside PROJECT_ROOT or return an expanded absolute Path."""
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (PROJECT_ROOT / p).resolve()


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure local rotating file logging with secret redaction."""
    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "ultron.log"

    root_logger = logging.getLogger("ultron")
    if root_logger.handlers:
        return root_logger

    root_logger.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        log_file, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(SecretRedactingFilter())

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.addFilter(SecretRedactingFilter())

    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    return root_logger

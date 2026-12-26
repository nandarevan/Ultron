"""Safe local file, folder, application launcher, and hardware telemetry tools."""

from __future__ import annotations

import ctypes
import glob
import logging
import os
import re
import shutil
import subprocess
import time
import unicodedata
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from core.config_loader import PROJECT_ROOT
from core.safety_guard import DANGEROUS_EXTENSIONS

logger = logging.getLogger("ultron.tools.system")

# Prime psutil counters so first UI tick returns meaningful readings
psutil.cpu_percent(interval=None)
_LAST_NET_IO = psutil.net_io_counters()
_LAST_NET_TS = time.monotonic()

_FOLDER_ALIASES: dict[str, str] = {
    "documents": "Documents",
    "document": "Documents",
    "my documents": "Documents",
    "dokumen": "Documents",
    "folder dokumen": "Documents",
    "downloads": "Downloads",
    "download": "Downloads",
    "unduhan": "Downloads",
    "folder unduhan": "Downloads",
    "desktop": "Desktop",
    "meja kerja": "Desktop",
    "pictures": "Pictures",
    "picture": "Pictures",
    "gambar": "Pictures",
    "foto": "Pictures",
    "music": "Music",
    "musik": "Music",
    "videos": "Videos",
    "video": "Videos",
    "home": "",
    "user": "",
}


@dataclass
class SystemMetrics:
    cpu_percent: float
    ram_used_gb: float
    ram_total_gb: float
    ram_percent: float
    gpu_name: str
    gpu_util_percent: float | None
    vram_used_mb: float | None
    vram_total_mb: float | None
    gpu_temp_c: float | None
    net_kbps: float = 0.0
    uptime_seconds: int = 0
    process_count: int = 0


@dataclass
class FileResolution:
    found: bool
    resolved_path: Path | None
    outside_allowed_dirs: bool
    is_executable: bool
    message: str


@dataclass
class AppResolution:
    found: bool
    executable: str | None
    display_name: str
    is_allowlisted: bool
    message: str


def get_system_metrics() -> SystemMetrics:
    """Collect real-time local CPU, RAM, NET, process, uptime, and NVIDIA GPU metrics."""
    global _LAST_NET_IO, _LAST_NET_TS

    cpu = float(psutil.cpu_percent(interval=None))
    vm = psutil.virtual_memory()
    ram_used_gb = vm.used / (1024**3)
    ram_total_gb = vm.total / (1024**3)
    ram_percent = float(vm.percent)

    now = time.monotonic()
    net_kbps = 0.0
    try:
        cur_net = psutil.net_io_counters()
        dt = max(0.1, now - _LAST_NET_TS)
        delta_bytes = max(0, (cur_net.bytes_sent + cur_net.bytes_recv) - (_LAST_NET_IO.bytes_sent + _LAST_NET_IO.bytes_recv))
        net_kbps = (delta_bytes / 1024.0) / dt
        _LAST_NET_IO = cur_net
        _LAST_NET_TS = now
    except Exception:
        pass

    try:
        uptime_seconds = max(0, int(time.time() - psutil.boot_time()))
    except Exception:
        uptime_seconds = 0

    try:
        process_count = len(psutil.pids())
    except Exception:
        process_count = 0

    gpu_name = "Unavailable"
    gpu_util = None
    vram_used = None
    vram_total = None
    gpu_temp = None

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4.5,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 5:
                gpu_name = parts[0]
                gpu_util = _safe_float(parts[1])
                vram_used = _safe_float(parts[2])
                vram_total = _safe_float(parts[3])
                gpu_temp = _safe_float(parts[4])
    except Exception as exc:
        logger.debug("nvidia-smi query skipped/failed: %s", exc)

    return SystemMetrics(
        cpu_percent=cpu,
        ram_used_gb=ram_used_gb,
        ram_total_gb=ram_total_gb,
        ram_percent=ram_percent,
        gpu_name=gpu_name,
        gpu_util_percent=gpu_util,
        vram_used_mb=vram_used,
        vram_total_mb=vram_total,
        gpu_temp_c=gpu_temp,
        net_kbps=net_kbps,
        uptime_seconds=uptime_seconds,
        process_count=process_count,
    )


def format_metrics_summary(metrics: SystemMetrics, ollama_status: str, language: str = "en") -> str:
    vram_str = (
        f"{metrics.vram_used_mb / 1024:.1f}/{metrics.vram_total_mb / 1024:.1f} GB"
        if metrics.vram_used_mb is not None and metrics.vram_total_mb is not None
        else "N/A"
    )
    gpu_str = (
        f"{metrics.gpu_util_percent:.0f}% (VRAM {vram_str}, {metrics.gpu_temp_c:.0f}C)"
        if metrics.gpu_util_percent is not None and metrics.gpu_temp_c is not None
        else "N/A"
    )
    if language == "id":
        return (
            f"Status Sistem: CPU {metrics.cpu_percent:.0f}%, "
            f"RAM {metrics.ram_used_gb:.1f}/{metrics.ram_total_gb:.1f} GB ({metrics.ram_percent:.0f}%), "
            f"GPU {metrics.gpu_name} {gpu_str}. Ollama: {ollama_status}."
        )
    return (
        f"System Telemetry: CPU {metrics.cpu_percent:.0f}%, "
        f"RAM {metrics.ram_used_gb:.1f}/{metrics.ram_total_gb:.1f} GB ({metrics.ram_percent:.0f}%), "
        f"GPU {metrics.gpu_name} {gpu_str}. Ollama: {ollama_status}."
    )


def _safe_float(val: str) -> float | None:
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _get_allowed_roots(config: dict[str, Any]) -> list[Path]:
    home = Path.home().resolve()
    roots: list[Path] = [PROJECT_ROOT.resolve()]
    for entry in config.get("safety", {}).get("allowed_directories", []):
        p = Path(entry).expanduser()
        if not p.is_absolute():
            p = home / entry
        try:
            resolved = p.resolve()
            if resolved.exists():
                roots.append(resolved)
        except OSError:
            continue
    return roots


def _is_within_roots(path: Path, roots: list[Path]) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    for root in roots:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def resolve_file_or_folder(target: str, config: dict[str, Any]) -> FileResolution:
    """Resolve a user-supplied folder alias, filename keyword, or path safely."""
    raw = (target or "").strip().strip('"').strip("'")
    if not raw or "\x00" in raw:
        return FileResolution(False, None, False, False, "Invalid or empty target path.")

    home = Path.home().resolve()
    allowed_roots = _get_allowed_roots(config)
    lower = raw.lower()

    # 1. Friendly bilingual folder alias (e.g., "dokumen", "documents", "downloads")
    if lower in _FOLDER_ALIASES:
        rel = _FOLDER_ALIASES[lower]
        candidate = (home / rel).resolve() if rel else home
        if candidate.exists():
            outside = not _is_within_roots(candidate, allowed_roots)
            return FileResolution(True, candidate, outside, False, f"Resolved folder: {candidate}")

    # 2. Direct absolute or ~-expanded path
    direct = Path(raw).expanduser()
    if direct.is_absolute() and direct.exists():
        resolved = direct.resolve()
        outside = not _is_within_roots(resolved, allowed_roots)
        is_exec = resolved.is_file() and resolved.suffix.lower() in DANGEROUS_EXTENSIONS
        return FileResolution(True, resolved, outside, is_exec, f"Resolved path: {resolved}")

    # 3. Safe bounded search inside allowed user folders (e.g., "skripsi" -> Documents\skripsi.docx)
    matches: list[tuple[int, float, Path]] = []
    visited = 0
    max_entries = 4000
    max_depth = 3

    for root in allowed_roots:
        if not root.is_dir():
            continue
        root_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            current = Path(dirpath)
            depth = len(current.parts) - root_depth
            # Skip hidden/system/venv directories for speed and safety
            dirnames[:] = [
                d for d in dirnames if not d.startswith(".") and d.lower() not in {"venv", "__pycache__", "node_modules"}
            ]
            if depth >= max_depth:
                dirnames[:] = []

            for name in list(dirnames) + list(filenames):
                visited += 1
                if visited > max_entries:
                    break
                name_low = name.lower()
                stem_low = Path(name).stem.lower()
                score = 0
                if name_low == lower or stem_low == lower:
                    score = 3
                elif name_low.startswith(lower) or stem_low.startswith(lower):
                    score = 2
                elif lower in name_low:
                    score = 1
                if score > 0:
                    p = current / name
                    try:
                        mtime = p.stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    matches.append((score, mtime, p))
            if visited > max_entries:
                break

    if matches:
        matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best = matches[0][2].resolve()
        is_exec = best.is_file() and best.suffix.lower() in DANGEROUS_EXTENSIONS
        return FileResolution(True, best, False, is_exec, f"Matched local file/folder: {best}")

    return FileResolution(False, None, False, False, f"Could not find file or folder matching '{raw}'.")


def open_resolved_path(path: Path) -> tuple[bool, str]:
    """Safely open an already-resolved local file or folder with Windows default handler."""
    if not path.exists():
        return False, f"Path does not exist: {path}"
    try:
        os.startfile(str(path))  # type: ignore[attr-defined]
        logger.info("Opened local path: %s", path)
        return True, f"Opened: {path}"
    except Exception as exc:
        logger.error("Failed to open %s: %s", path, exc)
        return False, f"Failed to open {path}: {exc}"


@dataclass
class AllowedAppSpec:
    key: str
    display_name: str
    aliases: tuple[str, ...]
    shortcuts: tuple[str, ...]
    executables: tuple[str, ...]


def _normalize_app_token(text: str) -> str:
    """Normalize app names/shortcuts (strip accents like Ragnarök -> ragnarok, lowercase, single spaces)."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_only.lower()).strip()


def iter_allowed_app_specs(config: dict[str, Any]) -> list[AllowedAppSpec]:
    """Parse safety.allowed_apps into normalized specs, supporting both rich dict entries and legacy strings."""
    raw_map = config.get("safety", {}).get("allowed_apps", {}) or {}
    rich_specs: list[AllowedAppSpec] = []
    legacy_specs: list[AllowedAppSpec] = []
    claimed_aliases: set[str] = set()

    for key, val in raw_map.items():
        norm_key = _normalize_app_token(str(key))
        if not norm_key:
            continue
        if isinstance(val, dict):
            display_name = str(val.get("display_name") or key).strip()
            raw_aliases = [norm_key, _normalize_app_token(display_name)]
            raw_aliases.extend(_normalize_app_token(str(a)) for a in val.get("aliases", []) if str(a).strip())
            dedup_aliases = tuple(dict.fromkeys(a for a in raw_aliases if a))
            shortcuts = tuple(
                dict.fromkeys(
                    _normalize_app_token(str(s))
                    for s in (val.get("shortcuts") or [display_name])
                    if str(s).strip()
                )
            )
            executables = tuple(str(e).strip() for e in val.get("executables", []) if str(e).strip())
            rich_specs.append(
                AllowedAppSpec(
                    key=norm_key,
                    display_name=display_name,
                    aliases=dedup_aliases,
                    shortcuts=shortcuts,
                    executables=executables,
                )
            )
            claimed_aliases.update(dedup_aliases)
        elif isinstance(val, str) and val.strip():
            legacy_specs.append(
                AllowedAppSpec(
                    key=norm_key,
                    display_name=str(key).strip().title(),
                    aliases=(norm_key,),
                    shortcuts=(norm_key,),
                    executables=(val.strip(),),
                )
            )

    # Rich specs take precedence over inherited legacy string aliases from DEFAULT_CONFIG
    result = list(rich_specs)
    for spec in legacy_specs:
        if spec.key not in claimed_aliases:
            result.append(spec)
    return result


def _get_windows_known_folder(csidl: int) -> Path | None:
    if os.name != "nt":
        return None
    try:
        buf = ctypes.create_unicode_buffer(260)
        res = ctypes.windll.shell32.SHGetFolderPathW(0, csidl, 0, 0, buf)
        if res == 0 and buf.value:
            p = Path(buf.value)
            if p.is_dir():
                return p
    except Exception:
        pass
    return None


def _get_shortcut_search_dirs(extra_dirs: list[Path] | None = None) -> list[tuple[Path, bool, int]]:
    """Return trusted Windows Desktop & Start Menu directories as (path, is_desktop, max_depth)."""
    candidates: list[tuple[Path, bool, int]] = []
    if extra_dirs:
        for d in extra_dirs:
            candidates.append((d, True, 1))

    # Active Windows Desktop (automatically follows OneDrive Known Folder Move on Windows 11!)
    for csidl, is_desktop, depth in (
        (0x0010, True, 1),   # CSIDL_DESKTOPDIRECTORY (User Desktop)
        (0x0019, True, 1),   # CSIDL_COMMON_DESKTOPDIRECTORY (Public Desktop)
        (0x0002, False, 3),  # CSIDL_PROGRAMS (User Start Menu Programs)
        (0x0017, False, 3),  # CSIDL_COMMON_PROGRAMS (All Users Start Menu Programs)
    ):
        known = _get_windows_known_folder(csidl)
        if known is not None:
            candidates.append((known, is_desktop, depth))

    home = Path.home()
    candidates.append((home / "Desktop", True, 1))
    candidates.append((home / "OneDrive" / "Desktop", True, 1))
    try:
        for child in home.iterdir():
            if child.is_dir() and child.name.lower().startswith("onedrive"):
                candidates.append((child / "Desktop", True, 1))
    except OSError:
        pass

    public_dir = os.environ.get("PUBLIC", "")
    if public_dir:
        candidates.append((Path(public_dir) / "Desktop", True, 1))
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        candidates.append((Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs", False, 3))
    progdata = os.environ.get("PROGRAMDATA", "")
    if progdata:
        candidates.append((Path(progdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs", False, 3))

    seen: set[str] = set()
    unique: list[tuple[Path, bool, int]] = []
    for path, is_desktop, depth in candidates:
        try:
            if not path.is_dir():
                continue
            key = str(path.resolve()).lower()
        except OSError:
            continue
        if key not in seen:
            seen.add(key)
            unique.append((path, is_desktop, depth))
    return unique


def _find_windows_shortcut(patterns: tuple[str, ...], search_dirs: list[Path] | None = None) -> str | None:
    """Locate the best matching .lnk or .url shortcut inside trusted Desktop/Start Menu folders."""
    norm_patterns = [_normalize_app_token(p) for p in patterns if p]
    if not norm_patterns:
        return None

    dirs = (
        [(d, True, 2) for d in search_dirs if d.is_dir()]
        if search_dirs is not None
        else _get_shortcut_search_dirs()
    )

    best: tuple[tuple[int, int, int, int], Path] | None = None
    for root, is_desktop, max_depth in dirs:
        root_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            current = Path(dirpath)
            if len(current.parts) - root_depth >= max_depth:
                dirnames[:] = []
            for fname in filenames:
                suffix = Path(fname).suffix.lower()
                if suffix not in (".lnk", ".url"):
                    continue
                stem = _normalize_app_token(Path(fname).stem)
                if not stem:
                    continue

                match_score = 0
                for pat in norm_patterns:
                    if stem == pat:
                        match_score = max(match_score, 40 if is_desktop else 30)
                    elif stem.startswith(f"{pat} ") or stem.startswith(f"{pat}-") or stem.startswith(f"{pat}."):
                        match_score = max(match_score, 24 if is_desktop else 18)
                    elif stem.startswith(pat):
                        match_score = max(match_score, 20 if is_desktop else 14)
                    elif pat in stem:
                        match_score = max(match_score, 12 if is_desktop else 8)

                if match_score <= 0:
                    continue
                # Prefer higher match score, shorter stem (Antigravity beats Antigravity IDE), .lnk over .url
                rank = (match_score, 1 if is_desktop else 0, -len(stem), 1 if suffix == ".lnk" else 0)
                if best is None or rank > best[0]:
                    best = (rank, current / fname)

    return str(best[1]) if best is not None else None


def resolve_application(
    app_name: str,
    config: dict[str, Any],
    shortcut_search_dirs: list[Path] | None = None,
) -> AppResolution:
    """Resolve a requested application name against the allowlist (Desktop/Start Menu shortcuts + executables)."""
    raw = _normalize_app_token(app_name)
    if not raw:
        return AppResolution(False, None, "", False, "No application name specified.")

    specs = iter_allowed_app_specs(config)

    # 1. Exact alias match
    matched_spec: AllowedAppSpec | None = None
    for spec in specs:
        if raw in spec.aliases:
            matched_spec = spec
            break

    # 2. Longest word-boundary or substring alias match
    if matched_spec is None:
        alias_pairs: list[tuple[str, AllowedAppSpec]] = [
            (alias, spec) for spec in specs for alias in spec.aliases
        ]
        alias_pairs.sort(key=lambda item: len(item[0]), reverse=True)
        for alias, spec in alias_pairs:
            if re.search(rf"\b{re.escape(alias)}\b", raw):
                matched_spec = spec
                break
        if matched_spec is None:
            for alias, spec in alias_pairs:
                if raw in alias or alias in raw:
                    matched_spec = spec
                    break

    if matched_spec is not None:
        # Prefer trusted Desktop/Start Menu shortcut first (preserves args/Steam/Epic URIs/Squirrel launchers)
        shortcut = _find_windows_shortcut(matched_spec.shortcuts, search_dirs=shortcut_search_dirs)
        if shortcut:
            return AppResolution(
                True,
                shortcut,
                matched_spec.display_name,
                True,
                f"Allowlisted app shortcut resolved: {shortcut}",
            )
        for exe_candidate in matched_spec.executables:
            resolved = _locate_executable(exe_candidate)
            if resolved:
                return AppResolution(
                    True,
                    resolved,
                    matched_spec.display_name,
                    True,
                    f"Allowlisted app resolved: {resolved}",
                )
        return AppResolution(
            False,
            None,
            matched_spec.display_name,
            True,
            f"App '{matched_spec.display_name}' is allowlisted, but its shortcut or executable was not found.",
        )

    # Non-allowlisted executable lookup (flagged so SafetyGuard requires explicit user confirmation!)
    if raw.replace(" ", "").replace("-", "").replace("_", "").isalnum():
        which_path = shutil.which(raw) or shutil.which(f"{raw}.exe")
        if which_path:
            return AppResolution(True, which_path, app_name.strip(), False, f"Unlisted app found at {which_path}")

    return AppResolution(False, None, app_name.strip(), False, f"Application '{app_name}' is not installed or not recognized.")


def _locate_executable(target: str) -> str | None:
    expanded = os.path.expandvars(target)
    if "*" in expanded or "?" in expanded:
        matches = sorted(glob.glob(expanded), reverse=True)
        for m in matches:
            if Path(m).is_file():
                return str(Path(m))
        return None
    p = Path(expanded)
    if p.is_file():
        return str(p)
    found = shutil.which(expanded)
    if found:
        return found
    return None


def launch_application(executable: str, display_name: str) -> tuple[bool, str]:
    """Launch an allowlisted shortcut (.lnk/.url via os.startfile) or executable strictly without shell=True."""
    try:
        suffix = Path(executable).suffix.lower()
        if suffix in (".lnk", ".url"):
            os.startfile(executable)  # type: ignore[attr-defined]
        else:
            subprocess.Popen([executable], shell=False)
        logger.info("Launched application %s (%s)", display_name, executable)
        return True, f"This app {display_name} is open."
    except Exception as exc:
        logger.error("Failed to launch %s: %s", executable, exc)
        return False, f"Failed to launch {display_name}: {exc}"


# ---- REVERSIBLE FLOATING OVERLAY HELPER (Acer QuickPanel hide / restore) ----

_SW_HIDE = 0
_SW_SHOW = 5
_ACER_OVERLAY_TITLES = ("acer quickpanel", "acer purifiedview", "quickpanel")
_ACER_OVERLAY_PROCS = frozenset({"quickpanel.exe", "quickpanelosd.exe", "acerquickpanel.exe"})
_HIDDEN_OVERLAY_HWNDS: set[int] = set()


def _is_acer_quickpanel_title(title: str) -> bool:
    low = (title or "").strip().lower()
    if not low:
        return False
    return any(key in low for key in _ACER_OVERLAY_TITLES)


def _is_acer_quickpanel_process(proc_name: str) -> bool:
    return (proc_name or "").strip().lower() in _ACER_OVERLAY_PROCS


def hide_acer_quickpanel() -> int:
    """Temporarily hide floating Acer QuickPanel overlay windows by process/title (non-destructive, reversible)."""
    if os.name != "nt":
        return 0
    hidden_now = 0
    pid_name_cache: dict[int, str] = {}
    try:
        user32 = ctypes.windll.user32
        enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lparam: int) -> bool:
            nonlocal hidden_now
            if not user32.IsWindowVisible(hwnd):
                return True

            # Check process name first (WinUI/WindowsApps QuickPanel often has an empty Win32 title)
            pid_val = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
            pid = int(pid_val.value)
            if pid not in pid_name_cache:
                try:
                    pid_name_cache[pid] = psutil.Process(pid).name()
                except Exception:
                    pid_name_cache[pid] = ""
            pname = pid_name_cache[pid]

            matched = _is_acer_quickpanel_process(pname)
            if not matched:
                length = user32.GetWindowTextLengthW(hwnd)
                if 0 < length <= 120:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    matched = _is_acer_quickpanel_title(buf.value)

            if not matched:
                return True

            # Extra safety: only hide small floating overlay popups (< 720x520), never full apps
            rect = wintypes.RECT()
            if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w <= 0 or h <= 0 or w > 720 or h > 520:
                    return True

            user32.ShowWindow(hwnd, _SW_HIDE)
            if not user32.IsWindowVisible(hwnd):
                _HIDDEN_OVERLAY_HWNDS.add(int(hwnd))
                hidden_now += 1
            return True

        user32.EnumWindows(enum_proc_type(_cb), 0)
        if hidden_now:
            logger.info("Temporarily hid %d Acer QuickPanel overlay window(s).", hidden_now)
    except Exception as exc:
        logger.debug("hide_acer_quickpanel skipped: %s", exc)
    return hidden_now


def restore_acer_quickpanel() -> int:
    """Restore any Acer QuickPanel overlay windows previously hidden by hide_acer_quickpanel()."""
    if os.name != "nt" or not _HIDDEN_OVERLAY_HWNDS:
        return 0
    restored = 0
    try:
        user32 = ctypes.windll.user32
        for hwnd in list(_HIDDEN_OVERLAY_HWNDS):
            if user32.IsWindow(hwnd):
                user32.ShowWindow(hwnd, _SW_SHOW)
                restored += 1
            _HIDDEN_OVERLAY_HWNDS.discard(hwnd)
        if restored:
            logger.info("Restored %d Acer QuickPanel overlay window(s).", restored)
    except Exception as exc:
        logger.debug("restore_acer_quickpanel skipped: %s", exc)
    return restored

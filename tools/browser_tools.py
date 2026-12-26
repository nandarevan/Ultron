"""Google Chrome URL opener and web search tool with strict URL validation."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, urlparse

logger = logging.getLogger("ultron.tools.browser")

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_HOSTNAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+$", re.I)
_BLOCKED_INTERNAL_PREFIXES = (
    "chrome://",
    "chrome-extension://",
    "chrome-search://",
    "chrome-untrusted://",
    "devtools://",
    "edge://",
    "about:",
    "view-source:",
    "file://",
    "javascript:",
    "data:",
)

# Static read-only Windows UI Automation script (zero user interpolation) to read Chrome's visible address bar.
# Strictly filters to running 'chrome' PIDs so Electron/Edge/VS Code windows (which also use Chrome_WidgetWin_1) are ignored.
# Searches Chrome's top-level ToolBar first (fast, avoids walking large web DOM trees) before any broader fallback.
_CHROME_ACTIVE_URL_PS_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes

$chromeProcs = @(Get-Process -Name chrome -ErrorAction SilentlyContinue)
if ($chromeProcs.Count -eq 0) {
    Write-Output '__NO_CHROME__'
    exit 0
}
$chromePids = @{}
foreach ($p in $chromeProcs) { $chromePids[$p.Id] = $true }

$root = [System.Windows.Automation.AutomationElement]::RootElement
$winCond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::Window
)
$toolbarCond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::ToolBar
)
$editCond = New-Object System.Windows.Automation.PropertyCondition(
    [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
    [System.Windows.Automation.ControlType]::Edit
)
$ctrlLCond = New-Object System.Windows.Automation.AndCondition(
    $editCond,
    (New-Object System.Windows.Automation.PropertyCondition(
        [System.Windows.Automation.AutomationElement]::AccessKeyProperty,
        'Ctrl+L'
    ))
)

function Get-EditValue($el) {
    if (-not $el) { return '' }
    try {
        $vp = $el.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern)
        if ($vp) { return ([string]$vp.Current.Value).Trim() }
    } catch {}
    return ''
}

$windows = $root.FindAll([System.Windows.Automation.TreeScope]::Children, $winCond)
$fallbackUrl = ''

for ($i = 0; $i -lt $windows.Count; $i++) {
    $win = $windows.Item($i)
    if (-not $win) { continue }
    if (-not $chromePids.ContainsKey($win.Current.ProcessId)) { continue }

    # Fast path 1: direct Ctrl+L omnibox lookup (stops immediately before web Document tree)
    $omni = $win.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $ctrlLCond)
    $val = Get-EditValue $omni
    if (-not [string]::IsNullOrWhiteSpace($val)) {
        Write-Output $val
        exit 0
    }

    # Fast path 2: search strictly inside Chrome ToolBar elements (localized UI safe, avoids web page inputs)
    $toolbars = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, $toolbarCond)
    if ($toolbars) {
        for ($t = 0; $t -lt $toolbars.Count; $t++) {
            $tb = $toolbars.Item($t)
            if (-not $tb) { continue }
            $edits = $tb.FindAll([System.Windows.Automation.TreeScope]::Descendants, $editCond)
            if (-not $edits) { continue }
            for ($j = 0; $j -lt $edits.Count; $j++) {
                $ed = $edits.Item($j)
                $v = Get-EditValue $ed
                if ([string]::IsNullOrWhiteSpace($v)) { continue }
                $name = [string]$ed.Current.Name
                if ($name -match 'Address|Bilah alamat|URL|Omnibox') {
                    Write-Output $v
                    exit 0
                }
                if ([string]::IsNullOrWhiteSpace($fallbackUrl) -and $v -match '^(https?://)?[a-zA-Z0-9-]+(\.[a-zA-Z0-9-]+)+(/[^\s]*)?$') {
                    $fallbackUrl = $v
                }
            }
        }
    }
}

if (-not [string]::IsNullOrWhiteSpace($fallbackUrl)) {
    Write-Output $fallbackUrl
} else {
    Write-Output '__NO_URL__'
}
"""


def parse_chrome_address_bar_value(raw_value: str) -> tuple[bool, str | None, str]:
    """Validate a raw URL string read from Chrome's omnibox into a safe public http/https URL."""
    val = (raw_value or "").strip()
    if not val or val in ("__NO_URL__", "__NO_CHROME__"):
        return False, None, "No active public webpage URL detected in Google Chrome."

    low = val.lower()
    if any(low.startswith(prefix) for prefix in _BLOCKED_INTERNAL_PREFIXES):
        return False, None, f"Active Chrome tab is an internal browser page ({val}), not a public website."

    if any(ch.isspace() for ch in val):
        return False, None, "Active Chrome address bar does not contain a direct website URL."

    ok, safe_url, err = normalize_and_validate_url(val)
    if not ok:
        return False, None, err
    return True, safe_url, "OK"


def get_active_chrome_url(timeout: float = 6.0) -> tuple[bool, str | None, str]:
    """Read the visible URL of the active Google Chrome window via Windows UI Automation (100% read-only)."""
    if sys.platform != "win32":
        return False, None, "Active Chrome URL detection is only supported on Windows."

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _CHROME_ACTIVE_URL_PS_SCRIPT],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            creationflags=creationflags,
        )
    except subprocess.TimeoutExpired:
        logger.warning("Timed out reading active Chrome URL via UI Automation.")
        return False, None, "Timed out while reading Google Chrome's active tab."
    except Exception as exc:
        logger.warning("Failed to inspect active Chrome URL: %s", exc)
        return False, None, f"Could not inspect Google Chrome: {exc}"

    output = (proc.stdout or "").strip()
    first_line = output.splitlines()[0].strip() if output else ""
    if first_line == "__NO_CHROME__":
        return False, None, "Google Chrome is not currently open."
    if not first_line or first_line == "__NO_URL__":
        return False, None, "No active website URL detected in Google Chrome (it may be on a New Tab or minimized)."

    ok, safe_url, err = parse_chrome_address_bar_value(first_line)
    if not ok or not safe_url:
        logger.info("Ignored non-public Chrome omnibox value: %r (%s)", first_line, err)
        return False, None, err

    logger.info("Detected active Chrome tab URL: %s", safe_url)
    return True, safe_url, "OK"


def normalize_and_validate_url(raw_url: str) -> tuple[bool, str, str]:
    """Validate and normalize a URL to strictly http/https, preventing scheme & flag injection."""
    candidate = (raw_url or "").strip().strip(".,;!?\"'<>")
    if not candidate:
        return False, "", "Empty URL."

    # Reject flag injection or control characters
    if candidate.startswith("-") or any(ch.isspace() or ord(ch) < 32 for ch in candidate):
        return False, "", f"Invalid URL syntax: {raw_url!r}"

    if "://" not in candidate:
        # Check if someone passed dangerous scheme like javascript:alert(1) or file:/etc/passwd
        if ":" in candidate.split("/", 1)[0]:
            scheme_part = candidate.split(":", 1)[0].lower()
            if scheme_part not in _ALLOWED_SCHEMES:
                return False, "", f"Blocked unsupported URL scheme: {scheme_part!r}"
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        return False, "", f"Blocked URL scheme '{parsed.scheme}'. Only http and https are allowed."

    host = (parsed.hostname or "").strip().lower()
    if not host or (not _HOSTNAME_RE.match(host) and host != "localhost"):
        return False, "", f"Invalid hostname in URL: {candidate!r}"

    return True, candidate, "OK"


def find_chrome_executable(config: dict[str, Any] | None = None) -> str | None:
    """Locate Google Chrome on Windows without shell invocation."""
    candidates: list[str] = []
    if config:
        cfg_path = config.get("browser", {}).get("chrome_path", "")
        if cfg_path:
            candidates.append(cfg_path)

    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates.extend(
        [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            str(Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe") if local_app else "",
        ]
    )

    for path_str in candidates:
        if path_str and Path(path_str).is_file():
            return path_str
    return None


def open_url(url: str, config: dict[str, Any] | None = None) -> tuple[bool, str]:
    """Open a validated http/https URL in Google Chrome (with safe browser fallback)."""
    ok, safe_url, err = normalize_and_validate_url(url)
    if not ok:
        logger.warning("Blocked unsafe URL open attempt: %s (%s)", url, err)
        return False, err

    chrome_exe = find_chrome_executable(config)
    try:
        if chrome_exe:
            # '--' terminates Chrome CLI flags so safe_url is strictly treated as a URL argument
            subprocess.Popen([chrome_exe, "--", safe_url], shell=False)
            logger.info("Opened URL in Chrome: %s", safe_url)
            return True, f"Opened {safe_url} in Google Chrome."
        webbrowser.open(safe_url, new=2)
        logger.info("Opened URL in default browser: %s", safe_url)
        return True, f"Opened {safe_url} in default browser."
    except Exception as exc:
        logger.error("Failed to open URL %s: %s", safe_url, exc)
        return False, f"Failed to open {safe_url}: {exc}"


def web_search(query: str, config: dict[str, Any] | None = None) -> tuple[bool, str]:
    """Perform a web search in Google Chrome using URL-encoded query."""
    clean_query = (query or "").strip()
    if not clean_query:
        return False, "Empty search query."

    template = (config or {}).get("browser", {}).get(
        "search_engine_url", "https://www.google.com/search?q={query}"
    )
    search_url = template.replace("{query}", quote_plus(clean_query))
    return open_url(search_url, config=config)

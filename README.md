# ULTRON: 100% Local Privacy-First AI Assistant & AR 3D Holo-Desk

![Platform](https://img.shields.io/badge/Platform-Windows%2011-0078D6?logo=windows)
![Python](https://img.shields.io/badge/Python-3.11%2B%20%7C%203.15-3776AB?logo=python)
![GUI](https://img.shields.io/badge/GUI-PySide6%20HUD-41CD52)
![LLM](https://img.shields.io/badge/LLM-Local%20Ollama-111111)
![Privacy](https://img.shields.io/badge/Privacy-100%25%20Local%20%26%20Offline-00C8FF)

**ULTRON** is a 100% local, privacy-first, bilingual (**English & Bahasa Indonesia**), voice-controlled AI desktop assistant for Windows 11. It combines a fullscreen holographic **Neural HUD**, a camera-powered **AR 3D Holo-Desk** with two-hand tracking, **local Ollama** tool routing, offline **Faster-Whisper** speech recognition, a custom robotic **Ultron DSP** voice engine, **Clap + Wake-Word Soft Sleep**, **28+ desktop app launching**, and a **100% passive web security posture & ethical Bug Bounty assistant**.

> Created by **Nanda Revan Saputro** (2026)

---

## Core Features

### 1. Fullscreen Neural HUD (`ui/dashboard.py`)
- Launches directly into a sleek fullscreen **Electric-Blue & Obsidian** sci-fi HUD with a glowing animated Ultron core, live dual audio waveform, and activity log.
- **Hands-Free Voice-First Design:** Microphone starts active by default (`Space` or single HUD button toggles Mute/Live).
- **Live Local Hardware Telemetry:** Real-time CPU, RAM, Network, NVIDIA GPU utilization, VRAM, temperature, uptime, and process count.

### 2. AR 3D Holo-Desk & Hand-Tracking Studio (`ui/holodesk.py`, `core/holo_blueprints.py`)
- Powered by local **OpenCV + MediaPipe** 21-landmark two-hand tracking:
  - **Left Hand:** Pinch or dwell-hover to grab 3D component blocks and snap them into the holographic blueprint.
  - **Right Hand:** Move and rotate the 3D hologram freely in mid-air (two open palms to zoom).
- **6 Multi-Material 3D Presets:**
  1. `MODERN HOUSE` (5 parts)
  2. `ULTRON ARMOR` (6 parts, full-body MK-I titanium & crimson emissive)
  3. `BATMAN ARMOR` (6 parts, tactical kevlar, obsidian cape & gold utility belt)
  4. `ARC REACTOR` (4 parts)
  5. `CYBER JET` (5 parts)
  6. `SUPERCAR 3D` (5 parts)
- **Manual 5-Pose → 5-Flight Motion Studio** (for **Ultron Armor** & **Batman Armor**): Choose 1 of 5 distinct 3D action poses first, then unlock 5 live flight animations (with zero auto-selection and zero auto-save).
- **Blender-Ready 3D Export:** Say *"save to my computer"* to trigger the holographic save animation and export **Wavefront `.obj` + companion `.mtl` (colored materials) + 3D-printable `.stl` + `.png` snapshot** into `Ultron/exports/`.

### 3. Bilingual Offline Voice Pipeline (`core/stt_engine.py`, `core/tts_engine.py`)
- **Speech-to-Text:** Local `faster-whisper` (`small`, CPU `int8`) supporting English, Indonesian, and mixed code-switching.
- **Robotic Ultron Voice DSP:** Local Windows SAPI5 / Piper TTS processed through a custom NumPy/SciPy pitch-shift, metallic comb resonance, and subtle ring-modulation chain, played via native Windows kernel `winsound` for zero GIL audio stutter.

### 4. Soft Sleep Mode & Clap + Wake-Phrase (`core/sleep_wake.py`)
- Say *"Ultron, sleep"* or *"Mode tidur"* to turn off the display via Windows API while keeping an ultra-light local clap detector active.
- Clap + say **"Come on Ultron, wake up"** (or **"Ultron bangun"**) → wakes display → speaks *"Yes, Boss. Always ready."* → automatically restores the fullscreen ULTRON HUD → speaks *"Welcome back, Boss."*

### 5. Desktop Apps, Files & Productivity (`tools/system_tools.py`, `tools/email_tools.py`, `tools/whatsapp_tools.py`)
- **Allowlisted App & File Launcher:** Opens documents, folders, and 28+ pre-configured Windows desktop apps/games via `.lnk`/`.url` shortcuts or safe `subprocess.Popen(..., shell=False)` and confirms in English (*"This app \<App Name\> is open."*).
- **Email & WhatsApp Web (Strict HITL):** Supports local persistent Playwright browser profiles or optional `.env` IMAP/SMTP. **Always reads drafts aloud and requires explicit confirmation before sending.**

### 6. 100% Passive Web Security Posture & Ethical Bug Bounty Assistant (`tools/security_audit.py`, `tools/browser_tools.py`)
- **Active Google Chrome Tab Inspection:** Reads the visible URL of whichever public website is currently open in Google Chrome via read-only Windows UI Automation (no browser hooks or DevTools port flags).
- **100% Passive Read-Only Checks ONLY:** Single TLS handshake + single browser-like HTTP `GET` + single RFC 9116 `/.well-known/security.txt` check (SSRF-guarded against private/loopback/metadata IPs). **Zero active scanning, zero fuzzing, zero exploit generation.**
- **Calibrated Severity & Honest Bug Bounty Triage:** Separates normal header-hardening items (`HARDENING_ONLY` / Out-of-Scope) from serious passive signals (`ACTIONABLE_VERIFY`, reported strictly to you first).
- **Local Ethical Bug Bounty Report Draft Generator:** Creates structured HackerOne/Bugcrowd-ready Markdown drafts in `Ultron/reports/` with CWE metadata, official `security.txt` contacts, and a mandatory pre-submission scope & secret-redaction checklist.

---

## System Requirements (Minimum & Recommended)

| Component | Minimum | Recommended |
| :--- | :--- | :--- |
| **OS** | Windows 10 (64-bit) | Windows 11 (64-bit) |
| **CPU** | 4-core x64 (Intel Core i5 / AMD Ryzen 5 or equivalent) | 6+ cores (smooth CPU `faster-whisper` STT + MediaPipe hand tracking) |
| **RAM** | 8 GB RAM (using compact 3B models like `llama3.2:3b`) | 16 GB+ RAM (comfortable for 7B to 8B models + AR 3D Holo-Desk) |
| **GPU / VRAM** | Integrated GPU / CPU only *(Ollama runs slower without GPU)* | Dedicated GPU with 6 to 8 GB+ VRAM *(handled natively by Ollama, no manual CUDA Toolkit changes needed)* |
| **Storage** | ~4 GB free space (`venv` + Whisper `small` + 3B Ollama model) | 8 to 10 GB+ free SSD space (for 7B to 8B models & 3D exports) |
| **Python** | Python 3.11+ (isolated inside `Ultron\venv`) | Python 3.11 to 3.15 |
| **Local LLM** | [Ollama](https://ollama.com/) at `http://localhost:11434` (`llama3.2:3b`) | Ollama with `llama3.1:8b` or `qwen2.5:7b` |
| **Peripherals** | Microphone (voice & clap wake) | Microphone + 720p+ Webcam (for AR 3D Holo-Desk hand tracking) |

---

## Installation & Setup

### 1. Clone the Repository
```powershell
git clone https://github.com/nandarevan/Ultron.git
cd Ultron
```

### 2. Install & Verify Local Ollama
Install [Ollama for Windows](https://ollama.com/), ensure it is running, and pull a local model:
```powershell
ollama pull llama3.2:3b
# Or pull a larger 7B/8B model if you have 6 to 8 GB+ VRAM and 16 GB RAM:
# ollama pull llama3.1:8b
# ollama pull qwen2.5:7b
ollama list
```
*(You can change the active model anytime in `config.json` under `ollama.model`.)*

### 3. Create an Isolated Python Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install --no-deps faster-whisper==1.2.1
```

### 4. Download the Local Whisper STT Model (One-Time Explicit Action)
ULTRON never downloads models silently in the background. Run once to store the offline speech model inside `Ultron\models\whisper\`:
```powershell
.\venv\Scripts\python.exe main.py --download-stt-model
```

---

## How to Run

### One-Click Launcher
Double-click **`run_ultron.bat`** or execute:
```powershell
.\run_ultron.bat
```

### Manual Launch from CMD / PowerShell
```powershell
cd C:\Users\<YourUser>\...\Ultron
.\venv\Scripts\python.exe main.py
```

**Optional CLI Flags:**
- `--windowed`: Launch maximized in a window instead of fullscreen.
- `--no-greeting`: Launch without speaking the startup greeting.
- `--check-health`: Print local Ollama, STT, CPU/RAM, and GPU health and exit.

---

## Voice Command Examples (English & Indonesian)

| Category | English Command | Indonesian Command |
| :--- | :--- | :--- |
| **AR 3D Holo-Desk** | *"Open Holo-Desk"* → *"Ultron armor"* / *"Batman armor"* / *"Modern house"* | *"Buka Holo-Desk"* → *"Rumah"* / *"Armor Batman"* |
| **Holo-Desk Assist & Pose** | *"Ultron assist"* / *"Heroic pose"* / *"Hyper cruise"* / *"Save to my computer"* | *"Ultron bantu pasang semua"* / *"Gabung semua"* / *"Simpan ke komputer"* |
| **Passive Web Audit (Active Chrome Tab)** | *"Check security of this website in Chrome"* / *"Analyze the current tab in Chrome"* | *"Analisa website yang lagi dibuka di Chrome"* / *"Cek bug bounty tab aktif"* |
| **Passive Web Audit (Domain)** | *"Check security of github dot com"* / *"Open kompas dot com and analyze weaknesses"* | *"Cek keamanan dan security.txt di github.com"* |
| **Bug Bounty Report Draft** | *"Create a bug bounty report for IDOR on this website in Chrome"* | *"Buat template laporan bug bounty untuk XSS di web di Chrome"* |
| **Desktop Apps & Files** | *"Open Visual Studio Code"* / *"Open Blender"* / *"Open my documents"* | *"Buka Discord"* / *"Buka folder dokumen"* |
| **Soft Sleep & Wake** | *"Ultron, sleep"* → Clap + *"Come on Ultron, wake up"* | *"Mode tidur"* → Tepuk tangan + *"Ultron bangun"* |
| **Email & WhatsApp (HITL)** | *"Read my emails"* / *"Send WhatsApp to Budi saying I am on my way"* | *"Baca pesan WA terbaru"* / *"Kirim WA ke Budi bilang saya otw"* |
| **Telemetry** | *"Check system status"* | *"Cek status CPU dan GPU"* |

---

## Project Structure

```text
Ultron/
├── main.py                     # Main entry point & thread-safe PySide6 orchestrator
├── run_ultron.bat              # One-click Windows launcher
├── config.json                 # Local model, voice DSP, safety & app allowlist config
├── requirements.txt            # Minimal pinned dependencies (no NVIDIA/CUDA SDKs)
├── .env.example                # Optional IMAP/SMTP placeholder template (no real secrets)
├── .gitignore                  # Protects secrets, sessions, logs, models, exports & reports
├── core/
│   ├── config_loader.py        # Localhost Ollama lock, config loader & secret-redacting logs
│   ├── llm_router.py           # Local Ollama client + fast bilingual deterministic intent router
│   ├── stt_engine.py           # Offline faster-whisper bilingual STT + NumPy VAD
│   ├── tts_engine.py           # Offline TTS + robotic Ultron DSP + native winsound playback
│   ├── sleep_wake.py           # Clap detector + wake-phrase listener + Windows display power API
│   ├── safety_guard.py         # Human-in-the-Loop (HITL) & anti-autonomous execution gate
│   ├── hand_tracker.py         # Local MediaPipe 21-landmark two-hand tracker
│   └── holo_blueprints.py      # Multi-material 3D presets, 5 poses, OBJ/MTL/STL exporter
├── ui/
│   ├── dashboard.py            # Fullscreen Electric-Blue Neural HUD
│   ├── holodesk.py             # AR 3D Holo-Desk renderer, Pose/Flight Studio & save animation
│   ├── styles.qss              # Sci-fi HUD stylesheet
│   └── assets/ultron_head.jpg  # Centerpiece Ultron avatar asset
├── tools/
│   ├── system_tools.py         # Allowlisted Windows app/file resolver & telemetry
│   ├── browser_tools.py        # Safe Chrome URL launcher & read-only active tab UIA reader
│   ├── security_audit.py       # 100% passive HTTP/TLS/security.txt auditor & report draft builder
│   ├── email_tools.py          # Local Playwright or IMAP/SMTP email tool (HITL enforced)
│   └── whatsapp_tools.py       # Local Playwright WhatsApp Web tool (HITL enforced)
└── tests/
    └── test_ultron.py          # Automated unit & offscreen HUD smoke test suite
```

---

## Privacy, Security & Ethical Guarantees

- **100% Local AI & Zero Telemetry:** `validate_local_ollama_url()` rejects any non-loopback Ollama endpoint; HuggingFace/analytics telemetry env vars are disabled at startup.
- **Zero Autonomous Background Actions:** `SafetyGuard` blocks any action that does not originate from an explicit user command. Sensitive actions (`email_send`, `whatsapp_send`, `os_sleep`, executable/outside-directory files) require one-time Human-in-the-Loop approval.
- **Secret Hygiene for GitHub:** `.gitignore` automatically excludes `.env`, `data/` (browser cookies/WhatsApp/Gmail profiles), `logs/`, `models/`, `exports/`, `reports/`, `venv/`, and private key/token files. Never commit real credentials or personal browser profiles.
- **Strictly Passive & Ethical Security Inspection:** The security inspector performs only standard read-only HTTP `GET`, TLS handshake, and RFC 9116 `/.well-known/security.txt` lookups. Always respect legal authorization and official Bug Bounty program scopes before manual testing.

---

## Diagnostics & Automated Tests

```powershell
# Check local Ollama, STT, CPU/RAM, and GPU health
.\venv\Scripts\python.exe main.py --check-health

# Run the full unit and offscreen HUD test suite
.\venv\Scripts\python.exe -m pytest -v
```

---

## Author

**Nanda Revan Saputro** (© 2026)

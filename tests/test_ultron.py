"""Unit and smoke tests for ULTRON Local AI Assistant."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
import pytest

from core.config_loader import SecretRedactingFilter, load_config, validate_local_ollama_url
from core.holo_blueprints import PRESET_BUILDERS, _compile_ai_parts, export_parts_to_3d_files, get_preset_blueprint
from core.llm_router import LLMRouter, detect_language, extract_json_object
from core.safety_guard import RiskLevel, SafetyGuard
from core.sleep_wake import ClapDetector, matches_wake_phrase
from core.tts_engine import _tighten_speech_pauses, apply_ultron_dsp
from tools.browser_tools import normalize_and_validate_url
from tools.email_tools import EmailTools, validate_email_address
from tools.security_audit import (
    SecurityAuditReport,
    TLSReport,
    _is_private_or_restricted_ip,
    format_audit_report,
    parse_set_cookie_headers,
)
from tools.system_tools import (
    _is_acer_quickpanel_process,
    _is_acer_quickpanel_title,
    resolve_application,
    resolve_file_or_folder,
)
from tools.whatsapp_tools import WhatsAppTools


# ---- CONFIG & PRIVACY TESTS ----

def test_load_config_valid() -> None:
    cfg = load_config()
    assert cfg["assistant"]["name"] == "ULTRON"
    assert cfg["ollama"]["base_url"].startswith("http://localhost")
    assert cfg["stt"]["local_files_only"] is True


def test_ollama_url_blocks_remote_hosts() -> None:
    assert validate_local_ollama_url("http://localhost:11434") == "http://localhost:11434"
    assert validate_local_ollama_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    with pytest.raises(ValueError):
        validate_local_ollama_url("https://api.openai.com/v1")
    with pytest.raises(ValueError):
        validate_local_ollama_url("http://192.168.1.50:11434")


def test_secret_redacting_log_filter() -> None:
    filt = SecretRedactingFilter()
    rec = logging.LogRecord(
        "ultron",
        logging.INFO,
        "",
        0,
        "Login failed password=SuperSecret123 token=abc999 Authorization: Bearer eyJhbGciOi.test.sig",
        None,
        None,
    )
    filt.filter(rec)
    msg = rec.getMessage()
    assert "SuperSecret123" not in msg
    assert "abc999" not in msg
    assert "eyJhbGciOi" not in msg
    assert "[REDACTED]" in msg


# ---- SAFETY GUARD (HITL & ANTI-AUTONOMOUS) TESTS ----

def test_safety_guard_blocks_autonomous_execution() -> None:
    guard = SafetyGuard(load_config())
    dec = guard.assess_action("open_url", {"url": "https://example.com"}, origin="background_cron")
    assert not dec.allowed
    assert dec.risk_level == RiskLevel.BLOCKED


def test_safety_guard_requires_confirmation_for_sensitive_tools() -> None:
    guard = SafetyGuard(load_config())

    for tool, params in [
        ("email_send", {"to": "a@example.com", "subject": "Hi", "body": "Test"}),
        ("whatsapp_send", {"contact": "Budi", "message": "Halo"}),
        ("os_sleep", {}),
    ]:
        dec = guard.assess_action(tool, params, origin="user_voice", language="id")
        assert not dec.allowed
        assert dec.requires_confirmation
        assert dec.pending is not None
        assert dec.risk_level == RiskLevel.CONFIRM_CRITICAL

        # One-time approval works once, then replay fails
        approved = guard.approve(dec.pending.action_id)
        assert approved is not None
        assert approved.tool_name == tool
        assert guard.approve(dec.pending.action_id) is None


def test_safety_guard_flags_executables_and_outside_dirs() -> None:
    guard = SafetyGuard(load_config())
    dec_exec = guard.assess_action(
        "open_file_or_folder",
        {"resolved_path": r"C:\Users\Revan\Documents\script.ps1"},
        origin="user_text",
    )
    assert dec_exec.requires_confirmation
    assert dec_exec.risk_level == RiskLevel.CONFIRM_CRITICAL

    dec_out = guard.assess_action(
        "open_file_or_folder",
        {"resolved_path": r"C:\Windows\System32\drivers\etc\hosts"},
        origin="user_text",
        extra_flags={"outside_allowed_dirs"},
    )
    assert dec_out.requires_confirmation


def test_verbal_confirmation_parser() -> None:
    assert SafetyGuard.parse_verbal_confirmation("Yes, send it") == "approve"
    assert SafetyGuard.parse_verbal_confirmation("ya kirim sekarang") == "approve"
    assert SafetyGuard.parse_verbal_confirmation("Jangan kirim, batal") == "deny"
    assert SafetyGuard.parse_verbal_confirmation("No cancel") == "deny"
    assert SafetyGuard.parse_verbal_confirmation("hmm wait a second") == "unclear"


# ---- LLM ROUTER & BILINGUAL PARSER TESTS ----

def test_detect_language_bilingual() -> None:
    assert detect_language("Tolong bukain folder dokumen saya dong") == "id"
    assert detect_language("Ultron buka Chrome terus cek web kompas") == "id"
    assert detect_language("Open my documents folder please") == "en"
    assert detect_language("Check security headers of example.com") == "en"


def test_extract_json_handles_think_tags_and_fences() -> None:
    raw = '<think>Let me classify this carefully.</think>\n```json\n{"tool": "open_url", "params": {"url": "kompas.com"}, "language": "id", "reply": "Siap Boss"}\n```'
    parsed = extract_json_object(raw)
    assert parsed is not None
    assert parsed["tool"] == "open_url"
    assert parsed["params"]["url"] == "kompas.com"


def test_deterministic_sleep_routing() -> None:
    router = LLMRouter(load_config())
    r1 = router.route("Ultron, sleep")
    assert r1.tool == "soft_sleep"
    r2 = router.route("Mode tidur dulu")
    assert r2.tool == "soft_sleep"
    r3 = router.route("Put Windows to sleep")
    assert r3.tool == "os_sleep"


# ---- ULTRON DSP FILTER TESTS ----

def test_ultron_dsp_preserves_valid_waveform() -> None:
    sr = 22050
    t = np.linspace(0, 0.8, int(sr * 0.8), dtype=np.float32)
    dry = 0.5 * np.sin(2.0 * np.pi * 220.0 * t)
    dsp_cfg = dict(load_config()["tts"]["ultron_dsp"])
    processed = apply_ultron_dsp(dry, sr, dsp_cfg)
    # Normal tempo (1.0) preserves original duration cleanly while staying bounded and finite
    assert len(processed) == len(dry)
    assert np.all(np.isfinite(processed))
    assert float(np.max(np.abs(processed))) <= 1.0
    assert float(np.sqrt(np.mean(processed**2))) > 0.05

    # Verify pitch actually shifted DOWN (220 Hz -> ~194 Hz for -2.2 semitones)
    pure_pitch_cfg = dict(dsp_cfg, metallic_mix=0.0, ring_mod_mix=0.0)
    pitched = apply_ultron_dsp(dry, sr, pure_pitch_cfg)
    freqs = np.fft.rfftfreq(len(pitched), 1.0 / sr)
    peak_freq = float(freqs[int(np.argmax(np.abs(np.fft.rfft(pitched))))])
    assert 175.0 < peak_freq < 208.0, f"Expected pitch shift down near ~194Hz, got {peak_freq:.1f}Hz"


def test_tts_pause_tightening_trims_long_gaps() -> None:
    sr = 22050
    tone = 0.4 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 0.2, int(sr * 0.2), dtype=np.float32))
    silence_pad = np.zeros(int(sr * 0.4), dtype=np.float32)
    raw = np.concatenate([silence_pad, tone, silence_pad, tone, silence_pad])
    tight = _tighten_speech_pauses(raw, sr)
    # Leading/trailing 0.4s silence removed and middle 0.4s gap tightened
    assert len(tight) < len(raw) * 0.65


def test_holodesk_blueprints_and_routing() -> None:
    for key in PRESET_BUILDERS:
        bp = get_preset_blueprint(key)
        assert bp.vertices.shape[1] == 3
        assert len(bp.parts) >= 4
        assert all(len(p.faces) >= 4 for p in bp.parts)
        assert len(bp.edges) > 20
        assert len(bp.edge_layers) == len(bp.edges)

    custom = _compile_ai_parts(
        {
            "title": "SPACE TOWER",
            "parts": [
                {"name": "BASE", "shape": "cylinder", "pos": [0, -0.3, 0], "size": [0.5, 0.8, 0.5], "color": "cyan"},
                {"name": "SPIRE", "shape": "pyramid", "pos": [0, 0.4, 0], "size": [0.6, 0.5, 0.6], "color": "blue"},
            ],
        },
        "tower",
    )
    assert custom.title == "SPACE TOWER"
    assert len(custom.parts) == 2

    router = LLMRouter(load_config())
    r_open = router.route("Open holo desk")
    assert r_open.tool == "holodesk_open" and r_open.params["pattern"] == "select"
    assert router.route("holo desk.").params["pattern"] == "select"
    assert router.route("What holo desk now?").params["pattern"] == "select"
    assert router.route("Open hollow desk").tool == "holodesk_open"
    r_house = router.route("Buka holodesk desain rumah")
    assert r_house.tool == "holodesk_open" and r_house.params["pattern"] == "house"
    # Direct short voice triggers while Holo-Desk is open (zero clicking needed)
    r_direct_house = router.route("house", holodesk_active=True)
    assert r_direct_house.tool == "holodesk_open" and r_direct_house.params["pattern"] == "house"
    r_direct_suit = router.route("ultron armor", holodesk_active=True)
    assert r_direct_suit.tool == "holodesk_open" and r_direct_suit.params["pattern"] == "ultron_suit"
    r_save = router.route("simpan 3d", holodesk_active=True)
    assert r_save.tool == "holodesk_save"
    assert router.route("save to 3d file").tool == "holodesk_save"
    assert router.route("simpan jadi file 3d").tool == "holodesk_save"
    r_assist_all = router.route("Ultron bantu pasang semua", holodesk_active=True)
    assert r_assist_all.tool == "holodesk_assist" and r_assist_all.params["action"] == "assist_all"
    assert router.route("Gabung semua").tool == "holodesk_print"
    assert router.route("Start 3D printing").tool == "holodesk_print"
    assert router.route("Close holodesk").tool == "holodesk_close"
    r_bat = router.route("Open Batman armor")
    assert r_bat.tool == "holodesk_open" and r_bat.params["pattern"] == "batman_suit"
    r_pose4 = router.route("superhero landing", holodesk_active=True)
    assert r_pose4.tool == "holodesk_pose" and r_pose4.params["pose"] == "landing"
    r_pose2 = router.route("pose 2", holodesk_active=True)
    assert r_pose2.tool == "holodesk_pose" and r_pose2.params["pose"] == "combat"
    r_flt = router.route("hyper cruise", holodesk_active=True)
    assert r_flt.tool == "holodesk_flight" and r_flt.params["flight"] == "cruise"
    assert router.route("save to my computer").tool == "holodesk_save"
    assert router.route("save this to my computer", holodesk_active=True).tool == "holodesk_save"
    assert router.route("Okay, now let's have to my computer.", holodesk_active=True).tool == "holodesk_save"
    assert router.route("simpan ke komputer saya").tool == "holodesk_save"
    assert router.route("choose pose", holodesk_active=True).tool == "holodesk_pose_studio"
    assert router.route("pilih pose", holodesk_active=True).tool == "holodesk_pose_studio"


def test_batman_and_ultron_5_poses_and_manual_flight_unlock() -> None:
    import os
    from core.holo_blueprints import POSE_OPTIONS, FLIGHT_OPTIONS

    assert len(POSE_OPTIONS) == 5
    assert len(FLIGHT_OPTIONS) == 5

    # Verify Batman Armor 6 parts, vibrant materials, and all 5 poses generate distinct 3D meshes
    for suit_key in ("ultron_suit", "batman_suit"):
        neutral = get_preset_blueprint(suit_key, pose="neutral")
        assert len(neutral.parts) == 6
        pose_means = []
        for pose_key, _, _ in POSE_OPTIONS:
            posed = get_preset_blueprint(suit_key, pose=pose_key)
            assert len(posed.parts) == 6
            pose_means.append(tuple(np.round(posed.vertices.mean(axis=0), 4)))
            assert not np.allclose(posed.vertices[:20], neutral.vertices[:20])
        assert len(set(pose_means)) == 5, f"Expected 5 distinct 3D poses for {suit_key}"

    bat = get_preset_blueprint("batman_suit")
    bat_mats = {m for part in bat.parts for m in part.face_materials}
    assert {"bat_kevlar", "bat_obsidian", "bat_gold", "emissive_white"}.issubset(bat_mats)

    # Verify strict 2-step UI rule: NO auto-selected pose, NO top menu buttons, NO custom card, NO auto-save!
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ui.holodesk import HoloDeskWidget

    app = QApplication.instance() or QApplication([])
    w = HoloDeskWidget(load_config())
    w.resize(1280, 720)
    assert len(w._gallery_cards) == 6
    assert [c.key for c in w._gallery_cards] == ["house", "ultron_suit", "batman_suit", "reactor", "drone", "car"]
    w._layout_ui_regions(1280, 720)
    assert w._action_pads == []  # clean voice-only HUD with zero top buttons

    w.load_project(bat, speak=False)
    # Regression test: multi-frame Stage 2 assemble + grabbing + flying parts must NEVER raise IndexError or glitch!
    for _ in range(3):
        w.grab()
    w._grabbed_part = w._part_states[0]
    w._grab_screen_pos = (420.0, 360.0)
    w._part_states[1].flying = True
    w._part_states[1].fly_t = 0.5
    w._part_states[1].fly_start = (120.0, 240.0)
    for _ in range(3):
        w.grab()
    w._grabbed_part = None
    w._part_states[1].flying = False

    w.enter_pose_studio(speak=False)
    w._layout_ui_regions(1280, 720)
    assert w._action_pads == []

    assert w._selected_pose is None
    assert w._selected_flight is None
    assert not w.select_flight_motion("cruise", speak=False)  # must stay locked before pose!
    assert w._selected_flight is None

    assert w.select_pose("landing", speak=False)
    assert w._selected_pose == "landing"
    assert w._selected_flight is None  # flight also never auto-selected!

    assert w.select_flight_motion("cruise", speak=False)
    assert w._selected_flight == "cruise"
    assert not w._save_anim_active  # MUST NOT auto-save until user says "save to my computer"!
    assert not w._return_to_menu_after_save
    w.close()
    app.processEvents()


def test_holodesk_3d_export_obj_and_stl(tmp_path: Path) -> None:
    bp = get_preset_blueprint("ultron_suit")
    assert len(bp.parts) == 6
    all_mats = {m for part in bp.parts for m in part.face_materials}
    assert {"titanium", "carbon", "chrome", "emissive_crimson"}.issubset(all_mats)

    obj_path, stl_path = export_parts_to_3d_files(bp.title, bp.parts, output_dir=tmp_path)
    mtl_path = obj_path.with_suffix(".mtl")
    assert obj_path.is_file() and stl_path.is_file() and mtl_path.is_file()
    obj_txt = obj_path.read_text(encoding="utf-8")
    mtl_txt = mtl_path.read_text(encoding="utf-8")
    stl_txt = stl_path.read_text(encoding="utf-8")
    assert "v " in obj_txt and "f " in obj_txt and "mtllib " in obj_txt and "usemtl emissive_crimson" in obj_txt
    assert "newmtl titanium" in mtl_txt and "newmtl emissive_crimson" in mtl_txt
    assert stl_txt.startswith("solid ") and "facet normal" in stl_txt and "endsolid" in stl_txt


def test_handsfree_noise_hallucination_filter() -> None:
    from main import is_valid_handsfree_utterance

    assert not is_valid_handsfree_utterance("")
    assert not is_valid_handsfree_utterance("...")
    assert not is_valid_handsfree_utterance("Thank you.")
    assert not is_valid_handsfree_utterance("Thanks for watching!")
    assert is_valid_handsfree_utterance("house")
    assert is_valid_handsfree_utterance("Ultron bantu pasang")
    assert is_valid_handsfree_utterance("save 3D")


# ---- CLAP DETECTOR & WAKE PHRASE TESTS ----

def test_clap_detector_distinguishes_clap_from_hum() -> None:
    det = ClapDetector(sample_rate=16000, clap_mode="single_or_double")
    rng = np.random.default_rng(42)

    # Low steady background room hum should NOT trigger
    t = np.arange(512, dtype=np.float32) / 16000.0
    hum = 0.02 * np.sin(2.0 * np.pi * 120.0 * t)
    for i in range(15):
        trig, _ = det.process_frame(hum, timestamp=i * 0.032)
        assert not trig

    # Crisp broadband transient clap SHOULD trigger
    clap = rng.normal(0.0, 0.45, size=512).astype(np.float32)
    clap[:100] *= np.linspace(0.0, 1.0, 100)
    clap[180:] *= np.exp(-np.linspace(0.0, 4.0, 332))
    trig, count = det.process_frame(clap, timestamp=1.0)
    assert trig
    assert count == 1


def test_wake_phrase_matching_bilingual() -> None:
    phrases = load_config()["sleep_wake"]["wake_phrases"]
    assert matches_wake_phrase("Come on Ultron, wake up!", phrases)
    assert matches_wake_phrase("Come on, Ultron. Wake up!", phrases)
    assert matches_wake_phrase("Come Ultron, wake up!", phrases)
    assert matches_wake_phrase("Ultron bangun dong", phrases)
    assert matches_wake_phrase("Altron wake up", phrases)
    assert matches_wake_phrase("Come on, wake up!", phrases)
    assert not matches_wake_phrase("the weather is nice today", phrases)

    # Also verify direct LLMRouter deterministic wake_up routing (works even outside Soft Sleep)
    router = LLMRouter(load_config())
    r_wake = router.route("Come on, Ultron. Wake up!")
    assert r_wake.tool == "wake_up" and r_wake.source == "deterministic"
    r_wake_id = router.route("Ayo Ultron bangun")
    assert r_wake_id.tool == "wake_up" and r_wake_id.source == "deterministic"


def test_wake_sequence_speaks_restores_ui_and_welcomes_back(monkeypatch) -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import main as ultron_main
    from ui.dashboard import UltronDashboard

    app = QApplication.instance() or QApplication([])
    cfg = load_config()
    dash = UltronDashboard(cfg)
    ctrl = ultron_main.UltronController(cfg, dash, no_greeting=True)

    events: list[str] = []
    monkeypatch.setattr(ultron_main, "wake_display", lambda: events.append("wake_display") or True)
    monkeypatch.setattr(
        ctrl.tts,
        "speak",
        lambda text, interrupt=False: events.append(f"speak:{text}"),
    )
    monkeypatch.setattr(ctrl.tts, "wait_until_idle", lambda timeout=5.0, stop_event=None: True)
    ctrl.sig_soft_sleep.connect(lambda sleeping: events.append(f"soft_sleep:{sleeping}"))

    ctrl._wake_transition_active = True
    ctrl._wake_sequence_worker("Come on Ultron, wake up")
    app.processEvents()

    assert events == [
        "wake_display",
        "speak:Yes, Boss. Always ready.",
        "soft_sleep:False",
        "speak:Welcome back, Boss.",
    ]
    assert not ctrl._wake_transition_active
    ctrl.shutdown()
    dash.close()


# ---- BROWSER, SYSTEM, EMAIL, WHATSAPP & PASSIVE AUDIT TESTS ----

def test_url_validation_blocks_dangerous_schemes_and_flags() -> None:
    ok, url, _ = normalize_and_validate_url("kompas.com.")
    assert ok and url == "https://kompas.com"

    for bad in [
        "javascript:alert(1)",
        "file:///C:/Windows/System32/cmd.exe",
        "data:text/html,<h1>hi</h1>",
        "--remote-debugging-port=9222",
        "http://bad host.com",
    ]:
        ok, _, _ = normalize_and_validate_url(bad)
        assert not ok, f"Should have blocked: {bad}"


def test_system_file_and_app_resolution(tmp_path: Path) -> None:
    cfg = load_config()
    cfg["safety"]["allowed_directories"] = [str(tmp_path)]
    doc = tmp_path / "skripsi_final.txt"
    doc.write_text("Bab 1", encoding="utf-8")

    res = resolve_file_or_folder("skripsi", cfg)
    assert res.found
    assert res.resolved_path == doc.resolve()
    assert not res.outside_allowed_dirs
    assert not res.is_executable

    app_ok = resolve_application("notepad", cfg)
    assert app_ok.found and app_ok.is_allowlisted
    assert app_ok.display_name == "Notepad"
    assert _is_acer_quickpanel_title("Acer QuickPanel")
    assert not _is_acer_quickpanel_title("Visual Studio Code")
    assert _is_acer_quickpanel_process("QuickPanel.exe")
    assert _is_acer_quickpanel_process("QuickPanelOSD.exe")
    assert not _is_acer_quickpanel_process("explorer.exe")


def test_desktop_apps_routing_resolution_and_english_reply(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config()
    router = LLMRouter(cfg)

    # All 28 user desktop apps route deterministically with longest-alias disambiguation
    sample_commands = [
        ("Open Antigravity", "antigravity", "This app Antigravity is open."),
        ("Open Antigravity IDE", "antigravity ide", "This app Antigravity IDE is open."),
        ("Buka Microsoft Edge", "microsoft edge", "This app Microsoft Edge is open."),
        ("Open DBeaver", "dbeaver", "This app DBeaver is open."),
        ("Buka Ollama", "ollama", "This app Ollama is open."),
        ("Open Epic Games Launcher", "epic games launcher", "This app Epic Games Launcher is open."),
        ("Play Death Stranding", "death stranding", "This app Death Stranding is open."),
        ("Buka Postman", "postman", "This app Postman is open."),
        ("Open Free Download Manager", "free download manager", "This app Free Download Manager is open."),
        ("Buka Discord", "discord", "This app Discord is open."),
        ("Open PowerPoint", "powerpoint", "This app PowerPoint is open."),
        ("Buka Google Chrome", "google chrome", "This app Google Chrome is open."),
        ("Open Docker Desktop", "docker desktop", "This app Docker Desktop is open."),
        ("Play God of War Ragnarök", "god of war ragnarok", "This app God of War Ragnarok is open."),
        ("Buka Power BI", "power bi desktop", "This app Power BI Desktop is open."),
        ("Open Excel", "excel", "This app Excel is open."),
        ("Buka VS Code", "visual studio code", "This app Visual Studio Code is open."),
        ("Open Steam", "steam", "This app Steam is open."),
        ("Buka GitHub Desktop", "github desktop", "This app GitHub Desktop is open."),
        ("Open Word", "word", "This app Word is open."),
        ("Buka VLC", "vlc media player", "This app VLC media player is open."),
        ("Open Jupiter Notebook", "jupyter notebook", "This app Jupyter Notebook is open."),
        ("Buka Zoom", "zoom workplace", "This app Zoom Workplace is open."),
        ("Open WinRAR", "winrar", "This app WinRAR is open."),
        ("Buka Laragon", "laragon", "This app Laragon is open."),
        ("Play Hogwarts Legacy", "hogwarts legacy", "This app Hogwarts Legacy is open."),
        ("Buka Mendeley", "mendeley reference manager", "This app Mendeley Reference Manager is open."),
        ("Open Blender", "blender 5.3", "This app Blender 5.3 is open."),
    ]
    for cmd, expected_key, expected_reply in sample_commands:
        res = router.route(cmd)
        assert res.tool == "open_application", f"{cmd} routed to {res.tool}"
        assert res.params["app_name"] == expected_key, f"{cmd} -> {res.params}"
        assert res.reply == expected_reply
        assert res.language == "en"

    # Negative checks: URL/audit commands and partial word overlaps must NOT be hijacked
    assert router._match_allowed_app_intent("Open Chrome and check security of kompas.com") is None
    assert router._match_allowed_app_intent("Open password file") is None

    # Shortcut disambiguation test with mock Desktop containing .lnk and .url files
    for fname in (
        "Antigravity.lnk",
        "Antigravity IDE.lnk",
        "God of War Ragnarök.url",
        "Death Stranding.url",
        "Hogwarts Legacy.url",
        "Blender 5.3.lnk",
        "Discord.lnk",
        "Mendeley Reference Manager.lnk",
    ):
        (tmp_path / fname).write_text("mock", encoding="utf-8")

    r_ag = resolve_application("antigravity", cfg, shortcut_search_dirs=[tmp_path])
    assert r_ag.found and r_ag.is_allowlisted and r_ag.display_name == "Antigravity"
    assert Path(str(r_ag.executable)).name == "Antigravity.lnk"

    r_ide = resolve_application("antigravity ide", cfg, shortcut_search_dirs=[tmp_path])
    assert r_ide.found and r_ide.is_allowlisted and r_ide.display_name == "Antigravity IDE"
    assert Path(str(r_ide.executable)).name == "Antigravity IDE.lnk"

    r_gow = resolve_application("god of war", cfg, shortcut_search_dirs=[tmp_path])
    assert r_gow.found and r_gow.is_allowlisted and r_gow.display_name == "God of War Ragnarok"
    assert Path(str(r_gow.executable)).name == "God of War Ragnarök.url"

    r_blend = resolve_application("blender", cfg, shortcut_search_dirs=[tmp_path])
    assert r_blend.found and r_blend.is_allowlisted and r_blend.display_name == "Blender 5.3"
    assert Path(str(r_blend.executable)).name == "Blender 5.3.lnk"

    # Verify launch_application launches .lnk/.url via os.startfile and returns English message
    started: list[str] = []
    monkeypatch.setattr("tools.system_tools.os.startfile", lambda p: started.append(p), raising=False)
    from tools.system_tools import launch_application

    ok, msg = launch_application(str(r_gow.executable), r_gow.display_name)
    assert ok and msg == "This app God of War Ragnarok is open."
    assert started == [str(r_gow.executable)]


def test_ssrf_private_ip_blocklist() -> None:
    for ip in ("127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1"):
        assert _is_private_or_restricted_ip(ip)
    assert not _is_private_or_restricted_ip("93.184.216.34")


def test_cookie_parser_and_audit_formatting(tmp_path: Path) -> None:
    from tools.security_audit import save_audit_report_markdown

    cookies = [
        "sessionid=secret_val_123; Path=/; HttpOnly",
        "prefs=dark; Path=/; Secure; HttpOnly; SameSite=Lax",
    ]
    findings = parse_set_cookie_headers(cookies)
    assert len(findings) == 1
    assert findings[0].name == "sessionid"
    assert "Secure" in findings[0].missing_flags
    assert "SameSite" in findings[0].missing_flags
    # Cookie value must never leak into findings
    assert "secret_val_123" not in str(findings)

    report = SecurityAuditReport(
        target_url="https://example.com",
        final_url="https://example.com/",
        status_code=200,
        score=72,
        grade="C",
        tls=TLSReport(https_reachable=True, cert_valid=True, protocol_version="TLSv1.3", issuer="DigiCert", not_after="Jan 01 2027", days_remaining=60),
        present_headers={"Strict-Transport-Security": "max-age=31536000"},
        missing_headers=["Content-Security-Policy", "X-Frame-Options"],
        header_notes=[],
        cookie_findings=findings,
        total_cookies=2,
        exposed_banners={"Server": "nginx/1.24.0"},
    )
    assert report.risk_level == "HIGH"
    assert report.needs_responsible_disclosure is True
    assert any(f.category == "CSP / XSS Defense" for f in report.findings)
    assert any(f.category == "Clickjacking" for f in report.findings)

    hud_id, spoken_id = format_audit_report(report, "id")
    assert "LAPORAN AUDIT KEAMANAN PASIF" in hud_id
    assert "Responsible Disclosure" in hud_id
    assert "TIDAK menghubungi pemilik situs otomatis" in hud_id
    assert "72" in spoken_id
    hud_en, spoken_en = format_audit_report(report, "en")
    assert "PASSIVE SECURITY POSTURE REPORT" in hud_en
    assert "TLSv1.3" in spoken_en

    md_path = save_audit_report_markdown(report, hud_id, output_dir=tmp_path)
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Responsible Disclosure Notice" in md_text and "CSP / XSS Defense" in md_text

    # Verify fast deterministic routing for URL & spoken domain security audits
    router = LLMRouter(load_config())
    r_id = router.route("Buka https://www.kompas.com/ di Chrome dan analisa kelemahan dan kerentanannya")
    assert r_id.tool == "security_audit"
    assert r_id.params["url"] == "https://www.kompas.com/"
    assert r_id.params["open_in_browser"] is True

    r_spoken = router.route("Analisa potensi hack kompas dot com")
    assert r_spoken.tool == "security_audit"
    assert r_spoken.params["url"] == "kompas.com"
    assert r_spoken.params["open_in_browser"] is False


def test_calibrated_severity_security_txt_and_chrome_tab_audit(tmp_path: Path, monkeypatch) -> None:
    import subprocess
    from tools.browser_tools import get_active_chrome_url, parse_chrome_address_bar_value
    from tools.security_audit import (
        CookieFinding,
        SecurityTxtInfo,
        parse_security_txt,
        save_audit_report_markdown,
    )

    # 1. Hardening-only posture (like kompas.com: valid TLSv1.3, missing CSP/HSTS, brand Server=KG Media)
    hardening_report = SecurityAuditReport(
        target_url="https://www.kompas.com/",
        final_url="https://www.kompas.com/",
        status_code=200,
        score=45,
        grade="D",
        tls=TLSReport(
            https_reachable=True,
            cert_valid=True,
            protocol_version="TLSv1.3",
            issuer="Amazon",
            not_after="May 19 00:23:05 2027 GMT",
            days_remaining=143,
        ),
        present_headers={"X-Frame-Options": "SAMEORIGIN", "X-Content-Type-Options": "nosniff"},
        missing_headers=["Content-Security-Policy", "Strict-Transport-Security", "Referrer-Policy", "Permissions-Policy"],
        header_notes=[],
        cookie_findings=[],
        total_cookies=0,
        exposed_banners={"Server": "KG Media"},
    )
    assert hardening_report.risk_level == "MEDIUM"
    assert hardening_report.needs_responsible_disclosure is False
    assert hardening_report.bounty_verdict == "HARDENING_ONLY"
    severities = {f.category: f.severity for f in hardening_report.findings}
    assert severities["CSP / XSS Defense"] == "MEDIUM"
    assert severities["HSTS / MITM Defense"] == "MEDIUM"
    assert severities["Server Brand Header"] == "INFO"

    hud_id, spoken_id = format_audit_report(hardening_report, "id")
    assert "Out-of-Scope" in hud_id
    assert "pengerasan" in spoken_id.lower()

    # Non-sensitive preference cookie missing flags stays MEDIUM (HARDENING_ONLY), not HIGH
    non_sens_report = SecurityAuditReport(
        target_url="https://site.example",
        final_url="https://site.example/",
        status_code=200,
        score=85,
        grade="B",
        tls=TLSReport(https_reachable=True, cert_valid=True, protocol_version="TLSv1.3"),
        present_headers={
            "Content-Security-Policy": "default-src 'self'",
            "Strict-Transport-Security": "max-age=31536000",
            "X-Frame-Options": "DENY",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "strict-origin",
            "Permissions-Policy": "camera=()",
        },
        missing_headers=[],
        header_notes=[],
        cookie_findings=[CookieFinding("theme_pref", ["HttpOnly", "SameSite"])],
        total_cookies=1,
        exposed_banners={"Server": "nginx/1.24.0"},
    )
    assert non_sens_report.risk_level == "MEDIUM"
    assert non_sens_report.bounty_verdict == "HARDENING_ONLY"
    assert any(f.category == "Version Disclosure" and f.severity == "LOW" for f in non_sens_report.findings)

    # 2. RFC 9116 /.well-known/security.txt parser (valid HackerOne policy vs HTML error page)
    sec_body = (
        "# Official Security Policy\n"
        "Contact: mailto:security@example.org\n"
        "Contact: https://hackerone.com/example\n"
        "Policy: https://example.org/security/policy\n"
        "Acknowledgments: https://example.org/security/hof\n"
        "Expires: 2027-12-31T23:59:00.000Z\n"
    )
    sec_info = parse_security_txt(sec_body, url="https://example.org/.well-known/security.txt")
    assert sec_info.found is True
    assert sec_info.platform_hint == "HackerOne"
    assert "https://hackerone.com/example" in sec_info.contacts
    assert sec_info.policy == "https://example.org/security/policy"
    assert sec_info.acknowledgments == "https://example.org/security/hof"

    html_fake = parse_security_txt("<!DOCTYPE html><html><body>Contact: fake@example.com</body></html>")
    assert html_fake.found is False

    # High-risk CORS + security.txt report -> ACTIONABLE_VERIFY + reported strictly to user first
    cors_report = SecurityAuditReport(
        target_url="https://api.example.org",
        final_url="https://api.example.org/",
        status_code=200,
        score=70,
        grade="C",
        tls=TLSReport(https_reachable=True, cert_valid=True, protocol_version="TLSv1.3"),
        present_headers={"Strict-Transport-Security": "max-age=31536000"},
        missing_headers=[],
        header_notes=[],
        cookie_findings=[],
        total_cookies=0,
        exposed_banners={},
        cors_warning="Access-Control-Allow-Origin: * combined with Access-Control-Allow-Credentials: true.",
        security_txt=sec_info,
    )
    assert cors_report.risk_level == "HIGH"
    assert cors_report.needs_responsible_disclosure is True
    assert cors_report.bounty_verdict == "ACTIONABLE_VERIFY"
    hud_en, spoken_en = format_audit_report(cors_report, "en")
    assert "HackerOne" in hud_en and "https://example.org/security/policy" in hud_en
    assert "HackerOne" in spoken_en
    md_path = save_audit_report_markdown(cors_report, hud_en, output_dir=tmp_path)
    md_txt = md_path.read_text(encoding="utf-8")
    assert "ACTIONABLE_VERIFY" in md_txt and "Official Bug Bounty" in md_txt and "HackerOne" in md_txt

    # 3. Chrome address bar URL validation & mocked active-tab detection
    ok_u, norm_u, _ = parse_chrome_address_bar_value("www.kompas.com/tren")
    assert ok_u and norm_u == "https://www.kompas.com/tren"
    ok_http, norm_http, _ = parse_chrome_address_bar_value("http://example.org/test")
    assert ok_http and norm_http == "http://example.org/test"
    for blocked in (
        "chrome://settings",
        "chrome-extension://abcdef/popup.html",
        "about:blank",
        "file:///C:/Windows/win.ini",
        "javascript:alert(1)",
        "how to hunt bug bounties",
        "__NO_URL__",
    ):
        ok_b, u_b, _ = parse_chrome_address_bar_value(blocked)
        assert not ok_b and u_b is None, f"Should reject Chrome omnibox value: {blocked!r}"

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="github.com/security\n", stderr=""),
    )
    ok_c, chrome_u, _ = get_active_chrome_url()
    assert ok_c and chrome_u == "https://github.com/security"

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="__NO_CHROME__\n", stderr=""),
    )
    ok_no, no_u, no_msg = get_active_chrome_url()
    assert not ok_no and no_u is None and "Chrome" in no_msg

    # 4. LLMRouter active Chrome tab & bug bounty routing
    router = LLMRouter(load_config())
    for phrase in (
        "Analisa website yang lagi dibuka di Chrome",
        "Cek bug bounty website di Chrome sekarang",
        "Analyze security of this website in Chrome",
        "Buka Chrome dan analisa kerentanan web sekarang",
        "Cek kelemahan tab aktif sekarang",
    ):
        r = router.route(phrase)
        assert r.tool == "security_audit", f"{phrase!r} routed to {r.tool}"
        assert r.params["url"] == ""
        assert r.params["from_active_chrome"] is True
        assert r.params["open_in_browser"] is False

    # security.txt in utterance must NOT be mistaken for the target domain!
    r_sectxt = router.route("Cek security.txt dan bug bounty di kompas.com")
    assert r_sectxt.tool == "security_audit"
    assert r_sectxt.params["url"] == "kompas.com"


def test_bug_bounty_report_draft_generator_and_routing(tmp_path: Path) -> None:
    from tools.security_audit import (
        SecurityTxtInfo,
        create_bug_bounty_report_draft,
        detect_vuln_category,
    )

    # 1. Category detection (ID & EN)
    assert detect_vuln_category("Broken Access Control / IDOR on profile API") == "idor"
    assert detect_vuln_category("Stored XSS in comment box") == "xss"
    assert detect_vuln_category("SSRF webhook issue") == "ssrf"
    assert detect_vuln_category("Celah logika bisnis pada voucher") == "business_logic"
    assert detect_vuln_category("Something custom") == "general"

    # 2. Local Markdown report generation with official security.txt metadata & ethical checklist
    sec = SecurityTxtInfo(
        found=True,
        url="https://example.org/.well-known/security.txt",
        contacts=["https://hackerone.com/example"],
        policy="https://example.org/security/policy",
        platform_hint="HackerOne",
    )
    md_path, hud_en, spoken_en = create_bug_bounty_report_draft(
        target_url="https://api.example.org/v1/orders",
        vuln_type="idor",
        notes="Test Account A could read Test Account B's order summary.",
        security_txt=sec,
        language="en",
        output_dir=tmp_path,
    )
    assert md_path.is_file()
    assert md_path.name.startswith("bounty_draft_api_example_org_idor_")
    md_txt = md_path.read_text(encoding="utf-8")
    assert "CWE-639" in md_txt
    assert "HackerOne" in md_txt and "https://example.org/security/policy" in md_txt
    assert "Pre-Submission Ethical & Scope Checklist" in md_txt
    assert "Redacted all secrets" in md_txt
    assert "Steps to Reproduce (Human-Verified)" in md_txt
    assert "Recommended Remediation" in md_txt
    assert "Test Account A" in md_txt
    assert "BUG BOUNTY REPORT DRAFT CREATED" in hud_en
    assert "reports folder" in spoken_en.lower()

    # Placeholder mode (no target URL provided -> still creates a clean template cleanly)
    md_blank, hud_id, spoken_id = create_bug_bounty_report_draft(
        target_url="",
        vuln_type="xss",
        language="id",
        output_dir=tmp_path,
    )
    assert md_blank.is_file()
    assert "[https://in-scope-target.example.com/endpoint]" in md_blank.read_text(encoding="utf-8")
    assert "DRAFT LAPORAN BUG BOUNTY TERBUAT" in hud_id
    assert "folder reports" in spoken_id.lower()

    # 3. SafetyGuard allows user-triggered draft & blocks autonomous background trigger
    guard = SafetyGuard(load_config())
    assert guard.assess_action("bounty_report_draft", {}, origin="user_voice").allowed
    assert not guard.assess_action("bounty_report_draft", {}, origin="background_cron").allowed

    # 4. Deterministic voice routing (zero clash with passive security_audit or email_draft!)
    router = LLMRouter(load_config())
    r_en = router.route("Create a bug bounty report for IDOR on github dot com")
    assert r_en.tool == "bounty_report_draft"
    assert r_en.params["url"] == "github.com"
    assert r_en.params["vuln_type"] == "idor"

    r_chrome = router.route("Create bug bounty report draft for this website in Chrome")
    assert r_chrome.tool == "bounty_report_draft"
    assert r_chrome.params["url"] == ""
    assert r_chrome.params["from_active_chrome"] is True

    r_id = router.route("Buat template laporan bug bounty untuk XSS di web yang lagi dibuka di Chrome")
    assert r_id.tool == "bounty_report_draft"
    assert r_id.params["vuln_type"] == "xss"
    assert r_id.params["from_active_chrome"] is True

    # Ensure passive audit commands still go to security_audit (NOT bounty_report_draft)
    r_audit = router.route("Check bug bounty for this website in Chrome")
    assert r_audit.tool == "security_audit"
    # Ensure email draft does NOT get hijacked by _FAST_BOUNTY_DRAFT_RE
    assert router._check_fast_intents("Create an email draft to Budi", "en") is None


def test_email_and_whatsapp_enforce_hard_approval_flag() -> None:
    cfg = load_config()
    em = EmailTools(cfg)
    assert validate_email_address("user@example.com")
    assert not validate_email_address("not-an-email")
    ok, msg = em.send_email("user@example.com", "Test", "Body", approved=False)
    assert not ok and "BLOCKED" in msg

    wa = WhatsAppTools(cfg)
    ok_w, msg_w = wa.send_message("Budi", "Halo", approved=False)
    assert not ok_w and "BLOCKED" in msg_w


# ---- PYSIDE6 HUD OFFSCREEN SMOKE TEST ----

def test_pyside6_hud_offscreen_smoke() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from core.llm_router import OllamaHealth
    from core.stt_engine import STTStatus
    from tools.system_tools import SystemMetrics
    from ui.dashboard import UltronDashboard

    app = QApplication.instance() or QApplication([])
    dash = UltronDashboard(load_config())
    # Verify minimal voice-only UI (no top status pills/model selector, no text input/send button)
    assert not hasattr(dash, "cmd_input")
    assert not hasattr(dash, "model_combo")
    assert not hasattr(dash, "ollama_pill")
    assert hasattr(dash, "voice_btn")
    assert dash.watermark_lbl.text() == "© 2026 Nanda Revan Saputro"

    dash.append_log("ULTRON", "Smoke test online.")
    dash.update_metrics(SystemMetrics(22.0, 6.4, 16.0, 40.0, "RTX 5060", 15.0, 2048.0, 8192.0, 52.0, 128.0, 4200, 195))
    dash.update_ollama_health(OllamaHealth(True, "http://localhost:11434", "llama3.1:8b", "llama3.1:8b", ["llama3.1:8b"]))
    dash.update_stt_status(STTStatus(True, True, True, "small", "Ready"))
    assert not dash.download_stt_btn.isVisible()
    dash.core_widget.set_audio_level(0.6)
    dash.core_widget.grab()  # Exercises QPainter paintEvent cleanly
    dash.close()
    app.processEvents()

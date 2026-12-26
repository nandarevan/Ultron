"""Local Ollama LLM client and fast bilingual (ID/EN) structured intent & tool router."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import requests

from core.config_loader import validate_local_ollama_url
from core.safety_guard import KNOWN_TOOLS
from tools.security_audit import detect_vuln_category
from tools.system_tools import _normalize_app_token, iter_allowed_app_specs

logger = logging.getLogger("ultron.llm_router")

_INDONESIAN_MARKERS = frozenset(
    {
        "buka",
        "bukain",
        "bukakan",
        "tolong",
        "dong",
        "cek",
        "periksa",
        "audit",
        "tidur",
        "bangun",
        "kirim",
        "kirimkan",
        "baca",
        "bacakan",
        "pesan",
        "keamanan",
        "situs",
        "dokumen",
        "skripsi",
        "saya",
        "aku",
        "kamu",
        "yang",
        "untuk",
        "dengan",
        "dari",
        "terus",
        "lalu",
        "dan",
        "ke",
        "di",
        "ini",
        "itu",
        "apa",
        "bagaimana",
        "berapa",
        "halo",
        "selamat",
        "cari",
        "carikan",
        "berkas",
        "komputer",
        "laptop",
        "sistem",
        "siaga",
        "batal",
        "jangan",
        "bilang",
        "kelemahan",
        "celah",
        "unduhan",
    }
)

_SOFT_SLEEP_PATTERNS = [
    re.compile(r"\b(ultron[,\s]+)?(go\s+to\s+sleep|sleep\s+mode|soft\s+sleep|standby(\s+mode)?|sleep)\b", re.I),
    re.compile(r"\b(ultron[,\s]+)?(mode\s+tidur|tidur(\s+dulu)?|mode\s+siaga|istirahat)\b", re.I),
]

_OS_SLEEP_PATTERNS = [
    re.compile(
        r"\b(windows\s+sleep|os\s+sleep|full\s+sleep|suspend\s+(windows|pc|laptop|system)|put\s+(windows|pc|laptop)\s+to\s+sleep)\b",
        re.I,
    ),
    re.compile(r"\b(tidurkan\s+(windows|komputer|laptop|pc|sistem)|sleep\s+windows)\b", re.I),
]

_FAST_WAKE_UP_RE = re.compile(
    r"\b((come(\s+on)?|c'mon|ayo|hey|hai)?[\s,.!?]*(ultron|altron|oltron|ultra)[\s,.!?]+(wake\s*up|bangun)|(wake\s*up|bangun)[\s,.!?]+(ultron|altron|oltron))\b",
    re.I,
)

_FAST_STATUS_RE = re.compile(
    r"^(ultron[,\s]+)?(cek\s+|check\s+|show\s+)?(system\s+status|status\s+sistem|cpu|gpu|ram|telemetry|telemetri)[\s?.!]*$",
    re.I,
)

_FAST_BOUNTY_DRAFT_RE = re.compile(
    r"\b((create|make|generate|write|draft|prepare|buat|buatin|buatkan|bikin|bikinin)\s+(?:(?:a|an|me|the|new)\s+)?(?:(?:draft|template|report|laporan)\s+(?:of|for|untuk)?\s*)?(bug\s*bounty|bounty|vulnerability|disclosure|kerentanan)(?:\s+(?:report|draft|template|laporan))?|(bug\s*bounty|bounty|disclosure)\s+(report|draft|template|laporan)|(template|draft)\s+(?:laporan\s+)?(bug\s*bounty|bounty|kerentanan|vulnerability|disclosure))\b",
    re.I,
)

_FAST_AUDIT_KEYWORDS_RE = re.compile(
    r"\b(analisa|analisis|analyze|audit|cek\s+keamanan|check\s+security|periksa\s+keamanan|keamanan|kelemahan|kerentanan|celah|vulnerability|vulnerabilities|weakness|weaknesses|potensi\s+(ke\s*)?hack|security\s+(audit|check|posture|scan)|bug\s*bounty|bounty|bug\s*hunter|responsible\s+disclosure|security\.txt)\b",
    re.I,
)

_FAST_ACTIVE_CHROME_RE = re.compile(
    r"\b(chrome|browser|tab(\s+(ini|sekarang|aktif))?|web(site)?\s+(ini|sekarang|yang\s+(lagi\s+|sedang\s+)?(di\s*buka|kebuka|terbuka))|situs\s+(ini|sekarang|yang\s+(lagi\s+|sedang\s+)?(di\s*buka|kebuka|terbuka))|halaman\s+(ini|sekarang)|yang\s+(lagi\s+|sedang\s+)?(di\s*buka|kebuka|terbuka)|current\s+(tab|page|site|website)|active\s+(tab|page|site|website)|open\s+(tab|website|site)|this\s+(website|site|page|tab))\b",
    re.I,
)

_FAST_DOMAIN_RE = re.compile(
    r"\b((?:https?://)?(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/[^\s,;\"']*)?)",
    re.I,
)

_NON_DOMAIN_FILE_EXTS = frozenset(
    {".txt", ".md", ".pdf", ".py", ".json", ".obj", ".stl", ".mtl", ".png", ".jpg", ".jpeg", ".exe", ".lnk", ".bat"}
)

_FAST_SPOKEN_DOMAIN_RE = re.compile(
    r"\b([a-z0-9-]+)\s+(?:dot|titik)\s+(co\s+(?:dot|titik)\s+id|go\s+(?:dot|titik)\s+id|ac\s+(?:dot|titik)\s+id|or\s+(?:dot|titik)\s+id|com|id|org|net|io|ai|gov|edu|co|app|dev)\b",
    re.I,
)

_FAST_HOLODESK_CLOSE_RE = re.compile(
    r"\b(close|exit|stop|tutup|keluar|matikan)\s+(the\s+)?(holo\s*desk|holodesk|hollow\s*desk|halo\s*desk|holo\s*des|3d\s*desk|mode\s*holo)\b",
    re.I,
)

_FAST_HOLODESK_SAVE_RE = re.compile(
    r"\b(save|export|simpan)\s+(?:(?:this|it|the|my|to|as|ke|jadi|sebagai|di)\s+){0,3}(my\s+)?(computer|komputer|laptop|pc|3d(\s+file)?|model|file|desain|design|obj|stl|hologram|ini|nya)\b",
    re.I,
)

_FAST_HOLODESK_ASSIST_RE = re.compile(
    r"\b(ultron\s+(bantu|assist|help|pasang|rakit|assemble|auto\s*fit)|bantu\s+(pasang|rakit|saya|aku)|auto\s*fit|assemble\s+all|pasang\s+semua|tambah\s+balok|add\s+block)\b",
    re.I,
)

_FAST_HOLODESK_PRINT_RE = re.compile(
    r"\b(start|begin|run|mulai|cetak|jalankan|gas|gabung|fuse)\s+(the\s+)?(3d\s*print(ing)?|holo\s*print(ing)?|print(ing)?|semua|sekarang|3d|all|now)?\b",
    re.I,
)

_FAST_HOLODESK_MENU_RE = re.compile(
    r"\b(kembali\s+ke\s+(menu|pilihan)|menu\s+utama|ganti\s+desain|pilih\s+desain|show\s+projects|main\s+menu|back\s+to\s+(menu|projects)|switch\s+design)\b",
    re.I,
)

_FAST_HOLODESK_OPEN_RE = re.compile(
    r"\b(holo\s*desk|holodesk|hollow\s*desk|halo\s*desk|holo\s*des|3d\s*desk|mode\s*holo)\b",
    re.I,
)

_FAST_HOLODESK_DESIGN_RE = re.compile(
    r"\b(pilih\s+(rumah|house|ultron|batman|kostum|reaktor|reactor|drone|jet|mobil|car)|desain\s+3d|design\s+3d|desain\s+kostum|design\s+(an?\s+)?(ultron|batman)|desain\s+rumah|design\s+(a\s+)?house|desain\s+mobil|desain\s+drone|desain\s+reaktor|buat\s+desain|buat\s+pola|desain\s+\w+\s+3d)\b",
    re.I,
)

_FAST_APP_OPEN_VERB_RE = re.compile(
    r"\b(open|launch|start|run|play|buka|bukain|bukakan|jalankan|nyalain|nyalakan|main|mainkan)\b",
    re.I,
)

_FAST_APP_SKIP_RE = re.compile(
    r"(https?://|www\.|\b[a-z0-9-]+\.(com|org|net|id|io|co|ai|gov|edu)\b|\b(security|keamanan|audit|kelemahan|kerentanan|celah|bounty|analisa|analisis|analyze|vulnerability|weakness|hack|search|cari|carikan|terus|lalu)\b)",
    re.I,
)

# Compact high-signal system prompt (~460 tokens) for low-latency prefill & strict language mirroring
_SYSTEM_PROMPT = """You are ULTRON, a 100% local bilingual (English & Indonesian) AI assistant on Windows 11.
Persona: sharp, calm, loyal ("Boss"), very concise (1 short spoken sentence max).
STRICT RULE: Match the user's language! If English -> reply ONLY in English ("language":"en"). If Indonesian -> reply ONLY in Indonesian ("language":"id").

Return ONLY a single JSON object (no markdown, no extra text):
{"tool":"<tool_name>","params":{...},"language":"en"|"id","reply":"<brief spoken reply>"}

Tools:
- open_file_or_folder: {"target":"<documents|downloads|desktop|pictures|music|videos|filename|path>"}
- open_application: {"app_name":"<desktop app name, e.g. chrome|edge|discord|vscode|antigravity|antigravity ide|blender|word|excel|powerpoint|power bi|dbeaver|postman|docker|steam|epic games|github desktop|vlc|jupyter notebook|zoom|winrar|laragon|mendeley|ollama|free download manager|death stranding|god of war ragnarok|hogwarts legacy>"}
- open_url: {"url":"<domain or https url>"}
- web_search: {"query":"<search query>"}
- security_audit: {"url":"<domain or https url, or empty string to inspect active Chrome tab>","open_in_browser":true|false,"from_active_chrome":true|false}
- bounty_report_draft: {"url":"<optional domain/url or empty for active Chrome tab>","vuln_type":"<idor|auth_bypass|xss|csrf|ssrf|sqli|business_logic|info_disclosure|cors|open_redirect|general>","notes":"<optional brief summary of user-verified finding>","from_active_chrome":true|false}
- holodesk_open: {"pattern":"select|house|ultron_suit|batman_suit|reactor|drone|car|custom","prompt":"<optional custom 3D object>"}
- holodesk_design: {"pattern":"select|house|ultron_suit|batman_suit|reactor|drone|car|custom","prompt":"<exact object user wants to design in 3D>"}
- holodesk_print: {}
- holodesk_close: {}
- email_read: {"limit":5,"query":""}
- email_draft: {"to":"<email>","subject":"<subj>","body":"<body>"}
- email_send: {"to":"<email>","subject":"<subj>","body":"<body>"}
- whatsapp_read: {"contact":"","limit":5}
- whatsapp_send: {"contact":"<name or phone>","message":"<text>"}
- soft_sleep: {}
- os_sleep: {}
- system_status: {}
- chat: {}

Examples:
"Hello Ultron" -> {"tool":"chat","params":{},"language":"en","reply":"Online and ready, Boss."}
"Halo Ultron" -> {"tool":"chat","params":{},"language":"id","reply":"Online dan siap, Boss."}
"Activate holodesk" -> {"tool":"holodesk_open","params":{"pattern":"select","prompt":""},"language":"en","reply":"Welcome, Boss. Wanna try something new?"}
"Buka holodesk desain rumah" -> {"tool":"holodesk_design","params":{"pattern":"house","prompt":"rumah modern"},"language":"id","reply":"Holo-Desk aktif. Pola 3D rumah siap diikuti tangan Anda, Boss."}
"Design a spaceship in 3D" -> {"tool":"holodesk_design","params":{"pattern":"custom","prompt":"spaceship"},"language":"en","reply":"Generating custom 3D spaceship blueprint on Holo-Desk, Boss."}
"Start 3D printing" -> {"tool":"holodesk_print","params":{},"language":"en","reply":"Initiating holographic 3D print sequence, Boss."}
"Tolong bukain folder dokumen" -> {"tool":"open_file_or_folder","params":{"target":"documents"},"language":"id","reply":"Membuka folder Documents, Boss."}
"Open Chrome and check security of kompas.com" -> {"tool":"security_audit","params":{"url":"kompas.com","open_in_browser":true},"language":"en","reply":"Opening kompas.com and running passive security inspection, Boss."}
"""


@dataclass
class OllamaHealth:
    online: bool
    base_url: str
    configured_model: str
    active_model: str
    available_models: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class IntentResult:
    tool: str
    params: dict[str, Any]
    reply: str
    language: str
    source: str = "ollama"
    raw_response: str = ""


def detect_language(text: str, default: str = "en") -> str:
    """Detect whether text is primarily Indonesian ('id') or English ('en')."""
    if not text:
        return "id" if default == "id" else "en"
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    if not tokens:
        return "id" if default == "id" else "en"
    id_hits = sum(1 for t in tokens if t in _INDONESIAN_MARKERS)
    if id_hits >= 2 or (len(tokens) <= 4 and id_hits >= 1):
        return "id"
    return "en"


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Robustly extract the first valid JSON object from an LLM response."""
    cleaned = _strip_think_tags(raw_text)
    if not cleaned:
        return None

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escaped = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = cleaned[start : idx + 1]
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break
        start = cleaned.find("{", start + 1)
    return None


class LLMRouter:
    """Routes bilingual natural language commands via local Ollama with low-latency pre-warming."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        ollama_cfg = config.get("ollama", {})
        self.base_url = validate_local_ollama_url(ollama_cfg.get("base_url", "http://localhost:11434"))
        self.configured_model: str = ollama_cfg.get("model", "llama3.1:8b")
        self.active_model: str = self.configured_model
        self.fallback_models: list[str] = list(ollama_cfg.get("fallback_models", []))
        self.timeout_seconds: float = float(ollama_cfg.get("timeout_seconds", 120))
        self.temperature: float = float(ollama_cfg.get("temperature", 0.2))
        self.keep_alive: str = str(ollama_cfg.get("keep_alive", "30m"))
        self.num_ctx: int = int(ollama_cfg.get("num_ctx", 2048))
        self.num_predict: int = int(ollama_cfg.get("num_predict", 160))
        self.max_history_turns: int = int(config.get("assistant", {}).get("max_history_turns", 4))
        self._history: list[dict[str, str]] = []
        self._session = requests.Session()

    def clear_history(self) -> None:
        self._history.clear()

    def set_model(self, model_name: str) -> None:
        if model_name and isinstance(model_name, str):
            self.active_model = model_name.strip()
            logger.info("Active Ollama model switched to: %s", self.active_model)

    def warm_up_model(self) -> bool:
        """Load local Ollama model into GPU VRAM and prefill system prompt KV-cache for instant first reply."""
        try:
            resp = self._session.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.active_model,
                    "messages": [
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": "ready"},
                    ],
                    "stream": False,
                    "keep_alive": self.keep_alive,
                    "options": {
                        "num_ctx": self.num_ctx,
                        "num_predict": 1,
                    },
                },
                timeout=90.0,
            )
            resp.raise_for_status()
            logger.info("Local Ollama model '%s' pre-warmed with system prompt KV-cache.", self.active_model)
            return True
        except requests.RequestException as exc:
            logger.debug("Ollama warm-up skipped: %s", exc)
            return False

    def check_health(self) -> OllamaHealth:
        """Check whether local Ollama is reachable and resolve the best available local model."""
        try:
            resp = self._session.get(f"{self.base_url}/api/tags", timeout=3.0)
            resp.raise_for_status()
            payload = resp.json()
            models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
            selected = self._select_installed_model(models)
            if selected:
                self.active_model = selected
            return OllamaHealth(
                online=True,
                base_url=self.base_url,
                configured_model=self.configured_model,
                active_model=self.active_model,
                available_models=models,
                error=None if models else "Ollama is running but no local models are installed.",
            )
        except requests.RequestException as exc:
            logger.warning("Local Ollama unreachable at %s: %s", self.base_url, exc)
            return OllamaHealth(
                online=False,
                base_url=self.base_url,
                configured_model=self.configured_model,
                active_model=self.active_model,
                available_models=[],
                error=f"Ollama offline at {self.base_url}",
            )

    def _select_installed_model(self, available: list[str]) -> str:
        if not available:
            return self.configured_model
        if self.active_model in available:
            return self.active_model
        if self.configured_model in available:
            return self.configured_model
        for candidate in self.fallback_models:
            if candidate in available:
                return candidate
        for pref in [self.configured_model, *self.fallback_models]:
            base = pref.split(":")[0].lower()
            for avail in available:
                if avail.split(":")[0].lower() == base:
                    return avail
        return available[0]

    def route(self, user_text: str, holodesk_active: bool = False) -> IntentResult:
        """Convert user text (ID/EN) into a structured tool IntentResult using local Ollama."""
        text = (user_text or "").strip()
        lang = detect_language(text)
        if not text:
            return IntentResult(
                tool="chat",
                params={},
                reply="Saya siap menerima perintah, Boss." if lang == "id" else "Ready for your command, Boss.",
                language=lang,
                source="deterministic",
            )

        # Ultra-fast deterministic path for unambiguous sleep, status, Holo-Desk & allowlisted apps (<1ms)
        fast = self._check_fast_intents(text, lang, holodesk_active=holodesk_active)
        if fast is not None:
            return fast
        app_fast = self._match_allowed_app_intent(text)
        if app_fast is not None:
            return app_fast

        messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
        messages.extend(self._history[-(self.max_history_turns * 2) :])
        messages.append({"role": "user", "content": text})

        payload = {
            "model": self.active_model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }

        try:
            resp = self._session.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            raw_content = data.get("message", {}).get("content", "")
            parsed = extract_json_object(raw_content)

            if parsed is None:
                logger.warning("Ollama returned non-JSON output; falling back to chat response.")
                clean_reply = _strip_think_tags(raw_content) or (
                    "Maaf Boss, format perintah belum dikenali."
                    if lang == "id"
                    else "Sorry Boss, I could not parse that response."
                )
                self._append_history(text, clean_reply)
                return IntentResult(
                    tool="chat",
                    params={},
                    reply=clean_reply,
                    language=lang,
                    source="ollama",
                    raw_response=raw_content,
                )

            tool_name = str(parsed.get("tool", "chat")).strip().lower()
            if tool_name not in KNOWN_TOOLS:
                logger.warning("LLM proposed unknown tool '%s'; coercing to 'chat'.", tool_name)
                tool_name = "chat"

            params = parsed.get("params")
            if not isinstance(params, dict):
                params = {}

            # Guard: never jump straight into Ultron Armor unless the user actually asked for armor/suit/kostum
            if tool_name == "holodesk_open" and str(params.get("pattern", "")).lower() == "ultron_suit":
                if not any(k in text.lower() for k in ("armor", "suit", "kostum", "helm", "helmet")):
                    params["pattern"] = "select"

            out_lang = str(parsed.get("language", lang)).strip().lower()
            if out_lang not in ("id", "en"):
                out_lang = lang

            reply = str(parsed.get("reply", "")).strip()
            if not reply:
                reply = "Baik, Boss." if out_lang == "id" else "Understood, Boss."

            self._append_history(text, reply)
            return IntentResult(
                tool=tool_name,
                params=params,
                reply=reply,
                language=out_lang,
                source="ollama",
                raw_response=raw_content,
            )
        except requests.RequestException as exc:
            logger.error("Ollama request failed: %s", exc)
            return self._offline_fallback_route(text, lang)

    def summarize_result(self, user_text: str, tool_name: str, tool_output: str, language: str = "en") -> str:
        """Optionally ask local Ollama to produce a concise spoken summary; degrades cleanly if offline."""
        if not tool_output:
            return "Selesai, Boss." if language == "id" else "Done, Boss."
        if len(tool_output) <= 240:
            return tool_output

        prompt = (
            "Summarize this tool result in 1-2 brief spoken sentences as ULTRON. "
            f"Respond ONLY in {'Indonesian' if language == 'id' else 'English'}. No markdown.\n\n"
            f"Request: {user_text}\nTool: {tool_name}\nResult:\n{tool_output[:2000]}"
        )
        try:
            resp = self._session.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.active_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "keep_alive": self.keep_alive,
                    "options": {"temperature": 0.25, "num_predict": 120},
                },
                timeout=20.0,
            )
            resp.raise_for_status()
            content = _strip_think_tags(resp.json().get("message", {}).get("content", ""))
            if content:
                return content
        except requests.RequestException:
            pass
        return tool_output[:260]

    def _append_history(self, user_text: str, assistant_reply: str) -> None:
        self._history.append({"role": "user", "content": user_text})
        self._history.append({"role": "assistant", "content": assistant_reply})
        max_msgs = self.max_history_turns * 2
        if len(self._history) > max_msgs:
            self._history = self._history[-max_msgs:]

    def _match_allowed_app_intent(self, text: str) -> IntentResult | None:
        """Fast deterministic matcher for user's allowlisted desktop applications (longest alias first)."""
        norm = _normalize_app_token(text)
        if not norm or not _FAST_APP_OPEN_VERB_RE.search(norm) or _FAST_APP_SKIP_RE.search(norm):
            return None

        alias_pairs = [
            (alias, spec)
            for spec in iter_allowed_app_specs(self._config)
            for alias in spec.aliases
        ]
        alias_pairs.sort(key=lambda item: len(item[0]), reverse=True)
        for alias, spec in alias_pairs:
            if re.search(rf"\b{re.escape(alias)}\b", norm):
                return IntentResult(
                    tool="open_application",
                    params={"app_name": spec.key},
                    reply=f"This app {spec.display_name} is open.",
                    language="en",
                    source="deterministic",
                )
        return None

    @staticmethod
    def _check_fast_intents(text: str, lang: str, holodesk_active: bool = False) -> IntentResult | None:
        for pat in _OS_SLEEP_PATTERNS:
            if pat.search(text):
                reply = (
                    "Boss, saya memerlukan konfirmasi sebelum menidurkan sistem Windows."
                    if lang == "id"
                    else "Boss, I need your confirmation before putting Windows into full sleep."
                )
                return IntentResult(tool="os_sleep", params={}, reply=reply, language=lang, source="deterministic")

        for pat in _SOFT_SLEEP_PATTERNS:
            if pat.search(text):
                reply = (
                    "Memasuki mode tidur ringan, Boss. Tepuk tangan dan panggil nama saya untuk membangunkan."
                    if lang == "id"
                    else "Entering soft sleep mode, Boss. Clap and call my name to wake me."
                )
                return IntentResult(tool="soft_sleep", params={}, reply=reply, language=lang, source="deterministic")

        if _FAST_WAKE_UP_RE.search(text):
            return IntentResult(
                tool="wake_up",
                params={"heard": text},
                reply="Yes, Boss. Always ready.",
                language="en",
                source="deterministic",
            )

        if _FAST_STATUS_RE.match(text):
            return IntentResult(
                tool="system_status",
                params={},
                reply="Memeriksa telemetri sistem, Boss." if lang == "id" else "Checking system telemetry, Boss.",
                language=lang,
                source="deterministic",
            )

        # Ultra-fast ethical Bug Bounty / Responsible Disclosure report draft generator (runs BEFORE passive audit!)
        if _FAST_BOUNTY_DRAFT_RE.search(text):
            target_url = ""
            for m_dom in _FAST_DOMAIN_RE.finditer(text):
                cand = m_dom.group(1).rstrip(".,!?;:")
                cand_host = cand.split("://", 1)[-1].split("/", 1)[0].lower()
                if any(cand_host.endswith(ext) for ext in _NON_DOMAIN_FILE_EXTS):
                    continue
                target_url = cand
                break
            if not target_url:
                m_spoken = _FAST_SPOKEN_DOMAIN_RE.search(text)
                if m_spoken:
                    tld = re.sub(r"\s+(?:dot|titik)\s+", ".", m_spoken.group(2).strip(), flags=re.I)
                    target_url = f"{m_spoken.group(1).lower()}.{tld.lower()}"
            vuln_cat = detect_vuln_category(text)
            use_chrome = (not target_url) and bool(_FAST_ACTIVE_CHROME_RE.search(text))
            reply = (
                "Membuat draft template laporan Bug Bounty lokal untuk Anda tinjau, Boss."
                if lang == "id"
                else "Creating a local Bug Bounty report draft for your manual review, Boss."
            )
            return IntentResult(
                tool="bounty_report_draft",
                params={
                    "url": target_url,
                    "vuln_type": vuln_cat,
                    "notes": "",
                    "from_active_chrome": use_chrome,
                },
                reply=reply,
                language=lang,
                source="deterministic",
            )

        # Ultra-fast passive web security audit matcher (supports full URLs, bare domains, spoken domains & active Chrome tab!)
        if _FAST_AUDIT_KEYWORDS_RE.search(text):
            target_url = ""
            for m_dom in _FAST_DOMAIN_RE.finditer(text):
                cand = m_dom.group(1).rstrip(".,!?;:")
                cand_host = cand.split("://", 1)[-1].split("/", 1)[0].lower()
                if any(cand_host.endswith(ext) for ext in _NON_DOMAIN_FILE_EXTS):
                    continue
                target_url = cand
                break
            if not target_url:
                m_spoken = _FAST_SPOKEN_DOMAIN_RE.search(text)
                if m_spoken:
                    tld = re.sub(r"\s+(?:dot|titik)\s+", ".", m_spoken.group(2).strip(), flags=re.I)
                    target_url = f"{m_spoken.group(1).lower()}.{tld.lower()}"
            if target_url:
                low_t = text.lower()
                open_browser = any(k in low_t for k in ("chrome", "browser", "buka", "bukain", "open"))
                reply = (
                    f"Menjalankan analisa keamanan pasif dan cek security.txt untuk {target_url}, Boss."
                    if lang == "id"
                    else f"Running passive security posture and security.txt analysis for {target_url}, Boss."
                )
                return IntentResult(
                    tool="security_audit",
                    params={"url": target_url, "open_in_browser": open_browser, "from_active_chrome": False},
                    reply=reply,
                    language=lang,
                    source="deterministic",
                )
            if _FAST_ACTIVE_CHROME_RE.search(text):
                reply = (
                    "Membaca website yang sedang terbuka di Google Chrome dan menjalankan analisa keamanan pasif, Boss."
                    if lang == "id"
                    else "Reading the active website in Google Chrome and running passive security analysis, Boss."
                )
                return IntentResult(
                    tool="security_audit",
                    params={"url": "", "open_in_browser": False, "from_active_chrome": True},
                    reply=reply,
                    language=lang,
                    source="deterministic",
                )

        if _FAST_HOLODESK_CLOSE_RE.search(text):
            return IntentResult(
                tool="holodesk_close",
                params={},
                reply="Menutup Holo-Desk, kembali ke HUD utama, Boss."
                if lang == "id"
                else "Closing Holo-Desk. Returning to main HUD, Boss.",
                language=lang,
                source="deterministic",
            )

        low = text.lower()
        if _FAST_HOLODESK_SAVE_RE.search(text) or (
            holodesk_active and re.search(r"\b(save|safe|simpan|export)\b|\b(to\s+my\s+computer|ke\s+komputer)\b", low)
        ):
            return IntentResult(
                tool="holodesk_save",
                params={},
                reply="Menyimpan model 3D ke folder exports, Boss."
                if lang == "id"
                else "Saving your 3D model files now, Boss.",
                language=lang,
                source="deterministic",
            )

        if _FAST_HOLODESK_ASSIST_RE.search(text) or (holodesk_active and re.search(r"\b(bantu|assist|pasang|rakit|assemble)\b", low)):
            if any(k in low for k in ("tambah balok", "add block")):
                action = "add_block"
            elif any(k in low for k in ("semua", "all", "sisanya", "remaining")):
                action = "assist_all"
            else:
                action = "assist"
            return IntentResult(
                tool="holodesk_assist",
                params={"action": action},
                reply="Siap Boss, saya bantu pasangkan komponennya."
                if lang == "id"
                else "On it, Boss. Assisting component alignment.",
                language=lang,
                source="deterministic",
            )

        if _FAST_HOLODESK_MENU_RE.search(text):
            return IntentResult(
                tool="holodesk_open",
                params={"pattern": "select", "prompt": ""},
                reply="Menampilkan galeri pilihan desain 3D, Boss."
                if lang == "id"
                else "Showing 3D blueprint gallery, Boss.",
                language=lang,
                source="deterministic",
            )

        if re.search(
            r"\b(3d\s*print(ing)?|holo\s*print(ing)?|mulai\s+print(ing)?|start\s+print(ing)?|gabung(\s+semua)?|gas\s+print(ing)?|fuse(\s+(3d|all|now))?)\b",
            text,
            re.I,
        ):
            return IntentResult(
                tool="holodesk_print",
                params={},
                reply="Menggabungkan komponen dan memulai 3D printing hologram sekarang, Boss."
                if lang == "id"
                else "Fusing all components and starting holographic 3D print, Boss.",
                language=lang,
                source="deterministic",
            )

        # Voice Pose & Flight Motion selectors while Holo-Desk is active (for Ultron & Batman armors)
        if holodesk_active:
            if re.search(r"\b(pilih\s+pose|choose\s+pose|open\s+pose|pose\s+mode|pose\s+studio|show\s+poses)\b", low):
                return IntentResult(
                    tool="holodesk_pose_studio",
                    params={},
                    reply="",
                    language="en",
                    source="deterministic",
                )

            pose_hit = None
            if re.search(r"\b(pose\s*(1|one|satu)|heroic(\s+power)?|power\s+stance)\b", low):
                pose_hit = "heroic"
            elif re.search(r"\b(pose\s*(2|two|dua)|combat(\s+guard)?|fighting\s+pose|bertarung)\b", low):
                pose_hit = "combat"
            elif re.search(r"\b(pose\s*(3|three|tiga)|action\s+strike|attack(\s+pose)?|repulsor|batarang|tembak|serang)\b", low):
                pose_hit = "attack"
            elif re.search(r"\b(pose\s*(4|four|empat)|hero\s+landing|superhero\s+landing|landing(\s+pose)?|mendarat)\b", low):
                pose_hit = "landing"
            elif re.search(r"\b(pose\s*(5|five|lima)|sky\s+command|command(\s+pose)?|victory(\s+pose)?)\b", low):
                pose_hit = "command"
            if pose_hit is not None:
                return IntentResult(
                    tool="holodesk_pose",
                    params={"pose": pose_hit},
                    reply="",
                    language="en",
                    source="deterministic",
                )

            flight_hit = None
            if re.search(r"\b(flight\s*(1|one|satu)|terbang\s*(1|satu)|hover(\s+float)?|melayang)\b", low):
                flight_hit = "hover"
            elif re.search(r"\b(flight\s*(2|two|dua)|terbang\s*(2|dua)|sky\s+launch|supersonic|launch|roket|terbang\s+ke\s+atas)\b", low):
                flight_hit = "boost_up"
            elif re.search(r"\b(flight\s*(3|three|tiga)|terbang\s*(3|tiga)|hyper\s+cruise|cruise|glide|glider|terbang\s+cepat)\b", low):
                flight_hit = "cruise"
            elif re.search(r"\b(flight\s*(4|four|empat)|terbang\s*(4|empat)|orbit(\s+spiral)?|spiral|terbang\s+muter)\b", low):
                flight_hit = "spiral"
            elif re.search(r"\b(flight\s*(5|five|lima)|terbang\s*(5|lima)|grounded|stop\s+flying|berhenti\s+terbang)\b", low):
                flight_hit = "none"
            if flight_hit is not None:
                return IntentResult(
                    tool="holodesk_flight",
                    params={"flight": flight_hit},
                    reply="",
                    language="en",
                    source="deterministic",
                )

        # Direct project name recognition (works both inside Holo-Desk with short words AND from Main HUD!)
        explicit_preset = None
        if any(k in low for k in ("modern house", "rumah", "house", "villa")):
            explicit_preset = "house"
        elif any(k in low for k in ("batman armor", "batman suit", "batsuit", "bat suit", "kostum batman", "armor batman", "dark knight", "batman")):
            explicit_preset = "batman_suit"
        elif any(k in low for k in ("ultron armor", "ultron suit", "kostum ultron", "kostum", "armor", "suit")):
            explicit_preset = "ultron_suit"
        elif any(k in low for k in ("arc reactor", "reactor", "reaktor")):
            explicit_preset = "reactor"
        elif any(k in low for k in ("cyber jet", "stealth jet", "drone", "pesawat", "jet")):
            explicit_preset = "drone"
        elif any(k in low for k in ("supercar", "cyber car", "mobil", "car")):
            explicit_preset = "car"

        if holodesk_active and explicit_preset is not None:
            return IntentResult(
                tool="holodesk_open",
                params={"pattern": explicit_preset, "prompt": text},
                reply="",
                language=lang,
                source="deterministic",
            )

        if _FAST_HOLODESK_OPEN_RE.search(text) or _FAST_HOLODESK_DESIGN_RE.search(text) or (
            explicit_preset is not None and any(k in low for k in ("open", "buka", "pilih", "mau", "buat", "desain", "design", "build"))
        ):
            pattern = explicit_preset or "select"
            return IntentResult(
                tool="holodesk_open",
                params={"pattern": pattern, "prompt": text},
                reply="",
                language=lang,
                source="deterministic",
            )
        return None

    @staticmethod
    def _offline_fallback_route(text: str, lang: str) -> IntentResult:
        """Safe deterministic fallback for obvious commands when Ollama is offline."""
        lower = text.lower()
        domain_match = re.search(r"\b((?:https?://)?[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/[^\s]*)?)\b", lower)

        if domain_match and any(
            k in lower for k in ("keamanan", "security", "audit", "header", "ssl", "tls", "kelemahan", "celah")
        ):
            open_browser = any(k in lower for k in ("buka", "open", "chrome"))
            url = domain_match.group(1)
            reply = (
                f"Ollama sedang offline, menjalankan inspeksi keamanan pasif pada {url}."
                if lang == "id"
                else f"Ollama is offline; running passive security inspection on {url}."
            )
            return IntentResult(
                tool="security_audit",
                params={"url": url, "open_in_browser": open_browser},
                reply=reply,
                language=lang,
                source="fallback",
            )

        if domain_match and any(k in lower for k in ("buka", "open", "chrome", "web", "situs")):
            url = domain_match.group(1)
            reply = (
                f"Ollama offline. Membuka {url} di Chrome."
                if lang == "id"
                else f"Ollama is offline. Opening {url} in Chrome."
            )
            return IntentResult(tool="open_url", params={"url": url}, reply=reply, language=lang, source="fallback")

        if any(k in lower for k in ("cpu", "ram", "gpu", "status", "sistem", "system")):
            return IntentResult(
                tool="system_status",
                params={},
                reply="Menampilkan telemetri perangkat keras lokal."
                if lang == "id"
                else "Showing local hardware telemetry.",
                language=lang,
                source="fallback",
            )

        msg = (
            "Ollama lokal tidak terhubung di http://localhost:11434. Jalankan Ollama terlebih dahulu, Boss."
            if lang == "id"
            else "Local Ollama is offline at http://localhost:11434. Please start Ollama first, Boss."
        )
        return IntentResult(tool="chat", params={}, reply=msg, language=lang, source="fallback")

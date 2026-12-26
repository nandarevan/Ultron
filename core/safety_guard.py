"""Human-in-the-Loop (HITL) safety guard and anti-autonomous execution gate."""

from __future__ import annotations

import logging
import re
import secrets
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger("ultron.safety")

VALID_USER_ORIGINS = frozenset({"user_voice", "user_text", "user_ui_button"})

DANGEROUS_EXTENSIONS = frozenset(
    {
        ".exe",
        ".bat",
        ".cmd",
        ".ps1",
        ".psm1",
        ".vbs",
        ".vbe",
        ".js",
        ".jse",
        ".wsf",
        ".wsh",
        ".msi",
        ".msp",
        ".scr",
        ".com",
        ".pif",
        ".reg",
        ".hta",
        ".cpl",
        ".msc",
        ".lnk",
    }
)

KNOWN_TOOLS = frozenset(
    {
        "chat",
        "system_status",
        "soft_sleep",
        "os_sleep",
        "wake_up",
        "open_file_or_folder",
        "open_application",
        "open_url",
        "web_search",
        "security_audit",
        "bounty_report_draft",
        "email_read",
        "email_draft",
        "email_send",
        "whatsapp_read",
        "whatsapp_send",
        "holodesk_open",
        "holodesk_design",
        "holodesk_assist",
        "holodesk_pose_studio",
        "holodesk_pose",
        "holodesk_flight",
        "holodesk_print",
        "holodesk_save",
        "holodesk_close",
    }
)

_APPROVE_TOKENS = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "confirm",
        "confirmed",
        "approve",
        "approved",
        "send",
        "send it",
        "do it",
        "go ahead",
        "proceed",
        "execute",
        "ok",
        "okay",
        "ya",
        "iya",
        "setuju",
        "kirim",
        "kirimkan",
        "lanjut",
        "lanjutkan",
        "konfirmasi",
        "oke",
        "oke kirim",
        "ya kirim",
        "gas",
    }
)

_DENY_TOKENS = frozenset(
    {
        "no",
        "nope",
        "cancel",
        "stop",
        "abort",
        "deny",
        "reject",
        "dont",
        "don't",
        "nevermind",
        "never mind",
        "tidak",
        "nggak",
        "enggak",
        "gak",
        "ga",
        "batal",
        "batalkan",
        "jangan",
        "stop dulu",
    }
)


class RiskLevel(str, Enum):
    SAFE = "safe"
    CONFIRM_MODERATE = "confirm_moderate"
    CONFIRM_CRITICAL = "confirm_critical"
    BLOCKED = "blocked"


@dataclass
class PendingConfirmation:
    action_id: str
    tool_name: str
    params: dict[str, Any]
    risk_level: RiskLevel
    reason: str
    summary: str
    spoken_prompt: str
    origin: str
    language: str = "en"
    created_at: float = field(default_factory=time.monotonic)
    expires_at: float = 0.0

    def is_expired(self) -> bool:
        return time.monotonic() > self.expires_at


@dataclass
class GuardDecision:
    allowed: bool
    requires_confirmation: bool
    risk_level: RiskLevel
    reason: str
    pending: PendingConfirmation | None = None


class SafetyGuard:
    """Enforces strict user-originated execution and HITL confirmation on sensitive actions."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        safety_cfg = config.get("safety", {})
        self._confirm_rules = set(safety_cfg.get("require_confirmation_for", []))
        self._timeout_sec = float(safety_cfg.get("confirmation_timeout_seconds", 120))
        self._pending: dict[str, PendingConfirmation] = {}

    def _cleanup_expired(self) -> None:
        expired_ids = [aid for aid, item in self._pending.items() if item.is_expired()]
        for aid in expired_ids:
            logger.info("Confirmation expired and cleared: %s", aid)
            self._pending.pop(aid, None)

    def get_active_pending(self) -> PendingConfirmation | None:
        """Return the latest non-expired pending confirmation, if any."""
        self._cleanup_expired()
        if not self._pending:
            return None
        return list(self._pending.values())[-1]

    def has_pending(self) -> bool:
        return self.get_active_pending() is not None

    def clear_all_pending(self) -> None:
        self._pending.clear()

    def assess_action(
        self,
        tool_name: str,
        params: dict[str, Any],
        origin: str,
        language: str = "en",
        extra_flags: set[str] | None = None,
    ) -> GuardDecision:
        """Evaluate whether a tool invocation is allowed immediately, needs confirmation, or is blocked."""
        self._cleanup_expired()

        # Anti-autonomous invariant: every action MUST originate from explicit user input.
        if origin not in VALID_USER_ORIGINS:
            logger.warning("Blocked autonomous execution attempt: tool=%s origin=%s", tool_name, origin)
            return GuardDecision(
                allowed=False,
                requires_confirmation=False,
                risk_level=RiskLevel.BLOCKED,
                reason="Autonomous background execution is strictly prohibited.",
            )

        if tool_name not in KNOWN_TOOLS:
            logger.warning("Blocked unknown tool call: %s", tool_name)
            return GuardDecision(
                allowed=False,
                requires_confirmation=False,
                risk_level=RiskLevel.BLOCKED,
                reason=f"Tool '{tool_name}' is not in the allowlist.",
            )

        flags = extra_flags or set()
        needs_confirm = False
        risk = RiskLevel.SAFE
        reason = "Safe read/user-triggered action."

        # Critical actions ALWAYS require explicit Human-in-the-Loop confirmation.
        if tool_name == "email_send":
            needs_confirm = True
            risk = RiskLevel.CONFIRM_CRITICAL
            reason = "Sending an email requires explicit user confirmation."
        elif tool_name == "whatsapp_send":
            needs_confirm = True
            risk = RiskLevel.CONFIRM_CRITICAL
            reason = "Sending a WhatsApp message requires explicit user confirmation."
        elif tool_name == "os_sleep":
            needs_confirm = True
            risk = RiskLevel.CONFIRM_CRITICAL
            reason = "Putting Windows OS to sleep requires explicit user confirmation."
        elif tool_name == "open_file_or_folder":
            target_path = str(params.get("resolved_path") or params.get("target") or "")
            ext = Path(target_path).suffix.lower() if target_path else ""
            if ext in DANGEROUS_EXTENSIONS and "open_executable" in self._confirm_rules:
                needs_confirm = True
                risk = RiskLevel.CONFIRM_CRITICAL
                reason = f"Opening executable/script file ({ext}) requires explicit confirmation."
            elif "outside_allowed_dirs" in flags and "open_outside_allowed_dirs" in self._confirm_rules:
                needs_confirm = True
                risk = RiskLevel.CONFIRM_MODERATE
                reason = "Target path is outside standard user folders."
        elif tool_name == "open_application":
            if "unlisted_app" in flags:
                needs_confirm = True
                risk = RiskLevel.CONFIRM_CRITICAL
                reason = "Application is not in the pre-approved allowlist."

        if not needs_confirm:
            return GuardDecision(
                allowed=True,
                requires_confirmation=False,
                risk_level=risk,
                reason=reason,
            )

        summary, spoken_prompt = self._build_confirmation_prompts(tool_name, params, language)
        action_id = secrets.token_hex(8)
        now = time.monotonic()
        pending = PendingConfirmation(
            action_id=action_id,
            tool_name=tool_name,
            params=dict(params),
            risk_level=risk,
            reason=reason,
            summary=summary,
            spoken_prompt=spoken_prompt,
            origin=origin,
            language=language,
            created_at=now,
            expires_at=now + self._timeout_sec,
        )
        self._pending[action_id] = pending
        logger.info("Confirmation required [%s] tool=%s risk=%s", action_id, tool_name, risk.value)
        return GuardDecision(
            allowed=False,
            requires_confirmation=True,
            risk_level=risk,
            reason=reason,
            pending=pending,
        )

    def approve(self, action_id: str) -> PendingConfirmation | None:
        """Consume a one-time approval token if valid and not expired."""
        self._cleanup_expired()
        pending = self._pending.pop(action_id, None)
        if pending is None:
            logger.warning("Approval rejected: unknown or expired action_id=%s", action_id)
            return None
        logger.info("User APPROVED action [%s] tool=%s", action_id, pending.tool_name)
        return pending

    def deny(self, action_id: str) -> bool:
        """Cancel and discard a pending confirmation."""
        self._cleanup_expired()
        removed = self._pending.pop(action_id, None)
        if removed:
            logger.info("User DENIED action [%s] tool=%s", action_id, removed.tool_name)
            return True
        return False

    @staticmethod
    def parse_verbal_confirmation(text: str) -> str:
        """Classify a spoken/typed reply during confirmation as 'approve', 'deny', or 'unclear'."""
        cleaned = re.sub(r"[^\w\s']", " ", (text or "").lower()).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned:
            return "unclear"

        # Deny takes priority if mixed/negated ("jangan kirim", "don't send", "no cancel").
        words = set(cleaned.split())
        if cleaned in _DENY_TOKENS or bool(words & {"no", "cancel", "stop", "abort", "tidak", "batal", "batalkan", "jangan", "nggak", "gak"}):
            return "deny"
        if cleaned in _APPROVE_TOKENS or bool(words & {"yes", "confirm", "approve", "ya", "iya", "setuju", "kirim", "konfirmasi"}):
            return "approve"
        return "unclear"

    @staticmethod
    def _build_confirmation_prompts(
        tool_name: str, params: dict[str, Any], language: str
    ) -> tuple[str, str]:
        is_id = language == "id"
        if tool_name == "email_send":
            to = params.get("to", "(unknown)")
            subject = params.get("subject", "(no subject)")
            body = str(params.get("body", ""))
            preview = body if len(body) <= 220 else body[:217] + "..."
            if is_id:
                summary = f"KIRIM EMAIL\nKepada: {to}\nSubjek: {subject}\nIsi: {preview}"
                spoken = (
                    f"Boss, konfirmasi pengiriman email ke {to}, dengan subjek {subject}. "
                    f"Isi pesan: {preview}. Apakah saya harus mengirimnya sekarang?"
                )
            else:
                summary = f"SEND EMAIL\nTo: {to}\nSubject: {subject}\nBody: {preview}"
                spoken = (
                    f"Boss, please confirm sending email to {to}, subject {subject}. "
                    f"Message content: {preview}. Should I send it now?"
                )
            return summary, spoken

        if tool_name == "whatsapp_send":
            contact = params.get("contact", "(unknown)")
            message = str(params.get("message", ""))
            preview = message if len(message) <= 220 else message[:217] + "..."
            if is_id:
                summary = f"KIRIM WHATSAPP\nPenerima: {contact}\nPesan: {preview}"
                spoken = (
                    f"Boss, konfirmasi kirim pesan WhatsApp ke {contact}. "
                    f"Isi pesan: {preview}. Lanjutkan mengirim?"
                )
            else:
                summary = f"SEND WHATSAPP\nRecipient: {contact}\nMessage: {preview}"
                spoken = (
                    f"Boss, please confirm sending WhatsApp message to {contact}. "
                    f"Message: {preview}. Proceed to send?"
                )
            return summary, spoken

        if tool_name == "os_sleep":
            if is_id:
                summary = "WINDOWS OS SLEEP\nMenidurkan sistem Windows sepenuhnya (memerlukan password saat bangun)."
                spoken = "Boss, apakah Anda yakin ingin menidurkan sistem Windows sepenuhnya sekarang?"
            else:
                summary = "WINDOWS OS SLEEP\nPut Windows into full OS sleep (lock screen password will be required on resume)."
                spoken = "Boss, are you sure you want me to put Windows into full sleep mode now?"
            return summary, spoken

        if tool_name == "open_file_or_folder":
            target = params.get("resolved_path") or params.get("target") or "(unknown)"
            if is_id:
                summary = f"BUKA FILE/FOLDER TERBATAS\nTarget: {target}"
                spoken = f"Boss, file atau folder ini berada di luar daftar aman: {target}. Tetap buka?"
            else:
                summary = f"OPEN RESTRICTED PATH\nTarget: {target}"
                spoken = f"Boss, this target requires confirmation before opening: {target}. Should I open it?"
            return summary, spoken

        target_app = params.get("app_name", "(unknown)")
        if is_id:
            summary = f"BUKA APLIKASI\nAplikasi: {target_app}"
            spoken = f"Boss, aplikasi {target_app} belum ada di daftar izinkan. Tetap buka?"
        else:
            summary = f"LAUNCH APPLICATION\nApp: {target_app}"
            spoken = f"Boss, {target_app} is not in the standard allowlist. Should I launch it?"
        return summary, spoken

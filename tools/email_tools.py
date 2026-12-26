"""Local Email Assistant supporting persistent Playwright Webmail and local IMAP/SMTP (HITL enforced)."""

from __future__ import annotations

import email
import imaplib
import logging
import os
import re
import smtplib
import ssl
from email.header import decode_header
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from core.config_loader import PROJECT_ROOT, resolve_project_path
from tools.browser_tools import find_chrome_executable

logger = logging.getLogger("ultron.tools.email")

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def validate_email_address(addr: str) -> bool:
    return bool(_EMAIL_RE.match((addr or "").strip()))


def _decode_mime_header(value: str | None) -> str:
    if not value:
        return ""
    parts = decode_header(value)
    decoded: list[str] = []
    for chunk, charset in parts:
        if isinstance(chunk, bytes):
            decoded.append(chunk.decode(charset or "utf-8", errors="replace"))
        else:
            decoded.append(str(chunk))
    return "".join(decoded)


class EmailTools:
    """Draft, read, and send emails locally. Sending strictly requires approved=True."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._cfg = config.get("email", {})
        self.mode: str = str(self._cfg.get("mode", "playwright_web")).lower()
        self.web_provider: str = str(self._cfg.get("web_provider", "gmail")).lower()
        self.profile_dir: Path = resolve_project_path(self._cfg.get("profile_dir", "data/browser_profiles/email"))

    def draft_email(self, to: str, subject: str, body: str, language: str = "en") -> tuple[bool, str]:
        """Validate and present a local draft without transmitting anything."""
        clean_to = (to or "").strip()
        clean_subj = re.sub(r"[\r\n]+", " ", (subject or "").strip()) or "(No Subject)"
        clean_body = (body or "").strip()
        if clean_to and not validate_email_address(clean_to):
            return False, f"Invalid recipient email address: {clean_to!r}"

        if language == "id":
            return (
                True,
                f"DRAFT EMAIL (Belum dikirim)\nKepada : {clean_to or '(belum diisi)'}\n"
                f"Subjek : {clean_subj}\nIsi    : {clean_body}\n"
                "Katakan 'kirim email' jika Anda ingin melanjutkan ke tahap konfirmasi pengiriman.",
            )
        return (
            True,
            f"EMAIL DRAFT (Not sent)\nTo      : {clean_to or '(unspecified)'}\n"
            f"Subject : {clean_subj}\nBody    : {clean_body}\n"
            "Ask me to send the email when you are ready to confirm.",
        )

    def read_emails(self, limit: int = 5, query: str = "", language: str = "en") -> tuple[bool, str]:
        limit = max(1, min(int(limit or 5), 15))
        if self.mode == "imap_smtp":
            return self._read_imap(limit, query, language)
        return self._read_playwright_web(limit, language)

    def send_email(
        self,
        to: str,
        subject: str,
        body: str,
        approved: bool = False,
        language: str = "en",
    ) -> tuple[bool, str]:
        """Send an email ONLY when approved=True has been verified by SafetyGuard."""
        if not approved:
            logger.warning("Blocked unconfirmed email_send call.")
            return False, "BLOCKED: Email sending requires explicit user confirmation."

        clean_to = (to or "").strip()
        if not validate_email_address(clean_to):
            return False, f"Invalid recipient email address: {clean_to!r}"

        clean_subj = re.sub(r"[\r\n]+", " ", (subject or "").strip()) or "(No Subject)"
        clean_body = (body or "").strip()

        if self.mode == "imap_smtp":
            return self._send_smtp(clean_to, clean_subj, clean_body, language)
        return self._send_playwright_web(clean_to, clean_subj, clean_body, language)

    # ---- IMAP / SMTP backend (credentials read strictly from local .env / env vars) ----

    def _load_imap_smtp_creds(self) -> tuple[str, str, str, int, str, int]:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        addr = os.environ.get("ULTRON_EMAIL_ADDRESS", "").strip()
        pwd = os.environ.get("ULTRON_EMAIL_PASSWORD", "").strip()
        imap_host = os.environ.get("ULTRON_IMAP_HOST", self._cfg.get("imap_host", "imap.gmail.com"))
        imap_port = int(os.environ.get("ULTRON_IMAP_PORT", self._cfg.get("imap_port", 993)))
        smtp_host = os.environ.get("ULTRON_SMTP_HOST", self._cfg.get("smtp_host", "smtp.gmail.com"))
        smtp_port = int(os.environ.get("ULTRON_SMTP_PORT", self._cfg.get("smtp_port", 587)))
        return addr, pwd, imap_host, imap_port, smtp_host, smtp_port

    def _read_imap(self, limit: int, query: str, language: str) -> tuple[bool, str]:
        addr, pwd, imap_host, imap_port, _, _ = self._load_imap_smtp_creds()
        if not addr or not pwd:
            msg = (
                "Kredensial IMAP belum diatur. Salin .env.example ke .env dan isi ULTRON_EMAIL_ADDRESS & ULTRON_EMAIL_PASSWORD, atau gunakan mode playwright_web."
                if language == "id"
                else "IMAP credentials not configured. Copy .env.example to .env and set ULTRON_EMAIL_ADDRESS & ULTRON_EMAIL_PASSWORD, or switch to playwright_web mode."
            )
            return False, msg

        ctx = ssl.create_default_context()
        try:
            with imaplib.IMAP4_SSL(imap_host, imap_port, ssl_context=ctx) as client:
                client.login(addr, pwd)
                client.select("INBOX", readonly=True)
                safe_query = re.sub(r'["\\\r\n]', "", (query or "")).strip()
                criteria = f'(SUBJECT "{safe_query}")' if safe_query else "ALL"
                status, data = client.search(None, criteria)
                if status != "OK" or not data or not data[0]:
                    return True, "Kotak masuk kosong atau tidak ada email yang cocok." if language == "id" else "No matching emails found."

                msg_ids = data[0].split()[-limit:]
                lines: list[str] = []
                for mid in reversed(msg_ids):
                    st, msg_data = client.fetch(mid, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
                    if st != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
                        continue
                    parsed = email.message_from_bytes(msg_data[0][1])
                    sender = _decode_mime_header(parsed.get("From"))
                    subj = _decode_mime_header(parsed.get("Subject")) or "(No Subject)"
                    lines.append(f"- {sender} | {subj}")
                return True, "\n".join(lines) if lines else "No emails retrieved."
        except Exception as exc:
            logger.error("IMAP read error: %s", exc)
            return False, f"IMAP read failed: {exc}"

    def _send_smtp(self, to: str, subject: str, body: str, language: str) -> tuple[bool, str]:
        addr, pwd, _, _, smtp_host, smtp_port = self._load_imap_smtp_creds()
        if not addr or not pwd:
            return False, "SMTP credentials missing in local .env file."

        msg = EmailMessage()
        msg["From"] = addr
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)

        ctx = ssl.create_default_context()
        try:
            if smtp_port == 465:
                with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=20, context=ctx) as server:
                    server.login(addr, pwd)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
                    server.ehlo()
                    server.starttls(context=ctx)
                    server.ehlo()
                    server.login(addr, pwd)
                    server.send_message(msg)
            logger.info("Sent email via local SMTP to %s", to)
            return (
                True,
                f"Email berhasil dikirim ke {to}." if language == "id" else f"Email sent successfully to {to}.",
            )
        except Exception as exc:
            logger.error("SMTP send failed: %s", exc)
            return False, f"SMTP send failed: {exc}"

    # ---- Playwright Persistent Local Profile Backend (Gmail / Outlook Web) ----

    def _provider_url(self) -> str:
        if self.web_provider == "outlook":
            return "https://outlook.live.com/mail/0/"
        return "https://mail.google.com/mail/u/0/#inbox"

    def _launch_persistent_context(self, playwright: Any):
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        chrome_exe = find_chrome_executable(self._config)
        launch_kwargs: dict[str, Any] = {
            "user_data_dir": str(self.profile_dir),
            "headless": False,
            "viewport": {"width": 1280, "height": 840},
        }
        if chrome_exe:
            launch_kwargs["executable_path"] = chrome_exe
        return playwright.chromium.launch_persistent_context(**launch_kwargs)

    def _read_playwright_web(self, limit: int, language: str) -> tuple[bool, str]:
        try:
            from playwright.sync_api import sync_playwright
        except Exception as exc:
            return False, f"Playwright unavailable: {exc}"

        url = self._provider_url()
        try:
            with sync_playwright() as pw:
                context = self._launch_persistent_context(pw)
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=25000)
                page.wait_for_timeout(3500)

                current_url = page.url.lower()
                if "accounts.google.com" in current_url or "login.live.com" in current_url:
                    msg = (
                        "Profil browser email lokal belum login. Silakan login sekali di jendela Chrome yang terbuka lalu coba baca email kembali."
                        if language == "id"
                        else "Local webmail browser profile is not signed in yet. Please sign in once in the opened browser window, then retry."
                    )
                    # Wait briefly so user sees the login page clearly, then return cleanly
                    page.wait_for_timeout(15000)
                    context.close()
                    return False, msg

                rows = page.locator("tr.zA") if self.web_provider == "gmail" else page.locator("[role='option']")
                count = min(rows.count(), limit)
                summaries: list[str] = []
                for idx in range(count):
                    txt = " ".join(rows.nth(idx).inner_text(timeout=3000).split())
                    if txt:
                        summaries.append(f"- {txt[:140]}")
                context.close()
                if not summaries:
                    return True, "Tidak ada pesan yang terbaca di tampilan inbox." if language == "id" else "No inbox rows could be read."
                return True, "\n".join(summaries)
        except Exception as exc:
            logger.error("Playwright webmail read failed: %s", exc)
            return False, f"Webmail read failed: {exc}"

    def _send_playwright_web(self, to: str, subject: str, body: str, language: str) -> tuple[bool, str]:
        try:
            from playwright.sync_api import sync_playwright
        except Exception as exc:
            return False, f"Playwright unavailable: {exc}"

        url = self._provider_url()
        try:
            with sync_playwright() as pw:
                context = self._launch_persistent_context(pw)
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=25000)
                page.wait_for_timeout(3500)

                current_url = page.url.lower()
                if "accounts.google.com" in current_url or "login.live.com" in current_url:
                    context.close()
                    return (
                        False,
                        "Belum login ke webmail pada profil lokal. Silakan login terlebih dahulu."
                        if language == "id"
                        else "Not signed into webmail in the local profile yet. Please sign in first.",
                    )

                if self.web_provider == "gmail":
                    compose_btn = page.locator("div[gh='cm'], div[role='button']:has-text('Compose'), div[role='button']:has-text('Tulis')").first
                    compose_btn.click(timeout=10000)
                    page.wait_for_timeout(1200)

                    to_input = page.locator("input[peoplekit-id], textarea[name='to'], input[aria-label*='To'], input[aria-label*='Kepada']").first
                    to_input.fill(to, timeout=8000)
                    to_input.press("Enter")

                    subj_input = page.locator("input[name='subjectbox']").first
                    subj_input.fill(subject, timeout=8000)

                    body_box = page.locator("div[aria-label*='Message Body'], div[aria-label*='Isi Pesan'], div[role='textbox']").last
                    body_box.click(timeout=8000)
                    body_box.fill(body)

                    # Ctrl+Enter sends the confirmed draft in Gmail
                    page.keyboard.press("Control+Enter")
                    page.wait_for_timeout(2500)
                else:
                    new_mail = page.locator("button[aria-label*='New mail'], button:has-text('New mail')").first
                    new_mail.click(timeout=10000)
                    page.wait_for_timeout(1500)
                    to_box = page.locator("div[aria-label='To'], input[aria-label='To']").first
                    to_box.click()
                    page.keyboard.type(to)
                    page.keyboard.press("Enter")
                    subj_box = page.locator("input[aria-label*='subject']").first
                    subj_box.fill(subject)
                    body_box = page.locator("div[role='textbox'][aria-label*='Message body']").first
                    body_box.click()
                    page.keyboard.type(body)
                    page.keyboard.press("Control+Enter")
                    page.wait_for_timeout(2500)

                context.close()
                logger.info("Sent email via local Playwright webmail to %s", to)
                return (
                    True,
                    f"Email berhasil dikirim ke {to} melalui webmail lokal."
                    if language == "id"
                    else f"Email sent to {to} via local webmail.",
                )
        except Exception as exc:
            logger.error("Playwright webmail send failed: %s", exc)
            return False, f"Webmail send failed: {exc}"

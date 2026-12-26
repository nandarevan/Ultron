"""Local WhatsApp Web Assistant via persistent Playwright browser profile (HITL enforced)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from core.config_loader import resolve_project_path
from tools.browser_tools import find_chrome_executable

logger = logging.getLogger("ultron.tools.whatsapp")

WHATSAPP_WEB_URL = "https://web.whatsapp.com"


class WhatsAppTools:
    """Read and send WhatsApp messages via local WhatsApp Web session. Sending requires approved=True."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._cfg = config.get("whatsapp", {})
        self.profile_dir: Path = resolve_project_path(
            self._cfg.get("profile_dir", "data/browser_profiles/whatsapp")
        )
        # Keep visible by default so user can scan QR and visually verify drafts
        self.headless: bool = bool(self._cfg.get("headless", False))

    def _launch_context(self, playwright: Any):
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        chrome_exe = find_chrome_executable(self._config)
        kwargs: dict[str, Any] = {
            "user_data_dir": str(self.profile_dir),
            "headless": self.headless,
            "viewport": {"width": 1240, "height": 820},
        }
        if chrome_exe:
            kwargs["executable_path"] = chrome_exe
        return playwright.chromium.launch_persistent_context(**kwargs)

    def _wait_for_login(self, page: Any, wait_ms: int = 12000) -> bool:
        """Return True if WhatsApp Web chat pane is loaded, False if QR login is still required."""
        try:
            page.locator("#pane-side, div[aria-label='Chat list'], div[aria-label='Daftar chat']").first.wait_for(
                state="visible", timeout=wait_ms
            )
            return True
        except Exception:
            return False

    def read_messages(
        self, contact: str = "", limit: int = 5, language: str = "en"
    ) -> tuple[bool, str]:
        """Read recent chat list previews or messages from a specific contact on WhatsApp Web."""
        try:
            from playwright.sync_api import sync_playwright
        except Exception as exc:
            return False, f"Playwright unavailable: {exc}"

        limit = max(1, min(int(limit or 5), 15))
        clean_contact = (contact or "").strip()

        try:
            with sync_playwright() as pw:
                context = self._launch_context(pw)
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(WHATSAPP_WEB_URL, wait_until="domcontentloaded", timeout=30000)

                if not self._wait_for_login(page, wait_ms=15000):
                    msg = (
                        "WhatsApp Web memerlukan pemindaian kode QR di jendela Chrome yang terbuka. "
                        "Silakan scan QR code sekali saja, lalu ulangi perintah Anda."
                        if language == "id"
                        else "WhatsApp Web requires a one-time QR code scan in the opened Chrome window. "
                        "Please scan the QR code and retry your command."
                    )
                    # Give the user 25s to scan QR if they wish right away
                    if not self._wait_for_login(page, wait_ms=25000):
                        context.close()
                        return False, msg

                if clean_contact:
                    if not self._open_contact_chat(page, clean_contact):
                        context.close()
                        return (
                            False,
                            f"Kontak WhatsApp '{clean_contact}' tidak ditemukan."
                            if language == "id"
                            else f"WhatsApp contact '{clean_contact}' not found.",
                        )
                    page.wait_for_timeout(1500)
                    bubbles = page.locator("div.message-in span.selectable-text, div.message-out span.selectable-text")
                    total = bubbles.count()
                    start_idx = max(0, total - limit)
                    lines = []
                    for i in range(start_idx, total):
                        txt = " ".join(bubbles.nth(i).inner_text(timeout=2000).split())
                        if txt:
                            lines.append(f"- {txt[:180]}")
                    context.close()
                    if not lines:
                        return True, "Belum ada pesan teks yang terbaca di chat ini." if language == "id" else "No readable text messages found in this chat."
                    return True, f"WhatsApp ({clean_contact}):\n" + "\n".join(lines)

                # Read top chat previews
                chats = page.locator("#pane-side div[role='listitem']")
                count = min(chats.count(), limit)
                previews = []
                for idx in range(count):
                    txt = " ".join(chats.nth(idx).inner_text(timeout=2000).split())
                    if txt:
                        previews.append(f"- {txt[:150]}")
                context.close()
                if not previews:
                    return True, "Tidak ada daftar chat yang terbaca." if language == "id" else "No recent chats could be read."
                return True, "WhatsApp Inbox:\n" + "\n".join(previews)
        except Exception as exc:
            logger.error("WhatsApp read failed: %s", exc)
            return False, f"WhatsApp read failed: {exc}"

    def send_message(
        self,
        contact: str,
        message: str,
        approved: bool = False,
        language: str = "en",
    ) -> tuple[bool, str]:
        """Send a WhatsApp message ONLY when approved=True has been verified by SafetyGuard."""
        if not approved:
            logger.warning("Blocked unconfirmed whatsapp_send call.")
            return False, "BLOCKED: WhatsApp sending requires explicit user confirmation."

        clean_contact = (contact or "").strip()
        clean_msg = (message or "").strip()
        if not clean_contact or not clean_msg:
            return False, "Both recipient contact and message text are required."

        try:
            from playwright.sync_api import sync_playwright
        except Exception as exc:
            return False, f"Playwright unavailable: {exc}"

        try:
            with sync_playwright() as pw:
                context = self._launch_context(pw)
                page = context.pages[0] if context.pages else context.new_page()
                page.goto(WHATSAPP_WEB_URL, wait_until="domcontentloaded", timeout=30000)

                if not self._wait_for_login(page, wait_ms=20000):
                    context.close()
                    return (
                        False,
                        "WhatsApp Web belum login. Silakan scan QR terlebih dahulu sebelum mengirim pesan."
                        if language == "id"
                        else "WhatsApp Web is not signed in. Please scan the QR code first before sending.",
                    )

                if not self._open_contact_chat(page, clean_contact):
                    context.close()
                    return (
                        False,
                        f"Kontak WhatsApp '{clean_contact}' tidak ditemukan."
                        if language == "id"
                        else f"WhatsApp contact '{clean_contact}' not found.",
                    )

                msg_box = page.locator("footer div[contenteditable='true'][role='textbox']").last
                msg_box.wait_for(state="visible", timeout=8000)
                msg_box.click()
                page.keyboard.insert_text(clean_msg)
                page.wait_for_timeout(300)
                page.keyboard.press("Enter")
                page.wait_for_timeout(1500)

                context.close()
                logger.info("Sent confirmed WhatsApp message to %s", clean_contact)
                return (
                    True,
                    f"Pesan WhatsApp berhasil dikirim ke {clean_contact}."
                    if language == "id"
                    else f"WhatsApp message sent to {clean_contact}.",
                )
        except Exception as exc:
            logger.error("WhatsApp send failed: %s", exc)
            return False, f"WhatsApp send failed: {exc}"

    @staticmethod
    def _open_contact_chat(page: Any, contact: str) -> bool:
        try:
            search_box = page.locator(
                "div[contenteditable='true'][data-tab='3'], div[aria-label*='Search'], div[aria-label*='Cari']"
            ).first
            search_box.wait_for(state="visible", timeout=8000)
            search_box.click()
            page.keyboard.press("Control+A")
            page.keyboard.press("Backspace")
            page.keyboard.insert_text(contact)
            page.wait_for_timeout(1500)
            page.keyboard.press("Enter")
            page.wait_for_timeout(1000)
            return True
        except Exception as exc:
            logger.warning("Failed to select WhatsApp contact '%s': %s", contact, exc)
            return False

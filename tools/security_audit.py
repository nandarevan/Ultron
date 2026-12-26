"""100% Passive, Read-Only HTTP Header, Cookie, CORS, Banner, and TLS Posture & Risk Inspector."""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import ssl
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from core.config_loader import PROJECT_ROOT
from tools.browser_tools import normalize_and_validate_url

logger = logging.getLogger("ultron.tools.security_audit")

SECURITY_HEADERS: list[tuple[str, str, int]] = [
    ("Content-Security-Policy", "Mitigates XSS and unauthorized script injection", 20),
    ("Strict-Transport-Security", "Enforces HTTPS connections (HSTS)", 20),
    ("X-Frame-Options", "Protects against clickjacking", 10),
    ("X-Content-Type-Options", "Prevents MIME-type sniffing (nosniff)", 10),
    ("Referrer-Policy", "Controls referrer header leakage", 8),
    ("Permissions-Policy", "Restricts browser APIs (camera, mic, geolocation)", 7),
]

BANNER_HEADERS = ("Server", "X-Powered-By", "X-AspNet-Version", "X-AspNetMvc-Version")
_SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "INFO": 0}
_SENSITIVE_COOKIE_RE = re.compile(
    r"(sess|sid|token|auth|jwt|login|csrf|xsrf|uid|account|bearer|key|oauth|remember)",
    re.I,
)
_BOUNTY_PLATFORM_HINTS: tuple[tuple[str, str], ...] = (
    ("hackerone.com", "HackerOne"),
    ("bugcrowd.com", "Bugcrowd"),
    ("intigriti.com", "Intigriti"),
    ("yeswehack.com", "YesWeHack"),
    ("immunefi.com", "Immunefi"),
    ("huntr.com", "Huntr"),
    ("bughunters.google.com", "Google VRP"),
    ("msrc.microsoft.com", "Microsoft MSRC"),
    ("security.apple.com", "Apple Security Bounty"),
)


@dataclass
class SecurityTxtInfo:
    """RFC 9116 /.well-known/security.txt passive responsible-disclosure / bug bounty metadata."""

    found: bool = False
    url: str = ""
    contacts: list[str] = field(default_factory=list)
    policy: str = ""
    acknowledgments: str = ""
    expires: str = ""
    platform_hint: str = ""


@dataclass
class TLSReport:
    https_reachable: bool = False
    cert_valid: bool = False
    protocol_version: str = "N/A"
    cipher: str = "N/A"
    subject_cn: str = "N/A"
    issuer: str = "N/A"
    not_after: str = "N/A"
    days_remaining: int | None = None
    error: str | None = None


@dataclass
class CookieFinding:
    name: str
    missing_flags: list[str] = field(default_factory=list)


@dataclass
class SecurityFinding:
    """One defensive passive posture finding with potential attack-vector explanation & fix."""

    severity: str  # CRITICAL | HIGH | MEDIUM | LOW | INFO
    category: str
    title_en: str
    title_id: str
    risk_en: str
    risk_id: str
    fix_en: str
    fix_id: str


@dataclass
class SecurityAuditReport:
    target_url: str
    final_url: str
    status_code: int | None
    score: int
    grade: str
    tls: TLSReport
    present_headers: dict[str, str]
    missing_headers: list[str]
    header_notes: list[str]
    cookie_findings: list[CookieFinding]
    total_cookies: int
    exposed_banners: dict[str, str]
    error: str | None = None
    cors_warning: str | None = None
    security_txt: SecurityTxtInfo | None = None
    findings: list[SecurityFinding] = field(default_factory=list)
    risk_level: str = "INFO"
    needs_responsible_disclosure: bool = False
    bounty_verdict: str = "HARDENING_ONLY"  # ACTIONABLE_VERIFY | HARDENING_ONLY | CLEAN_POSTURE | ERROR
    report_file_path: str | None = None

    def __post_init__(self) -> None:
        if not self.findings and self.error is None:
            self.findings = build_risk_findings(self)
        if self.error:
            self.risk_level = "UNKNOWN"
            self.needs_responsible_disclosure = False
            self.bounty_verdict = "ERROR"
        elif self.findings:
            top = max(self.findings, key=lambda f: _SEVERITY_RANK.get(f.severity, 0))
            self.risk_level = top.severity
            self.needs_responsible_disclosure = top.severity in ("CRITICAL", "HIGH")
            self.bounty_verdict = "ACTIONABLE_VERIFY" if self.needs_responsible_disclosure else "HARDENING_ONLY"
        else:
            self.risk_level = "INFO"
            self.needs_responsible_disclosure = False
            self.bounty_verdict = "CLEAN_POSTURE"


def _is_private_or_restricted_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_target_ips(hostname: str, block_private_ips: bool = True) -> tuple[bool, str]:
    """Resolve DNS and optionally block private/loopback/cloud-metadata IPs (SSRF protection)."""
    try:
        addr_info = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        return False, f"DNS resolution failed for '{hostname}': {exc}"

    ips = sorted({item[4][0] for item in addr_info if item and item[4]})
    if not ips:
        return False, f"No IP addresses resolved for '{hostname}'."

    if block_private_ips:
        for ip_str in ips:
            if _is_private_or_restricted_ip(ip_str):
                return (
                    False,
                    f"Blocked passive audit for restricted/private IP ({ip_str}) resolved from '{hostname}' (SSRF guard).",
                )
    return True, "OK"


def inspect_tls_certificate(hostname: str, port: int = 443, timeout: float = 8.0) -> TLSReport:
    """Perform a single passive TLS handshake to inspect protocol version and certificate validity."""
    report = TLSReport()
    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((hostname, port), timeout=timeout) as sock:
            with ctx.wrap_socket(sock, server_hostname=hostname) as tls_sock:
                report.https_reachable = True
                report.cert_valid = True
                report.protocol_version = tls_sock.version() or "Unknown"
                cipher_tuple = tls_sock.cipher()
                report.cipher = cipher_tuple[0] if cipher_tuple else "Unknown"

                cert = tls_sock.getpeercert() or {}
                subject = dict(x[0] for x in cert.get("subject", []) if x)
                issuer = dict(x[0] for x in cert.get("issuer", []) if x)
                report.subject_cn = str(subject.get("commonName", hostname))
                report.issuer = str(issuer.get("organizationName") or issuer.get("commonName") or "Unknown")

                not_after_raw = cert.get("notAfter")
                if not_after_raw:
                    report.not_after = str(not_after_raw)
                    try:
                        exp_dt = datetime.strptime(not_after_raw, "%b %d %H:%M:%S %Y %Z").replace(tzinfo=timezone.utc)
                        delta = exp_dt - datetime.now(timezone.utc)
                        report.days_remaining = delta.days
                    except ValueError:
                        pass
    except ssl.SSLCertVerificationError as exc:
        report.https_reachable = True
        report.cert_valid = False
        report.error = f"Certificate verification failed: {exc.verify_message}"
    except ssl.SSLError as exc:
        report.https_reachable = False
        report.cert_valid = False
        report.error = f"TLS error: {exc}"
    except OSError as exc:
        report.https_reachable = False
        report.cert_valid = False
        report.error = f"HTTPS connection error: {exc}"
    return report


def parse_set_cookie_headers(raw_cookies: list[str]) -> list[CookieFinding]:
    """Inspect Set-Cookie headers for missing HttpOnly, Secure, and SameSite flags (values never stored)."""
    findings: list[CookieFinding] = []
    for header in raw_cookies:
        parts = [p.strip() for p in header.split(";") if p.strip()]
        if not parts:
            continue
        name = parts[0].split("=", 1)[0].strip() or "(unnamed)"
        attrs_lower = {p.split("=", 1)[0].strip().lower() for p in parts[1:]}

        missing: list[str] = []
        if "httponly" not in attrs_lower:
            missing.append("HttpOnly")
        if "secure" not in attrs_lower:
            missing.append("Secure")
        if "samesite" not in attrs_lower:
            missing.append("SameSite")

        if missing:
            findings.append(CookieFinding(name=name, missing_flags=missing))
    return findings


def _extract_raw_set_cookies(response: requests.Response) -> list[str]:
    try:
        raw_headers = getattr(response.raw, "headers", None)
        if raw_headers is not None and hasattr(raw_headers, "getlist"):
            cookies = list(raw_headers.getlist("Set-Cookie"))
            if cookies:
                return cookies
    except Exception:
        pass
    header_val = response.headers.get("Set-Cookie")
    return [header_val] if header_val else []


def _grade_from_score(score: int) -> str:
    if score >= 90:
        return "A"
    if score >= 75:
        return "B"
    if score >= 60:
        return "C"
    if score >= 40:
        return "D"
    return "F"


def parse_security_txt(body: str, url: str = "") -> SecurityTxtInfo:
    """Parse an RFC 9116 security.txt body cleanly (rejecting HTML error pages)."""
    info = SecurityTxtInfo(found=False, url=url)
    if not body:
        return info

    head_sample = body[:400].lstrip().lower()
    if head_sample.startswith("<!doctype") or "<html" in head_sample or "<head" in head_sample:
        return info

    contacts: list[str] = []
    policy = ""
    acknowledgments = ""
    expires = ""

    for raw_line in body.splitlines()[:120]:
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key_l = key.strip().lower()
        val_s = val.strip()
        if not val_s or len(val_s) > 300:
            continue
        if key_l == "contact" and len(contacts) < 4:
            if val_s not in contacts:
                contacts.append(val_s)
        elif key_l == "policy" and not policy:
            policy = val_s
        elif key_l == "acknowledgments" and not acknowledgments:
            acknowledgments = val_s
        elif key_l == "expires" and not expires:
            expires = val_s

    if not contacts:
        return info

    joined_refs = " ".join([*contacts, policy, acknowledgments]).lower()
    platform_hint = ""
    for needle, label in _BOUNTY_PLATFORM_HINTS:
        if needle in joined_refs:
            platform_hint = label
            break
    if not platform_hint and ("bounty" in joined_refs or "vdp" in joined_refs or "disclosure" in joined_refs):
        platform_hint = "Official VDP / Bug Bounty"

    info.found = True
    info.contacts = contacts
    info.policy = policy
    info.acknowledgments = acknowledgments
    info.expires = expires
    info.platform_hint = platform_hint
    return info


def inspect_security_txt(
    base_url: str,
    timeout: float = 4.0,
    block_private_ips: bool = True,
    user_agent: str = "ULTRON-Passive-Posture-Inspector/1.0 (Read-Only)",
) -> SecurityTxtInfo:
    """Perform ONE passive read-only GET to /.well-known/security.txt (RFC 9116) with SSRF guard."""
    parsed = urlparse(base_url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        return SecurityTxtInfo(found=False)

    port_part = f":{parsed.port}" if parsed.port and parsed.port not in (80, 443) else ""
    sec_url = f"{parsed.scheme.lower()}://{parsed.hostname}{port_part}/.well-known/security.txt"

    ip_ok, _ = validate_public_target_ips(parsed.hostname, block_private_ips=block_private_ips)
    if not ip_ok:
        return SecurityTxtInfo(found=False, url=sec_url)

    session = requests.Session()
    session.max_redirects = 3
    try:
        with session.get(
            sec_url,
            headers={"User-Agent": user_agent, "Accept": "text/plain,*/*;q=0.5"},
            timeout=min(timeout, 4.0),
            verify=True,
            allow_redirects=True,
            stream=True,
        ) as resp:
            if resp.status_code != 200:
                return SecurityTxtInfo(found=False, url=sec_url)

            final_host = urlparse(resp.url).hostname or ""
            if final_host and final_host.lower() != parsed.hostname.lower():
                redir_ok, _ = validate_public_target_ips(final_host, block_private_ips=block_private_ips)
                if not redir_ok:
                    return SecurityTxtInfo(found=False, url=sec_url)

            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype or "application/json" in ctype:
                return SecurityTxtInfo(found=False, url=resp.url)

            # Read at most 8 KB to stay strictly lightweight and safe
            raw_bytes = resp.raw.read(8192, decode_content=True)
            body = raw_bytes.decode("utf-8", errors="replace") if isinstance(raw_bytes, bytes) else str(raw_bytes)
            return parse_security_txt(body, url=resp.url)
    except requests.RequestException:
        return SecurityTxtInfo(found=False, url=sec_url)
    finally:
        session.close()


def build_risk_findings(report: SecurityAuditReport) -> list[SecurityFinding]:
    """Translate passive posture signals into calibrated defensive risk & hardening findings (100% passive)."""
    out: list[SecurityFinding] = []
    tls = report.tls
    final_scheme = urlparse(report.final_url or report.target_url).scheme.lower()

    # 1. TLS / HTTPS encryption risks (CRITICAL if broken/unencrypted/deprecated)
    if not tls.cert_valid or final_scheme != "https":
        out.append(
            SecurityFinding(
                severity="CRITICAL",
                category="TLS/HTTPS",
                title_en="Invalid TLS certificate or unencrypted HTTP connection",
                title_id="Sertifikat TLS tidak valid atau koneksi HTTP tanpa enkripsi",
                risk_en="Traffic can be intercepted or tampered with via Man-in-the-Middle (MITM) attacks.",
                risk_id="Lalu lintas pengguna rentan disadap atau dimodifikasi (Man-in-the-Middle / MITM).",
                fix_en="Deploy a valid trusted TLS certificate and enforce HTTPS redirects on all endpoints.",
                fix_id="Pasang sertifikat TLS yang valid dan paksa pengalihan HTTPS di seluruh halaman.",
            )
        )
    elif tls.protocol_version in ("TLSv1", "TLSv1.1", "SSLv3"):
        out.append(
            SecurityFinding(
                severity="CRITICAL",
                category="TLS Protocol",
                title_en=f"Deprecated TLS protocol in use ({tls.protocol_version})",
                title_id=f"Protokol TLS usang masih aktif ({tls.protocol_version})",
                risk_en="Legacy TLS versions are vulnerable to known cryptographic downgrade attacks.",
                risk_id="Versi TLS lama rentan terhadap serangan kriptografi dan downgrade koneksi.",
                fix_en="Disable TLS 1.0/1.1 and enforce TLS 1.2 or TLS 1.3 only.",
                fix_id="Nonaktifkan TLS 1.0/1.1 dan aktifkan hanya TLS 1.2 atau TLS 1.3.",
            )
        )
    elif tls.days_remaining is not None and tls.days_remaining < 14:
        out.append(
            SecurityFinding(
                severity="MEDIUM",
                category="TLS Expiry",
                title_en=f"TLS certificate expiring soon ({tls.days_remaining} days left)",
                title_id=f"Sertifikat TLS hampir kedaluwarsa ({tls.days_remaining} hari lagi)",
                risk_en="Expired certificates break browser trust and expose users to spoofing warnings.",
                risk_id="Sertifikat kedaluwarsa memutus kepercayaan browser dan rawan dimanfaatkan phishing.",
                fix_en="Renew the TLS certificate and configure automated renewal.",
                fix_id="Perbarui sertifikat TLS dan aktifkan perpanjangan otomatis.",
            )
        )

    # 2. CORS wildcard + credentials (HIGH: real cross-origin misconfiguration signal)
    if report.cors_warning:
        out.append(
            SecurityFinding(
                severity="HIGH",
                category="CORS",
                title_en="Overly permissive CORS configuration detected",
                title_id="Konfigurasi CORS terlalu longgar terdeteksi",
                risk_en="Malicious external origins could potentially read sensitive authenticated API responses.",
                risk_id="Situs eksternal berbahaya berpotensi membaca respons sensitif lintas-origin.",
                fix_en="Restrict Access-Control-Allow-Origin to an explicit allowlist and avoid '*' with credentials.",
                fix_id="Batasi Access-Control-Allow-Origin ke daftar domain tepercaya, jangan gunakan '*' dengan credentials.",
            )
        )

    # 3. CSP missing or weak (calibrated: MEDIUM hardening gap — not a confirmed XSS exploit by itself)
    csp_val = report.present_headers.get("Content-Security-Policy", "")
    if "Content-Security-Policy" in report.missing_headers:
        out.append(
            SecurityFinding(
                severity="MEDIUM",
                category="CSP / XSS Defense",
                title_en="Missing Content-Security-Policy (CSP) hardening header",
                title_id="Header pengerasan Content-Security-Policy (CSP) belum terpasang",
                risk_en="Reduces browser defense-in-depth if an XSS or unauthorized third-party script injection bug exists elsewhere.",
                risk_id="Mengurangi pertahanan berlapis browser bila suatu saat ada celah XSS atau injeksi skrip pihak ketiga (bukan bukti XSS langsung).",
                fix_en="Add a Content-Security-Policy limiting script-src to trusted origins or nonces.",
                fix_id="Tambahkan header Content-Security-Policy yang membatasi sumber skrip hanya ke domain tepercaya/nonce.",
            )
        )
    elif csp_val and ("'unsafe-inline'" in csp_val.lower() or "'unsafe-eval'" in csp_val.lower()):
        out.append(
            SecurityFinding(
                severity="LOW",
                category="CSP Quality",
                title_en="CSP contains 'unsafe-inline' or 'unsafe-eval'",
                title_id="CSP masih mengizinkan 'unsafe-inline' atau 'unsafe-eval'",
                risk_en="Permissive CSP directives weaken browser defense-in-depth against XSS script execution.",
                risk_id="Direktif CSP yang longgar melemahkan lapisan pertahanan browser terhadap eksekusi skrip XSS.",
                fix_en="Replace 'unsafe-inline'/'unsafe-eval' with cryptographic nonces or hashes.",
                fix_id="Ganti 'unsafe-inline'/'unsafe-eval' dengan nonce atau hash kriptografi.",
            )
        )

    # 4. HSTS missing or disabled (calibrated: MEDIUM hardening gap)
    hsts_val = report.present_headers.get("Strict-Transport-Security", "")
    if "Strict-Transport-Security" in report.missing_headers or "max-age=0" in hsts_val.lower():
        out.append(
            SecurityFinding(
                severity="MEDIUM",
                category="HSTS / MITM Defense",
                title_en="Missing or disabled Strict-Transport-Security (HSTS) header",
                title_id="Header Strict-Transport-Security (HSTS) belum aktif",
                risk_en="Defense-in-depth gap: first-time HTTP visits on untrusted public Wi-Fi could be exposed to SSL-stripping MITM.",
                risk_id="Celah pengerasan: kunjungan HTTP awal di Wi-Fi publik tak tepercaya berisiko terkena SSL-stripping (biasanya Out-of-Scope Bug Bounty).",
                fix_en="Enable 'Strict-Transport-Security: max-age=31536000; includeSubDomains'.",
                fix_id="Aktifkan 'Strict-Transport-Security: max-age=31536000; includeSubDomains'.",
            )
        )

    # 5. Clickjacking protection (only flag if BOTH X-Frame-Options and CSP frame-ancestors are absent)
    has_frame_ancestors = "frame-ancestors" in csp_val.lower()
    if "X-Frame-Options" in report.missing_headers and not has_frame_ancestors:
        out.append(
            SecurityFinding(
                severity="MEDIUM",
                category="Clickjacking",
                title_en="Missing X-Frame-Options and CSP frame-ancestors",
                title_id="Header X-Frame-Options dan CSP frame-ancestors belum terpasang",
                risk_en="Pages could be embedded inside hidden iframes; real impact depends on whether sensitive user actions live on this page.",
                risk_id="Halaman berpotensi disematkan di iframe tersembunyi (Clickjacking); dampaknya bergantung pada ada tidaknya aksi sensitif di halaman.",
                fix_en="Set 'X-Frame-Options: SAMEORIGIN' (or 'DENY') and CSP 'frame-ancestors'.",
                fix_id="Pasang 'X-Frame-Options: SAMEORIGIN' (atau 'DENY') dan CSP 'frame-ancestors'.",
            )
        )

    # 6. Cookie security flags (HIGH only if sensitive/session-like cookie lacks Secure or HttpOnly!)
    if report.cookie_findings:
        sensitive_high = [
            c
            for c in report.cookie_findings
            if _SENSITIVE_COOKIE_RE.search(c.name)
            and ("Secure" in c.missing_flags or "HttpOnly" in c.missing_flags)
        ]
        names_preview = ", ".join(c.name for c in report.cookie_findings[:4])
        if sensitive_high:
            sens_names = ", ".join(c.name for c in sensitive_high[:4])
            out.append(
                SecurityFinding(
                    severity="HIGH",
                    category="Cookie Security",
                    title_en=f"Sensitive/session cookie(s) missing Secure or HttpOnly ({sens_names})",
                    title_id=f"Cookie sesi sensitif kekurangan atribut Secure atau HttpOnly ({sens_names})",
                    risk_en="Missing Secure/HttpOnly on session/auth cookies increases risk of session hijacking if XSS or MITM occurs.",
                    risk_id="Cookie sesi/autentikasi tanpa Secure/HttpOnly berisiko tinggi dicuri bila terjadi XSS atau MITM.",
                    fix_en="Set 'Secure; HttpOnly; SameSite=Lax' (or Strict) on all authentication and session cookies.",
                    fix_id="Wajibkan flag 'Secure; HttpOnly; SameSite=Lax' (atau Strict) pada semua cookie sesi/autentikasi.",
                )
            )
        else:
            out.append(
                SecurityFinding(
                    severity="MEDIUM",
                    category="Cookie Hardening",
                    title_en=f"{len(report.cookie_findings)} cookie(s) missing hardening flags ({names_preview})",
                    title_id=f"{len(report.cookie_findings)} cookie kekurangan atribut pengerasan ({names_preview})",
                    risk_en="Non-session or SameSite-missing cookies weaken browser isolation against CSRF or cross-site leakage.",
                    risk_id="Cookie tanpa flag lengkap melemahkan isolasi browser (perlu diverifikasi apakah cookie menyimpan data sensitif).",
                    fix_en="Apply 'Secure; SameSite=Lax' and add 'HttpOnly' where JavaScript access is unnecessary.",
                    fix_id="Terapkan 'Secure; SameSite=Lax' dan 'HttpOnly' jika cookie tidak dibutuhkan oleh JavaScript.",
                )
            )

    # 7. MIME sniffing (calibrated: LOW hardening header)
    if "X-Content-Type-Options" in report.missing_headers:
        out.append(
            SecurityFinding(
                severity="LOW",
                category="MIME Sniffing",
                title_en="Missing X-Content-Type-Options: nosniff",
                title_id="Header X-Content-Type-Options: nosniff tidak ditemukan",
                risk_en="Browsers may attempt MIME-type sniffing on ambiguous static or uploaded responses.",
                risk_id="Browser dapat menebak tipe MIME pada respons statis/unggahan yang tidak jelas.",
                fix_en="Add header 'X-Content-Type-Options: nosniff'.",
                fix_id="Tambahkan header 'X-Content-Type-Options: nosniff'.",
            )
        )

    # 8. Referrer / Permissions Policy (LOW hardening headers)
    minor_missing = [h for h in ("Referrer-Policy", "Permissions-Policy") if h in report.missing_headers]
    if minor_missing:
        out.append(
            SecurityFinding(
                severity="LOW",
                category="Privacy & Browser APIs",
                title_en=f"Missing hardening headers: {', '.join(minor_missing)}",
                title_id=f"Header pengerasan tambahan belum terpasang: {', '.join(minor_missing)}",
                risk_en="May send broader Referer details or leave unused browser hardware APIs at browser defaults.",
                risk_id="Berpotensi mengirim detail Referer lebih luas atau membiarkan izin API browser pada setelan bawaan.",
                fix_en="Configure 'Referrer-Policy: strict-origin-when-cross-origin' and a minimal 'Permissions-Policy'.",
                fix_id="Tambahkan 'Referrer-Policy: strict-origin-when-cross-origin' dan 'Permissions-Policy' seperlunya.",
            )
        )

    # 9. Server / Version banner disclosure (LOW only if version digits exposed; INFO if brand/CDN name only!)
    if report.exposed_banners:
        has_version = any(bool(re.search(r"\d+\.\d+", v)) for v in report.exposed_banners.values())
        banners_str = ", ".join(f"{k}={v}" for k, v in report.exposed_banners.items())
        if has_version:
            out.append(
                SecurityFinding(
                    severity="LOW",
                    category="Version Disclosure",
                    title_en=f"Server/framework version exposed ({banners_str})",
                    title_id=f"Nomor versi server/framework terekspos ({banners_str})",
                    risk_en="Exposing exact software version numbers aids passive fingerprinting (hardening recommendation).",
                    risk_id="Menampilkan nomor versi software mempermudah fingerprinting pasif (saran pengerasan).",
                    fix_en="Strip exact version numbers from Server and X-Powered-By headers.",
                    fix_id="Sembunyikan nomor versi dari header Server dan X-Powered-By pada konfigurasi server.",
                )
            )
        else:
            out.append(
                SecurityFinding(
                    severity="INFO",
                    category="Server Brand Header",
                    title_en=f"Versionless server/CDN label present ({banners_str})",
                    title_id=f"Label server/CDN tanpa nomor versi ({banners_str})",
                    risk_en="Informational only: custom brand/CDN names without version numbers are normal and not a vulnerability.",
                    risk_id="Hanya informasi: nama brand/CDN tanpa nomor versi adalah hal normal dan bukan kerentanan keamanan.",
                    fix_en="Optional: omit or keep generic if internal naming policy prefers silence.",
                    fix_id="Opsional: tidak wajib diubah karena tidak membocorkan versi perangkat lunak.",
                )
            )

    out.sort(key=lambda f: _SEVERITY_RANK.get(f.severity, 0), reverse=True)
    return out


def run_passive_security_audit(url: str, config: dict[str, Any] | None = None) -> SecurityAuditReport:
    """Execute a 100% passive, read-only TLS & HTTP security posture inspection on a public URL."""
    audit_cfg = (config or {}).get("security_audit", {})
    timeout = float(audit_cfg.get("timeout_seconds", 10.0))
    max_redirects = int(audit_cfg.get("max_redirects", 5))
    block_private = bool(audit_cfg.get("block_private_ips", True))
    user_agent = str(audit_cfg.get("user_agent", "ULTRON-Passive-Posture-Inspector/1.0 (Read-Only)"))

    ok, safe_url, err = normalize_and_validate_url(url)
    if not ok:
        return SecurityAuditReport(
            target_url=url,
            final_url="",
            status_code=None,
            score=0,
            grade="F",
            tls=TLSReport(error=err),
            present_headers={},
            missing_headers=[],
            header_notes=[],
            cookie_findings=[],
            total_cookies=0,
            exposed_banners={},
            error=err,
        )

    parsed = urlparse(safe_url)
    hostname = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    ip_ok, ip_msg = validate_public_target_ips(hostname, block_private_ips=block_private)
    if not ip_ok:
        return SecurityAuditReport(
            target_url=safe_url,
            final_url="",
            status_code=None,
            score=0,
            grade="F",
            tls=TLSReport(error=ip_msg),
            present_headers={},
            missing_headers=[],
            header_notes=[],
            cookie_findings=[],
            total_cookies=0,
            exposed_banners={},
            error=ip_msg,
        )

    tls_report = inspect_tls_certificate(hostname, port=443 if port in (80, 443) else port, timeout=min(timeout, 8.0))

    session = requests.Session()
    session.max_redirects = max_redirects
    present_headers: dict[str, str] = {}
    missing_headers: list[str] = []
    header_notes: list[str] = []
    exposed_banners: dict[str, str] = {}
    cookie_findings: list[CookieFinding] = []
    total_cookies = 0
    final_url = safe_url
    status_code: int | None = None
    http_error: str | None = None
    cors_warning: str | None = None

    try:
        # Single standard browser-like GET request (strictly passive, zero fuzzing/scanning!)
        with session.get(
            safe_url,
            headers={"User-Agent": user_agent, "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8"},
            timeout=timeout,
            verify=True,
            allow_redirects=True,
            stream=True,
        ) as resp:
            final_url = resp.url
            status_code = resp.status_code

            final_host = urlparse(final_url).hostname or ""
            if final_host and final_host.lower() != hostname.lower():
                redir_ok, redir_msg = validate_public_target_ips(final_host, block_private_ips=block_private)
                if not redir_ok:
                    http_error = redir_msg

            if not http_error:
                for header_name, _desc, _weight in SECURITY_HEADERS:
                    val = resp.headers.get(header_name)
                    if val:
                        present_headers[header_name] = val[:220]
                        if header_name == "X-Content-Type-Options" and "nosniff" not in val.lower():
                            header_notes.append("X-Content-Type-Options is present but not set to 'nosniff'.")
                        if header_name == "Strict-Transport-Security" and "max-age=0" in val.lower():
                            header_notes.append("HSTS max-age is 0 (disabled).")
                        if header_name == "Content-Security-Policy" and (
                            "'unsafe-inline'" in val.lower() or "'unsafe-eval'" in val.lower()
                        ):
                            header_notes.append("CSP includes 'unsafe-inline' or 'unsafe-eval', weakening XSS defense.")
                    else:
                        missing_headers.append(header_name)

                # Passive CORS wildcard + credentials check
                acao = (resp.headers.get("Access-Control-Allow-Origin") or "").strip()
                acac = (resp.headers.get("Access-Control-Allow-Credentials") or "").strip().lower()
                if acao == "*" and acac == "true":
                    cors_warning = "Access-Control-Allow-Origin: * combined with Access-Control-Allow-Credentials: true."
                    header_notes.append(cors_warning)

                raw_cookies = _extract_raw_set_cookies(resp)
                total_cookies = len(raw_cookies)
                cookie_findings = parse_set_cookie_headers(raw_cookies)

                for banner in BANNER_HEADERS:
                    bval = resp.headers.get(banner)
                    if bval:
                        exposed_banners[banner] = bval[:100]
    except requests.exceptions.SSLError as exc:
        http_error = f"HTTPS request failed TLS verification: {exc}"
    except requests.RequestException as exc:
        http_error = f"HTTP request failed: {exc}"
    finally:
        session.close()

    score = 0
    if tls_report.cert_valid and urlparse(final_url).scheme == "https":
        score += 20
        if tls_report.protocol_version in ("TLSv1.3", "TLSv1.2"):
            score += 5
        if tls_report.days_remaining is not None and tls_report.days_remaining < 14:
            score -= 5
            header_notes.append(f"TLS certificate expires soon ({tls_report.days_remaining} days left).")

    for header_name, _desc, weight in SECURITY_HEADERS:
        if header_name in present_headers:
            score += weight

    # Credit CSP frame-ancestors if X-Frame-Options is omitted
    if "X-Frame-Options" in missing_headers and "frame-ancestors" in present_headers.get("Content-Security-Policy", "").lower():
        score += 10
    if cors_warning:
        score = max(0, score - 15)
    if cookie_findings:
        score = max(0, score - min(10, len(cookie_findings) * 3))
    versioned_banners = sum(1 for v in exposed_banners.values() if re.search(r"\d+\.\d+", v))
    if versioned_banners:
        score = max(0, score - min(5, versioned_banners * 2))

    # Optional single passive RFC 9116 /.well-known/security.txt lookup (Bug Bounty / VDP metadata)
    security_txt = (
        inspect_security_txt(
            final_url,
            timeout=min(timeout, 4.0),
            block_private_ips=block_private,
            user_agent=user_agent,
        )
        if http_error is None
        else None
    )

    score = max(0, min(100, score)) if http_error is None else 0
    grade = _grade_from_score(score)

    return SecurityAuditReport(
        target_url=safe_url,
        final_url=final_url,
        status_code=status_code,
        score=score,
        grade=grade,
        tls=tls_report,
        present_headers=present_headers,
        missing_headers=missing_headers,
        header_notes=header_notes,
        cookie_findings=cookie_findings,
        total_cookies=total_cookies,
        exposed_banners=exposed_banners,
        error=http_error,
        cors_warning=cors_warning,
        security_txt=security_txt,
    )


def save_audit_report_markdown(
    report: SecurityAuditReport,
    hud_text: str,
    output_dir: Path | None = None,
) -> Path:
    """Save a local Markdown posture report inside Ultron/reports/ for the user to review first."""
    out_root = (output_dir or (PROJECT_ROOT / "reports")).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    host = urlparse(report.final_url or report.target_url).hostname or "website"
    slug = re.sub(r"[^a-z0-9]+", "_", host.lower()).strip("_")[:40] or "website"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = out_root / f"security_audit_{slug}_{stamp}.md"

    md_lines = [
        f"# ULTRON Passive Web Security Posture Report — `{host}`",
        "",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Target URL:** `{report.final_url or report.target_url}` (HTTP `{report.status_code}`)",
        "- **Mode:** 100% Passive Read-Only Inspection (Single HTTP GET + TLS Handshake + RFC 9116 `security.txt` check — zero active scanning/fuzzing)",
        f"- **Posture Score:** `{report.score}/100` (Grade `{report.grade}`) | **Highest Risk Level:** `{report.risk_level}`",
        f"- **Bug Bounty Triage Verdict:** `{report.bounty_verdict}`",
        "",
    ]

    sec_txt = report.security_txt
    if sec_txt and sec_txt.found:
        md_lines.extend(
            [
                "## Official Bug Bounty / Responsible Disclosure (`/.well-known/security.txt`)",
                f"- **Source:** `{sec_txt.url}`",
                f"- **Platform / Program Hint:** `{sec_txt.platform_hint or 'Direct Security Contact'}`",
                f"- **Contacts:** {', '.join(f'`{c}`' for c in sec_txt.contacts)}",
            ]
        )
        if sec_txt.policy:
            md_lines.append(f"- **Scope / Policy:** `{sec_txt.policy}`")
        if sec_txt.acknowledgments:
            md_lines.append(f"- **Hall of Fame / Acknowledgments:** `{sec_txt.acknowledgments}`")
        if sec_txt.expires:
            md_lines.append(f"- **Expires:** `{sec_txt.expires}`")
        md_lines.append("")

    md_lines.extend(
        [
            "## Summary Output",
            "```text",
            hud_text,
            "```",
            "",
            "## Detailed Findings, Potential Attack Surface & Defensive Fixes",
            "",
        ]
    )
    if not report.findings:
        md_lines.append("No major passive posture weaknesses detected on the inspected response.")
    else:
        for idx, f in enumerate(report.findings, start=1):
            md_lines.extend(
                [
                    f"### {idx}. [{f.severity}] {f.title_id} / {f.title_en}",
                    f"- **Category:** {f.category}",
                    f"- **Potential Risk (ID):** {f.risk_id}",
                    f"- **Potential Risk (EN):** {f.risk_en}",
                    f"- **Recommended Fix (ID):** {f.fix_id}",
                    f"- **Recommended Fix (EN):** {f.fix_en}",
                    "",
                ]
            )

    md_lines.extend(
        [
            "---",
            "> **Responsible Disclosure Notice:** This report is stored locally for **your review only**. "
            "ULTRON never contacts website owners automatically. If severe configuration weaknesses are confirmed "
            "and you wish to help the organization, notify them ethically via their official `/.well-known/security.txt`, "
            "bug bounty program, or security contact.",
            "",
        ]
    )

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    report.report_file_path = str(md_path)
    logger.info("Saved passive security posture report to %s", md_path)
    return md_path


def format_audit_report(report: SecurityAuditReport, language: str = "en") -> tuple[str, str]:
    """Return (hud_detailed_text, concise_spoken_summary) in Indonesian or English."""
    is_id = language == "id"
    if report.error:
        if is_id:
            msg = f"Inspeksi keamanan pasif untuk {report.target_url} gagal: {report.error}"
        else:
            msg = f"Passive security inspection for {report.target_url} failed: {report.error}"
        return msg, msg

    tls = report.tls
    host = urlparse(report.final_url or report.target_url).hostname or report.target_url
    exp_info = (
        f"{tls.not_after} ({tls.days_remaining} hari lagi)"
        if is_id and tls.days_remaining is not None
        else (f"{tls.not_after} ({tls.days_remaining} days left)" if tls.days_remaining is not None else tls.not_after)
    )
    risk_id_map = {"CRITICAL": "KRITIS", "HIGH": "TINGGI", "MEDIUM": "SEDANG", "LOW": "RENDAH", "INFO": "INFO"}
    sec_txt = report.security_txt

    lines: list[str] = []
    if is_id:
        lines.append("=== LAPORAN AUDIT KEAMANAN PASIF (100% READ-ONLY) ===")
        lines.append(f"Target   : {report.final_url} (HTTP {report.status_code})")
        lines.append(
            f"Skor     : {report.score}/100 (Grade {report.grade}) | Tingkat Risiko: {risk_id_map.get(report.risk_level, report.risk_level)}"
        )
        lines.append(
            f"TLS/SSL  : {'VALID' if tls.cert_valid else 'TIDAK VALID'} | {tls.protocol_version} | "
            f"Penerbit: {tls.issuer} | Kedaluwarsa: {exp_info}"
        )
        if tls.error:
            lines.append(f"  Catatan TLS: {tls.error}")
        lines.append(
            f"Header Terpasang ({len(report.present_headers)}/6): "
            + (", ".join(report.present_headers.keys()) if report.present_headers else "Tidak ada")
        )
        lines.append(
            f"Header Hilang ({len(report.missing_headers)}): "
            + (", ".join(report.missing_headers) if report.missing_headers else "Tidak ada")
        )
        if sec_txt and sec_txt.found:
            hint_str = f" [{sec_txt.platform_hint}]" if sec_txt.platform_hint else ""
            lines.append(f"Bug Bounty / security.txt : DITEMUKAN{hint_str} -> {', '.join(sec_txt.contacts[:2])}")
            if sec_txt.policy:
                lines.append(f"  Kebijakan / Scope       : {sec_txt.policy}")
        else:
            lines.append("Bug Bounty / security.txt : Tidak ditemukan file /.well-known/security.txt publik.")

        if report.findings:
            lines.append("Analisa Kelemahan & Saran Pengerasan (100% Pasif):")
            for f in report.findings[:6]:
                lines.append(f"  [{f.severity}] {f.title_id}")
                lines.append(f"    Catatan : {f.risk_id}")
                lines.append(f"    Saran   : {f.fix_id}")
        else:
            lines.append("Analisa  : Tidak ditemukan kelemahan konfigurasi pasif utama.")

        if report.needs_responsible_disclosure:
            lines.append(
                "Triage Bug Bounty (Untuk Anda Dulu): Ditemukan indikasi tingkat TINGGI/KRITIS yang layak diverifikasi manual. "
                "ULTRON hanya melapor ke Anda dan TIDAK menghubungi pemilik situs otomatis. "
                "Pastikan selalu mengikuti aturan resmi program Bug Bounty / Responsible Disclosure."
            )
        elif report.bounty_verdict == "HARDENING_ONLY":
            lines.append(
                "Triage Bug Bounty: Temuan saat ini bersifat pengerasan (hardening / informational) — "
                "umumnya Out-of-Scope untuk kompetisi Bug Bounty tanpa dampak eksploitasi nyata yang terverifikasi sesuai aturan scope."
            )

        actionable_cats = [f.category for f in report.findings if f.severity in ("CRITICAL", "HIGH", "MEDIUM")][:3]
        spoken_parts = [
            f"Analisa keamanan pasif selesai untuk {host}, Boss.",
            f"Skor postur {report.score} dari 100, grade {report.grade}, tingkat risiko {risk_id_map.get(report.risk_level, report.risk_level)}.",
            (
                f"Sertifikat HTTPS valid dengan {tls.protocol_version}."
                if tls.cert_valid
                else "Peringatan, sertifikat HTTPS bermasalah atau koneksi tidak terenkripsi."
            ),
        ]
        if actionable_cats:
            spoken_parts.append(f"Area utama yang perlu diperhatikan adalah {', '.join(actionable_cats)}.")
        if sec_txt and sec_txt.found:
            spoken_parts.append(
                f"Program keamanan resmi terdeteksi melalui security dot txt{f' di {sec_txt.platform_hint}' if sec_txt.platform_hint else ''}."
            )
        if report.needs_responsible_disclosure:
            spoken_parts.append(
                "Ada indikasi risiko tinggi yang layak Anda tinjau dulu di layar dan laporan lokal sebelum pelaporan etis."
            )
        elif report.bounty_verdict == "HARDENING_ONLY":
            spoken_parts.append(
                "Catatan bug bounty: temuan ini hanya rekomendasi pengerasan header, jadi umumnya bukan laporan bug bounty yang valid."
            )
        spoken = " ".join(spoken_parts)
    else:
        lines.append("=== PASSIVE SECURITY POSTURE REPORT (100% READ-ONLY) ===")
        lines.append(f"Target   : {report.final_url} (HTTP {report.status_code})")
        lines.append(f"Score    : {report.score}/100 (Grade {report.grade}) | Risk Level: {report.risk_level}")
        lines.append(
            f"TLS/SSL  : {'VALID' if tls.cert_valid else 'INVALID'} | {tls.protocol_version} | "
            f"Issuer: {tls.issuer} | Expires: {exp_info}"
        )
        if tls.error:
            lines.append(f"  TLS Note: {tls.error}")
        lines.append(
            f"Present Headers ({len(report.present_headers)}/6): "
            + (", ".join(report.present_headers.keys()) if report.present_headers else "None")
        )
        lines.append(
            f"Missing Headers ({len(report.missing_headers)}): "
            + (", ".join(report.missing_headers) if report.missing_headers else "None")
        )
        if sec_txt and sec_txt.found:
            hint_str = f" [{sec_txt.platform_hint}]" if sec_txt.platform_hint else ""
            lines.append(f"Bug Bounty / security.txt : FOUND{hint_str} -> {', '.join(sec_txt.contacts[:2])}")
            if sec_txt.policy:
                lines.append(f"  Policy / Scope          : {sec_txt.policy}")
        else:
            lines.append("Bug Bounty / security.txt : No public /.well-known/security.txt found.")

        if report.findings:
            lines.append("Passive Posture Findings & Hardening Guidance:")
            for f in report.findings[:6]:
                lines.append(f"  [{f.severity}] {f.title_en}")
                lines.append(f"    Note : {f.risk_en}")
                lines.append(f"    Fix  : {f.fix_en}")
        else:
            lines.append("Analysis : No major passive security posture weaknesses detected.")

        if report.needs_responsible_disclosure:
            lines.append(
                "Bug Bounty Triage (Reported to You First): HIGH/CRITICAL passive indicators detected for your manual review. "
                "ULTRON reports strictly to you and NEVER contacts website owners automatically. "
                "Verify official Bug Bounty / Responsible Disclosure scope rules before reporting."
            )
        elif report.bounty_verdict == "HARDENING_ONLY":
            lines.append(
                "Bug Bounty Triage: Findings are defensive hardening gaps only — "
                "typically Out-of-Scope / Informational for Bug Bounty programs without a verified in-scope impact."
            )

        actionable_cats = [f.category for f in report.findings if f.severity in ("CRITICAL", "HIGH", "MEDIUM")][:3]
        spoken_parts = [
            f"Passive security analysis complete for {host}, Boss.",
            f"Security posture score is {report.score} out of 100, grade {report.grade}, risk level {report.risk_level}.",
            (
                f"HTTPS certificate is valid using {tls.protocol_version}."
                if tls.cert_valid
                else "Warning, TLS certificate validation failed or connection is unencrypted."
            ),
        ]
        if actionable_cats:
            spoken_parts.append(f"Main posture areas to review are {', '.join(actionable_cats)}.")
        if sec_txt and sec_txt.found:
            spoken_parts.append(
                f"An official security policy was found via security dot txt{f' on {sec_txt.platform_hint}' if sec_txt.platform_hint else ''}."
            )
        if report.needs_responsible_disclosure:
            spoken_parts.append(
                "High severity indicators were detected, so I reported them to you first and saved a local report for your review."
            )
        elif report.bounty_verdict == "HARDENING_ONLY":
            spoken_parts.append(
                "Bug bounty note: these are header hardening items only, typically out of scope for bug bounties."
            )
        spoken = " ".join(spoken_parts)

    return "\n".join(lines), spoken


# ---- PROFESSIONAL ETHICAL BUG BOUNTY / RESPONSIBLE DISCLOSURE REPORT DRAFT GENERATOR ----

BOUNTY_VULN_CATALOG: dict[str, dict[str, str]] = {
    "idor": {
        "name": "Broken Access Control / Insecure Direct Object Reference (IDOR)",
        "cwe": "CWE-639 (Authorization Bypass Through User-Controlled Key)",
        "severity": "High (Verify CVSS based on exposed data/actions)",
        "impact_en": "An authenticated user could view or modify records belonging to another user account without proper authorization checks.",
        "impact_id": "Pengguna terautentikasi berpotensi membaca atau mengubah data milik akun lain tanpa pemeriksaan otorisasi objek di server.",
        "fix_en": "Enforce server-side object-level authorization verifying that the authenticated principal owns or is explicitly permitted to access the requested resource ID; avoid predictable sequential IDs where sensitive.",
        "fix_id": "Terapkan verifikasi otorisasi tingkat objek di sisi server untuk memastikan akun yang login benar-benar berhak mengakses resource tersebut.",
    },
    "auth_bypass": {
        "name": "Authentication / Authorization Bypass",
        "cwe": "CWE-287 / CWE-863 (Improper Authentication / Incorrect Authorization)",
        "severity": "Critical / High (Verify actual privilege boundary crossed)",
        "impact_en": "An unauthorized caller could access protected endpoints, administrative functions, or another user's session.",
        "impact_id": "Pihak tidak berwenang berpotensi mengakses endpoint terlindungi, fitur admin, atau sesi pengguna lain.",
        "fix_en": "Enforce centralized server-side authentication and role/permission checks on every protected route and API action; fail closed on missing or invalid tokens.",
        "fix_id": "Terapkan pemeriksaan autentikasi dan hak akses terpusat di sisi server pada setiap endpoint sensitif (prinsip fail-closed).",
    },
    "xss": {
        "name": "Cross-Site Scripting (XSS)",
        "cwe": "CWE-79 (Improper Neutralization of Input During Web Page Generation)",
        "severity": "Medium / High (Stored or account-takeover scope raises impact)",
        "impact_en": "Untrusted script execution in a victim's browser origin could read non-HttpOnly data or perform unintended authenticated actions.",
        "impact_id": "Eksekusi skrip tidak tepercaya di origin browser korban berpotensi mencuri data non-HttpOnly atau melakukan aksi atas nama korban.",
        "fix_en": "Apply strict context-aware output encoding (HTML, attribute, JS, URL), sanitize rich HTML with an allowlist sanitizer, avoid unsafe DOM sinks, and deploy a nonce-based Content-Security-Policy.",
        "fix_id": "Terapkan output encoding sesuai konteks, sanitasi HTML dengan allowlist aman, hindari DOM sink berbahaya, dan pasang Content-Security-Policy berbasis nonce.",
    },
    "csrf": {
        "name": "Cross-Site Request Forgery (CSRF)",
        "cwe": "CWE-352 (Cross-Site Request Forgery)",
        "severity": "Medium (Verify state-changing impact on authenticated users)",
        "impact_en": "A malicious site could cause a logged-in user's browser to submit unintended state-changing requests.",
        "impact_id": "Situs berbahaya dapat memicu browser pengguna yang sedang login untuk mengirim permintaan perubahan data tanpa sepengetahuan pengguna.",
        "fix_en": "Validate unpredictable per-session anti-CSRF tokens on state-changing endpoints, verify Origin/Referer headers, and set SameSite=Lax or Strict on session cookies.",
        "fix_id": "Validasi token anti-CSRF pada semua aksi pengubah data, verifikasi header Origin/Referer, dan aktifkan SameSite=Lax atau Strict pada cookie sesi.",
    },
    "ssrf": {
        "name": "Server-Side Request Forgery (SSRF)",
        "cwe": "CWE-918 (Server-Side Request Forgery)",
        "severity": "High (Critical if internal services or metadata are reachable)",
        "impact_en": "A server-side fetch feature could be directed toward unintended internal hosts or restricted network services.",
        "impact_id": "Fitur pengambilan URL di sisi server berpotensi diarahkan ke layanan jaringan internal atau alamat terbatas.",
        "fix_en": "Enforce a strict outbound URL allowlist (scheme, host, port), resolve DNS and block private/loopback/link-local/metadata IP ranges before connecting, and disable or re-validate redirects.",
        "fix_id": "Gunakan allowlist ketat untuk URL keluar, blokir rentang IP private/loopback/link-local/metadata setelah resolusi DNS, dan validasi ulang setiap redirect.",
    },
    "sqli": {
        "name": "SQL Injection (SQLi)",
        "cwe": "CWE-89 (Improper Neutralization of Special Elements used in an SQL Command)",
        "severity": "Critical / High",
        "impact_en": "Unsanitized input reaching a database query could allow unauthorized data disclosure or integrity compromise.",
        "impact_id": "Input yang masuk langsung ke query database berpotensi mengakibatkan kebocoran atau perubahan data tanpa izin.",
        "fix_en": "Use parameterized queries / prepared statements or safe ORM bindings everywhere, enforce least-privilege DB accounts, and validate inputs with allowlists.",
        "fix_id": "Gunakan parameterized queries / prepared statements secara menyeluruh, terapkan hak akses database minimal (least privilege), dan validasi input dengan allowlist.",
    },
    "business_logic": {
        "name": "Business Logic Vulnerability",
        "cwe": "CWE-840 (Business Logic Errors)",
        "severity": "Medium / High (Depends on financial or workflow impact)",
        "impact_en": "Flawed workflow or validation assumptions could allow bypassing intended limits, pricing rules, or multi-step checks.",
        "impact_id": "Celah pada logika alur bisnis berpotensi melewati batasan sistem, aturan transaksi, atau validasi multi-tahap.",
        "fix_en": "Re-validate all authoritative state, pricing, quantities, quotas, and workflow transitions strictly on the server side with atomic transactions where needed.",
        "fix_id": "Validasi ulang seluruh state penting, harga, kuota, dan urutan proses secara ketat di sisi server dengan transaksi atomik.",
    },
    "info_disclosure": {
        "name": "Sensitive Information Disclosure",
        "cwe": "CWE-200 (Exposure of Sensitive Information to an Unauthorized Actor)",
        "severity": "Medium / High (Depends on sensitivity of exposed data)",
        "impact_en": "Unintended exposure of sensitive user PII, internal credentials, or private operational data to unauthorized parties.",
        "impact_id": "Terbukanya data sensitif pengguna, kredensial internal, atau informasi privat kepada pihak yang tidak berhak.",
        "fix_en": "Remove sensitive fields from public API/HTML responses, apply least-privilege access controls, rotate exposed credentials immediately, and disable debug/verbose traces in production.",
        "fix_id": "Hapus field sensitif dari respons publik, terapkan kontrol akses ketat, segera rotasi kredensial yang terekspos, dan matikan mode debug di produksi.",
    },
    "cors": {
        "name": "CORS Misconfiguration",
        "cwe": "CWE-942 (Permissive Cross-domain Policy with Untrusted Domains)",
        "severity": "Medium / High (Requires verified authenticated data read)",
        "impact_en": "Overly permissive Access-Control-Allow-Origin combined with credentials could allow untrusted origins to read authenticated responses.",
        "impact_id": "Konfigurasi Access-Control-Allow-Origin yang terlalu longgar bersama credentials berpotensi memungkinkan situs eksternal membaca respons terautentikasi.",
        "fix_en": "Validate Origin strictly against an explicit exact-match allowlist and never reflect arbitrary origins or '*' together with Access-Control-Allow-Credentials: true.",
        "fix_id": "Validasi header Origin terhadap allowlist eksplisit yang ketat dan jangan pernah menggunakan '*' atau refleksi origin bebas bersama Access-Control-Allow-Credentials: true.",
    },
    "open_redirect": {
        "name": "Open Redirect",
        "cwe": "CWE-601 (URL Redirection to Untrusted Site)",
        "severity": "Low / Medium (Higher if chained with OAuth/token flows)",
        "impact_en": "Unvalidated redirect parameters can direct users from a trusted domain to external phishing destinations.",
        "impact_id": "Parameter redirect tanpa validasi dapat mengarahkan pengguna dari domain tepercaya ke halaman eksternal berbahaya.",
        "fix_en": "Restrict redirect targets to relative internal paths or an explicit allowlist of trusted hostnames.",
        "fix_id": "Batasi target redirect hanya ke path internal relatif atau daftar domain tepercaya (allowlist).",
    },
    "general": {
        "name": "Manually Verified Security Vulnerability",
        "cwe": "CWE-TBD (Select matching CWE before submission)",
        "severity": "Medium (Adjust after CVSS v3.1/v4.0 calculation)",
        "impact_en": "[Describe the concrete, verified security impact on confidentiality, integrity, or availability within program scope.]",
        "impact_id": "[Jelaskan dampak keamanan nyata yang telah diverifikasi pada kerahasiaan, integritas, atau ketersediaan dalam scope program.]",
        "fix_en": "[Recommend the minimal, durable server-side or architectural fix to eliminate the root cause.]",
        "fix_id": "[Berikan saran perbaikan arsitektur atau sisi server yang langsung menutup akar masalah.]",
    },
}

_VULN_DETECT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("idor", re.compile(r"\b(idor|broken\s+access\s+control|bola|object\s+level\s+auth)\b", re.I)),
    ("auth_bypass", re.compile(r"\b(auth(entication|orization)?\s+bypass|privilege\s+escalation|bypass\s+login)\b", re.I)),
    ("sqli", re.compile(r"\b(sql\s*i(njection)?|injeksi\s+sql)\b", re.I)),
    ("ssrf", re.compile(r"\b(ssrf|server[\s-]side\s+request\s+forgery)\b", re.I)),
    ("xss", re.compile(r"\b(xss|cross[\s-]site\s+scripting)\b", re.I)),
    ("csrf", re.compile(r"\b(csrf|xsrf|cross[\s-]site\s+request\s+forgery)\b", re.I)),
    ("business_logic", re.compile(r"\b(business\s+logic|logic\s+(flaw|bug)|logika\s+bisnis)\b", re.I)),
    ("info_disclosure", re.compile(r"\b(info(rmation)?\s+disclosure|data\s+leak|kebocoran\s+data|pii\s+leak)\b", re.I)),
    ("cors", re.compile(r"\b(cors)\b", re.I)),
    ("open_redirect", re.compile(r"\b(open\s+redirect)\b", re.I)),
)


def detect_vuln_category(text: str) -> str:
    """Detect a standard defensive vulnerability category key from user text, defaulting to 'general'."""
    if not text:
        return "general"
    for key, pat in _VULN_DETECT_RULES:
        if pat.search(text):
            return key
    return "general"


def create_bug_bounty_report_draft(
    target_url: str = "",
    vuln_type: str = "",
    notes: str = "",
    security_txt: SecurityTxtInfo | None = None,
    config: dict[str, Any] | None = None,
    language: str = "en",
    output_dir: Path | None = None,
) -> tuple[Path, str, str]:
    """Generate a local HackerOne/Bugcrowd-ready ethical disclosure report draft (100% defensive, zero auto-submit)."""
    cat_key = vuln_type if vuln_type in BOUNTY_VULN_CATALOG else detect_vuln_category(f"{vuln_type} {notes}")
    meta = BOUNTY_VULN_CATALOG[cat_key]

    safe_target = ""
    host = "target_website"
    if target_url:
        ok, norm_url, _ = normalize_and_validate_url(target_url)
        if ok:
            safe_target = norm_url
            host = urlparse(norm_url).hostname or "target_website"

    sec_info = security_txt
    if sec_info is None and safe_target:
        audit_cfg = (config or {}).get("security_audit", {})
        sec_info = inspect_security_txt(
            safe_target,
            timeout=min(float(audit_cfg.get("timeout_seconds", 4.0)), 4.0),
            block_private_ips=bool(audit_cfg.get("block_private_ips", True)),
            user_agent=str(audit_cfg.get("user_agent", "ULTRON-Passive-Posture-Inspector/1.0 (Read-Only)")),
        )

    out_root = (output_dir or (PROJECT_ROOT / "reports")).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", host.lower()).strip("_")[:36] or "target"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = out_root / f"bounty_draft_{slug}_{cat_key}_{stamp}.md"

    target_display = safe_target or "[https://in-scope-target.example.com/endpoint]"
    if sec_info and sec_info.found:
        channel_line = f"{sec_info.platform_hint + ' — ' if sec_info.platform_hint else ''}{', '.join(sec_info.contacts)}"
        policy_line = sec_info.policy or "[Verify official Bug Bounty / VDP Policy URL]"
    else:
        channel_line = "[Insert official Bug Bounty platform (HackerOne/Bugcrowd/Intigriti) or vendor security email]"
        policy_line = "[Insert official Program Scope & Rules URL and verify target is In-Scope]"

    clean_notes = (notes or "").strip()
    notes_block = clean_notes if clean_notes else "[Summarize what you manually observed on your own test account in 2-3 clear sentences.]"

    lines = [
        f"# Bug Bounty / Responsible Disclosure Report Draft — `{meta['name']}`",
        "",
        "> **DRAFT ONLY (100% LOCAL):** Generated by ULTRON strictly for **your manual review and editing**. "
        "ULTRON never submits reports automatically and never runs active exploit tests. "
        "Complete every bracketed `[...]` section with your own verified observations before submitting.",
        "",
        "## Report Metadata",
        f"- **Created:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Target Asset / URL:** `{target_display}`",
        f"- **Vulnerability Class:** `{meta['name']}`",
        f"- **Weakness (CWE):** `{meta['cwe']}`",
        f"- **Suggested Severity:** `{meta['severity']}` *(recalculate with CVSS v3.1 / v4.0)*",
        f"- **Official Submission Channel:** `{channel_line}`",
        f"- **Program Policy / Scope URL:** `{policy_line}`",
        "",
        "## Pre-Submission Ethical & Scope Checklist (Mandatory)",
        "- [ ] Confirmed the target domain/asset is explicitly listed as **In-Scope** in the program policy.",
        "- [ ] Tested strictly with **my own test accounts/data** (zero access to other real users' private data and zero service disruption).",
        "- [ ] Verified this is a **real, reproducible security impact** (not a header-only / informational / out-of-scope finding).",
        "- [ ] **Redacted all secrets** (real session cookies, JWTs, API keys, passwords, and personal PII) from screenshots and HTTP traces.",
        "- [ ] Reviewed the report manually for clarity, accuracy, and respectful tone.",
        "",
        "## 1. Executive Summary",
        f"- **Observation:** {notes_block}",
        f"- **Weakness Pattern:** {meta['name']} (`{meta['cwe']}`).",
        "",
        "## 2. Affected Asset & Environment",
        f"- **Endpoint / URL:** `{target_display}`",
        "- **HTTP Method & Parameters:** `[e.g., GET /api/v1/resource/{id} — parameter: id]`",
        "- **Account / Role Required:** `[e.g., Standard authenticated user (Account A vs. own test Account B)]`",
        "- **Environment / Browser:** `[e.g., Google Chrome on Windows 11]`",
        "",
        "## 3. Steps to Reproduce (Human-Verified)",
        "1. `[Create or sign in to two test accounts that you own: Test Account A and Test Account B.]`",
        "2. `[Navigate to the affected feature/endpoint and record the normal expected behavior.]`",
        "3. `[Describe the exact minimal, safe request or user action that reproduces the authorization/logic flaw.]`",
        "4. `[State the observed result vs. the expected secure behavior.]`",
        "",
        "## 4. Security Impact",
        f"- **EN:** {meta['impact_en']}",
        f"- **ID:** {meta['impact_id']}",
        "- **Concrete Scope Impact:** `[Explain specifically what an attacker could do in this application without exaggerating.]`",
        "",
        "## 5. Supporting Evidence (Redact Secrets First!)",
        "- **Screenshots / Video:** `[Attach redacted screenshots or short screen recording showing only test accounts.]`",
        "- **Redacted Request / Response Snippet:**",
        "```http",
        "[Paste minimal sanitized HTTP request & response here — replace Authorization / Cookie values with <REDACTED>]",
        "```",
        "",
        "## 6. Recommended Remediation",
        f"- **EN:** {meta['fix_en']}",
        f"- **ID:** {meta['fix_id']}",
        "",
        "## 7. Disclosure Timeline",
        f"- **{datetime.now().strftime('%Y-%m-%d')}:** Local draft prepared for manual review.",
        "- **YYYY-MM-DD:** Submitted ethically via official program channel.",
        "",
    ]

    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved local bug bounty report draft to %s", md_path)

    is_id = language == "id"
    if is_id:
        hud = (
            "=== DRAFT LAPORAN BUG BOUNTY TERBUAT (100% LOKAL) ===\n"
            f"Target    : {target_display}\n"
            f"Kategori  : {meta['name']} ({meta['cwe']})\n"
            f"Kanal     : {channel_line}\n"
            f"File Draft: {md_path}\n"
            "Catatan   : Isi bagian [...] dengan temuan manual yang sudah diverifikasi pada akun uji Anda, "
            "cek checklist scope & redaksi rahasia sebelum dikirim manual."
        )
        spoken = (
            f"Draft laporan bug bounty untuk {meta['name']} sudah saya buat dan simpan di folder reports, Boss. "
            "Silakan lengkapi langkah reproduksi yang terverifikasi dan periksa checklist scope sebelum Anda kirim secara manual."
        )
    else:
        hud = (
            "=== BUG BOUNTY REPORT DRAFT CREATED (100% LOCAL) ===\n"
            f"Target     : {target_display}\n"
            f"Category   : {meta['name']} ({meta['cwe']})\n"
            f"Channel    : {channel_line}\n"
            f"Draft File : {md_path}\n"
            "Note       : Fill in the [...] sections with your own verified test-account steps, "
            "redact all secrets, and verify program scope before submitting manually."
        )
        spoken = (
            f"Bug bounty report draft for {meta['name']} is saved locally in your reports folder, Boss. "
            "Review the scope checklist and fill in your verified reproduction steps before submitting manually."
        )

    return md_path, hud, spoken

"""Security layer: password hashing, sessions, CSRF tokens, login throttling, rate
limiting, upload checks, an audit log, and the middleware that enforces them."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings
from app.privacy import is_local_client

SESSION_COOKIE = "rag_session"
CSRF_HEADER = "x-csrf-token"
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
PUBLIC_PATHS = {"/", "/favicon.ico", "/auth/status", "/auth/login"}
PUBLIC_PREFIXES = ("/static/",)
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}

# Sent with every response. The content policy lets the page load scripts, styles
# and images only from this app itself, and forbids embedding it in other pages.
SECURITY_HEADERS = {
    "content-security-policy": (
        "default-src 'self'; object-src 'none'; base-uri 'none'; "
        "frame-ancestors 'none'; form-action 'self'"
    ),
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "same-origin",
    "permissions-policy": "camera=(), microphone=(), geolocation=()",
    "cache-control": "no-store",
}

# ------------------------------------------------------------------ passwords

# scrypt with the parameters OWASP recommends (N=2^17, r=8, p=1): each guess costs
# an attacker about 128 MB of memory and a noticeable fraction of a second.
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**17, 8, 1
_SCRYPT_MAXMEM = 256 * 1024 * 1024
MIN_PASSWORD_LENGTH = 10


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=n, r=r, p=p, maxmem=_SCRYPT_MAXMEM, dklen=32
    )


def hash_password(password: str) -> dict:
    """Return a record that can be stored on disk. The password itself is never stored."""
    salt = secrets.token_bytes(16)
    key = _scrypt(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
    return {
        "algorithm": "scrypt",
        "n": SCRYPT_N,
        "r": SCRYPT_R,
        "p": SCRYPT_P,
        "salt": salt.hex(),
        "hash": key.hex(),
    }


def verify_password(password: str, record: dict) -> bool:
    try:
        salt = bytes.fromhex(record["salt"])
        expected = bytes.fromhex(record["hash"])
        key = _scrypt(password, salt, int(record["n"]), int(record["r"]), int(record["p"]))
    except (KeyError, TypeError, ValueError):
        return False
    return hmac.compare_digest(key, expected)  # constant-time comparison


class PasswordFile:
    """Stores the password record in storage/auth.json."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> dict | None:
        try:
            record = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return record if isinstance(record, dict) and "hash" in record else None

    def exists(self) -> bool:
        return self.load() is not None

    def save(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        try:
            os.chmod(self.path, 0o600)  # owner-only on macOS and Linux
        except OSError:
            pass


# ------------------------------------------------------------------- sessions


@dataclass
class Session:
    csrf_token: str
    created: float
    last_seen: float


def _fingerprint(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class SessionManager:
    """Sessions live in memory only. The server keeps a fingerprint of each token,
    never the token itself, and forgets every session when it stops."""

    def __init__(self, idle_seconds: float, max_seconds: float) -> None:
        self.idle_seconds = idle_seconds
        self.max_seconds = max_seconds
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self) -> tuple[str, Session]:
        token = secrets.token_urlsafe(32)
        now = time.monotonic()
        session = Session(csrf_token=secrets.token_urlsafe(32), created=now, last_seen=now)
        with self._lock:
            self._sessions[_fingerprint(token)] = session
        return token, session

    def get(self, token: str) -> Session | None:
        """Return the session for a token, or None if it is unknown or expired."""
        if not token:
            return None
        key = _fingerprint(token)
        now = time.monotonic()
        with self._lock:
            session = self._sessions.get(key)
            if session is None:
                return None
            idle = now - session.last_seen > self.idle_seconds
            too_old = now - session.created > self.max_seconds
            if idle or too_old:
                del self._sessions[key]
                return None
            session.last_seen = now
            return session

    def revoke(self, token: str) -> None:
        with self._lock:
            self._sessions.pop(_fingerprint(token), None)


class LoginThrottle:
    """Locks sign-in for a while after too many wrong passwords in a row."""

    def __init__(self, max_attempts: int, lockout_seconds: float) -> None:
        self.max_attempts = max_attempts
        self.lockout_seconds = lockout_seconds
        self._failures = 0
        self._locked_until = 0.0
        self._lock = threading.Lock()

    def locked_for(self) -> float:
        """Seconds until sign-in is allowed again (0 when it is allowed now)."""
        return max(0.0, self._locked_until - time.monotonic())

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.max_attempts:
                self._locked_until = time.monotonic() + self.lockout_seconds
                self._failures = 0

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0


class RateLimiter:
    """Allows at most `limit` requests per key in any `window_seconds`."""

    def __init__(self, limit: int, window_seconds: float = 60.0) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] > self.window_seconds:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


class AuditLog:
    """Appends one JSON line per security-relevant event to storage/audit.log.

    It records what happened and when, never the text of a question or a document.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def write(self, event: str, **fields) -> None:
        entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event}
        entry.update(fields)
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except OSError:
                pass  # logging must never break the app


# -------------------------------------------------------------- upload checks

_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {f"{p}{n}" for p in ("COM", "LPT") for n in range(1, 10)}
_JOINERS = chr(0x200C) + chr(0x200D)  # invisible joiners used inside words of Indic scripts


def _is_safe_character(character: str) -> bool:
    """Letters and digits of any language (with their accent marks), plus a few symbols."""
    return (
        character.isalnum()
        or character in "._- ()"
        or character in _JOINERS
        or unicodedata.category(character).startswith("M")
    )


def safe_filename(name: str) -> str:
    """Reduce an uploaded file name to a harmless one. Returns "" if nothing usable is left."""
    name = unicodedata.normalize("NFKC", name).replace("\\", "/").split("/")[-1]
    cleaned, previous_unsafe = [], False
    for character in name:
        safe = _is_safe_character(character)
        if safe:
            cleaned.append(character)
        elif not previous_unsafe:
            cleaned.append("_")  # a run of unsafe characters becomes one underscore
        previous_unsafe = not safe
    name = "".join(cleaned).strip(" .")
    if not name or name.split(".")[0].upper() in _RESERVED_NAMES:
        return ""
    return name[-120:]


def matches_type(suffix: str, head: bytes) -> bool:
    """Check that a file's first bytes agree with its extension."""
    if suffix == ".pdf":
        return b"%PDF-" in head[:1024]
    if suffix == ".docx":
        return head.startswith(b"PK\x03\x04")
    if suffix == ".png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if suffix in {".jpg", ".jpeg"}:
        return head.startswith(b"\xff\xd8\xff")
    if suffix == ".webp":
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if suffix == ".bmp":
        return head.startswith(b"BM")
    if suffix in {".tif", ".tiff"}:
        return head[:4] in (b"II*\x00", b"MM\x00*")
    if suffix in {".txt", ".md"}:
        return b"\x00" not in head
    return False


# ----------------------------------------------------------------- middleware


class SecurityGuard:
    """The security state shared by the middleware and the routes."""

    def __init__(self, settings: Settings) -> None:
        self.passwords = PasswordFile(settings.storage_dir / "auth.json")
        self.sessions = SessionManager(
            idle_seconds=settings.session_idle_minutes * 60,
            max_seconds=settings.session_max_hours * 3600,
        )
        self.throttle = LoginThrottle(settings.login_max_attempts, settings.login_lockout_minutes * 60)
        self.limiter = RateLimiter(settings.rate_limit_per_minute)
        self.audit = AuditLog(settings.storage_dir / "audit.log")
        self.max_request_bytes = (settings.max_upload_mb + 1) * 1024 * 1024


def _cookie(header: str, name: str) -> str:
    for part in header.split(";"):
        key, _, value = part.strip().partition("=")
        if key == name:
            return value
    return ""


class SecurityMiddleware:
    """Checks every request before the app sees it. Anything not explicitly public
    needs a valid session, so a new route is protected by default.

    In order: the request must come from this computer; its Host header must name
    this computer (stops DNS rebinding); a request that changes something must come
    from the app's own page (stops cross-site requests) and carry the session's CSRF
    token; and questions are rate limited. Security headers go on every response.
    """

    def __init__(self, app, guard: SecurityGuard) -> None:
        self.app = app
        self.guard = guard

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "websocket":  # the app has no websockets; refuse them all
            await receive()
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        guard = self.guard
        headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope["headers"]}
        method = scope["method"].upper()
        path = scope["path"]
        client = scope.get("client")

        if not is_local_client(client[0] if client else None):
            guard.audit.write("blocked", reason="remote client", path=path)
            await self._reject(send, 403, "This app only accepts requests from the computer it runs on.")
            return

        host = headers.get("host", "")
        if host.split(":")[0].lower() not in ALLOWED_HOSTS:
            guard.audit.write("blocked", reason="host header", path=path)
            await self._reject(send, 400, "Invalid Host header.")
            return

        if method not in SAFE_METHODS:
            origin = headers.get("origin")
            fetch_site = headers.get("sec-fetch-site")
            cross_site = (origin is not None and origin != f"http://{host}") or (
                origin is None and fetch_site not in (None, "same-origin", "none")
            )
            if cross_site:
                guard.audit.write("blocked", reason="cross-site request", path=path)
                await self._reject(send, 403, "Cross-site request blocked.")
                return

        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > guard.max_request_bytes:
            await self._reject(send, 413, "The request is too large.")
            return

        public = path in PUBLIC_PATHS or path.startswith(PUBLIC_PREFIXES)
        if not public:
            token = _cookie(headers.get("cookie", ""), SESSION_COOKIE)
            session = guard.sessions.get(token)
            if session is None:
                await self._reject(send, 401, "Sign in required.")
                return
            if method not in SAFE_METHODS and not hmac.compare_digest(
                headers.get(CSRF_HEADER, ""), session.csrf_token
            ):
                guard.audit.write("blocked", reason="csrf token", path=path)
                await self._reject(send, 403, "Missing or wrong CSRF token.")
                return
            if path.startswith("/query") and not guard.limiter.allow(_fingerprint(token)):
                guard.audit.write("blocked", reason="rate limit", path=path)
                await self._reject(send, 429, "Too many questions. Wait a moment and try again.")
                return

        async def send_with_headers(message) -> None:
            if message["type"] == "http.response.start":
                present = {key.lower() for key, _ in message.get("headers", [])}
                extra = [
                    (key.encode("latin-1"), value.encode("latin-1"))
                    for key, value in SECURITY_HEADERS.items()
                    if key.encode("latin-1") not in present
                ]
                message = {**message, "headers": list(message.get("headers", [])) + extra}
            await send(message)

        await self.app(scope, receive, send_with_headers)

    @staticmethod
    async def _reject(send, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        headers += [(key.encode("latin-1"), value.encode("latin-1")) for key, value in SECURITY_HEADERS.items()]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

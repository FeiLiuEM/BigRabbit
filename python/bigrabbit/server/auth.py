"""API key authentication for the BigRabbit HTTP API — the decision logic only.

This module is the server's single auth seam, kept dependency-free on purpose:
stdlib only (no torch, no fastapi, no bigrabbit package imports), so the mirror
test can exercise every decision under a bare ``python3``, and the routing
layer (``api_server.py``) just wires the decisions into middleware.

The contract, in one place:

- The server accepts keys configured with ``--api-key`` (repeatable; a value
  may hold several comma-separated keys) or the ``BIGRABBIT_API_KEY``
  environment variable; the flag wins when both are given (see ``args.py``).
- No key configured means auth is DISABLED: every request passes unchanged.
  The philosophy is "warn, never refuse" — binding a non-loopback address
  without a key logs one startup warning instead of refusing to start.
- Clients present the key as ``Authorization: Bearer <key>``; the
  ``x-api-key`` header is the compatibility fallback. When both are present,
  ``Authorization`` wins.
- ``PUBLIC_PATHS`` stay open even when keys are configured: the lifecycle
  probe and the read-only metrics endpoints. They carry no prompt text and
  can generate nothing, so every client (and every loader) can poll them
  before it knows a key. Everything else — the whole ``/v1/*`` surface
  (chat, completions, messages, responses, models, cache control, safety,
  admin) and ``/generate`` — answers 401 without a valid key.
- Key comparison is constant-time, and every configured key is compared
  whatever the outcome, so neither validity nor which key matched is
  recoverable from response timing.
"""

from __future__ import annotations

import hmac
import ipaddress
import os
from typing import Iterable, Mapping, NamedTuple

# The environment variable the server reads its key from AND every co-located
# client (``br launch``, ``br ctl``, ``br shell``, the daemon) sends its key
# from: one name, one meaning — "the API key of this BigRabbit server
# instance". Two ends of the same credential, never two different secrets.
API_KEY_ENV = "BIGRABBIT_API_KEY"

# Open even when keys are configured: ``/health`` is the lifecycle probe every
# client waits on; ``/v1/stats``, ``/v1/telemetry`` and ``/v1/requests`` are
# read-only observability — counters and timings, no prompt text, no
# generation. Everything else under protection.
PUBLIC_PATHS = frozenset({"/health", "/v1/stats", "/v1/telemetry", "/v1/requests"})

# Loopback bind names that never trigger the open-bind warning. Anything that
# is not a literal loopback address (0.0.0.0, "::", a LAN IP, a hostname) is
# treated as exposed: better one warning too many than none.
_LOOPBACK_HOSTNAMES = frozenset({"localhost"})


def normalize_keys(values: object) -> tuple[str, ...]:
    """Configuration input -> the keys to accept.

    Accepts ``None``, one string or any iterable of strings; each value may
    hold several comma-separated keys (llama.cpp's ``--api-key`` form).
    Whitespace around a key is dropped, empty entries removed, duplicates
    collapsed (first occurrence wins). Order is preserved so the first key is
    the one a client that must pick one (the launcher) hands out."""
    if values is None:
        return ()
    if isinstance(values, str):
        values = (values,)
    keys: list[str] = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part and part not in keys:
                keys.append(part)
    return tuple(keys)


def keys_from_env(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The keys an environment mapping carries under :data:`API_KEY_ENV`
    (default: ``os.environ``). Comma-separated like the flag."""
    source = os.environ if env is None else env
    return normalize_keys([source.get(API_KEY_ENV, "")])


class AuthDecision(NamedTuple):
    """One request's auth outcome. ``code`` is machine-readable
    (``disabled``/``authorized``/``missing_key``/``invalid_key``); ``message``
    is human-readable and safe to return to the client (it never mentions
    which keys exist)."""

    ok: bool
    code: str
    message: str


_MISSING_MESSAGE = (
    "Missing API key. Send 'Authorization: Bearer <key>' or the 'x-api-key' header."
)
_INVALID_MESSAGE = "Invalid API key."


def is_public_path(path: str) -> bool:
    """True for the endpoints that stay open even when keys are configured.
    Exact match on the canonical path: a near miss (``/health/``) is not a
    route the server answers anyway, so it stays under protection rather than
    getting a public alias."""
    return path in PUBLIC_PATHS


def extract_api_key(headers: Mapping[str, str]) -> str | None:
    """The key a request presents, or ``None``.

    ``Authorization: Bearer <key>`` wins; ``x-api-key`` is the fallback.
    Header names and the Bearer scheme are matched case-insensitively (HTTP
    header names are case-insensitive; some clients spell the scheme
    differently). A bare ``Bearer`` or an empty value counts as absent."""
    lowered = {str(name).lower(): value for name, value in headers.items()}
    parts = lowered.get("authorization", "").split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return lowered.get("x-api-key", "").strip() or None


def check_auth(headers: Mapping[str, str], configured_keys: Iterable[str]) -> AuthDecision:
    """Decide one request against the configured keys.

    ``headers`` is a mapping of header name to value exactly as the middleware
    decoded it (ASGI delivers raw bytes; the wiring decodes latin-1, so a
    non-ASCII key sent as UTF-8 bytes survives the round trip — see the dual
    encoding below). With no keys configured the decision is always
    ``ok``/``disabled``: auth off means auth invisible, byte for byte."""
    keys = normalize_keys(configured_keys)
    if not keys:
        return AuthDecision(True, "disabled", "")
    presented = extract_api_key(headers)
    if presented is None:
        return AuthDecision(False, "missing_key", _MISSING_MESSAGE)
    # The header as bytes the client actually sent. A key stored as text can
    # have been sent either way (UTF-8 from most clients, latin-1 from a few),
    # so both encodings are tried; every key is compared whatever the outcome,
    # and each comparison is constant-time, so timing leaks nothing.
    raw = presented.encode("latin-1", "replace")
    matched = False
    for key in keys:
        matched |= hmac.compare_digest(raw, key.encode("utf-8"))
        try:
            matched |= hmac.compare_digest(raw, key.encode("latin-1"))
        except UnicodeEncodeError:
            pass
    if matched:
        return AuthDecision(True, "authorized", "")
    return AuthDecision(False, "invalid_key", _INVALID_MESSAGE)


def auth_error_body(decision: AuthDecision) -> dict:
    """The 401 JSON body: the same envelope the route layer emits for every
    other error (``openai_api._error_body``), so one client-side parser reads
    all of them. Anthropic-protocol clients surface the message the same way."""
    return {
        "error": {
            "message": decision.message,
            "type": "authentication_error",
            "code": decision.code,
            "param": None,
        }
    }


def is_loopback_host(host: str) -> bool:
    """True for bind addresses that keep the server on this machine: the
    literal loopback addresses (127.0.0.0/8, ::1) and ``localhost``. A bind
    address that is empty or unresolvable here counts as loopback too — the
    warning exists for addresses that demonstrably leave the machine."""
    name = (host or "").strip().strip("[]").lower()
    if not name or name in _LOOPBACK_HOSTNAMES:
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def should_warn_open_bind(host: str, configured_keys: Iterable[str]) -> bool:
    """Warn (never refuse) when the server would be exposed with no key."""
    return not normalize_keys(configured_keys) and not is_loopback_host(host)


def open_bind_warning(host: str, port: int) -> str:
    """The one plain startup warning for a keyless server on the network."""
    return (
        f"no API key configured: anyone who can reach {host}:{port} can use the model. "
        f"Pass --api-key (or set {API_KEY_ENV}) to require one."
    )
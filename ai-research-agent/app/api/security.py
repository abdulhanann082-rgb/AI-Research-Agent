"""API-key authentication. No keys configured = open mode (local development only)."""
import hashlib
import hmac

from fastapi import Header, HTTPException

from app.config import settings


def _parse_keys() -> dict[str, str]:
    """API_KEYS='alice:key1,bob:key2' -> {key: user}. A bare key gets a hashed user id."""
    keys: dict[str, str] = {}
    for entry in settings.api_keys_raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        user, sep, key = entry.partition(":")
        if not sep:
            key, user = entry, "user-" + hashlib.sha256(entry.encode()).hexdigest()[:6]
        key, user = key.strip(), user.strip()
        if key and user:
            keys[key] = user
    return keys


def auth_enabled() -> bool:
    return bool(_parse_keys())


def resolve_user(api_key: str | None) -> str | None:
    """Return the user id for a key, 'anonymous' in open mode, or None if rejected."""
    keys = _parse_keys()
    if not keys:
        return "anonymous"
    if not api_key:
        return None
    found = None
    for key, user in keys.items():  # compare against every key: constant-ish time
        if hmac.compare_digest(key.encode(), api_key.encode()):
            found = user
    return found


def current_user(x_api_key: str | None = Header(default=None)) -> str:
    user = resolve_user(x_api_key)
    if user is None:
        raise HTTPException(401, "Missing or invalid API key", headers={"WWW-Authenticate": "ApiKey"})
    return user

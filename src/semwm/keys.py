"""Secret keys: generate, fingerprint, and read/write key files.

A key file is plain text. Lines starting with '#' are comments; the key is the first other
non-empty line. Files written by the app look like:

    # SemStamp watermark key. Keep this file private: anyone with it can create or check your watermark.
    # Fingerprint: d7beb3faada7
    3qL0...43 characters...

The same file works with `python -m semwm.rewrite ... --key-file semwm-key-d7beb3faada7.txt`.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

MIN_KEY_LENGTH = 12
MAX_KEY_LENGTH = 512


def generate_key() -> str:
    """256 random bits as URL-safe text (43 characters)."""
    return secrets.token_urlsafe(32)


def key_id(key: str) -> str:
    """Short public fingerprint of a key (SHA-256 prefix); safe to show and store."""
    return hashlib.sha256(("semwm-key-id|" + key).encode()).hexdigest()[:12]


def validate_key(key: str | None) -> str:
    key = (key or "").strip()
    if len(key) < MIN_KEY_LENGTH:
        raise ValueError(f"A key needs at least {MIN_KEY_LENGTH} characters (this one has {len(key)}).")
    if len(key) > MAX_KEY_LENGTH:
        raise ValueError(f"A key can have at most {MAX_KEY_LENGTH} characters.")
    if any(c.isspace() for c in key):
        raise ValueError("A key cannot contain spaces or line breaks.")
    return key


def key_file_text(key: str) -> str:
    key = validate_key(key)
    return ("# SemStamp watermark key. Keep this file private: anyone with it can create or check your watermark.\n"
            f"# Fingerprint: {key_id(key)}\n{key}\n")


def key_file_name(key: str) -> str:
    return f"semwm-key-{key_id(key)}.txt"


def parse_key_text(text: str) -> str:
    """Key from the contents of a key file, or from a pasted key."""
    for line in (text or "").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return validate_key(line)
    raise ValueError("No key found in this file.")


def derive_subkeys(key: str) -> tuple[str, str]:
    """(sentence_key, token_key): two independent keys derived from one user key.

    Each is HMAC-SHA256(key, "semwm-sub|<purpose>") as 64 hex characters, so knowing one
    reveals nothing about the other or about the user's key. The key file format and
    `key_id` are unchanged, so existing key files keep working.

    Which key the sentence mark uses depends on the mode: SemStamp-only runs keep using the
    raw user key, so documents written before the token mark existed still verify. Only the
    token mark and the sentence mark of a "both" document use the derived keys.
    """
    key = validate_key(key)
    return tuple(hmac.new(key.encode(), f"semwm-sub|{purpose}".encode(), hashlib.sha256).hexdigest()
                 for purpose in ("sentence", "token"))  # type: ignore[return-value]


MODES = ("sentence", "token", "both")


def mode_keys(key: str, mode: str) -> tuple[str, str | None]:
    """(sentence_key, token_key) for a mode. token_key is None when the mode has no token mark."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "sentence":
        return key, None
    sentence_key, token_key = derive_subkeys(key)
    return sentence_key, token_key

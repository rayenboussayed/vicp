"""`.env` key management (OpenMontage #99).

Small, dependency-free helpers for reading and writing ``.env`` files: parsing
text into a mapping, serialising a mapping back, looking up and updating keys
without mutating the caller's data, checking that required keys are present
and non-empty, and masking secret values for display.
"""

from __future__ import annotations

__all__ = [
    "dump_env",
    "get_key",
    "mask_value",
    "parse_env",
    "set_key",
    "validate_required",
]


def parse_env(text: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines from ``text`` into a dictionary.

    Blank lines and lines whose first non-whitespace character is ``#`` are
    ignored. Surrounding whitespace is stripped from both keys and values, and
    a single matching pair of surrounding quotes is removed from the value.
    Lines without an ``=`` separator are skipped. Duplicate keys keep the last
    value, matching typical ``.env`` loaders.

    Args:
        text: The full contents of a ``.env`` file.

    Returns:
        A new dictionary mapping environment variable names to their values.
    """
    result: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        result[key] = value
    return result


def dump_env(env: dict[str, str]) -> str:
    """Serialise ``env`` back into ``.env`` text.

    Each entry becomes one ``KEY=VALUE`` line terminated by a newline, in the
    insertion order of ``env``.

    Args:
        env: Mapping of environment variable names to values.

    Returns:
        The serialised ``.env`` contents.
    """
    return "".join(f"{key}={value}\n" for key, value in env.items())


def get_key(env: dict[str, str], key: str, default: str | None = None) -> str | None:
    """Return the value of ``key`` from ``env``, or ``default`` when absent."""
    return env.get(key, default)


def set_key(env: dict[str, str], key: str, value: str) -> dict[str, str]:
    """Return a copy of ``env`` with ``key`` set to ``value``."""
    updated: dict[str, str] = dict(env)
    updated[key] = value
    return updated


def validate_required(env: dict[str, str], required: list[str]) -> list[str]:
    """Return the required keys that are missing or empty in ``env``."""
    missing: list[str] = []
    for key in required:
        value = env.get(key)
        if value is None or not value.strip():
            missing.append(key)
    return missing


def mask_value(value: str) -> str:
    """Mask a secret value, revealing only its first and last four chars."""
    if len(value) <= 8:
        return "*" * len(value)
    return value[:4] + "*" * (len(value) - 8) + value[-4:]

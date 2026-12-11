"""Tiny dependency-free ``.env`` reader.

The REAL process environment always wins over values from the file, and nothing is written
to ``os.environ`` (loading configuration has no global side effects).

File lookup order (first that exists):
  1. the ``env_file`` argument,
  2. the ``WEBHOOK_ENV_FILE`` environment variable,
  3. ``./.env`` in the current working directory,
  4. ``.env`` next to this package.
An explicitly requested file (1 or 2) that is missing is an error; 3 and 4 are optional.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from .exceptions import ConfigurationError

PACKAGE_DIR = Path(__file__).resolve().parent
ENV_FILE_VARIABLE = "WEBHOOK_ENV_FILE"


def parse_env_text(text: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines. Supports comments, ``export``, quotes and `` # `` comments."""
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):  # blank lines and full-line comments
            continue
        if line.startswith("export "):  # allow shell-style "export KEY=value"
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")  # split on the FIRST '=' only
        key = key.strip()
        # Skip malformed lines instead of crashing: no '=', empty key, or odd characters.
        if not sep or not key or not key.replace("_", "").isalnum():
            continue
        values[key] = _parse_value(value.strip())
    return values


def _parse_value(value: str) -> str:
    """Handle quotes and trailing comments in a single value."""
    if value[:1] in ("'", '"'):
        quote = value[0]
        end = value.find(quote, 1)
        if end != -1:
            return value[1:end]  # quoted values keep '#' and '=' literally
    # Unquoted: '#' starts a comment only when preceded by whitespace, so URLs with
    # fragments (https://x/y#frag) stay intact.
    for index, char in enumerate(value):
        if char == "#" and index > 0 and value[index - 1].isspace():
            return value[:index].rstrip()
    return value


def parse_env_file(path: Path) -> dict[str, str]:
    """Read and parse one file; raise ``ConfigurationError`` if it cannot be read."""
    try:
        return parse_env_text(path.read_text(encoding="utf-8"))
    except OSError:
        raise ConfigurationError(f"cannot read env file: {path}") from None


def find_env_file(
    explicit: str | os.PathLike[str] | None = None, *, environ: Mapping[str, str] | None = None
) -> Path | None:
    """Locate the env file per the lookup order in the module docstring."""
    env = os.environ if environ is None else environ
    requested = explicit or env.get(ENV_FILE_VARIABLE) or None
    if requested:
        path = Path(requested)
        if not path.is_file():  # the operator asked for this file by name: fail loudly
            raise ConfigurationError(f"env file not found: {path}")
        return path
    for candidate in (Path.cwd() / ".env", PACKAGE_DIR / ".env"):
        if candidate.is_file():
            return candidate
    return None  # no file is fine: configuration may come purely from the environment


def load_environment(
    env_file: str | os.PathLike[str] | None = None, *, environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Return ``.env`` values merged UNDER the real environment (real environment wins)."""
    env = dict(os.environ if environ is None else environ)
    path = find_env_file(env_file, environ=env)
    return {**parse_env_file(path), **env} if path else env

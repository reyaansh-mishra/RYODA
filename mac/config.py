"""Backwards-compatible shim. Real configuration lives in `ryoda.settings`.
This file is intentionally NOT a misleading placeholder: it re-exports the
actual single source of truth. No secrets are defined here."""
from ryoda.settings import *  # noqa: F401,F403

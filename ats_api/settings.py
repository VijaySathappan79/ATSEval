"""Environment-based production settings (no hardcoded secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List


def _csv_env(name: str, default: str = "") -> List[str]:
    raw = os.getenv(name, default).strip()
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class APISettings:
    log_level: str
    request_timeout_seconds: float
    cors_origins: List[str]
    trusted_hosts: List[str]


def get_settings() -> APISettings:
    return APISettings(
        log_level=os.getenv("ATS_LOG_LEVEL", "INFO").upper(),
        request_timeout_seconds=float(os.getenv("ATS_REQUEST_TIMEOUT_SECONDS", "15.0")),
        cors_origins=_csv_env("ATS_CORS_ORIGINS", "*"),
        trusted_hosts=_csv_env("ATS_TRUSTED_HOSTS", ""),
    )

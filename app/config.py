"""Central configuration for the Student A service.

Everything that can differ between environments (peer URLs, timeouts, CORS, logging) is read
from environment variables here, so the rest of the code base never touches ``os.environ``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "student_a_xgboost_api.joblib"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"

SERVICE_NAME = "Asset Performance Index API"
SERVICE_VERSION = "1.0.0"
GITHUB_URL = "https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api"
SUPPORTED_HORIZONS: tuple[int, ...] = (7,)

# Feature -> (environment variable holding the peer base URL, default Render deployment, provenance label)
PEER_FEATURES: dict[str, tuple[str, str, str]] = {
    "TrendStrength": (
        "STUDENT_B_API_URL",
        "https://at3-group06-studentb-mri-api.onrender.com",
        "peer_student_b_api",
    ),
    "Volatility20": (
        "STUDENT_C_API_URL",
        "https://three6120-26sp-at3-group06-studentc.onrender.com",
        "peer_student_c_api",
    ),
    "RelativeVolume": (
        "STUDENT_D_API_URL",
        "https://three6120-26sp-at3-group06-studentd.onrender.com",
        "peer_student_d_api",
    ),
}

# Plausible value ranges used to reject nonsense returned by a peer (it then falls back to local calculation).
PEER_VALUE_BOUNDS: dict[str, tuple[float, float]] = {
    "TrendStrength": (-1.0, 10.0),
    "Volatility20": (0.0, 5.0),
    "RelativeVolume": (0.0, 1000.0),
}


@dataclass(frozen=True)
class Settings:
    """Runtime settings resolved from the environment."""

    peer_urls: dict[str, str]
    peer_timeout: float
    cors_origins: list[str]
    log_level: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Read settings once per process (call ``get_settings.cache_clear()`` in tests)."""
    peer_urls = {
        feature: (os.getenv(env_var) or default).rstrip("/")
        for feature, (env_var, default, _label) in PEER_FEATURES.items()
    }
    origins = [o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",") if o.strip()]
    return Settings(
        peer_urls=peer_urls,
        peer_timeout=float(os.getenv("PEER_API_TIMEOUT", "4.0")),
        cors_origins=origins or ["*"],
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )


def configure_logging() -> None:
    """Configure root logging once, at application start-up (never at import time of library modules)."""
    logging.basicConfig(
        level=get_settings().log_level,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )

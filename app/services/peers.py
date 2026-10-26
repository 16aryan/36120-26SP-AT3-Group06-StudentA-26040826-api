"""Client for the peer feature services (Students B, C and D).

The client calls every configured peer concurrently with a short timeout. A peer that is slow,
unreachable, returns an error status or returns an implausible value is simply reported as
unavailable, and the caller falls back to computing that feature locally.
"""

from __future__ import annotations

import concurrent.futures
import logging
import math
from dataclasses import dataclass

import requests

from app.config import PEER_FEATURES, PEER_VALUE_BOUNDS, get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PeerResult:
    """Outcome of one peer lookup: ``value`` is None when the peer could not supply the feature."""

    feature: str
    value: float | None
    source: str


def is_plausible(feature: str, value: float) -> bool:
    """Return True when ``value`` is finite and within the plausible range for ``feature``."""
    if not math.isfinite(value):
        return False
    low, high = PEER_VALUE_BOUNDS.get(feature, (-math.inf, math.inf))
    return low <= value <= high


def fetch_peer_feature(base_url: str, token: str, feature: str, timeout: float) -> float | None:
    """Ask one peer's ``POST /features`` endpoint for ``feature``; return None on any failure."""
    if not base_url:
        return None
    url = f"{base_url}/features"
    try:
        response = requests.post(url, json={"token": token}, timeout=timeout)
        if response.status_code != 200:
            logger.warning("Peer %s answered HTTP %s", url, response.status_code)
            return None
        raw = response.json().get("features", {}).get(feature)
        if raw is None:
            return None
        value = float(raw)
    except (requests.RequestException, ValueError, TypeError, AttributeError) as exc:
        logger.warning("Peer call to %s failed (%s); using local calculation", url, exc)
        return None
    if not is_plausible(feature, value):
        logger.warning("Peer %s returned implausible %s=%r; using local calculation", url, feature, value)
        return None
    return value


def fetch_all_peer_features(token: str) -> dict[str, PeerResult]:
    """Fetch every peer feature concurrently; the worst-case wait is one timeout, not the sum of three."""
    settings = get_settings()
    active = {f: settings.peer_urls.get(f, "") for f in PEER_FEATURES if settings.peer_urls.get(f)}
    results: dict[str, PeerResult] = {f: PeerResult(f, None, "fallback_local_calculation") for f in PEER_FEATURES}
    if not active:
        return results
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(active)) as pool:
        futures = {
            pool.submit(fetch_peer_feature, url, token, feature, settings.peer_timeout): feature
            for feature, url in active.items()
        }
        for future in concurrent.futures.as_completed(futures):
            feature = futures[future]
            try:
                value = future.result()
            except Exception:
                logger.exception("Unexpected error while fetching %s from a peer", feature)
                value = None
            if value is not None:
                results[feature] = PeerResult(feature, value, PEER_FEATURES[feature][2])
    return results

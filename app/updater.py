"""Lightweight Async GitHub Releases Update Checker for Kinect Mocap Studio."""

from __future__ import annotations

import json
from typing import Optional, Tuple
import urllib.request

APP_VERSION = "3.0.0"
GITHUB_REPO = "kreativastudio-ba/KinectMocapStudio"
RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
RELEASES_WEB_URL = f"https://github.com/{GITHUB_REPO}/releases/latest"


def _parse_ver(tag: str) -> Tuple[int, ...]:
    clean = tag.strip().lstrip("vV").split("-")[0]
    parts = []
    for p in clean.split("."):
        try:
            parts.append(int(p))
        except ValueError:
            parts.append(0)
    return tuple(parts or [0])


def check_for_updates(timeout_sec: float = 5.0) -> Tuple[bool, str, str]:
    """Query GitHub Releases API. Returns (update_available, latest_version, html_url_or_error)."""
    try:
        req = urllib.request.Request(
            RELEASES_API_URL,
            headers={"User-Agent": f"KinectMocapStudio/{APP_VERSION}", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        tag = str(data.get("tag_name", "")).strip()
        url = str(data.get("html_url", RELEASES_WEB_URL)).strip() or RELEASES_WEB_URL
        if not tag:
            return False, APP_VERSION, RELEASES_WEB_URL
        latest_clean = tag.lstrip("vV")
        avail = _parse_ver(latest_clean) > _parse_ver(APP_VERSION)
        return avail, latest_clean, url
    except Exception as exc:
        return False, APP_VERSION, f"Could not check updates: {exc}"

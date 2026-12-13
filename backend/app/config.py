"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    """Runtime settings for ReflexOps backend."""

    policy_path: Path = Path(
        os.environ.get("REFLEXOPS_POLICY_PATH", str(REPO_ROOT / "policies" / "loto.yaml"))
    )
    db_path: Path = Path(
        os.environ.get("REFLEXOPS_DB_PATH", str(BACKEND_ROOT / "data" / "reflexops.db"))
    )
    evidence_dir: Path = Path(
        os.environ.get("REFLEXOPS_EVIDENCE_DIR", str(BACKEND_ROOT / "data" / "evidence_blobs"))
    )
    key_dir: Path = Path(
        os.environ.get("REFLEXOPS_KEY_DIR", str(BACKEND_ROOT / "data" / "keys"))
    )
    benchmark_dir: Path = Path(
        os.environ.get("REFLEXOPS_BENCHMARK_DIR", str(REPO_ROOT / "eval" / "results"))
    )
    gemini_api_key: str | None = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    google_cloud_project: str | None = os.environ.get("GOOGLE_CLOUD_PROJECT")
    use_vertex_for_neon: bool = os.environ.get("USE_VERTEX_FOR_NEON", "false").lower() == "true"
    ble_hmac_secret: str = os.environ.get("REFLEXOPS_BLE_HMAC_SECRET", "reflexops-dev-ble-secret-v1")

    live_model: str = os.environ.get("REFLEXOPS_LIVE_MODEL", "gemini-4-live")
    decision_model: str = os.environ.get("REFLEXOPS_DECISION_MODEL", "gemini-decision-1")
    neon_model: str = os.environ.get("REFLEXOPS_NEON_MODEL", "gemini-4-neon")
    vlm_baseline_model: str = os.environ.get("REFLEXOPS_VLM_MODEL", "gemini-3.5-flash")

    decision_timeout_s: float = float(os.environ.get("REFLEXOPS_DECISION_TIMEOUT_S", "2.5"))
    live_idle_close_s: float = float(os.environ.get("REFLEXOPS_LIVE_IDLE_CLOSE_S", "90.0"))
    frame_max_age_s: float = float(os.environ.get("REFLEXOPS_FRAME_MAX_AGE_S", "3.0"))
    watchdog_debounce_ms: int = int(os.environ.get("REFLEXOPS_WATCHDOG_DEBOUNCE_MS", "350"))


def get_settings() -> Settings:
    """Return a fresh Settings snapshot from the current environment."""
    return Settings()

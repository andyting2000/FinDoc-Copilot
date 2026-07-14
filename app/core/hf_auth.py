from __future__ import annotations

import logging
import os


_diagnostic_logged = False


def get_hf_token() -> str | None:
    from app.core.config import settings

    return settings.hf_token


def hf_hub_token_kwargs() -> dict[str, str]:
    token = get_hf_token()
    return {"token": token} if token else {}


def ensure_hf_token_env() -> None:
    resolved = get_hf_token()
    if resolved and not os.getenv("HF_TOKEN"):
        os.environ["HF_TOKEN"] = resolved


def log_hf_auth_status_once(logger: logging.Logger | None = None) -> None:
    global _diagnostic_logged
    if _diagnostic_logged:
        return
    _diagnostic_logged = True

    target_logger = logger or logging.getLogger(__name__)
    if get_hf_token():
        target_logger.debug("HF token is configured for Hub downloads.")
    else:
        target_logger.warning(
            "HF_TOKEN is not set; Hugging Face Hub downloads may be unauthenticated, "
            "rate-limited, or slower."
        )

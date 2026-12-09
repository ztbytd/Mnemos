"""OpenAI-compatible gateway client defaults.

Keep provider compatibility details in one place so chat, extraction and
embedding requests use the same, honest application identity.
"""

from typing import Dict

from mnemos.config.settings import settings


def get_openai_default_headers() -> Dict[str, str]:
    """Return minimal headers shared by all OpenAI-compatible clients."""
    return {
        "User-Agent": f"{settings.app_name}/{settings.app_version}",
        "X-Title": settings.app_name,
    }

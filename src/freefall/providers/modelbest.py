"""ModelBest Open Platform Chat Completions (OpenAI format), streamed.

Allows using `modelbest:<model>` (e.g. `modelbest:MiniCPM-V-4.7-35B-A3B` or
`modelbest:MiniCPM-V-4.7-1B`) as Freefall's planner, structured decider, or visual
grounder with the same `MODELBEST_API_KEY` used by Live mode.
"""

from __future__ import annotations

from ..commands import NORM1000
from .base import ProviderError
from .openai_compatible import OpenAICompatibleProvider

DEFAULT_BASE_URL = "https://api.modelbest.cn/v1"


class ModelBestProvider(OpenAICompatibleProvider):
    vendor = "modelbest"

    def __init__(self, model: str, api_key: str | None, base_url: str):
        super().__init__(model, api_key, base_url or DEFAULT_BASE_URL, vendor="modelbest")
        self.coordinate_space = NORM1000

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError("no ModelBest API key (set MODELBEST_API_KEY)")
        return super().headers()


def create(model: str, config) -> ModelBestProvider:
    return ModelBestProvider(
        model,
        config.api_key("modelbest"),
        config.base_url("modelbest") or DEFAULT_BASE_URL,
    )

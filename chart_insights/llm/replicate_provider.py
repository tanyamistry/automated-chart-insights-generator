import base64
import os

from .base import LLMProvider
from ..models import ChartMetadata
from ..prompts import SYSTEM_PROMPT


class ReplicateProvider(LLMProvider):
    """
    Uses meta/llava-13b on Replicate (vision-capable open-source model).
    Requires REPLICATE_API_TOKEN in environment.
    """

    MODEL = "yorickvp/llava-13b:b5f6212d032508382d61ff00469ddda3e32fd8a0755a17f0e78b4b7e"

    def __init__(self, model: str | None = None):
        import replicate  # lazy import — only needed if this provider is used
        self._replicate = replicate
        self._model = model or self.MODEL
        # replicate SDK picks up REPLICATE_API_TOKEN from the environment automatically

    def analyze(self, image_path: str, prompt: str, metadata: ChartMetadata) -> str:
        with open(image_path, "rb") as f:
            image_b64 = base64.standard_b64encode(f.read()).decode()

        full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"

        output = self._replicate.run(
            self._model,
            input={
                "image": f"data:image/png;base64,{image_b64}",
                "prompt": full_prompt,
                "max_tokens": 1024,
            },
        )
        # replicate returns a generator of string chunks
        return "".join(output) if hasattr(output, "__iter__") else str(output)

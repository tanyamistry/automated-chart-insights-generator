"""
Groq provider — free API key from https://console.groq.com
Uses llama-3.2-11b-vision-preview by default (strong vision model, free tier).

Set GROQ_API_KEY in your .env file.
"""

import base64
import mimetypes
import os

from groq import Groq

from .base import LLMProvider
from ..models import ChartMetadata
from ..prompts import SYSTEM_PROMPT


class GroqProvider(LLMProvider):
    DEFAULT_MODEL = "llama-3.2-11b-vision-preview"

    def __init__(self, model: str | None = None):
        self._client = Groq(api_key=os.environ["GROQ_API_KEY"])
        self._model = model or self.DEFAULT_MODEL

    def analyze(self, image_path: str, prompt: str, metadata: ChartMetadata) -> str:
        with open(image_path, "rb") as f:
            image_data = base64.standard_b64encode(f.read()).decode()

        mime_type, _ = mimetypes.guess_type(image_path)
        if mime_type not in ("image/jpeg", "image/png", "image/gif", "image/webp"):
            mime_type = "image/jpeg"

        response = self._client.chat.completions.create(
            model=self._model,
            max_tokens=1024,
            temperature=0.1,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{image_data}"
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
        )
        return response.choices[0].message.content

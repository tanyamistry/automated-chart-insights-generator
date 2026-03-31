"""
Ollama provider — runs locally, completely free, no API key required.

Install Ollama: https://ollama.com
Pull a vision model first:
    ollama pull llava          (7B, good balance)
    ollama pull llama3.2-vision  (11B, better quality)
    ollama pull moondream      (1.8B, very fast)
"""

import base64
import os

import ollama

from .base import LLMProvider
from ..models import ChartMetadata
from ..prompts import SYSTEM_PROMPT


class OllamaProvider(LLMProvider):
    def __init__(self, model: str = "llava"):
        self._model = model
        self._host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self._client = ollama.Client(host=self._host)

    def analyze(self, image_path: str, prompt: str, metadata: ChartMetadata) -> str:
        with open(image_path, "rb") as f:
            image_data = base64.standard_b64encode(f.read()).decode()

        full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"

        response = self._client.chat(
            model=self._model,
            messages=[
                {
                    "role": "user",
                    "content": full_prompt,
                    "images": [image_data],
                }
            ],
            options={"temperature": 0.1},
        )
        return response["message"]["content"]

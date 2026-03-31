from abc import ABC, abstractmethod
from ..models import ChartMetadata


class LLMProvider(ABC):
    @abstractmethod
    def analyze(self, image_path: str, prompt: str, metadata: ChartMetadata) -> str:
        """Send the chart image + prompt to an LLM. Returns raw response string."""
        ...

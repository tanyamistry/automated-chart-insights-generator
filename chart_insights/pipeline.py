"""
Orchestrates the full chart → insights pipeline.
"""

import json
import re

from .models import ChartInsights, ChartMetadata
from . import preprocessor, chart_type_detector, prompts
from .llm.base import LLMProvider
from .llm.ollama_provider import OllamaProvider


def _extract_json(text: str) -> dict:
    """
    Robustly pull a JSON object out of an LLM response.
    Handles: bare JSON, JSON inside markdown code fences, stray trailing commas.
    """
    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if fence_match:
        text = fence_match.group(1)

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Remove trailing commas before ] or }
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Last resort: find first { ... } block
    brace_match = re.search(r"\{[\s\S]+\}", text)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from LLM response:\n{text[:500]}")


def run(
    image_path: str,
    provider: LLMProvider | None = None,
    verbose: bool = False,
) -> ChartInsights:
    if provider is None:
        provider = OllamaProvider()

    if verbose:
        print(f"[1/4] Extracting metadata from {image_path!r} …")
    metadata: ChartMetadata = preprocessor.extract_metadata(image_path)

    if verbose:
        print(f"[2/4] Detecting chart type …")
    chart_type = chart_type_detector.detect(image_path, metadata)
    metadata.chart_type = chart_type

    if verbose:
        print(f"      Detected: {chart_type}")
        if metadata.title:
            print(f"      Title: {metadata.title}")

    if verbose:
        print(f"[3/4] Calling LLM ({provider.__class__.__name__}) …")
    prompt = prompts.build_prompt(chart_type, metadata)
    raw_response = provider.analyze(image_path, prompt, metadata)

    if verbose:
        print(f"[4/4] Parsing response …")

    try:
        parsed = _extract_json(raw_response)
        insights = ChartInsights(
            summary=parsed.get("summary", ""),
            key_findings=parsed.get("key_findings", []),
            trends=parsed.get("trends", []),
            anomalies=parsed.get("anomalies", []),
            chart_type=parsed.get("chart_type", chart_type),
            confidence=parsed.get("confidence", "low"),
            raw_response=raw_response,
        )
    except (ValueError, KeyError) as exc:
        # Graceful fallback — return what we have with low confidence
        insights = ChartInsights(
            summary=raw_response[:300],
            key_findings=[],
            trends=[],
            anomalies=[],
            chart_type=chart_type,
            confidence="low",
            raw_response=raw_response,
        )

    return insights

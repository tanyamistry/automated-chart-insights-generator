#!/usr/bin/env python3
"""
Chart Insights Generator — CLI entry point.

Usage:
    python main.py chart.png                            # Ollama (default, local)
    python main.py chart.png --model llama3.2-vision   # different Ollama model
    python main.py chart.png --provider groq            # Groq free cloud API
    python main.py chart.png --provider replicate       # Replicate
    python main.py chart.png --output-format json
    python main.py chart.png --verbose
"""

import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()


def _build_provider(args):
    from chart_insights.llm import OllamaProvider, GroqProvider, ReplicateProvider

    if args.provider == "groq":
        if not os.environ.get("GROQ_API_KEY"):
            sys.exit("Error: GROQ_API_KEY not set. Get a free key at https://console.groq.com")
        return GroqProvider(model=args.model)

    if args.provider == "replicate":
        if not os.environ.get("REPLICATE_API_TOKEN"):
            sys.exit("Error: REPLICATE_API_TOKEN not set in environment / .env file.")
        return ReplicateProvider()

    # Default: Ollama (local, free, no API key)
    model = args.model or "llava"
    return OllamaProvider(model=model)


def _print_text_report(insights) -> None:
    w = 70
    print("=" * w)
    print(" CHART INSIGHTS REPORT ".center(w, "="))
    print("=" * w)
    print(f"\nChart type : {insights.chart_type}")
    print(f"Confidence : {insights.confidence}\n")

    print("SUMMARY")
    print("-" * w)
    print(insights.summary)

    if insights.key_findings:
        print("\nKEY FINDINGS")
        print("-" * w)
        for f in insights.key_findings:
            print(f"  * {f}")

    if insights.trends:
        print("\nTRENDS")
        print("-" * w)
        for t in insights.trends:
            print(f"  * {t}")

    if insights.anomalies:
        print("\nANOMALIES / OUTLIERS")
        print("-" * w)
        for a in insights.anomalies:
            print(f"  * {a}")

    print("=" * w)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate text insights from a chart image."
    )
    parser.add_argument("image", help="Path to the chart image (PNG, JPG, etc.)")
    parser.add_argument(
        "--provider",
        choices=["ollama", "groq", "replicate"],
        default="ollama",
        help="LLM backend to use (default: ollama — runs locally, free)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model name override. "
            "Ollama examples: llava, llama3.2-vision, moondream. "
            "Groq: llama-3.2-11b-vision-preview (default)."
        ),
    )
    parser.add_argument(
        "--output-format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress information",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.image):
        sys.exit(f"Error: file not found: {args.image!r}")

    from chart_insights import run

    provider = _build_provider(args)
    insights = run(args.image, provider=provider, verbose=args.verbose)

    if args.output_format == "json":
        print(insights.model_dump_json(indent=2, exclude={"raw_response"}))
    else:
        _print_text_report(insights)


if __name__ == "__main__":
    main()

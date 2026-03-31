# Automated Chart Insights Generator

Extracts structured text insights from any chart image (bar, line, pie, scatter, area) using a two-stage pipeline: OpenCV + EasyOCR for structured metadata extraction, followed by a free vision LLM for natural-language analysis.

## How it works

1. **OpenCV + EasyOCR** — reads the image, spatially clusters text into zones (title, x-axis, y-axis, legend), and returns structured metadata
2. **Chart type detection** — Hough circles for pie charts, contour analysis for bars/lines
3. **Prompt construction** — chart-type-aware prompt injected with the extracted metadata
4. **LLM analysis** — Ollama (local) or Groq (free cloud) generates JSON insights
5. **Output** — formatted text report or raw JSON

## Free LLM options

| Provider | Cost | Setup |
|---|---|---|
| **Ollama** (default) | Free, runs locally | Install Ollama + pull a vision model |
| **Groq** | Free API tier | Sign up at console.groq.com |
| **Replicate** | Free credits | Sign up at replicate.com |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

### Option A — Ollama (local, no API key)

```bash
# Install Ollama from https://ollama.com, then pull a vision model:
ollama pull llava                # 7B — good balance of speed and quality
ollama pull llama3.2-vision      # 11B — better quality
ollama pull moondream            # 1.8B — very fast, lighter hardware
```

### Option B — Groq (cloud, free API key)

Get a free key at https://console.groq.com, then add it to `.env`:
```
GROQ_API_KEY=your_key_here
```

## Usage

```bash
# Ollama (default, uses llava)
python main.py chart.png

# Ollama with a specific model
python main.py chart.png --model llama3.2-vision

# Groq (free cloud API)
python main.py chart.png --provider groq

# JSON output
python main.py chart.png --output-format json

# Verbose progress
python main.py chart.png --verbose
```

## Example output

```
======================================================================
========================= CHART INSIGHTS REPORT =======================
======================================================================

Chart type : bar
Confidence : high

SUMMARY
----------------------------------------------------------------------
Monthly revenue grew 34% from January to June, with March showing the
strongest single-month jump at +18%.

KEY FINDINGS
----------------------------------------------------------------------
  * June had the highest revenue at $2.4M, nearly double January's $1.3M
  * February was the only month with a revenue decline (-4%)
  * Q2 average ($2.1M) was 45% higher than Q1 average ($1.45M)

TRENDS
----------------------------------------------------------------------
  * Strong upward trend across the 6-month period

ANOMALIES / OUTLIERS
----------------------------------------------------------------------
  * February dip breaks the otherwise consistent upward pattern
======================================================================
```

## Project structure

```
automated-chart-insights-generator/
├── main.py                          # CLI entry point
├── requirements.txt
├── .env.example
└── chart_insights/
    ├── pipeline.py                  # Orchestrates all stages
    ├── preprocessor.py              # OpenCV + EasyOCR extraction
    ├── chart_type_detector.py       # Heuristic chart classification
    ├── prompts.py                   # Chart-type-aware prompt templates
    ├── models.py                    # Pydantic data models
    └── llm/
        ├── base.py                  # Abstract provider interface
        ├── ollama_provider.py       # Local Ollama (llava, llama3.2-vision)
        ├── groq_provider.py         # Groq free cloud API
        └── replicate_provider.py   # Replicate
```

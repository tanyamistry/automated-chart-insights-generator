# Automated Chart Insights Generator

Upload any chart image and get plain-English insights powered by Ollama + LLaVA running locally.

![Example](example.png)

## How it works

1. **OpenCV + EasyOCR** — extracts axis labels, tick values, title, and legend from the image
2. **Chart type detection** — classifies bar, line, pie, scatter, or area using contour and Hough analysis
3. **LLaVA via Ollama** — receives the image + structured metadata and returns categorised insights
4. **Streamlit UI** — displays summary, key findings, trends, anomalies, and a JSON export button

## Setup

```bash
pip install -r requirements.txt
```

Install Ollama from https://ollama.com/download, then pull the vision model:

```bash
ollama pull llava
```

## Run

```bash
streamlit run app.py
```

## Project structure

```
automated-chart-insights-generator/
├── app.py                           # Streamlit UI
├── main.py                          # CLI entry point
├── requirements.txt
└── chart_insights/
    ├── pipeline.py                  # Orchestrates all stages
    ├── preprocessor.py              # OpenCV + EasyOCR extraction
    ├── chart_type_detector.py       # Heuristic chart classification
    ├── prompts.py                   # Chart-type-aware prompt templates
    ├── models.py                    # Pydantic data models
    └── llm/
        ├── base.py
        └── ollama_provider.py
```

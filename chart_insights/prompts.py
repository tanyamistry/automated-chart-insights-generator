"""
Prompt templates for each chart type.
"""

from .models import ChartMetadata

SYSTEM_PROMPT = (
    "You are a senior data analyst who specialises in interpreting data visualisations. "
    "You will be given a chart image and structured metadata extracted from it (axis labels, "
    "tick values, legend items, etc.). Your job is to produce clear, accurate insights that "
    "a non-technical stakeholder can act on. Be specific — reference actual values from the "
    "chart rather than vague descriptions. Do not hallucinate data points you cannot see."
)

_CHART_FOCUS = {
    "bar": (
        "Focus on: comparing category magnitudes, identifying the highest and lowest bars, "
        "any large gaps between groups, and whether the differences are meaningful or marginal."
    ),
    "line": (
        "Focus on: the overall trend direction (upward/downward/flat), rate of change, "
        "inflection points, seasonal patterns, and any sharp spikes or drops."
    ),
    "pie": (
        "Focus on: the proportional breakdown, which segment dominates, segments that are "
        "nearly equal, and segments so small they are negligible."
    ),
    "scatter": (
        "Focus on: the direction and strength of any correlation, visible clusters or groups, "
        "and clear outlier points far from the main distribution."
    ),
    "area": (
        "Focus on: cumulative magnitude trends over time, the relative contribution of stacked "
        "layers if present, and any points where the total grows or shrinks significantly."
    ),
    "unknown": (
        "First, identify what type of chart this appears to be and explain your reasoning. "
        "Then analyse it as thoroughly as possible given its structure."
    ),
}

_JSON_SCHEMA = """{
  "summary": "<1-2 sentence plain-English overview of the chart>",
  "key_findings": ["<finding 1>", "<finding 2>", "..."],
  "trends": ["<trend 1>", "..."],
  "anomalies": ["<anomaly or outlier 1>", "..."],
  "chart_type": "<your best assessment of the chart type>",
  "confidence": "<high | medium | low>"
}"""


def build_prompt(chart_type: str, metadata: ChartMetadata) -> str:
    focus = _CHART_FOCUS.get(chart_type, _CHART_FOCUS["unknown"])

    lines = [f"**Detected chart type:** {chart_type}"]
    if metadata.title:
        lines.append(f"**Title:** {metadata.title}")
    if metadata.x_axis_label:
        lines.append(f"**X-axis label:** {metadata.x_axis_label}")
    if metadata.y_axis_label:
        lines.append(f"**Y-axis label:** {metadata.y_axis_label}")
    if metadata.x_tick_values:
        lines.append(f"**X-axis tick values:** {', '.join(metadata.x_tick_values)}")
    if metadata.y_tick_values:
        lines.append(f"**Y-axis tick values:** {', '.join(metadata.y_tick_values)}")
    if metadata.legend_items:
        lines.append(f"**Legend items:** {', '.join(metadata.legend_items)}")
    if metadata.detected_values:
        lines.append(f"**Other numeric labels:** {', '.join(metadata.detected_values)}")

    metadata_block = "\n".join(lines)

    return (
        f"Here is metadata extracted from the chart image:\n\n"
        f"{metadata_block}\n\n"
        f"**Analysis focus:** {focus}\n\n"
        f"Respond with ONLY valid JSON matching this exact schema — no markdown, no extra text:\n"
        f"{_JSON_SCHEMA}"
    )

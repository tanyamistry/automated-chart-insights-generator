from pydantic import BaseModel


class ChartMetadata(BaseModel):
    title: str | None = None
    chart_type: str = "unknown"
    x_axis_label: str | None = None
    y_axis_label: str | None = None
    x_tick_values: list[str] = []
    y_tick_values: list[str] = []
    legend_items: list[str] = []
    detected_values: list[str] = []


class ChartInsights(BaseModel):
    summary: str
    key_findings: list[str]
    trends: list[str]
    anomalies: list[str]
    chart_type: str
    confidence: str  # "high" | "medium" | "low"
    raw_response: str = ""

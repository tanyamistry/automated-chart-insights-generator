import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Chart Insights Generator",
    page_icon="📊",
    layout="wide",
)

# ── Styles ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .insight-card {
        background: #f8f9fa;
        border-left: 4px solid #4f8ef7;
        border-radius: 6px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
    }
    .insight-card.trend  { border-color: #22c55e; }
    .insight-card.anomaly { border-color: #f97316; }
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-left: 8px;
    }
    .badge-high    { background:#dcfce7; color:#166534; }
    .badge-medium  { background:#fef9c3; color:#854d0e; }
    .badge-low     { background:#fee2e2; color:#991b1b; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📊 Chart Insights Generator")
st.caption("Upload any chart image and get plain-English insights powered by a local or free cloud LLM.")

# ── Sidebar — settings ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    provider = st.selectbox(
        "LLM Provider",
        ["ollama", "groq", "replicate"],
        help=(
            "**Ollama** — runs locally, no API key needed.\n\n"
            "**Groq** — free cloud API (GROQ_API_KEY in .env).\n\n"
            "**Replicate** — requires REPLICATE_API_TOKEN."
        ),
    )

    if provider == "ollama":
        model = st.selectbox(
            "Model",
            ["llava", "llama3.2-vision", "moondream", "bakllava"],
            help="Make sure the model is pulled: `ollama pull <model>`",
        )
        ollama_host = st.text_input(
            "Ollama host", value=os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        )
        os.environ["OLLAMA_HOST"] = ollama_host

    elif provider == "groq":
        groq_key = st.text_input(
            "GROQ_API_KEY",
            value=os.environ.get("GROQ_API_KEY", ""),
            type="password",
            help="Free key from https://console.groq.com",
        )
        if groq_key:
            os.environ["GROQ_API_KEY"] = groq_key
        model = st.selectbox(
            "Model",
            ["llama-3.2-11b-vision-preview", "llama-3.2-90b-vision-preview"],
        )

    else:  # replicate
        rep_token = st.text_input(
            "REPLICATE_API_TOKEN",
            value=os.environ.get("REPLICATE_API_TOKEN", ""),
            type="password",
        )
        if rep_token:
            os.environ["REPLICATE_API_TOKEN"] = rep_token
        model = None

    st.divider()
    verbose = st.checkbox("Show processing steps", value=False)

# ── Main area ─────────────────────────────────────────────────────────────────
col_upload, col_results = st.columns([1, 1], gap="large")

with col_upload:
    st.subheader("Upload Chart")
    uploaded = st.file_uploader(
        "Drop a chart image here",
        type=["png", "jpg", "jpeg", "webp", "gif"],
        label_visibility="collapsed",
    )

    if uploaded:
        st.image(uploaded, use_column_width=True)
        st.caption(f"{uploaded.name}  ·  {uploaded.size // 1024} KB")

with col_results:
    st.subheader("Insights")

    if not uploaded:
        st.info("Upload a chart image on the left to get started.")
    else:
        run_btn = st.button("✨ Generate Insights", type="primary", use_container_width=True)

        if run_btn:
            # Validate provider credentials before running
            if provider == "groq" and not os.environ.get("GROQ_API_KEY"):
                st.error("Enter your GROQ_API_KEY in the sidebar.")
                st.stop()
            if provider == "replicate" and not os.environ.get("REPLICATE_API_TOKEN"):
                st.error("Enter your REPLICATE_API_TOKEN in the sidebar.")
                st.stop()

            # Build provider
            from chart_insights.llm import OllamaProvider, GroqProvider, ReplicateProvider

            if provider == "ollama":
                llm = OllamaProvider(model=model)
            elif provider == "groq":
                llm = GroqProvider(model=model)
            else:
                llm = ReplicateProvider()

            # Save upload to a temp file (pipeline needs a path)
            suffix = os.path.splitext(uploaded.name)[1] or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name

            log_placeholder = st.empty()
            steps: list[str] = []

            def _log(msg: str):
                steps.append(msg)
                log_placeholder.info("\n\n".join(steps))

            try:
                from chart_insights import preprocessor, chart_type_detector, prompts
                from chart_insights.pipeline import _extract_json
                from chart_insights.models import ChartInsights

                with st.spinner("Extracting metadata…"):
                    _log("🔍 Extracting axis labels, title, and tick values via OCR…")
                    metadata = preprocessor.extract_metadata(tmp_path)

                with st.spinner("Detecting chart type…"):
                    chart_type = chart_type_detector.detect(tmp_path, metadata)
                    metadata.chart_type = chart_type
                    _log(f"📐 Detected chart type: **{chart_type}**")
                    if metadata.title:
                        _log(f"🏷️ Title: *{metadata.title}*")

                with st.spinner(f"Calling {provider} ({model or 'default'})…"):
                    _log(f"🤖 Sending to {provider}…")
                    prompt = prompts.build_prompt(chart_type, metadata)
                    raw = llm.analyze(tmp_path, prompt, metadata)

                with st.spinner("Parsing response…"):
                    try:
                        parsed = _extract_json(raw)
                        insights = ChartInsights(
                            summary=parsed.get("summary", ""),
                            key_findings=parsed.get("key_findings", []),
                            trends=parsed.get("trends", []),
                            anomalies=parsed.get("anomalies", []),
                            chart_type=parsed.get("chart_type", chart_type),
                            confidence=parsed.get("confidence", "low"),
                            raw_response=raw,
                        )
                    except Exception:
                        insights = ChartInsights(
                            summary=raw[:400],
                            key_findings=[],
                            trends=[],
                            anomalies=[],
                            chart_type=chart_type,
                            confidence="low",
                            raw_response=raw,
                        )

                log_placeholder.empty()
                st.session_state["insights"] = insights

            except Exception as exc:
                log_placeholder.empty()
                st.error(f"Error: {exc}")
            finally:
                os.unlink(tmp_path)

        # ── Display results ────────────────────────────────────────────────────
        if "insights" in st.session_state:
            ins = st.session_state["insights"]

            badge_cls = f"badge-{ins.confidence}"
            st.markdown(
                f"**Chart type:** `{ins.chart_type}` "
                f'<span class="badge {badge_cls}">{ins.confidence} confidence</span>',
                unsafe_allow_html=True,
            )

            st.markdown("#### Summary")
            st.markdown(
                f'<div class="insight-card">{ins.summary}</div>',
                unsafe_allow_html=True,
            )

            if ins.key_findings:
                st.markdown("#### Key Findings")
                for item in ins.key_findings:
                    st.markdown(
                        f'<div class="insight-card">• {item}</div>',
                        unsafe_allow_html=True,
                    )

            if ins.trends:
                st.markdown("#### Trends")
                for item in ins.trends:
                    st.markdown(
                        f'<div class="insight-card trend">↗ {item}</div>',
                        unsafe_allow_html=True,
                    )

            if ins.anomalies:
                st.markdown("#### Anomalies / Outliers")
                for item in ins.anomalies:
                    st.markdown(
                        f'<div class="insight-card anomaly">⚠ {item}</div>',
                        unsafe_allow_html=True,
                    )

            st.divider()
            st.download_button(
                "⬇️ Download as JSON",
                data=ins.model_dump_json(indent=2, exclude={"raw_response"}),
                file_name="chart_insights.json",
                mime="application/json",
                use_container_width=True,
            )

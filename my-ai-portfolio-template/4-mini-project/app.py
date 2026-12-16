import json
import os
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from streamlit.errors import StreamlitSecretNotFoundError


MODEL_NAME = "openai/gpt-oss-20b"
REQUIRED_COLUMNS = {"date", "city", "aqi"}
CATEGORY_LABELS = [
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
]
CATEGORY_COLORS = {
    "Good": "#2e8b57",
    "Satisfactory": "#9acd32",
    "Moderate": "#f0c419",
    "Poor": "#f28c28",
    "Very Poor": "#d9534f",
    "Severe": "#7e1e9c",
}
PROMPTS_DIR = Path(__file__).parent / "prompts"

load_dotenv(Path(__file__).parent / ".env")

st.set_page_config(page_title="Air Quality Weekly Brief", page_icon="🌿", layout="wide")
st.title("Air Quality Weekly Brief")
st.caption(
    "Explore city-level AQI trends and create a public-facing weekly brief. "
    "Statistics are calculated from your CSV; AI is used only for written summaries."
)


def get_api_key():
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except StreamlitSecretNotFoundError:
        return ""


def load_and_validate_csv(uploaded_file):
    try:
        frame = pd.read_csv(uploaded_file)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"Could not read this CSV: {error}") from error

    normalized_columns = [str(column).strip().lower() for column in frame.columns]
    if len(normalized_columns) != len(set(normalized_columns)):
        raise ValueError("This CSV has duplicate column names after normalization.")
    frame.columns = normalized_columns
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(
            "This file is missing required column(s): "
            + ", ".join(missing)
            + ". Required columns are date, city, and aqi."
        )
    if frame.empty:
        raise ValueError("The uploaded CSV has a header but no data rows.")

    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["aqi"] = pd.to_numeric(frame["aqi"], errors="coerce")
    frame["city"] = frame["city"].astype("string").str.strip()
    invalid = (
        frame["date"].isna()
        | frame["aqi"].isna()
        | frame["city"].isna()
        | frame["city"].eq("")
        | frame["aqi"].lt(0)
        | frame["aqi"].eq(float("inf"))
    )
    if invalid.any():
        raise ValueError(
            f"{int(invalid.sum())} row(s) have a missing/invalid date, city, "
            "or non-negative numeric AQI. Correct the file and upload it again."
        )

    frame["date"] = frame["date"].dt.normalize()
    frame["week_start"] = frame["date"] - pd.to_timedelta(
        frame["date"].dt.weekday, unit="D"
    )
    frame["category"] = pd.cut(
        frame["aqi"],
        bins=[-0.001, 50, 100, 200, 300, 400, float("inf")],
        labels=CATEGORY_LABELS,
        include_lowest=True,
    )
    if frame["category"].isna().any():
        raise ValueError("Some AQI values could not be assigned to a category.")
    return frame


def weekly_city_summary(week_frame):
    daily = (
        week_frame.groupby(["city", "date"], as_index=False, observed=True)["aqi"]
        .mean()
        .rename(columns={"aqi": "daily_average"})
    )
    rows = []
    for city, city_days in daily.groupby("city", sort=True, observed=True):
        worst = city_days.loc[city_days["daily_average"].idxmax()]
        best = city_days.loc[city_days["daily_average"].idxmin()]
        average = float(city_days["daily_average"].mean())
        rows.append(
            {
                "city": city,
                "weekly_average": average,
                "category": str(
                    pd.cut(
                        pd.Series([average]),
                        bins=[-0.001, 50, 100, 200, 300, 400, float("inf")],
                        labels=CATEGORY_LABELS,
                        include_lowest=True,
                    ).iloc[0]
                ),
                "worst_day": worst["date"].strftime("%Y-%m-%d"),
                "worst_day_average": float(worst["daily_average"]),
                "best_day": best["date"].strftime("%Y-%m-%d"),
                "best_day_average": float(best["daily_average"]),
            }
        )
    return pd.DataFrame(rows), daily


def read_prompt(name, data):
    prompt_path = PROMPTS_DIR / name
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Required prompt file is missing: {prompt_path.name}")
    return prompt_path.read_text(encoding="utf-8").format(
        data=json.dumps(data, ensure_ascii=False, indent=2)
    )


def call_groq(client, prompt):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("Groq returned an empty response.")
    return content.strip()


def validate_report(text):
    word_count = len(re.findall(r"\b[\w]+(?:['’-][\w]+)*\b", text))
    if word_count != 150:
        raise ValueError(
            f"The report contained {word_count} words instead of 150. "
            "Please try generating it again."
        )
    return text


def validate_precautions(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 3 or not all(
        re.match(r"^[123][.)]\s+\S", line) for line in lines
    ):
        raise ValueError(
            "The response was not exactly three numbered precautions. "
            "Please try generating it again."
        )
    return "\n".join(lines)


def validate_comparison(text):
    if not text.strip() or "\n" in text.strip():
        raise ValueError(
            "The comparison was not a single paragraph. Please try generating it again."
        )
    return text.strip()


def add_ai_result(label, operation, validator):
    try:
        return validator(operation())
    except Exception as error:
        st.error(f"{label} could not be generated: {error}")
        return None


uploader = st.file_uploader("Upload an air-quality CSV", type=["csv"])
if uploader is None:
    st.info("Upload a CSV with at least these columns: date, city, and aqi.")
    st.stop()

try:
    data = load_and_validate_csv(uploader)
except ValueError as error:
    st.error(str(error))
    st.stop()

st.subheader("CSV preview")
st.dataframe(data.drop(columns=["week_start", "category"]), use_container_width=True)

weeks = sorted(data["week_start"].drop_duplicates().tolist())
selected_week = st.selectbox(
    "Select week (Monday to Sunday)",
    weeks,
    format_func=lambda value: (
        f"{value:%Y-%m-%d} to {(value + pd.Timedelta(days=6)):%Y-%m-%d}"
    ),
)
week_data = data.loc[data["week_start"].eq(selected_week)].copy()
if week_data.empty:
    st.error("There are no records for the selected week.")
    st.stop()

summary, daily_averages = weekly_city_summary(week_data)
st.subheader("Weekly city statistics")
display_summary = summary.rename(
    columns={
        "weekly_average": "Weekly average AQI",
        "category": "Weekly category",
        "worst_day": "Worst day",
        "worst_day_average": "Worst-day average AQI",
        "best_day": "Best day",
        "best_day_average": "Best-day average AQI",
    }
)
st.dataframe(
    display_summary.style.format(
        {
            "Weekly average AQI": "{:.1f}",
            "Worst-day average AQI": "{:.1f}",
            "Best-day average AQI": "{:.1f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

city_names = summary["city"].tolist()
selected_city = st.selectbox("City for AQI trend and precautions", city_names)
chart_rows = daily_averages.loc[daily_averages["city"].eq(selected_city)].copy()
chart_rows["category"] = pd.cut(
    chart_rows["daily_average"],
    bins=[-0.001, 50, 100, 200, 300, 400, float("inf")],
    labels=CATEGORY_LABELS,
    include_lowest=True,
)

chart = go.Figure()
chart.add_hrect(
    y0=0, y1=50, fillcolor=CATEGORY_COLORS["Good"], opacity=0.10, line_width=0
)
chart.add_hrect(
    y0=50,
    y1=100,
    fillcolor=CATEGORY_COLORS["Satisfactory"],
    opacity=0.10,
    line_width=0,
)
chart.add_hrect(
    y0=100, y1=200, fillcolor=CATEGORY_COLORS["Moderate"], opacity=0.10, line_width=0
)
chart.add_hrect(
    y0=200, y1=300, fillcolor=CATEGORY_COLORS["Poor"], opacity=0.10, line_width=0
)
chart.add_hrect(
    y0=300, y1=400, fillcolor=CATEGORY_COLORS["Very Poor"], opacity=0.10, line_width=0
)
chart.add_hrect(
    y0=400,
    y1=max(500, float(chart_rows["daily_average"].max()) * 1.1),
    fillcolor=CATEGORY_COLORS["Severe"],
    opacity=0.10,
    line_width=0,
)
for category, midpoint in [
    ("Good", 25),
    ("Satisfactory", 75),
    ("Moderate", 150),
    ("Poor", 250),
    ("Very Poor", 350),
    ("Severe", 450),
]:
    chart.add_annotation(
        xref="paper",
        x=1.02,
        y=midpoint,
        text=category,
        showarrow=False,
        font={"color": CATEGORY_COLORS[category], "size": 10},
    )
chart.add_trace(
    go.Scatter(
        x=chart_rows["date"],
        y=chart_rows["daily_average"],
        mode="lines+markers",
        name="Daily average AQI",
        line={"color": "#245b8f", "width": 3},
        marker={
            "size": 10,
            "color": chart_rows["category"].map(CATEGORY_COLORS),
            "line": {"color": "white", "width": 1},
        },
        hovertemplate="%{x|%Y-%m-%d}<br>AQI: %{y:.1f}<extra></extra>",
    )
)
chart.update_layout(
    title=f"Daily AQI trend — {selected_city}",
    xaxis_title="Date",
    yaxis_title="Daily average AQI",
    yaxis={"rangemode": "tozero"},
    legend={"orientation": "h"},
    margin={"t": 55, "b": 35, "r": 105},
)
st.plotly_chart(chart, use_container_width=True)
st.caption("Background bands show AQI category ranges; marker colours show each day's category.")

st.subheader("AI-generated public brief")
st.caption(
    f"Model: {MODEL_NAME} via Groq API. AI text is generated from weekly aggregates, "
    "not from the full CSV."
)
if len(city_names) >= 2:
    comparison_columns = st.columns(2)
    with comparison_columns[0]:
        city_a = st.selectbox("First city", city_names, key="compare_city_a")
    with comparison_columns[1]:
        other_cities = [city for city in city_names if city != city_a]
        city_b = st.selectbox("Second city", other_cities, key="compare_city_b")

if st.button("Generate weekly report, precautions, and city comparison"):
    api_key = get_api_key()
    if not api_key:
        st.error(
            "Groq API key is not configured. Set GROQ_API_KEY in Streamlit secrets "
            "or in a local .env file."
        )
    elif len(city_names) < 2:
        st.error("At least two cities are needed to create a city comparison.")
    else:
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=45.0,
            max_retries=1,
        )
        report_data = {
            "week_start": selected_week.strftime("%Y-%m-%d"),
            "week_end": (selected_week + pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
            "cities": summary.to_dict(orient="records"),
        }
        selected_stats = summary.loc[summary["city"].eq(selected_city)].iloc[0]
        precaution_data = {
            "city": selected_city,
            "weekly_average_aqi": round(float(selected_stats["weekly_average"]), 1),
            "aqi_category": selected_stats["category"],
        }
        comparison_data = {
            "week_start": selected_week.strftime("%Y-%m-%d"),
            "city_a": summary.loc[summary["city"].eq(city_a)].iloc[0].to_dict(),
            "city_b": summary.loc[summary["city"].eq(city_b)].iloc[0].to_dict(),
        }

        report = add_ai_result(
            "150-word weekly public report",
            lambda: call_groq(client, read_prompt("weekly_report.txt", report_data)),
            validate_report,
        )
        precautions = add_ai_result(
            f"Three precautions for {selected_city} ({selected_stats['category']})",
            lambda: call_groq(
                client, read_prompt("health_precautions.txt", precaution_data)
            ),
            validate_precautions,
        )
        comparison = add_ai_result(
            f"{city_a} vs {city_b}",
            lambda: call_groq(client, read_prompt("city_comparison.txt", comparison_data)),
            validate_comparison,
        )
        st.session_state["generated_brief"] = {
            "signature": (
                selected_week.strftime("%Y-%m-%d"),
                selected_city,
                city_a,
                city_b,
            ),
            "report": report,
            "precautions": precautions,
            "comparison": comparison,
        }

if len(city_names) >= 2:
    current_signature = (
        selected_week.strftime("%Y-%m-%d"),
        selected_city,
        city_a,
        city_b,
    )
    generated = st.session_state.get("generated_brief", {})
    if generated.get("signature") == current_signature:
        for label, key in [
            ("150-word weekly public report", "report"),
            (f"Three precautions for {selected_city}", "precautions"),
            (f"{city_a} vs {city_b}", "comparison"),
        ]:
            if generated.get(key):
                st.subheader(label)
                st.write(generated[key])
        if generated.get("precautions"):
            st.caption(
                "Precautions are general public-health information, not medical advice. "
                "Follow local authority guidance and consult a health professional for concerns."
            )
        if generated.get("report"):
            st.download_button(
                "Download weekly report as text",
                data=generated["report"],
                file_name=f"air-quality-weekly-report-{selected_week:%Y-%m-%d}.txt",
                mime="text/plain",
            )

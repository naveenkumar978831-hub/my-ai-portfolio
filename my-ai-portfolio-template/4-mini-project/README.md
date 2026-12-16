# Air Quality Weekly Brief

A Streamlit dashboard for previewing a daily air-quality CSV, mapping AQI values to categories, calculating weekly city statistics, and producing a public-facing report with Groq-hosted `openai/gpt-oss-20b`.

## Problem and dataset

The app helps the public explore daily AQI readings by city and week. The `data/air_quality.csv` file is a small illustrative sample for trying the app; its values are examples, not official observations. The original `air_quality.csv` supplied with this project is also available at the project root; no external dataset source was provided. Both use daily records with `date`, `city`, particulate matter, nitrogen dioxide, and `aqi` columns.

Uploaded files must be CSVs with `date`, `city`, and `aqi` columns. Dates, city names, and non-negative numeric AQI values are validated before analysis.

## Run locally

1. Install Python 3.10 or later.
2. Install dependencies: `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set your Groq API key as `GROQ_API_KEY`, or configure the key in Streamlit secrets.
4. Start the dashboard with `streamlit run app.py`.

The app computes all category mappings and statistics with pandas. AQI categories use these inclusive upper bounds: Good (0–50), Satisfactory (51–100), Moderate (101–200), Poor (201–300), Very Poor (301–400), Severe (401+).

## AI workflow and prompts

The app sends only the weekly city aggregates needed by each request to the Groq API; it never sends the uploaded CSV. The model is `openai/gpt-oss-20b`, accessed through Groq's OpenAI-compatible API endpoint. Prompt templates are in `prompts/`:

- `weekly_report.txt` requests exactly 150 public-facing words.
- `health_precautions.txt` requests three cautious, category-linked precautions.
- `city_comparison.txt` requests one paragraph comparing two city aggregates.

The app checks output shape before display and reports API, empty-response, or validation errors in the UI. Health precautions are general information, not medical advice.

## Testing and improvement

**Test results:** Not run; the app was not launched or tested, as requested. **Improvement and re-test:** No improvement/re-test cycle was run. Before deployment, verify locally with a valid sample upload, an empty CSV, a CSV missing required columns, and AI generation with a configured API key. Check category boundary values (50/51, 100/101, 200/201, 300/301, and 400/401), weekly best/worst days, exact report word count, and the three-line precaution format; address any failures and re-test those cases before publishing.

## Responsible AI checks

- Pandas, not the LLM, computes categories, weekly averages, and best/worst days.
- Only the aggregates relevant to each prompt are sent to the model.
- Prompts prohibit unsupported statistics and medical diagnosis or treatment advice.
- Invalid AI output is rejected with a visible error; users should check official local air-quality advisories.
- Keep API keys in `.env` locally or Streamlit secrets in deployment. Never commit secrets.

## Deployment and submission

Push this project to GitHub with the `app.py`, `requirements.txt`, `data/`, and `prompts/` paths intact. In Streamlit Community Cloud, deploy `app.py` from the repository and add `GROQ_API_KEY` under **App settings → Secrets**. The app does not contain a hardcoded API key.

- GitHub repository: add your repository URL after publishing.
- Live Streamlit app: add your deployed app URL after deployment.

No live deployment link is available yet.

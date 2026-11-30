# EquityLens — AI-powered listed-company research dashboard

A Streamlit dashboard for screening a listed company from an investor's perspective. The first tab is an investor dashboard with adjusted price/volume charts, moving averages, benchmark-relative performance, return/volatility/drawdown context, annual financial trends, cash-flow analysis and leverage indicators. The remaining tabs provide the five-pillar ratio analysis, news intelligence, peer benchmarking and methodology. It uses Yahoo Finance data and Gemini for qualitative research.

## Five investor-analysis pillars

1. **Profitability:** gross, operating, EBITDA and net margins; ROA; ROE; ROIC; free-cash-flow margin; operating-cash-flow/earnings quality; capex intensity; and revenue / operating-income / net-income / free-cash-flow growth.
2. **Liquidity:** current, quick and cash ratios; operating cash-flow ratio.
3. **Solvency:** debt/equity; debt/assets; equity ratio; interest coverage; net debt/EBITDA; operating cash flow/debt.
4. **Efficiency:** asset and fixed-asset turnover; inventory, receivables and payables turnover; DIO, DSO, DPO, cash conversion cycle and working-capital turnover.
5. **Valuation:** P/E; forward P/E; P/B; P/S; EV/EBITDA; EV/Sales; free-cash-flow yield; earnings yield; dividend yield.

The four pillars named in the original brief are supplemented with **valuation** as the fifth. Valuation is deliberately separate from operating quality: a good company can still be an unattractive investment at an excessive price.

## Project structure

```text
stock_research_dashboard/
├── app.py                    # Streamlit UI and workflow orchestration
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
└── src/
    ├── __init__.py
    ├── market_data.py        # yfinance company search and statements
    ├── ratios.py             # transparent ratio formulas
    ├── news.py               # Yahoo Finance, Google News RSS, GDELT, optional X API
    └── gemini_service.py     # company brief, peers, news and peer commentary
```

## Run in Google Colab

The companion notebook `Stock_Research_AI_Dashboard_Colab.ipynb` is self-contained. It embeds this project, creates all the files under `/content/stock_research_dashboard`, installs dependencies, asks for your Gemini API key without writing it into the project, starts Streamlit, and opens a Cloudflare quick-tunnel URL.

1. Upload/open the notebook in Google Colab.
2. Run the cells from top to bottom.
3. Paste your Gemini API key when prompted. Create one in [Google AI Studio](https://aistudio.google.com/app/apikey).
4. Set a dashboard access password when prompted (the notebook generates one if you leave it blank).
5. Open the `trycloudflare.com` URL printed by the final cell and enter the dashboard password.
6. Enter a company name or Yahoo Finance ticker, select the correct listing, then click **Run full investor research**.

For Indian listed companies, Yahoo Finance commonly uses `.NS` for NSE and `.BO` for BSE (for example `RELIANCE.NS` and `TCS.NS`). Confirm the exchange and share class before analysing.

## Deploy on Streamlit Community Cloud

The Streamlit entry point is `app.py` (not the Colab notebook). The repository root must contain `app.py`, `requirements.txt`, and the `src/` folder.

1. Extract this project and publish the `stock_research_dashboard` folder contents to a GitHub repository.
2. Keep `.env` and `.streamlit/secrets.toml` out of Git. The supplied `.gitignore` already excludes both.
3. Sign in at <https://share.streamlit.io/> with GitHub and authorize the repository.
4. Select **Create app** and choose the repository, branch (`main`), and main file path (`app.py`).
5. In **Advanced settings → Secrets**, paste your real settings. Start from `.streamlit/secrets.toml.example`, replace the placeholder API key, and omit optional entries you do not use.
6. Choose Python 3.12 in Advanced settings, then deploy.

The app reads Community Cloud secrets first and falls back to local environment variables. You can also enter a Gemini key in the app sidebar for the current running session. Never place a real API key in `app.py`, `README.md`, a committed `.env`, or a committed `secrets.toml`.

Community Cloud apps are accessible through their Streamlit URL. Leave `APP_ACCESS_PASSWORD` unset for an open demo; setting it creates one shared password gate, not individual user accounts.

## Update the deployed app

After changing files locally, use GitHub Desktop to commit and push to the same branch. Community Cloud detects repository changes and redeploys the app. If you change dependencies, allow the build to finish before testing.

## Run locally

Python 3.10+ is recommended.

```bash
cd stock_research_dashboard
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your Gemini API key
streamlit run app.py
```

The Gemini API key can also be entered in the dashboard sidebar. The app does not save the key to source files. The optional `X_BEARER_TOKEN` can be added to `.env` or entered in the sidebar. Set `APP_ACCESS_PASSWORD` in `.env` to enable the same basic password gate for local or hosted use.

**Colab exposure:** Cloudflare Quick Tunnels create temporary public URLs; anyone who obtains the URL can reach the app's login page. Use the password gate, do not share the password, and stop the tunnel when finished. Quick Tunnels are for development/testing rather than production deployment.

## News coverage

- **Yahoo Finance:** ticker-related news where available.
- **Google News RSS:** company-name search results.
- **GDELT:** public global-news index over the selected lookback period.
- **X:** optional recent posts using the official X API v2. Availability depends on the access level on your X developer account. The app does not scrape X pages or bypass access controls.

Gemini analyses the headlines/snippets returned by these sources. It does not independently verify every article or necessarily read the full article. Source links are shown beside the article assessments.

## Financial-data and ratio methodology

- Ratios are calculated in Python from annual income statements, balance sheets and cash-flow statements. Gemini is **not** used to calculate numerical ratios. Daily price charts use Yahoo Finance history with `auto_adjust=True` for split/dividend-adjusted OHLCV; benchmark comparisons rebase both series to 100 at the first common observation.
- Where a ratio requires an average balance-sheet figure, the app uses the average of current and prior year-end balances. If prior-year data is unavailable, it falls back to the current balance and the result should be treated as less comparable.
- Valuation ratios use Yahoo quote statistics when available and selected fallbacks from statement/market-cap data.
- Missing line items or zero denominators return `N/A`; the app does not fabricate missing financial data.
- The history is limited by Yahoo Finance's statement coverage and can vary by company/exchange.

## Important limitations

1. `yfinance` is an open-source interface to Yahoo Finance's publicly available endpoints. It is not affiliated with or endorsed by Yahoo, and Yahoo's terms govern use of the data. The yfinance project describes its intended use as research/educational and personal use; check applicable terms before commercial deployment.
2. Coverage, timestamps, accounting labels and statement depth are not uniform across exchanges or companies. Some foreign listings and smaller companies may have incomplete data.
3. Banks, insurers, NBFCs, brokers, REITs and other financial businesses need sector-specific metrics. Current/quick ratios, debt/equity and inventory/working-capital ratios may be meaningless or misleading for these firms.
4. Gemini can make mistakes when summarising a business, proposing competitors or interpreting news. AI-generated peer names/tickers are candidates, not verified industry classifications. Peer financials are only included when statement retrieval succeeds; users should still confirm strategic comparability.
5. This is a research aid, not investment advice, a valuation model, or a personalised buy/sell recommendation. Cross-check all important figures against audited financial statements, company filings and exchange disclosures.

## Useful official documentation

- [Google Gen AI Python SDK](https://googleapis.github.io/python-genai/)
- [yfinance documentation](https://ranaroussi.github.io/yfinance/)
- [yfinance Search / Lookup reference](https://ranaroussi.github.io/yfinance/reference/yfinance.search.html)
- [Streamlit documentation](https://docs.streamlit.io/)
- [GDELT Project](https://www.gdeltproject.org/)
- [X API documentation](https://developer.x.com/en/docs)

## Troubleshooting

- **No ticker results:** search the exact exchange ticker (including `.NS` / `.BO`) and retry.
- **No statements:** try another share class/listing; some tickers have quote data but incomplete financials.
- **Gemini 503 overload errors:** the app lets the Google Gen AI SDK retry transient failures, then automatically tries the configured fallback model (default: `gemini-3.5-flash-lite`) only when the primary model returns HTTP 503. You can change both model names in the sidebar. A fallback reduces disruption but cannot guarantee availability if Google has a broader outage.
- **Other Gemini errors:** confirm the key is valid, API access is enabled, and both selected model names are available to your account. A 401/403 usually indicates an authentication or permission issue; a 429 can indicate rate/quota limits.
- **Peer symbols fail:** add confirmed Yahoo Finance symbols manually in the sidebar. The app will omit peers whose statements cannot be retrieved.
- **Colab tunnel does not start:** rerun the final cell. If Cloudflare is unavailable on your network, run locally or use a tunnel provider account you control.
- **Rate limiting:** rerun after a pause, reduce the number of peers, or use cached results. Yahoo Finance is not a guaranteed production-grade market-data API.

# AutoNotebook

Enter an **aim** + upload a **dataset (CSV)** → get back a real, executed
Jupyter notebook (actual code, actual outputs, actual plots, actual errors
if something breaks) → download it as a PDF that looks exactly like a
Jupyter export, because it is one (`nbconvert`).

No external API, no API key, no per-run cost. The notebook is assembled
from a rule-based EDA template driven by the actual shape of your data
(column types, cardinality, nulls) plus simple keyword-matching against
your aim to pick out which column(s) to focus the analysis on.

## How it works

1. You type an aim and upload a CSV.
2. Backend inspects the dataframe (dtypes, null counts, cardinality) and
   builds a sequence of cells: inspect → missing values → numeric
   distributions → categorical breakdown → correlation heatmap → and, if
   a column name is mentioned in your aim, a grouped/relationship analysis
   on that column specifically.
3. Those cells get assembled into a real `.ipynb` (via `nbformat`) and
   **executed in a real Python kernel** (via `nbclient`) — so whatever
   you see is genuinely what running that code produces.
4. The executed notebook is sent back to the frontend and rendered in a
   Jupyter-style layout (`In [n]:` / `Out[n]:`), pastel theme.
5. "Download as PDF" calls `jupyter nbconvert --to webpdf` on that exact
   executed notebook.

## Setup

### Backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Needed once, for nbclient to have a kernel to execute in:
python -m ipykernel install --user --name python3

# Needed once, for PDF export (webpdf uses headless Chromium):
playwright install chromium

uvicorn main:app --reload --port 8000
```

No API key needed — that's it.

### Frontend

Just open `frontend/index.html` in a browser (or serve it with any static
file server) while the backend above is running. It talks to
`http://localhost:8000` by default — override by setting
`window.AUTONOTEBOOK_API` before the script runs, e.g.:

```html
<script>window.AUTONOTEBOOK_API = "https://your-backend.example.com";</script>
```

## How the aim -> column matching works

It's intentionally simple: for each column name in your dataset, it checks
whether that column's name (split on `_`/spaces) shows up as a word in your
aim text. First categorical match found gets grouped-and-plotted against a
numeric column; first numeric match found gets scatter-plotted against
another numeric column. No aim match → you still get the full standard EDA
(distributions, missing values, correlation), just without the targeted
section.

## Notes / things to harden later (kept out of this MVP on purpose)

- **Security**: executing arbitrary code in a shared kernel is fine for
  personal/local use; for a public deployment, run each session's kernel
  in an isolated sandbox/container with resource limits and no network access.
- **Cleanup**: `backend/storage/<session_id>/` isn't garbage-collected —
  add a cron/TTL cleanup for real deployments.
- **File types**: only CSV is handled right now; Excel/JSON would just need
  another `pd.read_*` branch.
- **Smarter targeting**: the aim-matching is keyword-based, not semantic —
  fine for an MVP, but a real NLP pass (or a local, no-API-key model) would
  catch more cases if you want to extend it later.

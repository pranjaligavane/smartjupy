"""
AutoNotebook backend
=====================
Given an "aim" (goal) + one or more datasets (CSV), this:
  1. Validates each upload (readable as CSV, not empty) and figures out its
     role -- train / test / validation / plain -- from the filename, falling
     back to a sensible default when it can't tell.
  2. If a train+test pair is detected, checks their schemas actually line up
     (which columns exist in one but not the other -- e.g. missing target
     column in the test set) before doing anything else.
  3. Runs the full rule-based EDA template against the primary dataset
     (train, if present, else the first upload) -- no LLM call, no API key.
  4. Builds a real .ipynb, executes it in a real Jupyter kernel (nbclient)
     -> real outputs/plots/errors, one command per code cell, no commentary.
  5. Serves the executed notebook back to the frontend for preview, and can
     export that exact executed notebook to PDF via nbconvert (webpdf).

Nothing here fakes output. If a cell errors, the error shows up in the
notebook, exactly like it would in real Jupyter.
"""

import os
import re
import json
import uuid
import shutil
from pathlib import Path
from typing import List, Optional

import pandas as pd
import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
from nbclient import NotebookClient
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

APP_DIR = Path(__file__).parent
STORAGE = APP_DIR / "storage"
STORAGE.mkdir(exist_ok=True)

app = FastAPI(title="AutoNotebook")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Dataset validation / naming / role detection
# ---------------------------------------------------------------------------

def sanitize_varname(filename: str) -> str:
    """Turn an uploaded filename into a safe, readable Python identifier."""
    stem = Path(filename).stem
    name = re.sub(r"[^0-9a-zA-Z_]", "_", stem).strip("_").lower()
    if not name:
        name = "dataset"
    if name[0].isdigit():
        name = f"d_{name}"
    return f"df_{name}"


def detect_role(filename: str) -> Optional[str]:
    """Guess whether an upload is a train/test/validation split from its name."""
    fl = filename.lower()
    if "train" in fl:
        return "train"
    if "test" in fl:
        return "test"
    if "val" in fl:  # catches "val" and "valid"/"validation"
        return "val"
    return None


def load_and_validate(file_bytes_path: Path, original_filename: str) -> pd.DataFrame:
    """Read a CSV and reject it early with a clear reason if it's unusable."""
    try:
        df = pd.read_csv(file_bytes_path)
    except Exception as e:
        raise HTTPException(400, f"Could not read '{original_filename}' as CSV: {e}")

    if df.shape[1] == 0:
        raise HTTPException(400, f"'{original_filename}' has no columns -- is it a valid CSV?")
    if df.shape[0] == 0:
        raise HTTPException(400, f"'{original_filename}' has no rows.")
    return df


# ---------------------------------------------------------------------------
# Cell generation
# ---------------------------------------------------------------------------

def _mentions(aim: str, col: str) -> bool:
    """Loose match: does the aim text seem to reference this column?"""
    aim_l = aim.lower()
    col_words = re.split(r"[_\s]+", col.lower())
    return any(w and len(w) > 2 and w in aim_l for w in col_words)


def basic_check_cells(var: str) -> list[dict]:
    """Shape / dtypes / head / nulls -- run against every uploaded dataset
    before anything else, so nothing gets used without being looked at first."""
    return [
        {"type": "code", "content": f"{var}.shape"},
        {"type": "code", "content": f"{var}.dtypes"},
        {"type": "code", "content": f"{var}.head()"},
        {"type": "code", "content": f"{var}.isnull().sum().sort_values(ascending=False)"},
    ]


def schema_comparison_cells(train_var: str, test_var: str) -> list[dict]:
    """When both a train and a test set are uploaded, check upfront whether
    their columns actually line up -- catches a mismatched/wrong file early."""
    return [
        {"type": "code", "content": f"set({train_var}.columns) - set({test_var}.columns)"},
        {"type": "code", "content": f"set({test_var}.columns) - set({train_var}.columns)"},
    ]


def generate_cells(aim: str, df: pd.DataFrame, df_var: str = "df") -> list[dict]:
    """
    Deterministic EDA plan built from the dataset's actual shape -- no LLM
    call, no API key required. Every cell here is a single, real code
    statement that will genuinely run against `df_var` -- one command per
    cell, no markdown commentary in between.
    """
    cells: list[dict] = []

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in df.select_dtypes(exclude="number").columns
                         if df[c].nunique() <= 30]

    # Numeric summary
    if numeric_cols:
        cells.append({"type": "code", "content": f"{df_var}.describe()"})

        cols_str = numeric_cols[:9]
        cells.append({"type": "code", "content": f"{df_var}[{cols_str}].hist(figsize=(11, 8), bins=20, color='#b8a9e0', edgecolor='white')"})
        cells.append({"type": "code", "content": "plt.tight_layout()"})
        cells.append({"type": "code", "content": "plt.show()"})

    # Categorical breakdown
    if categorical_cols:
        top_cat = categorical_cols[0]
        cells.append({"type": "code", "content": f"{df_var}['{top_cat}'].value_counts()"})
        cells.append({"type": "code", "content": f"{df_var}['{top_cat}'].value_counts().plot(kind='bar', color='#a8ddd0', edgecolor='white')"})
        cells.append({"type": "code", "content": f"plt.title('{top_cat} counts')"})
        cells.append({"type": "code", "content": "plt.ylabel('count')"})
        cells.append({"type": "code", "content": "plt.xticks(rotation=45, ha='right')"})
        cells.append({"type": "code", "content": "plt.tight_layout()"})
        cells.append({"type": "code", "content": "plt.show()"})

    # Correlation
    if len(numeric_cols) >= 2:
        cells.append({"type": "code", "content": "import seaborn as sns"})
        cells.append({"type": "code", "content": f"corr = {df_var}[{numeric_cols}].corr()"})
        cells.append({"type": "code", "content": "corr"})
        cells.append({"type": "code", "content": "plt.figure(figsize=(7, 5))"})
        cells.append({"type": "code", "content": "sns.heatmap(corr, annot=True, fmt='.2f', cmap='PuBuGn', linewidths=0.5)"})
        cells.append({"type": "code", "content": "plt.title('Correlation matrix')"})
        cells.append({"type": "code", "content": "plt.tight_layout()"})
        cells.append({"type": "code", "content": "plt.show()"})

    # Try to relate the aim to actual columns (groupby / relationship)
    mentioned_cat = next((c for c in categorical_cols if _mentions(aim, c)), None)
    mentioned_num = next((c for c in numeric_cols if _mentions(aim, c)), None)

    if mentioned_cat and numeric_cols:
        target = mentioned_num if mentioned_num and mentioned_num != mentioned_cat else numeric_cols[0]
        cells.append({"type": "code", "content": f"grouped = {df_var}.groupby('{mentioned_cat}')['{target}'].mean().sort_values(ascending=False)"})
        cells.append({"type": "code", "content": "grouped"})
        cells.append({"type": "code", "content": "grouped.plot(kind='bar', color='#ffd6c0', edgecolor='white')"})
        cells.append({"type": "code", "content": f"plt.ylabel('avg {target}')"})
        cells.append({"type": "code", "content": f"plt.title('{target} by {mentioned_cat}')"})
        cells.append({"type": "code", "content": "plt.xticks(rotation=45, ha='right')"})
        cells.append({"type": "code", "content": "plt.tight_layout()"})
        cells.append({"type": "code", "content": "plt.show()"})
    elif mentioned_num and len(numeric_cols) >= 2:
        other = next(c for c in numeric_cols if c != mentioned_num)
        cells.append({"type": "code", "content": f"plt.scatter({df_var}['{other}'], {df_var}['{mentioned_num}'], color='#d67a9c', alpha=0.7, edgecolor='white')"})
        cells.append({"type": "code", "content": f"plt.xlabel('{other}')"})
        cells.append({"type": "code", "content": f"plt.ylabel('{mentioned_num}')"})
        cells.append({"type": "code", "content": f"plt.title('{mentioned_num} vs {other}')"})
        cells.append({"type": "code", "content": "plt.tight_layout()"})
        cells.append({"type": "code", "content": "plt.show()"})

    return cells


def build_all_cells(aim: str, datasets: list[dict]) -> list[dict]:
    """
    datasets: list of {"varname", "filename", "role", "df"}
    Every dataset gets checked (shape/dtypes/head/nulls) before use. If a
    train+test pair is present, their schemas get compared before the full
    EDA runs. The full EDA (distributions/correlation/aim-targeted section)
    runs against the primary dataset: the one tagged "train" if present,
    otherwise whichever was uploaded first.
    """
    primary = next((d for d in datasets if d["role"] == "train"), datasets[0])
    test_ds = next((d for d in datasets if d["role"] == "test" and d is not primary), None)

    cells: list[dict] = []

    # Check every uploaded dataset before it gets used for anything.
    for d in datasets:
        cells.extend(basic_check_cells(d["varname"]))

    # If both a train and a test set were uploaded, verify their columns
    # actually line up before analysis proceeds.
    if test_ds is not None:
        cells.extend(schema_comparison_cells(primary["varname"], test_ds["varname"]))

    # Full EDA against the primary dataset.
    cells.extend(generate_cells(aim, primary["df"], df_var=primary["varname"]))

    return cells


def build_notebook(datasets: list[dict], cells_spec: list[dict]) -> nbformat.NotebookNode:
    nb = new_notebook()

    setup_code = (
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "%matplotlib inline"
    )
    nb.cells.append(new_code_cell(setup_code))

    # One load statement per dataset, each its own cell.
    for d in datasets:
        nb.cells.append(new_code_cell(f"{d['varname']} = pd.read_csv('{d['filename']}')"))

    for cell in cells_spec:
        if cell.get("type") == "markdown":
            nb.cells.append(new_markdown_cell(cell.get("content", "")))
        else:
            nb.cells.append(new_code_cell(cell.get("content", "")))

    return nb


def execute_notebook(nb: nbformat.NotebookNode, workdir: Path) -> nbformat.NotebookNode:
    runner = NotebookClient(
        nb,
        timeout=180,
        kernel_name="python3",
        allow_errors=True,  # capture tracebacks as output instead of aborting the run
        resources={"metadata": {"path": str(workdir)}},
    )
    runner.execute()
    return nb


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/analyze")
async def analyze(aim: str = Form(...), files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "Upload at least one CSV dataset.")

    session_id = str(uuid.uuid4())
    session_dir = STORAGE / session_id
    session_dir.mkdir(parents=True)

    datasets: list[dict] = []
    used_varnames: set[str] = set()

    for f in files:
        safe_filename = re.sub(r"[^0-9a-zA-Z_.\-]", "_", f.filename or "dataset.csv")
        dest = session_dir / safe_filename
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)

        df = load_and_validate(dest, f.filename or safe_filename)

        varname = sanitize_varname(f.filename or safe_filename)
        base, i = varname, 2
        while varname in used_varnames:
            varname = f"{base}_{i}"
            i += 1
        used_varnames.add(varname)

        datasets.append({
            "varname": varname,
            "filename": safe_filename,
            "role": detect_role(f.filename or safe_filename),
            "df": df,
        })

    cells_spec = build_all_cells(aim, datasets)
    nb = build_notebook(datasets, cells_spec)

    try:
        nb = execute_notebook(nb, session_dir)
    except Exception:
        # allow_errors=True means nbclient captures cell errors as output
        # rather than raising; this catch is just a safety net.
        pass

    nb_path = session_dir / "notebook.ipynb"
    with open(nb_path, "w", encoding="utf-8") as fp:
        nbformat.write(nb, fp)

    return JSONResponse({
        "session_id": session_id,
        "datasets": [{"filename": d["filename"], "varname": d["varname"], "role": d["role"]} for d in datasets],
        "notebook": json.loads(nbformat.writes(nb)),
    })


@app.post("/export-pdf/{session_id}")
async def export_pdf(session_id: str):
    session_dir = STORAGE / session_id
    nb_path = session_dir / "notebook.ipynb"
    if not nb_path.exists():
        raise HTTPException(404, "Session not found")

    pdf_path = session_dir / "notebook.pdf"
    exit_code = os.system(
        f'jupyter nbconvert --to webpdf --allow-chromium-download '
        f'--output notebook "{nb_path}"'
    )
    if exit_code != 0 or not pdf_path.exists():
        raise HTTPException(500, "PDF export failed. Is nbconvert + playwright/chromium installed?")

    return FileResponse(pdf_path, media_type="application/pdf", filename="notebook.pdf")


@app.get("/health")
async def health():
    return {"status": "ok"}

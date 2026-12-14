# Sales Analysis and Demand Prediction

Data cleaning, EDA, statistical tests, Linear Regression and Random Forest
on a **synthetic** sales dataset. Requires Python 3.10 or newer.

## Run in VS Code
1. Unzip, then File > Open Folder > `ds_project`.
2. Install the Python extension.
3. Open a terminal (Ctrl+`) and create an environment:

   Windows:

       python -m venv .venv
       .venv\Scripts\activate

   macOS / Linux:

       python3 -m venv .venv
       source .venv/bin/activate

4. Install and run:

       pip install -r requirements.txt
       python main.py
       python -m pytest

You can also press F5 (choose "Run pipeline") after selecting the `.venv`
interpreter with "Python: Select Interpreter".

If PowerShell blocks activation, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` first.

## Outputs
`outputs/report.md`, `model_results.csv`, `summary_statistics.csv`, `figures/`.

## Using your own data
Replace `data/raw_sales.csv` with a file using the same column names, or edit
`src/config.py`, `src/cleaning.py` and `src/eda.py` to match your columns.

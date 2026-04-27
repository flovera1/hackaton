import csv
from pathlib import Path
import pandas as pd
from jobspy import scrape_jobs

# =====================
# CONFIG
# =====================

INPUT_ROLES_PATH = " Hackaton - WD Experience.xlsx"   # ton CSV avec les rôles
ROLE_COLUMN = "role"                   # nom de la colonne contenant les rôles

OUTPUT_DIR = Path("new_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

RAW_OUTPUT_PATH = OUTPUT_DIR / "belux_raw_market_jobs.csv"
FAILED_OUTPUT_PATH = OUTPUT_DIR / "failed_searches.csv"

LOCATIONS = [
    "Belgium",
    "Brussels, Belgium",
    "Luxembourg",
]

SITES = ["linkedin"]  # garde simple pour hackathon
RESULTS_WANTED = 50


# =====================
# HELPERS
# =====================

def load_roles(file_path: str):
    df = pd.read_excel(file_path, sheet_name="Sheet2", header=2)

    print("Columns found:", df.columns.tolist())

    role_column = "Row Labels"

    if role_column not in df.columns:
        raise ValueError(f"Column '{role_column}' not found. Available columns: {df.columns.tolist()}")

    roles = (
        df[role_column]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    roles = [
        role for role in roles
        if role.lower() not in ["grand total", "total", ""]
    ]

    return roles


def load_existing_jobs() -> pd.DataFrame:
    if RAW_OUTPUT_PATH.exists():
        return pd.read_csv(RAW_OUTPUT_PATH)
    return pd.DataFrame()


def append_jobs_incrementally(new_jobs: pd.DataFrame) -> pd.DataFrame:
    existing_jobs = load_existing_jobs()

    combined = pd.concat([existing_jobs, new_jobs], ignore_index=True)

    dedup_cols = [
        col for col in ["site", "title", "company", "location", "job_url"]
        if col in combined.columns
    ]

    if dedup_cols:
        combined = combined.drop_duplicates(subset=dedup_cols)

    combined.to_csv(
        RAW_OUTPUT_PATH,
        index=False,
        quoting=csv.QUOTE_NONNUMERIC,
        encoding="utf-8-sig",
    )

    return combined


def log_failed_search(role: str, location: str, site: str, error: Exception):
    row = pd.DataFrame([{
        "role": role,
        "location": location,
        "site": site,
        "error": str(error),
    }])

    if FAILED_OUTPUT_PATH.exists():
        existing = pd.read_csv(FAILED_OUTPUT_PATH)
        row = pd.concat([existing, row], ignore_index=True)

    row.to_csv(
        FAILED_OUTPUT_PATH,
        index=False,
        quoting=csv.QUOTE_NONNUMERIC,
        encoding="utf-8-sig",
    )


# =====================
# MAIN
# =====================

roles = load_roles(INPUT_ROLES_PATH)

print(f"Loaded {len(roles)} roles from {INPUT_ROLES_PATH}")

for role in roles:
    for location in LOCATIONS:
        for site in SITES:
            print(f"\nScraping role='{role}' | location='{location}' | site='{site}'")

            try:
                jobs = scrape_jobs(
                    site_name=[site],
                    search_term=role,
                    location=location,
                    results_wanted=RESULTS_WANTED,
                    hyperlinks=True,
                )

                if jobs is None or jobs.empty:
                    print("No jobs found.")
                    continue

                jobs["searched_role"] = role
                jobs["searched_location"] = location
                jobs["source_site"] = site

                current_df = append_jobs_incrementally(jobs)

                print(f"Saved {len(jobs)} jobs.")
                print(f"Total raw jobs saved: {len(current_df)}")

            except Exception as e:
                print(f"FAILED: {role} | {location} | {site}")
                print(e)
                log_failed_search(role, location, site, e)
                continue

print("\nDone.")
print(f"Raw jobs saved to: {RAW_OUTPUT_PATH}")
print(f"Failed searches saved to: {FAILED_OUTPUT_PATH}")
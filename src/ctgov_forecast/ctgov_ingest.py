
# ctgov_ingest.py
# ---------------------------------------------
# Ingest ClinicalTrials.gov Study Fields API data.
# MVP: query epilepsy; easily broaden to neurology by passing multiple indications.
#
# Usage examples:
#   python ctgov_ingest.py --indications epilepsy --phases "Phase 3" --outdir data/raw
#   python ctgov_ingest.py --indications epilepsy "multiple sclerosis" --phases "Phase 2" "Phase 3"
#   python ctgov_ingest.py --indications epilepsy --phases "Phase 3" --min-rank 1 --max-rank 5000 --pagesize 1000
#
# Output: Parquet + CSV files under <outdir>/<indication_slug>/
# ---------------------------------------------
import argparse
import time
from typing import List, Dict, Any, Optional
import requests
import pandas as pd
from pathlib import Path
import re

API_URL = "https://clinicaltrials.gov/api/query/study_fields"

DEFAULT_FIELDS = [
    "NCTId",
    "BriefTitle",
    "Condition",
    "ConditionBrowseBranchAbbrev",
    "ConditionBrowseBranchName",
    "ConditionMeshTerm",
    "Phase",
    "OverallStatus",
    "StudyType",
    "StartDate",
    "PrimaryCompletionDate",
    "CompletionDate",
    "StudyFirstPostDate",
    "LastUpdatePostDate",
    "LeadSponsorName",
    "CollaboratorName",
    "LocationCountry",
    "LocationFacility",
    "InterventionType",
    "InterventionName",
    "Acronym",
    "EnrollmentCount",
    "EnrollmentType"
]

def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")

def build_expr(indication: str, phases: Optional[List[str]] = None) -> str:
    # Keep expr general; we will filter phases post-hoc to avoid over-restricting search.
    # This yields better recall and fewer missed studies due to metadata quirks.
    expr = f"{indication}"
    if phases:
        # Add a soft hint; quoting phases helps match exact tokens
        phase_terms = " OR ".join([f'\"{p}\"' for p in phases])
        expr = f"({expr}) AND ({phase_terms})"
    return expr

def fetch_page(expr: str, fields: List[str], min_rank: int, max_rank: int, timeout: int = 30) -> Dict[str, Any]:
    params = {
        "expr": expr,
        "fields": ",".join(fields),
        "min_rnk": min_rank,
        "max_rnk": max_rank,
        "fmt": "json",
    }
    resp = requests.get(API_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()

def fetch_all(expr: str, fields: List[str], pagesize: int = 1000, start: int = 1, stop: Optional[int] = None, sleep: float = 0.2) -> List[Dict[str, Any]]:
    results = []
    min_rank = start
    total_count = None
    while True:
        max_rank = min_rank + pagesize - 1
        if stop is not None:
            max_rank = min(max_rank, stop)
        data = fetch_page(expr, fields, min_rank, max_rank)
        sf = data.get("StudyFieldsResponse", {})
        if total_count is None:
            total_count = int(sf.get("NStudiesFound", 0))
            print(f"[INFO] NStudiesFound={total_count}")
        batch = sf.get("StudyFields", [])
        if not batch:
            break
        results.extend(batch)
        # Stop conditions
        if stop is not None and max_rank >= stop:
            break
        if max_rank >= total_count:
            break
        min_rank = max_rank + 1
        time.sleep(sleep)
    return results

def normalize_records(records: List[Dict[str, Any]]) -> pd.DataFrame:
    # The API returns lists for each field; flatten by taking joined strings
    def join_list(x):
        if isinstance(x, list):
            return "; ".join([str(i) for i in x])
        return x
    rows = []
    for rec in records:
        flat = {k: join_list(v) for k, v in rec.items()}
        rows.append(flat)
    df = pd.DataFrame(rows)
    # Ensure expected columns exist
    for col in DEFAULT_FIELDS:
        if col not in df.columns:
            df[col] = pd.NA
    # Basic cleaning
    df["Phase"] = df["Phase"].fillna("")
    df["OverallStatus"] = df["OverallStatus"].fillna("")
    return df

def filter_by_phase(df: pd.DataFrame, phases: Optional[List[str]]) -> pd.DataFrame:
    if not phases:
        return df
    pattern = "|".join([re.escape(p) for p in phases])
    mask = df["Phase"].str.contains(pattern, case=False, na=False)
    return df[mask].copy()

def main():
    parser = argparse.ArgumentParser(description="Ingest ClinicalTrials.gov Study Fields API to Parquet/CSV")
    parser.add_argument("--indications", nargs="+", required=True, help="One or more indication search terms (e.g., epilepsy 'multiple sclerosis')")
    parser.add_argument("--phases", nargs="+", default=["Phase 3"], help="Phases filter applied after fetch (default: 'Phase 3')")
    parser.add_argument("--outdir", default="data/raw", help="Output directory (default: data/raw)")
    parser.add_argument("--pagesize", type=int, default=1000, help="API page size (default: 1000)")
    parser.add_argument("--min-rank", type=int, default=1, dest="min_rank", help="API min_rnk (default: 1)")
    parser.add_argument("--max-rank", type=int, default=None, dest="max_rank", help="Optional API max_rnk upper bound")
    parser.add_argument("--sleep", type=float, default=0.2, help="Sleep between pages in seconds (default: 0.2)")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    all_frames = []
    for indication in args.indications:
        expr = build_expr(indication, args.phases)
        print(f"[INFO] Fetching for indication='{indication}' expr='{expr}'")
        records = fetch_all(expr, DEFAULT_FIELDS, pagesize=args.pagesize, start=args.min_rank, stop=args.max_rank, sleep=args.sleep)
        print(f"[INFO] Retrieved {len(records)} records for '{indication}'")
        df = normalize_records(records)
        df = filter_by_phase(df, args.phases)
        df["IndicationQuery"] = indication
        # Write outputs per indication
        slug = slugify(indication)
        target_dir = outdir / slug
        target_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = target_dir / f"ctgov_{slug}.parquet"
        csv_path = target_dir / f"ctgov_{slug}.csv"
        df.to_parquet(parquet_path, index=False)
        df.to_csv(csv_path, index=False)
        print(f"[OK] Wrote {len(df)} rows → {parquet_path} and {csv_path}")
        all_frames.append(df)

    # Combined export
    if all_frames:
        combined = pd.concat(all_frames, ignore_index=True)
        combined_path = outdir / "ctgov_combined.parquet"
        combined.to_parquet(combined_path, index=False)
        print(f"[OK] Combined dataset → {combined_path} ({len(combined)} rows)")

if __name__ == "__main__":
    main()

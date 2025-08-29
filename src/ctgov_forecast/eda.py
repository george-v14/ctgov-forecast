
# src/ctgov_forecast/eda.py
# Run quick EDA over Parquet outputs from the ingest step.
# Usage:
#   poetry run ctgov-eda --parquet data/raw/epilepsy/ctgov_epilepsy.parquet --outdir data/figures
import argparse
from pathlib import Path
import duckdb
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, help="Path to a Parquet file or glob (e.g., data/raw/*/*.parquet)")
    ap.add_argument("--outdir", default="data/figures", help="Directory to save figures")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")  # allows s3/http later if needed

    # Read parquet
    q = f"""
    SELECT
        IndicationQuery,
        Phase,
        OverallStatus,
        LeadSponsorName,
        TRY_CAST(strptime(StartDate, '%B %Y') AS DATE) as StartDate_dt,
        TRY_CAST(strptime(CompletionDate, '%B %Y') AS DATE) as CompletionDate_dt
    FROM read_parquet('{args.parquet}')
    """
    df = con.execute(q).fetch_df()

    # Basic counts
    counts_by_status = df['OverallStatus'].value_counts().sort_values(ascending=False)
    counts_by_sponsor = df['LeadSponsorName'].value_counts().head(15)

    # Plot: status distribution
    plt.figure()
    counts_by_status.plot(kind='barh')
    plt.title('Trial Status Distribution')
    plt.tight_layout()
    plt.savefig(outdir / 'status_distribution.png', dpi=200)
    plt.close()

    # Plot: top sponsors
    plt.figure()
    counts_by_sponsor.plot(kind='barh')
    plt.title('Top Sponsors (by # of trials in selection)')
    plt.tight_layout()
    plt.savefig(outdir / 'top_sponsors.png', dpi=200)
    plt.close()

    # Timeline histogram of completion dates
    plt.figure()
    df['CompletionDate_dt'].dropna().dt.to_period('M').value_counts().sort_index().plot(kind='bar')
    plt.title('Trial Completions by Month')
    plt.tight_layout()
    plt.savefig(outdir / 'completions_by_month.png', dpi=200)
    plt.close()

    print(f"[OK] Wrote figures to {outdir}")

if __name__ == "__main__":
    main()

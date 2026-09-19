"""
BOLD Portal Diatom rbcL Extractor
===================================
Downloads Bacillariophyta rbcL marker sequences from the BOLD Portal API.

API flow (3 steps):
  1. /api/query/preprocessor  → resolve taxon name to formal query triplet
  2. /api/query               → register query, get query_id token
  3. /api/documents/<id>/download → stream the data (TSV or JSON)

Usage:
  python bold_downloader.py
  python bold_downloader.py --format tsv      # default
  python bold_downloader.py --format json
  python bold_downloader.py --from-files      # skip download, use existing files
"""

import requests
import pandas as pd
from Bio import SeqIO
import sys
import io
import os
import json
import argparse
import time

# ==========================
# Configuration
# ==========================

TAXON  = "Bacillariophyta"
MARKER = "rbcl"

BASE_URL  = "https://portal.boldsystems.org"
EXTENT    = "full"          # "full" = all fields
DL_FORMAT = "tsv"           # "tsv" | "json"  (tsv = BCDM standard)

HEADERS = {
    "User-Agent": "BoldDiatomExtractor/2.0 (research script)",
    "Accept":     "application/json",
}

# ==========================
# Argument parsing
# ==========================

parser = argparse.ArgumentParser(description="Download diatom rbcL data from BOLD Portal")
parser.add_argument(
    "--format", choices=["tsv", "json"], default=DL_FORMAT,
    help="Download format (default: tsv)"
)
parser.add_argument(
    "--from-files", action="store_true",
    help="Skip download — use existing bold_raw.tsv/json and bold_all.fasta"
)
args = parser.parse_args()
DL_FORMAT = args.format

# ==========================
# Helper utilities
# ==========================

def api_get(url, label, stream=False, timeout=120):
    """GET a BOLD Portal API endpoint with error handling."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout, stream=stream)
        r.raise_for_status()
        return r
    except requests.exceptions.HTTPError as e:
        print(f"\n[ERROR] HTTP {r.status_code} for {label}")
        print(f"  URL: {url}")
        try:
            print(f"  Response: {r.text[:500]}")
        except Exception:
            pass
        sys.exit(1)
    except requests.exceptions.ConnectionError:
        print(f"\n[ERROR] Could not connect to {BASE_URL}. Check your internet connection.")
        sys.exit(1)
    except requests.exceptions.Timeout:
        print(f"\n[ERROR] Request timed out (>{timeout}s) for {label}.")
        sys.exit(1)


def stream_download(url, out_path, label, timeout=600):
    """Stream a large file to disk with a live progress indicator."""
    print(f"Downloading {label}...")
    r = api_get(url, label, stream=True, timeout=timeout)
    total   = int(r.headers.get("Content-Length", 0))
    written = 0
    start   = time.time()

    with open(out_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 256):
            if chunk:
                f.write(chunk)
                written += len(chunk)
                if total:
                    pct = written / total * 100
                    print(f"\r  {written/1e6:.1f} MB / {total/1e6:.1f} MB  ({pct:.0f}%)", end="", flush=True)
                else:
                    print(f"\r  {written/1e6:.1f} MB downloaded...", end="", flush=True)

    elapsed = time.time() - start
    print(f"\r  Done — {written/1e6:.2f} MB in {elapsed:.1f}s              ")
    return out_path


# ==================================================
# STEP 1 — Preprocessor: resolve taxon → query triplet
# ==================================================

raw_query      = f"tax:{TAXON}"
preprocessor_url = f"{BASE_URL}/api/query/preprocessor?query={raw_query}"

print(f"\n{'─'*55}")
print(f"  BOLD Portal rbcL Extractor  |  taxon: {TAXON}")
print(f"{'─'*55}\n")

if not args.from_files:
    print("[1/3] Resolving taxon name via preprocessor...")
    r1 = api_get(preprocessor_url, "preprocessor")
    pre = r1.json()

    if "successful_terms" not in pre or not pre["successful_terms"]:
        print(f"\n[ERROR] Taxon '{TAXON}' not recognised by BOLD.")
        print(f"  Response: {pre}")
        sys.exit(1)

    formal_query = pre["successful_terms"][0]["matched"]
    print(f"  Matched: '{TAXON}'  →  '{formal_query}'")

    # ==================================================
    # STEP 2 — Register query, get query_id token
    # ==================================================

    print("\n[2/3] Registering query with BOLD Portal...")
    query_url = f"{BASE_URL}/api/query?query={formal_query}&extent={EXTENT}"
    r2 = api_get(query_url, "query")
    q  = r2.json()

    query_id = q.get("query_id")
    if not query_id:
        print(f"\n[ERROR] No query_id returned. Response: {q}")
        sys.exit(1)

    limit = q.get("extent_limit")
    if limit is not None:
        print(f"  [!] Record count exceeds API limit. Only {limit:,} records will be returned.")
        print(f"      For the full dataset email: support@boldsystems.org")

    print(f"  Query ID: {query_id}")

    # ==================================================
    # STEP 3A — Peek at first record to confirm data shape
    # ==================================================

    peek_url = f"{BASE_URL}/api/documents/{query_id}"
    r_peek = api_get(peek_url, "document peek")
    peek = r_peek.json()
    if "data" in peek and peek["data"]:
        first = peek["data"][0]
        print(f"  First record: processid={first.get('processid')} | "
              f"species={first.get('species')} | "
              f"marker={first.get('marker_code', first.get('marker_codes', '?'))}")

    # ==================================================
    # STEP 3B — Download full dataset
    # ==================================================

    print(f"\n[3/3] Downloading full dataset (format={DL_FORMAT})...")
    download_url = (
        f"{BASE_URL}/api/documents/{query_id}/download?format={DL_FORMAT}"
    )

    out_ext  = "tsv" if DL_FORMAT in ("tsv", "tsv_dwc") else "json"
    raw_path = f"bold_raw.{out_ext}"

    stream_download(download_url, raw_path, f"full {DL_FORMAT} dataset")
    print(f"  Saved: {raw_path}")

else:
    # --from-files mode: find whichever raw file exists
    raw_path = None
    for candidate in ("bold_raw.tsv", "bold_raw.json"):
        if os.path.exists(candidate):
            raw_path = candidate
            print(f"--from-files: using existing {raw_path}")
            break
    if raw_path is None:
        print("[ERROR] No bold_raw.tsv or bold_raw.json found. Run without --from-files first.")
        sys.exit(1)

# ==========================
# Parse downloaded metadata
# ==========================

print(f"\nParsing {raw_path}...")

if raw_path.endswith(".json"):
    with open(raw_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # BCDM JSON: top-level list or {"data": [...]}
    if isinstance(data, list):
        df = pd.DataFrame(data)
    elif "data" in data:
        df = pd.DataFrame(data["data"])
    else:
        df = pd.json_normalize(data)
else:
    df = pd.read_csv(
        raw_path,
        sep="\t",
        low_memory=False,
        on_bad_lines="warn",
        encoding="utf-8",
    )

print(f"  Total records loaded: {len(df):,}")
print(f"  Columns ({len(df.columns)}): {df.columns.tolist()[:10]} ...")

# ==========================
# Find marker column
# ==========================

marker_candidates = [
    "marker_code", "markercode", "marker_codes",
    "marker code", "marker", "markercodes",
]

marker_col = None
for col in df.columns:
    if col.lower().strip() in marker_candidates:
        marker_col = col
        break

if marker_col is None:
    print(f"\n[ERROR] Marker column not found. All columns: {df.columns.tolist()}")
    sys.exit(1)

print(f"  Marker column: '{marker_col}'")
print(f"  Unique markers: {sorted(df[marker_col].dropna().unique())[:20]}")

# ==========================
# Filter rbcL records
# ==========================

rbcl_mask = (
    df[marker_col]
    .astype(str)
    .str.lower()
    .str.contains(MARKER, na=False)
)
rbcl_df = df[rbcl_mask].copy()

print(f"\n  rbcL records: {len(rbcl_df):,}")

if len(rbcl_df) == 0:
    print(f"\n[WARNING] No records matched marker='{MARKER}'.")
    print(f"  Tip: Check the marker values above — it may be 'rbcL' or 'rbcL-a'.")
    sys.exit(1)

rbcl_df.to_csv("bold_rbcl_metadata.csv", index=False)
print("  Saved: bold_rbcl_metadata.csv")

# ==========================
# Find sequence column
# ==========================

# In BCDM format, sequences are in the 'nuc' or 'nucleotides' column

seq_candidates = ["nuc", "nucleotides", "sequence", "sequences"]
seq_col = None
for col in rbcl_df.columns:
    if col.lower().strip() in seq_candidates:
        seq_col = col
        break

if seq_col:
    print(f"\n  Sequence column found: '{seq_col}'")
    print(f"  Extracting sequences directly from metadata (no separate FASTA needed)...")

    id_col = None
    for cname in ["processid", "process_id", "record_id"]:
        if cname in rbcl_df.columns:
            id_col = cname
            break

    species_col = None
    for cname in ["species", "identification", "taxon"]:
        if cname in rbcl_df.columns:
            species_col = cname
            break

    with open("bold_rbcl.fasta", "w", encoding="utf-8") as fasta_out:
        count = 0
        for _, row in rbcl_df.iterrows():
            seq = str(row.get(seq_col, "")).strip().upper()
            if not seq or seq in ("NAN", "NONE", ""):
                continue
            pid     = str(row.get(id_col, f"seq_{count}")).strip()
            species = str(row.get(species_col, "")).strip().replace(" ", "_") if species_col else ""
            header  = f">{pid}|{species}" if species else f">{pid}"
            fasta_out.write(f"{header}\n{seq}\n")
            count += 1

    print(f"\n✓ Saved {count:,} rbcL sequences → bold_rbcl.fasta")

else:
    # Sequence column not in metadata — need separate FASTA download
    print(f"\n  No sequence column in TSV — sequences are in the FASTA download.")
    print(f"  (The BCDM TSV download includes sequences in the 'nuc' column;")
    print(f"   if missing, re-download with --format json or check your extent setting.)")

    # Find process ID column for cross-referencing
    id_col = None
    for cname in ["processid", "process_id", "record_id"]:
        if cname in rbcl_df.columns:
            id_col = cname
            break

    if id_col:
        wanted_ids = set(rbcl_df[id_col].astype(str))
        print(f"  {len(wanted_ids):,} rbcL process IDs saved for FASTA filtering.")

        if os.path.exists("bold_all.fasta"):
            print("  Filtering bold_all.fasta...")
            with open("bold_all.fasta", "r", encoding="utf-8", errors="replace") as f:
                fasta_text = f.read()
            records  = list(SeqIO.parse(io.StringIO(fasta_text), "fasta"))
            filtered = [r for r in records if r.id.split("|")[0] in wanted_ids]
            SeqIO.write(filtered, "bold_rbcl.fasta", "fasta")
            print(f"\n✓ Saved {len(filtered):,} rbcL sequences → bold_rbcl.fasta")
        else:
            print("\n  bold_all.fasta not found — skipping FASTA output.")
            print("  The metadata CSV still has all rbcL records.")

# ==========================
# Summary
# ==========================

print(f"\n{'─'*55}")
print(f"  Output files:")
print(f"    {raw_path:<30}  ← full BOLD metadata download")
print(f"    bold_rbcl_metadata.csv            ← rbcL records only")
if os.path.exists("bold_rbcl.fasta"):
    import os as _os
    sz = _os.path.getsize("bold_rbcl.fasta")
    print(f"    bold_rbcl.fasta                   ← rbcL sequences ({sz/1e6:.2f} MB)")
print(f"{'─'*55}")
print(f"\nDone.")
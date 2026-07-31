import pandas as pd

# ==========================================================
# Input files
# ==========================================================

GENBANK_FILE = "genbank_rbcl_dataset_clean.csv"
BOLD_FILE = "bold_rbcl_clean.csv"

OUTPUT_FILE = "merged_rbcl_clean.csv"

# ==========================================================
# Load datasets
# ==========================================================

print("Loading datasets...")

genbank = pd.read_csv(GENBANK_FILE)
bold = pd.read_csv(BOLD_FILE)

print(f"GenBank records : {len(genbank):,}")
print(f"BOLD records    : {len(bold):,}")

# ==========================================================
# Merge
# ==========================================================

merged = pd.concat([genbank, bold], ignore_index=True)

print(f"\nMerged records : {len(merged):,}")

# ==========================================================
# Duplicate Report
# ==========================================================

dup_accession = merged["Accession"].duplicated().sum()

dup_sequence = merged["Sequence"].duplicated().sum()

dup_species_sequence = merged.duplicated(
    subset=["Species", "Sequence"]
).sum()

print("\n========== DUPLICATE REPORT ==========")
print(f"Duplicate Accessions       : {dup_accession:,}")
print(f"Duplicate Sequences        : {dup_sequence:,}")
print(f"Duplicate Species+Sequence : {dup_species_sequence:,}")

# ==========================================================
# Remove duplicate DNA sequences
# ==========================================================

merged = merged.drop_duplicates(
    subset="Sequence",
    keep="first"
).reset_index(drop=True)

print("\n========== AFTER DEDUPLICATION ==========")
print(f"Remaining sequences : {len(merged):,}")
print(f"Unique species      : {merged['Species'].nunique():,}")
print(f"Unique genera       : {merged['Genus'].nunique():,}")

# ==========================================================
# Sort
# ==========================================================

merged = merged.sort_values(
    ["Species", "Accession"]
).reset_index(drop=True)

# ==========================================================
# Save
# ==========================================================

merged.to_csv(OUTPUT_FILE, index=False)

print(f"\nSaved as: {OUTPUT_FILE}")
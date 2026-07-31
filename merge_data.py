import pandas as pd

OLD = "merged_rbcl_clean.csv"
FRENCH = "french_rbcl_standard.csv"
OUTPUT = "merged_with_french.csv"

# -----------------------------------------
# Load
# -----------------------------------------

old = pd.read_csv(OLD)
fr = pd.read_csv(FRENCH)

# -----------------------------------------
# Ensure same columns
# -----------------------------------------

required = [
    "Accession",
    "Species",
    "Genus",
    "Kingdom",
    "Phylum",
    "Class",
    "Order",
    "Family",
    "Length",
    "Sequence",
    "N_fraction",
]

for col in required:
    if col not in fr.columns:
        fr[col] = pd.NA

fr = fr[required]
old = old[required]

# -----------------------------------------
# Merge
# -----------------------------------------

merged = pd.concat([old, fr], ignore_index=True)

print(f"Sequences before deduplication: {len(merged):,}")

# -----------------------------------------
# Remove duplicate accessions
# -----------------------------------------

before = len(merged)

merged = merged.drop_duplicates(subset="Accession")

acc_removed = before - len(merged)

# -----------------------------------------
# Remove duplicate sequences
# -----------------------------------------

before = len(merged)

merged = merged.drop_duplicates(subset="Sequence")

seq_removed = before - len(merged)

# -----------------------------------------
# Check conflicting labels
# -----------------------------------------

conflicts = (
    merged.groupby("Sequence")["Species"]
          .nunique()
)

conflicts = conflicts[conflicts > 1]

# -----------------------------------------
# Save
# -----------------------------------------

merged = merged.sort_values(["Species", "Accession"])

merged.to_csv(OUTPUT, index=False)

# -----------------------------------------
# Report
# -----------------------------------------

print("\n========== SUMMARY ==========")
print(f"Duplicate accessions removed : {acc_removed:,}")
print(f"Duplicate sequences removed  : {seq_removed:,}")
print(f"Conflicting sequences        : {len(conflicts):,}")

print("\n========== FINAL DATASET ==========")
print(f"Sequences : {len(merged):,}")
print(f"Species   : {merged['Species'].nunique():,}")
print(f"Genera    : {merged['Genus'].nunique():,}")

print("Duplicates within previous:")
print(len(old) - old["Sequence"].nunique())

print("Duplicates within French:")
print(len(fr) - fr["Sequence"].nunique())

common = len(set(old["Sequence"]) & set(fr["Sequence"]))

print("Duplicates between datasets:")
print(common)

print(f"\nSaved to {OUTPUT}")
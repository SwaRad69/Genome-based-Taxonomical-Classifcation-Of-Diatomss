import pandas as pd

# ==========================
# INPUT / OUTPUT
# ==========================

INPUT_FILE = "diatom_rbcl_dataset.csv"
OUTPUT_FILE = "diatom_rbcl_dataset_clean.csv"

# Minimum acceptable sequence length
MIN_LENGTH = 400

# Maximum fraction of ambiguous bases allowed
MAX_N_PERCENT = 0.05      # 5%

# ==========================
# LOAD
# ==========================

df = pd.read_csv(INPUT_FILE)

print("="*50)
print("Original Dataset")
print("="*50)
print(f"Records : {len(df)}")

# ==========================
# Remove duplicate accession
# ==========================

df = df.drop_duplicates(subset="Accession")

print(f"After accession duplicates : {len(df)}")

# ==========================
# Remove duplicate Species + Sequence
# ==========================

df = df.drop_duplicates(subset=["Species", "Sequence"])

print(f"After Species+Sequence duplicates : {len(df)}")

# ==========================
# Standardize sequence
# ==========================

df["Sequence"] = (
    df["Sequence"]
    .astype(str)
    .str.upper()
    .str.replace(" ", "", regex=False)
)

# ==========================
# Keep only DNA bases
# ==========================

VALID = set("ATGCN")

df = df[
    df["Sequence"].apply(
        lambda x: set(x).issubset(VALID)
    )
]

print(f"After invalid characters : {len(df)}")

# ==========================
# Recalculate length
# ==========================

df["Length"] = df["Sequence"].str.len()

# ==========================
# Remove very short sequences
# ==========================

df = df[df["Length"] >= MIN_LENGTH]

print(f"After length filter : {len(df)}")

# ==========================
# Remove sequences with many Ns
# ==========================

df["N_fraction"] = (
    df["Sequence"].str.count("N")
    / df["Length"]
)

df = df[df["N_fraction"] <= MAX_N_PERCENT]

print(f"After ambiguous-base filter : {len(df)}")

# ==========================
# Remove exact duplicate sequences
# ==========================

df = df.drop_duplicates(subset=["Species", "Sequence"])

print(f"After exact sequence duplicates : {len(df)}")

# ==========================
# Sort
# ==========================

df = df.sort_values(
    ["Species", "Length"]
).reset_index(drop=True)

# ==========================
# Save
# ==========================

df.to_csv(OUTPUT_FILE, index=False)

print("="*50)
print("Cleaning Complete")
print("="*50)
print(f"Final records : {len(df)}")
print(f"Saved to : {OUTPUT_FILE}")
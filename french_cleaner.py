import pandas as pd

# ==========================
# SETTINGS
# ==========================

INPUT = "french.xlsx"
OUTPUT = "french_rbcl_clean.csv"

MIN_LENGTH = 400
MAX_N_FRAC = 0.05

VALID = set("ACGTNRYKMSWBDHV")

print("Loading French database...")

df = pd.read_excel(INPUT)

print(f"Original records : {len(df):,}")

# ===================================================
# Rename columns
# ===================================================

df = df.rename(columns={
    "Sequence ID": "Accession",
    "Sequence": "Sequence",
    "Species": "Species",
    "Amplified region": "Marker"
})

# ===================================================
# Keep only rbcL
# ===================================================

df = df[df["Marker"].str.lower() == "rbcl"]

print(f"After rbcL filter : {len(df):,}")

# ===================================================
# Remove missing values
# ===================================================

df = df.dropna(subset=["Species", "Sequence"])

df["Species"] = df["Species"].astype(str).str.strip()
df["Sequence"] = df["Sequence"].astype(str).str.strip()

df = df[
    (df["Species"] != "") &
    (df["Sequence"] != "")
]

print(f"After removing empty rows : {len(df):,}")

# ===================================================
# Remove uncertain taxonomy
# ===================================================

bad_patterns = [
    r"\bsp\.",
    r"\bcf\.",
    r"\baff\.",
    r"\bcomplex\b",
    r"uncultured",
    r"environmental",
    r"unknown"
]

mask = ~df["Species"].str.lower().str.contains(
    "|".join(bad_patterns),
    regex=True,
    na=False
)

df = df[mask]

print(f"After taxonomy cleaning : {len(df):,}")

# ===================================================
# Clean DNA sequence
# ===================================================

df["Sequence"] = (
    df["Sequence"]
      .str.upper()
      .str.replace(r"\s+", "", regex=True)
)

# ===================================================
# Sequence length
# ===================================================

df["Length"] = df["Sequence"].str.len()

df = df[df["Length"] >= MIN_LENGTH]

print(f"After length filter : {len(df):,}")

# ===================================================
# Remove invalid characters
# ===================================================

df = df[
    df["Sequence"].apply(lambda x: set(x).issubset(VALID))
]

print(f"After invalid base filter : {len(df):,}")

# ===================================================
# N fraction
# ===================================================

df["N_fraction"] = (
    df["Sequence"].str.count("N")
    / df["Length"]
)

df = df[df["N_fraction"] <= MAX_N_FRAC]

print(f"After ambiguity filter : {len(df):,}")

# ===================================================
# Extract genus
# ===================================================

df["Genus"] = df["Species"].str.split().str[0]

# ===================================================
# Add missing taxonomy columns
# ===================================================

df["Kingdom"] = pd.NA
df["Phylum"] = pd.NA
df["Class"] = pd.NA
df["Order"] = pd.NA
df["Family"] = pd.NA

# Optional but recommended
df["Source"] = "FrenchDB"

# ===================================================
# Arrange columns
# ===================================================

final = df[
    [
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
        "Source"
    ]
].copy()

final = final.sort_values(
    ["Species", "Accession"]
).reset_index(drop=True)

# ===================================================
# Save
# ===================================================

final.to_csv(OUTPUT, index=False)

print("\n========== FINAL DATASET ==========")
print(f"Sequences : {len(final):,}")
print(f"Species   : {final['Species'].nunique():,}")
print(f"Genera    : {final['Genus'].nunique():,}")

print(f"\nSaved to {OUTPUT}")
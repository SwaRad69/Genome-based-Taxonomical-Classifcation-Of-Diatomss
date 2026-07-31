import pandas as pd

INPUT = "bold_raw.tsv"
OUTPUT = "bold_rbcl_clean.csv"

MIN_LENGTH = 400
MAX_N_FRAC = 0.05

VALID = set("ACGTNRYKMSWBDHV")

print("Loading dataset...")

df = pd.read_csv(INPUT, sep="\t", low_memory=False)

print(f"Original records: {len(df):,}")

# ---------------------------------------------------
# Keep only rbcL
# ---------------------------------------------------

df = df[df["marker_code"].str.lower() == "rbcl"]

print(f"After rbcL filter: {len(df):,}")

# ---------------------------------------------------
# Keep only identified species
# ---------------------------------------------------

df = df.dropna(subset=["species", "nuc"])

df = df[df["species"].str.strip() != ""]
df = df[df["nuc"].str.strip() != ""]

# ---------------------------------------------------
# Remove uncertain or non-species identifications
# ---------------------------------------------------

bad_patterns = [
    r"\bsp\.",            # e.g. "Eunotia sp.", "Nitzschia sp. (in: diatoms)"
    r"\bcf\.",            # e.g. "Navicula cf. cryptocephala"
    r"\baff\.",           # e.g. "Gomphonema aff. parvulum"
    r"\bcomplex\b",       # e.g. "Pinnularia borealis complex"
    r"uncultured",
    r"environmental",
    r"unknown"
]

mask = ~df["species"].str.lower().str.contains(
    "|".join(bad_patterns),
    regex=True,
    na=False
)

df = df[mask]

print(f"After taxonomy cleaning: {len(df):,}")

# ---------------------------------------------------
# Clean sequences
# ---------------------------------------------------

df["nuc"] = (
    df["nuc"]
    .str.upper()
    .str.replace(r"\s+", "", regex=True)
)

# Length

df["Length"] = df["nuc"].str.len()

df = df[df["Length"] >= MIN_LENGTH]

print(f"After length filter: {len(df):,}")

# Valid bases

df = df[
    df["nuc"].apply(lambda x: set(x).issubset(VALID))
]

print(f"After invalid base filter: {len(df):,}")

# N fraction

df["N_fraction"] = df["nuc"].str.count("N") / df["Length"]

df = df[df["N_fraction"] <= MAX_N_FRAC]

print(f"After ambiguity filter: {len(df):,}")

# ---------------------------------------------------
# Rename columns to match GenBank
# ---------------------------------------------------

df = df.rename(
    columns={
        "processid": "Accession",
        "species": "Species",
        "genus": "Genus",
        "kingdom": "Kingdom",
        "phylum": "Phylum",
        "class": "Class",
        "order": "Order",
        "family": "Family",
        "nuc": "Sequence"
    }
)

# ---------------------------------------------------
# Keep exactly the GenBank columns
# ---------------------------------------------------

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
    ]
].copy()

final = final.sort_values(
    ["Species", "Accession"]
).reset_index(drop=True)

final.to_csv(OUTPUT, index=False)

print("\n========== FINAL DATASET ==========")
print(f"Sequences : {len(final):,}")
print(f"Species   : {final['Species'].nunique():,}")
print(f"Genera    : {final['Genus'].nunique():,}")

print(f"\nSaved to {OUTPUT}")
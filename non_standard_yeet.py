import pandas as pd

INPUT = "french_rbcl_clean_diatoms.csv"
OUTPUT = "french_rbcl_standard.csv"

REMOVED_NON_DIATOMS = "removed_non_diatoms.csv"
REMOVED_NONSTANDARD = "removed_nonstandard.csv"

df = pd.read_csv(INPUT)

print(f"Original sequences : {len(df):,}")

# ============================================================
# Remove confirmed non-diatoms
# ============================================================

REMOVE_SPECIES = [
    "Azolla rubra",
    "Bangia atropurpurea",
    "Chilomonas paramecium",
    "Danthonia intermedia",
    "Dinobryon sociale",
    "Mougeotia transeaui",
    "Pinus pinea",
    "Quercus monimotricha",
    "Quercus robur",
    "Solanum lycopersicum",
    "Spirogyra gracilis",
    "Ulothrix zonata",
    "Zea mays",
    "Zygnema aplanosporum"
]

non_diatoms = df[df["Species"].isin(REMOVE_SPECIES)].copy()

df = df[~df["Species"].isin(REMOVE_SPECIES)]

non_diatoms.to_csv(REMOVED_NON_DIATOMS, index=False)

# ============================================================
# Remove non-standard species names
# ============================================================

BAD_PATTERNS = [
    r"\bsp\b",
    r"\bgroup\b",
    r"\blineage\b",
    r"complex",
    r"/",
    r"\bcf\b",
    r"\baff\b"
]

pattern = "|".join(BAD_PATTERNS)

nonstandard = df[
    df["Species"].str.contains(
        pattern,
        case=False,
        regex=True,
        na=False
    )
].copy()

df = df[
    ~df["Species"].str.contains(
        pattern,
        case=False,
        regex=True,
        na=False
    )
]

nonstandard.to_csv(REMOVED_NONSTANDARD, index=False)

# ============================================================
# Save cleaned dataset
# ============================================================

df.to_csv(OUTPUT, index=False)

# ============================================================
# Report
# ============================================================

print("\n========== REMOVAL SUMMARY ==========")

print(f"Non-diatom sequences removed        : {len(non_diatoms):,}")
print(f"Non-diatom species removed          : {non_diatoms['Species'].nunique():,}")

print(f"Non-standard sequences removed      : {len(nonstandard):,}")
print(f"Non-standard species removed        : {nonstandard['Species'].nunique():,}")

print("\nNon-standard species removed:")

for s in sorted(nonstandard["Species"].unique()):
    print(" -", s)

print("\n========== FINAL DATASET ==========")

print(f"Sequences : {len(df):,}")
print(f"Species   : {df['Species'].nunique():,}")
print(f"Genera    : {df['Genus'].nunique():,}")

print(f"\nSaved cleaned dataset      : {OUTPUT}")
print(f"Saved non-diatoms          : {REMOVED_NON_DIATOMS}")
print(f"Saved non-standard labels  : {REMOVED_NONSTANDARD}")
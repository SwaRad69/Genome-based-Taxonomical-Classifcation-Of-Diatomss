import pandas as pd

INPUT = "french_rbcl_clean.csv"

OUTPUT_CLEAN = "french_rbcl_clean_diatoms.csv"
OUTPUT_REMOVED = "removed_non_diatoms.csv"

# --------------------------------------------------
# Genera known NOT to be diatoms
# --------------------------------------------------

NON_DIATOM_GENERA = [
    "Azolla",
    "Bangia",
    "Bolidomonas",
    "Chara",
    "Mougeotia",
    "Pinus",
    "Pseudictyota",
    "Quercus",
    "Ralfsiella",
    "Solanum",
    "Spirogyra",
    "Trigonium",
    "Ulothrix",
    "Zea",
    "Zygnema"
]

# --------------------------------------------------

df = pd.read_csv(INPUT)

pattern = r"^(" + "|".join(NON_DIATOM_GENERA) + r")\b"

mask = df["Species"].str.contains(
    pattern,
    case=False,
    regex=True,
    na=False
)

removed = df[mask].copy()
clean = df[~mask].copy()

# Save files
removed.to_csv(OUTPUT_REMOVED, index=False)
clean.to_csv(OUTPUT_CLEAN, index=False)

# --------------------------------------------------

print("========== SUMMARY ==========")
print(f"Original sequences : {len(df):,}")
print(f"Removed sequences  : {len(removed):,}")
print(f"Remaining sequences: {len(clean):,}")

print("\nRemoved species:\n")

for sp in sorted(removed["Species"].unique()):
    print(sp)

print(f"\nClean dataset saved to: {OUTPUT_CLEAN}")
print(f"Removed records saved to: {OUTPUT_REMOVED}")
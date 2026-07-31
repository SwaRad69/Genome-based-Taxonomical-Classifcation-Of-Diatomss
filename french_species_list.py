import pandas as pd

INPUT = "french_rbcl_clean_diatoms.csv"
OUTPUT = "french_species_list.csv"

# Load cleaned dataset
df = pd.read_csv(INPUT)

# Extract unique species
species = (
    df["Species"]
    .dropna()
    .astype(str)
    .str.strip()
    .sort_values()
    .drop_duplicates()
    .reset_index(drop=True)
)

# Save
species.to_frame(name="Species").to_csv(OUTPUT, index=False)

print("========== SPECIES SUMMARY ==========")
print(f"Total sequences : {len(df):,}")
print(f"Unique species  : {len(species):,}")

print("\nFirst 20 species:")
print(species.head(20).to_string(index=False))

print(f"\nSpecies list saved as: {OUTPUT}")
import pandas as pd

# ==========================================================
# INPUT
# ==========================================================

INPUT_CSV = "diatom_rbcl_dataset_clean.csv"

# ==========================================================
# LOAD DATA
# ==========================================================

df = pd.read_csv(INPUT_CSV)

# ==========================================================
# FUNCTION
# ==========================================================

def filter_dataset(dataframe, min_sequences, output_file):

    species_counts = dataframe["Species"].value_counts()

    valid_species = species_counts[
        species_counts >= min_sequences
    ].index

    filtered = dataframe[
        dataframe["Species"].isin(valid_species)
    ].copy()

    filtered.to_csv(output_file, index=False)

    print("=" * 50)
    print(f"Minimum sequences/species : {min_sequences}")
    print(f"Species retained          : {filtered['Species'].nunique()}")
    print(f"Total sequences retained  : {len(filtered)}")
    print(f"Saved to                  : {output_file}")

# ==========================================================
# CREATE DATASETS
# ==========================================================

filter_dataset(
    df,
    min_sequences=5,
    output_file="diatom_rbcl_min5.csv"
)

filter_dataset(
    df,
    min_sequences=10,
    output_file="diatom_rbcl_min10.csv"
)

filter_dataset(
    df,
    min_sequences=20,
    output_file="diatom_rbcl_min20.csv"
)

print("\nDone!")
import pandas as pd

INPUT_FILE = "merged_rbcl_clean.csv"

print("Loading dataset...")
df = pd.read_csv(INPUT_FILE)

print(f"\nTotal sequences : {len(df):,}")
print(f"Total species   : {df['Species'].nunique():,}")

# ----------------------------------------------------
# Species counts
# ----------------------------------------------------

species_counts = (
    df["Species"]
    .value_counts()
    .rename_axis("Species")
    .reset_index(name="Count")
)

species_counts.to_csv("species_counts.csv", index=False)

print("\nTop 20 most abundant species:\n")
print(species_counts.head(20))

# ----------------------------------------------------
# Create filtered datasets
# ----------------------------------------------------

thresholds = [5, 10, 20]

for threshold in thresholds:

    valid_species = species_counts[
        species_counts["Count"] >= threshold
    ]["Species"]

    subset = df[df["Species"].isin(valid_species)]

    output = f"merged_rbcl_min{threshold}.csv"
    subset.to_csv(output, index=False)

    print(f"\nMinimum {threshold} sequences/species")
    print(f"Sequences : {len(subset):,}")
    print(f"Species   : {subset['Species'].nunique():,}")
    print(f"Saved as  : {output}")

print("\nDone.")
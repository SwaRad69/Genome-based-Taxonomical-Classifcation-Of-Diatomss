import pandas as pd

INPUT = "merged_with_french.csv"
OUTPUT = "species_counts.csv"

df = pd.read_csv(INPUT)

species_counts = (
    df.groupby("Species")
      .size()
      .reset_index(name="Sequence_Count")
      .sort_values(
          by=["Sequence_Count", "Species"],
          ascending=[False, True]
      )
)

species_counts.to_csv(OUTPUT, index=False)

print(f"Total species : {len(species_counts):,}")
print(f"Saved to {OUTPUT}")

print("\nTop 20 species:")
print(species_counts.head(20))
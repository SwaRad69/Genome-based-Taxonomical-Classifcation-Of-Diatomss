import pandas as pd

INPUT = "merged_with_french.csv"

df = pd.read_csv(INPUT)

thresholds = [5, 10, 20]

for t in thresholds:

    # Count sequences per species
    counts = df["Species"].value_counts()

    # Keep only species meeting threshold
    keep_species = counts[counts >= t].index

    filtered = df[df["Species"].isin(keep_species)].copy()

    output = f"merged_min{t}.csv"
    filtered.to_csv(output, index=False)

    print(f"\n========== MIN {t} ==========")
    print(f"Species   : {filtered['Species'].nunique():,}")
    print(f"Genera    : {filtered['Genus'].nunique():,}")
    print(f"Sequences : {len(filtered):,}")
    print(f"Saved as  : {output}")
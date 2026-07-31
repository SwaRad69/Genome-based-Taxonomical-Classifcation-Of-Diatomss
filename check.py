import pandas as pd

df = pd.read_csv("merged_with_french.csv")

print("Rows:", len(df))
print("Unique accessions:", df["Accession"].nunique())
print("Unique sequences:", df["Sequence"].nunique())

print("Duplicate accessions:", len(df) - df["Accession"].nunique())
print("Duplicate sequences:", len(df) - df["Sequence"].nunique())
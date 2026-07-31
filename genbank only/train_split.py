import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================================
# INPUT
# ==========================================================

INPUT_CSV = "diatom_rbcl_min10.csv"

# ==========================================================
# LOAD DATA
# ==========================================================

df = pd.read_csv(INPUT_CSV)

print(f"Total sequences : {len(df)}")
print(f"Species         : {df['Species'].nunique()}")

# ==========================================================
# TRAIN (70%) / TEMP (30%)
# ==========================================================

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["Species"],
    random_state=42,
)

# ==========================================================
# VALIDATION (15%) / TEST (15%)
# ==========================================================

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["Species"],
    random_state=42,
)

# ==========================================================
# SAVE
# ==========================================================

train_df.to_csv("train.csv", index=False)
val_df.to_csv("val.csv", index=False)
test_df.to_csv("test.csv", index=False)

# ==========================================================
# SUMMARY
# ==========================================================

print("\n==============================")
print("Split Summary")
print("==============================")

print(f"Train      : {len(train_df)}")
print(f"Validation : {len(val_df)}")
print(f"Test       : {len(test_df)}")

print("\nSpecies in Train :", train_df["Species"].nunique())
print("Species in Val   :", val_df["Species"].nunique())
print("Species in Test  :", test_df["Species"].nunique())

print("\nSaved:")
print("  train.csv")
print("  val.csv")
print("  test.csv")
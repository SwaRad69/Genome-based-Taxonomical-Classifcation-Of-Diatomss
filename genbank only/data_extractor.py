from Bio import SeqIO
import pandas as pd
from tqdm import tqdm

# ==========================================================
# INPUT / OUTPUT
# ==========================================================

GENBANK_FILE = "diatom_rbcl_all_records.gb"
OUTPUT_CSV = "diatom_rbcl_dataset.csv"

# ==========================================================
# STORAGE
# ==========================================================

rows = []

total_records = 0
rbcl_found = 0
no_rbcl = 0

# ==========================================================
# PARSE GENBANK
# ==========================================================

for record in tqdm(SeqIO.parse(GENBANK_FILE, "genbank")):

    total_records += 1

    accession = record.id
    species = record.annotations.get("organism", "")
    taxonomy = record.annotations.get("taxonomy", [])

    genus = species.split()[0] if species else ""

    kingdom = taxonomy[0] if len(taxonomy) > 0 else ""
    phylum = taxonomy[1] if len(taxonomy) > 1 else ""
    class_name = taxonomy[2] if len(taxonomy) > 2 else ""
    order = taxonomy[3] if len(taxonomy) > 3 else ""
    family = taxonomy[4] if len(taxonomy) > 4 else ""

    found = False

    # Look for rbcL gene
    for feature in record.features:

        if feature.type != "gene":
            continue

        gene = feature.qualifiers.get("gene", [""])[0].lower()

        if gene != "rbcl":
            continue

        sequence = str(feature.extract(record.seq))

        rows.append({
            "Accession": accession,
            "Species": species,
            "Genus": genus,
            "Kingdom": kingdom,
            "Phylum": phylum,
            "Class": class_name,
            "Order": order,
            "Family": family,
            "Length": len(sequence),
            "Sequence": sequence
        })

        rbcl_found += 1
        found = True
        break

    if not found:
        no_rbcl += 1

# ==========================================================
# SAVE
# ==========================================================

df = pd.DataFrame(rows)

df.to_csv(OUTPUT_CSV, index=False)

# ==========================================================
# SUMMARY
# ==========================================================

print("\n========== SUMMARY ==========")
print(f"Total GenBank records : {total_records}")
print(f"rbcL extracted        : {rbcl_found}")
print(f"No rbcL annotation    : {no_rbcl}")
print(f"Dataset saved to      : {OUTPUT_CSV}")
from Bio import Entrez
from tqdm import tqdm
import time
import os
import ssl
import urllib.request

try:
    import truststore  # Uses OS trust store (works well behind corporate proxies)
except ImportError:
    truststore = None

try:
    import certifi
except ImportError:
    certifi = None


def configure_https_for_entrez() -> None:
    """Configure urllib HTTPS verification for Entrez requests."""
    if os.environ.get("NCBI_INSECURE_SSL", "").strip().lower() in {"1", "true", "yes"}:
        ssl._create_default_https_context = ssl._create_unverified_context
        print("Warning: insecure SSL mode enabled via NCBI_INSECURE_SSL.")
        return

    if truststore is not None:
        truststore.inject_into_ssl()
        return

    if certifi is not None:
        context = ssl.create_default_context(cafile=certifi.where())
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=context))
        urllib.request.install_opener(opener)
        return

    # Keep default behavior if no SSL helper package is available.
    print("Warning: neither truststore nor certifi is installed; using default SSL settings.")


configure_https_for_entrez()

# ==========================================================
# REQUIRED
# ==========================================================
Entrez.email = "hebbarks05@gmail.com"      # Replace with your email
# Entrez.api_key = "YOUR_API_KEY"            # Optional but recommended

# ==========================================================
# YOUR QUERY
# ==========================================================
query = (
    '"Bacillariophyta"[Organism] AND '
    'rbcL[All Fields] AND '
    '(protists[filter] AND biomol_genomic[PROP] '
    'AND ddbj_embl_genbank[filter] '
    'AND is_nuccore[filter] '
    'AND chloroplast[filter])'
)

print("Searching NCBI...")

# Search ALL matching records
search = Entrez.esearch(
    db="nucleotide",
    term=query,
    retmax=100000,          # Large enough for all results
    usehistory="y"
)

results = Entrez.read(search)
search.close()

count = int(results["Count"])
webenv = results["WebEnv"]
query_key = results["QueryKey"]

print(f"Found {count} records.")

batch_size = 200

with open("diatom_rbcl_all_records.gb", "w") as outfile:

    for start in tqdm(range(0, count, batch_size)):

        fetch = Entrez.efetch(
            db="nucleotide",
            rettype="gb",
            retmode="text",
            retstart=start,
            retmax=batch_size,
            webenv=webenv,
            query_key=query_key
        )

        outfile.write(fetch.read())
        fetch.close()

        time.sleep(0.34)

print("Finished downloading all records.")
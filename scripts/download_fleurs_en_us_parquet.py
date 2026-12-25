import os
from huggingface_hub import hf_hub_download

token = open(r"C:\Users\PowerX\.cache\huggingface\token", encoding="utf-8").read().strip()
os.environ["HF_TOKEN"] = token
for split in ["train", "validation", "test"]:
    fn = f"parquet-data/en_us/{split}-00000-of-00001.parquet"
    p = hf_hub_download(repo_id="google/fleurs", filename=fn, repo_type="dataset")
    print(split, "->", p, os.path.getsize(p) / 1e6, "MB")

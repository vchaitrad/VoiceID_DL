import os
from huggingface_hub import HfApi, hf_hub_download

token = open(r"C:\Users\PowerX\.cache\huggingface\token", encoding="utf-8").read().strip()
os.environ["HF_TOKEN"] = token
api = HfApi()
files = api.list_repo_files(repo_id="google/fleurs", repo_type="dataset")
en_tsv = [f for f in files if "/en_us/" in f and f.endswith(".tsv")]
print(en_tsv)
for f in en_tsv:
    p = hf_hub_download(repo_id="google/fleurs", filename=f, repo_type="dataset")
    print("got", f, os.path.getsize(p))

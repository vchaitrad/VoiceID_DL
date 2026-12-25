import os
from huggingface_hub import HfApi

token = open(r"C:\Users\PowerX\.cache\huggingface\token", encoding="utf-8").read().strip()
os.environ["HF_TOKEN"] = token
api = HfApi()
for repo in ["facebookresearch/fleurs", "facebook/fleurs"]:
    try:
        files = api.list_repo_files(repo_id=repo, repo_type="dataset")
        print("REPO", repo, "files:", len(files))
        en = [f for f in files if "/en/" in f]
        print("EN count", len(en))
        for f in en[:40]:
            print("  ", f)
        break
    except Exception as e:
        print("repo", repo, "failed:", type(e).__name__, str(e)[:100])

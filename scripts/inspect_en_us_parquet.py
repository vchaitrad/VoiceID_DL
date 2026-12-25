import os
import pyarrow.parquet as pq

root = r"C:\Users\PowerX\.cache\huggingface\hub\datasets--google--fleurs"
files = []
for dp, dn, fn in os.walk(root):
    for f in fn:
        if "en_us" in f and f.endswith(".parquet"):
            files.append(os.path.join(dp, f))
print("files:", files)
for f in files:
    pf = pq.ParquetFile(f)
    print("==", os.path.basename(f), "rows", pf.metadata.num_rows)
    t = pf.read_row_group(0)
    rows = t.slice(0, 2).to_pylist()
    for r in rows:
        for k, v in r.items():
            if isinstance(v, dict):
                print(k, "dict keys:", list(v.keys()))
            else:
                print(k, "=", str(v)[:100])
    break

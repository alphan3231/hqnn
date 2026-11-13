"""List Kaggle dataset files (metadata only, no download). Never prints credentials."""
import base64
import json
import os
import sys
import urllib.request

API = "https://www.kaggle.com/api/v1"


def _auth() -> str:
    path = os.path.expanduser("~/.kaggle/kaggle.json")
    with open(path) as f:
        cred = json.load(f)
    raw = f"{cred['username']}:{cred['key']}".encode()
    return "Basic " + base64.b64encode(raw).decode()


def list_files(ref: str):
    owner, slug = ref.split("/")
    names, token = [], ""
    while True:
        url = f"{API}/datasets/list/{owner}/{slug}?pageSize=200"
        if token:
            url += f"&pageToken={token}"
        req = urllib.request.Request(url, headers={"Authorization": _auth()})
        with urllib.request.urlopen(req) as r:
            data = json.load(r)
        files = data.get("datasetFiles") or []
        if not files:
            break
        names += [(f["name"], f["totalBytes"]) for f in files]
        token = data.get("nextPageToken") or ""
        if not token or not data.get("hasNextPageToken"):
            break
    return names


def main(ref, mode="summary"):
    names = list_files(ref)
    print(f"{ref}: {len(names)} files, total {sum(s for _, s in names)/1e9:.2f} GB")
    if mode == "summary":
        tops = {}
        for n, s in names:
            key = n.split("/")[0] if "/" in n else n
            tops[key] = tops.get(key, 0) + 1
        for k, v in sorted(tops.items(), key=lambda kv: -kv[1]):
            print(f"  {k:40s} {v:>7d}")
        print("  -- root-level non-waveform files:")
        for n, s in names:
            if "/" not in n:
                print(f"     {n:40s} {s:>12d}")
    else:
        for n, s in names:
            print(n, s)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "summary")

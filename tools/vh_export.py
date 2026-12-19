"""Pull Visible Human data for the build-a-neck playground out of the R2 bucket into export/.

Step 1 (this version): map what the viewer loads (index.html, info.json files, scripts),
so the neck slab range can be picked precisely in step 2.
"""
import json, os, re, urllib.request, urllib.parse

BASE = "https://pub-4d0a5e2b933a4e5a85afd2760c09c248.r2.dev/"
OUT = "export/meta"
os.makedirs(OUT, exist_ok=True)
seen, log = {}, []


def get(rel):
    url = urllib.parse.urljoin(BASE, rel)
    if url in seen:
        return seen[url]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36", "Accept": "*/*"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        log.append(f"200 {len(data):>10} {url}")
    except Exception as e:
        data = None
        log.append(f"ERR {e} {url}")
    seen[url] = data
    if data is not None and len(data) < 5_000_000:
        name = url[len(BASE):].replace("/", "__") or "root"
        open(os.path.join(OUT, name), "wb").write(data)
    return data


html = (get("index.html") or b"").decode("utf8", "replace")
refs = set(re.findall(r"""["'`]([^"'`\s<>]+\.(?:json|js|mjs|txt|csv))["'`]""", html))
dirs = set(re.findall(r"""["'`]([A-Za-z0-9_\-]+/)["'`]""", html)) | {"", "head/", "neck/", "face/", "female/", "male/"}
for d in sorted(dirs):
    refs.add(d + "info.json")
for r in sorted(refs):
    get(r)
# follow json files one level: any string ending in .json
for url, data in list(seen.items()):
    if data and url.endswith(".json"):
        try:
            j = json.loads(data)
        except Exception:
            continue
        rel_dir = url[len(BASE):].rsplit("/", 1)[0] + "/" if "/" in url[len(BASE):] else ""
        for s in set(re.findall(r'"([^"\s]+\.json)"', data.decode("utf8", "replace"))):
            get(rel_dir + s)
open(os.path.join(OUT, "_log.txt"), "w").write("\n".join(log) + "\n")
print("\n".join(log))

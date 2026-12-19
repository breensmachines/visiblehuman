"""Pull the Visible Human Female face & neck block out of the R2 brick store into export/,
as plain axial JPEG slices plus a meta.json, for the build-a-neck playground.

Brick format (vhp-bricks-1, see index.html): L{level}/{bz}_{by}_{bx}.webp, each an atlas of
(brick + 2*apron)^3 voxels, one z-slice per tile, atlasCols tiles per row.
"""
import base64, io, json, os, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

BASE = "https://pub-4d0a5e2b933a4e5a85afd2760c09c248.r2.dev/data/"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"}
# Face & neck region box from the viewer (mm from volume origin), trimmed to skull base .. ~T3
BOX_MIN = np.array([245.8, 47.5, 150.0])
BOX_MAX = np.array([433.1, 296.5, 354.5])
WANT_SPACING = 0.6


def get(rel):
    req = urllib.request.Request(urllib.parse.urljoin(BASE, rel), headers=UA)
    for _ in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:
            err = e
    raise err


info = json.loads(get("info.json"))
os.makedirs("export/meta", exist_ok=True)
json.dump(info, open("export/meta/data__info.json", "w"), indent=1)
try:
    open("export/meta/data__regions.json", "wb").write(get("regions.json"))
except Exception:
    pass

B, A, cols = info["brick"], info["apron"], info["atlasCols"]
S = B + 2 * A
li = min(range(len(info["levels"])), key=lambda i: abs(info["levels"][i]["spacing"][0] - WANT_SPACING))
L = info["levels"][li]
sp = np.array(L["spacing"])
nb = L["bricks"]
bits = base64.b64decode(L["empty"])
def empty(bx, by, bz):
    i = (bz * nb[1] + by) * nb[0] + bx
    return (bits[i >> 3] >> (i & 7)) & 1

v0 = np.floor(BOX_MIN / sp).astype(int)
v1 = np.minimum(np.ceil(BOX_MAX / sp).astype(int), np.array(L["size"]))
b0, b1 = v0 // B, (v1 - 1) // B
vol = np.zeros((v1[2] - v0[2], v1[1] - v0[1], v1[0] - v0[0], 3), np.uint8)  # z, y, x, rgb
jobs = [(bx, by, bz) for bz in range(b0[2], b1[2] + 1) for by in range(b0[1], b1[1] + 1)
        for bx in range(b0[0], b1[0] + 1) if not empty(bx, by, bz)]
print("level", li, "spacing", sp, "voxels", v1 - v0, "bricks", len(jobs), flush=True)


def fetch(j):
    bx, by, bz = j
    img = np.asarray(Image.open(io.BytesIO(get(f"L{li}/{bz}_{by}_{bx}.{info['image']}"))).convert("RGB"))
    return j, img


with ThreadPoolExecutor(16) as ex:
    for (bx, by, bz), img in ex.map(fetch, jobs):
        for z in range(B):
            zz = z + A
            tile = img[(zz // cols) * S:(zz // cols) * S + S, (zz % cols) * S:(zz % cols) * S + S]
            blk = tile[A:A + B, A:A + B]  # [y, x]
            gz, gy, gx = bz * B + z, by * B, bx * B
            z0 = gz - v0[2]
            if not (0 <= z0 < vol.shape[0]):
                continue
            ys, xs = slice(max(gy, v0[1]), min(gy + B, v1[1])), slice(max(gx, v0[0]), min(gx + B, v1[0]))
            if ys.start >= ys.stop or xs.start >= xs.stop:
                continue
            vol[z0, ys.start - v0[1]:ys.stop - v0[1], xs.start - v0[0]:xs.stop - v0[0]] = \
                blk[ys.start - gy:ys.stop - gy, xs.start - gx:xs.stop - gx]

out = f"export/female_neck_L{li}"
os.makedirs(out, exist_ok=True)
for z in range(vol.shape[0]):
    Image.fromarray(vol[z]).save(f"{out}/z{z:04d}.jpg", quality=90)
json.dump({"source": "Visible Human Project Female (US National Library of Medicine), via the breensmachines R2 brick store",
           "level": li, "spacing_mm": sp.tolist(), "origin_mm": (v0 * sp).tolist(), "voxel_origin": v0.tolist(),
           "shape_zyx": list(vol.shape[:3]), "orientation": info.get("orientation"),
           "files": "z####.jpg, axial, first file = most superior"}, open(f"{out}/meta.json", "w"), indent=1)
print("wrote", vol.shape, out)

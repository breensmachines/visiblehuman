"""Pull a block of the Visible Human Female out of the R2 brick store into export/,
as axial JPEG slices (anterior up) plus meta.json.

Brick format (vhp-bricks-1, see index.html): L{level}/{bz}_{by}_{bx}.webp, each an atlas of
(brick + 2*apron)^3 voxels, one z-slice per tile, atlasCols tiles per row.
"""
import base64, gc, io, json, os, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

BASE = "https://pub-4d0a5e2b933a4e5a85afd2760c09c248.r2.dev/data/"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"}
# Neck block at full resolution (level 0, 0.33 mm), voxel box [x0,x1) [y0,y1) [z0,z1), every ZSTEP-th slice
LEVEL, ZSTEP = 0, 2
V0 = np.array([540, 0, 120]); V1 = np.array([1540, 1000, 1200])   # brow to AP window, full neck/face/upper chest
OUT = "export/female_headneck_L0"


def get(rel):
    req = urllib.request.Request(urllib.parse.urljoin(BASE, rel), headers=UA)
    import time
    for k in range(12):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:
            err = e
            time.sleep(min(60, 2 ** k) if getattr(e, 'code', 0) == 429 else 1)
    raise err


info = json.loads(get("info.json"))
B, A, cols = info["brick"], info["apron"], info["atlasCols"]
S = B + 2 * A
L = info["levels"][LEVEL]
nb = L["bricks"]
bits = base64.b64decode(L["empty"])
def empty(bx, by, bz):
    i = (bz * nb[1] + by) * nb[0] + bx
    return (bits[i >> 3] >> (i & 7)) & 1

zs = list(range(V0[2], V1[2], ZSTEP))
zi = {z: k for k, z in enumerate(zs)}
vol = np.zeros((len(zs), V1[1] - V0[1], V1[0] - V0[0], 3), np.uint8)
b0, b1 = V0 // B, (V1 - 1) // B
jobs = [(bx, by, bz) for bz in range(b0[2], b1[2] + 1) for by in range(b0[1], b1[1] + 1)
        for bx in range(b0[0], b1[0] + 1) if not empty(bx, by, bz)]
print("bricks", len(jobs), "slices", len(zs), "shape", vol.shape, flush=True)


def fetch(j):
    bx, by, bz = j
    return j, np.asarray(Image.open(io.BytesIO(get(f"L{LEVEL}/{bz}_{by}_{bx}.{info['image']}"))).convert("RGB"))


done = 0
with ThreadPoolExecutor(6) as ex:
    for (bx, by, bz), img in ex.map(fetch, jobs):
        for z in range(B):
            gz = bz * B + z
            if gz not in zi: continue
            zz = z + A
            tile = img[(zz // cols) * S:(zz // cols) * S + S, (zz % cols) * S:(zz % cols) * S + S][A:A + B, A:A + B]
            gy, gx = by * B, bx * B
            ys = slice(max(gy, V0[1]), min(gy + B, V1[1])); xs = slice(max(gx, V0[0]), min(gx + B, V1[0]))
            if ys.start >= ys.stop or xs.start >= xs.stop: continue
            vol[zi[gz], ys.start - V0[1]:ys.stop - V0[1], xs.start - V0[0]:xs.stop - V0[0]] = \
                tile[ys.start - gy:ys.stop - gy, xs.start - gx:xs.stop - gx]
        done += 1
        if done % 50 == 0: print(done, flush=True)

os.makedirs(OUT, exist_ok=True)
H, W = vol.shape[1], vol.shape[2]
sheets = []
for k0 in range(0, len(zs), 4):
    S = np.zeros((2 * H, 2 * W, 3), np.uint8)
    for k in range(k0, min(k0 + 4, len(zs))):
        i = k - k0
        S[(i // 2) * H:(i // 2 + 1) * H, (i % 2) * W:(i % 2 + 1) * W] = vol[k][::-1]   # flip so anterior is up
    fn = f"ax_{k0 // 4:03d}.jpg"; Image.fromarray(S).save(f"{OUT}/{fn}", quality=86); sheets.append(fn)
json.dump({"source": "Visible Human Project Female (US National Library of Medicine), via the breensmachines R2 brick store",
           "level": LEVEL, "spacing_mm": [0.33, 0.33, 0.33 * ZSTEP], "voxel_box_L0": [V0.tolist(), V1.tolist()], "zstep": ZSTEP,
           "sheets": sheets, "per": 4, "cols": 2, "slice_wh": [W, H], "files": "ax_###.jpg: 2x2 sheets of axial slices, first = most superior; anterior up; patient right on the left"},
          open(f"{OUT}/meta.json", "w"), indent=1)
print("wrote", vol.shape)

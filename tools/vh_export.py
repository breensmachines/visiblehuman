"""Pull a block of the Visible Human Female out of the R2 brick store into export/,
as axial JPEG sheets (8 slices each, anterior up) plus meta.json. Streams one brick layer
(64 slices) at a time so memory stays small.

Brick format (vhp-bricks-1, see index.html): L{level}/{bz}_{by}_{bx}.webp, each an atlas of
(brick + 2*apron)^3 voxels, one z-slice per tile, atlasCols tiles per row.
"""
import base64, io, json, os, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

BASE = "https://pub-4d0a5e2b933a4e5a85afd2760c09c248.r2.dev/data/"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"}
LEVEL = 0                                                     # native 0.33 mm, every slice
V0 = np.array([540, 0, 120]); V1 = np.array([1540, 1000, 1200])   # brow to AP window
OUT = "export/female_headneck_native"
PER, COLS = 8, 2


def get(rel):
    req = urllib.request.Request(urllib.parse.urljoin(BASE, rel), headers=UA)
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
L = info["levels"][LEVEL]; nb = L["bricks"]; bits = base64.b64decode(L["empty"])
def empty(bx, by, bz):
    i = (bz * nb[1] + by) * nb[0] + bx
    return (bits[i >> 3] >> (i & 7)) & 1

W, H, NZ = V1[0] - V0[0], V1[1] - V0[1], V1[2] - V0[2]
os.makedirs(OUT, exist_ok=True)
b0, b1 = V0 // B, (V1 - 1) // B
pending = []   # slices waiting to fill a sheet
sheets = []

def flush(force=False):
    while len(pending) >= PER or (force and pending):
        chunk = pending[:PER]; del pending[:PER]
        Sh = np.zeros((((PER + COLS - 1) // COLS) * H, COLS * W, 3), np.uint8)
        for i, sl in enumerate(chunk):
            Sh[(i // COLS) * H:(i // COLS + 1) * H, (i % COLS) * W:(i % COLS + 1) * W] = sl[::-1]   # anterior up
        fn = f"ax_{len(sheets):03d}.jpg"; Image.fromarray(Sh).save(f"{OUT}/{fn}", quality=88); sheets.append(fn)

def fetch(j):
    bx, by, bz = j
    return j, np.asarray(Image.open(io.BytesIO(get(f"L{LEVEL}/{bz}_{by}_{bx}.{info['image']}"))).convert("RGB"))

with ThreadPoolExecutor(6) as ex:
    for bz in range(b0[2], b1[2] + 1):
        z_lo, z_hi = max(bz * B, V0[2]), min(bz * B + B, V1[2])
        layer = np.zeros((z_hi - z_lo, H, W, 3), np.uint8)
        jobs = [(bx, by, bz) for by in range(b0[1], b1[1] + 1) for bx in range(b0[0], b1[0] + 1) if not empty(bx, by, bz)]
        for (bx, by, _bz), img in ex.map(fetch, jobs):
            gy, gx = by * B, bx * B
            ys = slice(max(gy, V0[1]), min(gy + B, V1[1])); xs = slice(max(gx, V0[0]), min(gx + B, V1[0]))
            if ys.start >= ys.stop or xs.start >= xs.stop: continue
            for gz in range(z_lo, z_hi):
                zz = gz - bz * B + A
                tile = img[(zz // cols) * S:(zz // cols) * S + S, (zz % cols) * S:(zz % cols) * S + S][A:A + B, A:A + B]
                layer[gz - z_lo, ys.start - V0[1]:ys.stop - V0[1], xs.start - V0[0]:xs.stop - V0[0]] = \
                    tile[ys.start - gy:ys.stop - gy, xs.start - gx:xs.stop - gx]
        pending.extend(list(layer)); flush()
        print("layer", bz, "sheets", len(sheets), flush=True)
flush(True)
json.dump({"source": "Visible Human Project Female (US National Library of Medicine), via the breensmachines R2 brick store",
           "level": LEVEL, "spacing_mm": [0.33, 0.33, 0.33], "voxel_box_L0": [V0.tolist(), V1.tolist()], "nz": int(NZ),
           "sheets": sheets, "per": PER, "cols": COLS, "slice_wh": [int(W), int(H)],
           "files": "ax_###.jpg: 2x4 sheets of axial slices, first = most superior; anterior up; patient right on the left"},
          open(f"{OUT}/meta.json", "w"), indent=1)
print("done", len(sheets))

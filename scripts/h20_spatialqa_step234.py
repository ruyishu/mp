#!/usr/bin/env python
import os, sys, time, subprocess
M = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
ROOT = M + "/data/images/SpatialQA"

print("[STEP 2] Running zoe_gen.py on H20 GPU...", time.ctime(), flush=True)
r1 = subprocess.run(["/tmp/mp_env/bin/python", "-u", M + "/scripts/zoe_gen.py"], cwd="/tmp")
print("[STEP 2] zoe_gen rc =", r1.returncode, time.ctime(), flush=True)
if r1.returncode != 0:
    sys.exit(r1.returncode)

print("[STEP 3] Running rewrite_parquet_paths.py...", flush=True)
r2 = subprocess.run(["/tmp/mp_env/bin/python", "-u", M + "/scripts/rewrite_parquet_paths.py", "spatialqa"], cwd="/tmp")
print("[STEP 3] rewrite rc =", r2.returncode, flush=True)

eval_link_dir = M + "/MARS/data/images"
os.makedirs(eval_link_dir, exist_ok=True)
sq_link = os.path.join(eval_link_dir, "SpatialQA")
if not os.path.lexists(sq_link):
    os.symlink(ROOT, sq_link)
    print("[STEP 3] symlinked", sq_link, "->", ROOT, flush=True)

print("[STEP 4] Final verification...", flush=True)
import pandas as pd, numpy as np
from PIL import Image
for ds in ["ocrvqa", "nuscenes", "llvip", "spatialqa"]:
    for sp in ["train", "test"]:
        pq = f"{M}/data/MARS/rl_data_local/{ds}/{sp}.parquet"
        if not os.path.exists(pq):
            print(f"MISSING {pq}", flush=True)
            continue
        df = pd.read_parquet(pq)
        ok = sum(1 for ims in df["images"] if all(os.path.isfile(im["path"]) and os.path.getsize(im["path"]) > 0 for im in ims))
        print(f"PARQUET {ds}/{sp}: {ok}/{len(df)}", flush=True)

for dsub in ["sa1b_d", "kitti_d", "2d3ds_d"]:
    dpath = f"{ROOT}/rl/{dsub}"
    fs = sorted(os.listdir(dpath)) if os.path.isdir(dpath) else []
    bad = 0
    for f in fs[:30]:
        try:
            arr = np.array(Image.open(os.path.join(dpath, f)))
            if arr.dtype != np.uint16 or arr.ndim != 2 or arr.max() == 0:
                bad += 1
        except Exception:
            bad += 1
    print(f"DEPTH {dsub}: count={len(fs)} sample_bad={bad}", flush=True)

print("ALL_DONE_100PCT", time.ctime(), flush=True)

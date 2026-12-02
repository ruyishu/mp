#!/usr/bin/env python
import os, sys, time, zipfile, tarfile, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import hf_hub_download

os.environ.pop("HF_TOKEN", None)
os.environ["HF_HOME"] = "/tmp/hf_auth"
os.environ["HF_ENDPOINT"] = "https://huggingface.co"

M = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
ROOT = M + "/data/images/SpatialQA"
DL = "/tmp/sq_h20_dl"
os.makedirs(DL, exist_ok=True)

need_by_sub = {"2d3ds": set(), "kitti": set(), "sa1b": set()}
for line in open(M + "/data/spatialqa_needed.txt"):
    p = line.strip()
    if not p:
        continue
    parts = p.split("/")
    if parts[0] == "rl" and parts[1] in need_by_sub:
        need_by_sub[parts[1]].add(parts[2])

for sub in need_by_sub:
    os.makedirs(f"{ROOT}/rl/{sub}", exist_ok=True)
    print(f"NEED {sub}: {len(need_by_sub[sub])}", flush=True)

ARCHIVES = [
    ("2d3ds.zip", "2d3ds"),
    ("kitti.zip", "kitti"),
    ("sa1b-1.tar", "sa1b"),
    ("sa1b-2.tar", "sa1b"),
    ("sa1b-3.tar", "sa1b"),
    ("sa1b-4.tar", "sa1b"),
]

def dl_and_extract(fname, sub):
    t0 = time.time()
    out_dir = f"{ROOT}/rl/{sub}"
    want = need_by_sub[sub]
    print(f"[START] {fname} -> {sub}", flush=True)
    local_path = None
    for attempt in range(1, 6):
        try:
            local_path = hf_hub_download(
                repo_id="RussRobin/SpatialQA",
                repo_type="dataset",
                filename=fname,
                local_dir=DL,
                endpoint="https://huggingface.co",
            )
            break
        except Exception as e:
            print(f"[RETRY {attempt}] {fname}: {e}", flush=True)
            time.sleep(10 * attempt)
    if not local_path:
        raise RuntimeError(f"Failed to download {fname}")
    t1 = time.time()
    ext = 0
    if fname.endswith(".zip"):
        with zipfile.ZipFile(local_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                bn = os.path.basename(info.filename)
                if bn in want:
                    dst = os.path.join(out_dir, bn)
                    if os.path.exists(dst) and os.path.getsize(dst) > 0:
                        continue
                    tmp = dst + ".tmp"
                    with zf.open(info, "r") as src, open(tmp, "wb") as out:
                        shutil.copyfileobj(src, out)
                    os.replace(tmp, dst)
                    ext += 1
    else:
        with tarfile.open(local_path, "r:*") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                bn = os.path.basename(m.name)
                if bn in want:
                    dst = os.path.join(out_dir, bn)
                    if os.path.exists(dst) and os.path.getsize(dst) > 0:
                        continue
                    tmp = dst + ".tmp"
                    with tf.extractfile(m) as src, open(tmp, "wb") as out:
                        shutil.copyfileobj(src, out)
                    os.replace(tmp, dst)
                    ext += 1
    print(f"[DONE] {fname}: dl {t1-t0:.1f}s, extract {time.time()-t1:.1f}s, new_files={ext}", flush=True)
    return fname, ext

with ThreadPoolExecutor(max_workers=3) as ex:
    futs = [ex.submit(dl_and_extract, fn, sub) for fn, sub in ARCHIVES]
    for fut in as_completed(futs):
        fut.result()

for sub, want in need_by_sub.items():
    have = sum(1 for bn in want if os.path.isfile(f"{ROOT}/rl/{sub}/{bn}") and os.path.getsize(f"{ROOT}/rl/{sub}/{bn}") > 0)
    print(f"[RGB CHECK] {sub}: {have}/{len(want)}", flush=True)

print("[STEP 2] Running zoe_gen.py on H20 GPU...", flush=True)
r1 = subprocess.run(["/tmp/mp_env/bin/python", "-u", M + "/scripts/zoe_gen.py"], cwd="/tmp")
print("[STEP 2] zoe_gen rc =", r1.returncode, flush=True)
if r1.returncode != 0:
    sys.exit(r1.returncode)

print("[STEP 3] Running rewrite_parquet_paths.py...", flush=True)
r2 = subprocess.run(["/tmp/mp_env/bin/python", "-u", M + "/scripts/rewrite_parquet_paths.py", "spatialqa"], cwd="/tmp")
print("[STEP 3] rewrite rc =", r2.returncode, flush=True)

# Ensure SpatialBench eval symlinks under MARS/data/images/SpatialQA if needed
eval_link_dir = M + "/MARS/data/images"
os.makedirs(eval_link_dir, exist_ok=True)
sq_link = os.path.join(eval_link_dir, "SpatialQA")
if not os.path.lexists(sq_link):
    os.symlink(ROOT, sq_link)
    print("[STEP 3] symlinked", sq_link, "->", ROOT, flush=True)

print("[STEP 4] Final verification...", flush=True)
import pandas as pd
from PIL import Image
import numpy as np
for ds in ["ocrvqa", "nuscenes", "llvip", "spatialqa"]:
    for sp in ["train", "test"]:
        pq = f"{M}/data/MARS/rl_data_local/{ds}/{sp}.parquet"
        if not os.path.exists(pq):
            print(f"MISSING {pq}", flush=True)
            continue
        df = pd.read_parquet(pq)
        ok = 0
        for ims in df["images"]:
            if all(os.path.isfile(im["path"]) and os.path.getsize(im["path"]) > 0 for im in ims):
                ok += 1
        print(f"PARQUET {ds}/{sp}: {ok}/{len(df)}", flush=True)

for dsub in ["sa1b_d", "kitti_d", "2d3ds_d"]:
    dpath = f"{ROOT}/rl/{dsub}"
    fs = sorted(os.listdir(dpath)) if os.path.isdir(dpath) else []
    bad = 0
    for f in fs[:20]:
        try:
            arr = np.array(Image.open(os.path.join(dpath, f)))
            if arr.dtype != np.uint16 or arr.ndim != 2 or arr.max() == 0:
                bad += 1
        except Exception:
            bad += 1
    print(f"DEPTH {dsub}: count={len(fs)} sample_bad={bad}", flush=True)

print("ALL_DONE_100PCT", time.ctime(), flush=True)

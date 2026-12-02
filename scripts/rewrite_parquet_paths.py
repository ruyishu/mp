#!/usr/bin/env python
"""Rewrite MARS rl_data image paths to local files under mp/data/images.
Originals in data/MARS/rl_data are untouched; output -> data/MARS/rl_data_local/<ds>/{train,test}.parquet
Matching: longest unique path-suffix (up to 3 components) within the dataset's local image root."""
import os,sys,collections,pandas as pd
M="/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
ROOTS={"ocrvqa":f"{M}/data/images/M4","nuscenes":f"{M}/data/images/sel/nuscenes","llvip":f"{M}/data/images/sel/LLVIP","spatialqa":f"{M}/data/images/SpatialQA"}
HINT={"ocrvqa":"OCR-VQA","nuscenes":"nuscenes"}
def build_index(root,hint=None):
    idx=collections.defaultdict(list)
    for dp,_,fs in os.walk(root):
        if hint and hint not in dp: continue
        for f in fs:
            p=os.path.join(dp,f); parts=p.split("/")
            for k in (1,2,3): idx["/".join(parts[-k:])].append(p)
    return idx
def resolve(idx,old):
    parts=old.split("/")
    for k in (3,2,1):
        c=idx.get("/".join(parts[-k:]),[])
        if len(c)==1: return c[0]
    return None
ds_list=sys.argv[1:] or list(ROOTS)
for ds in ds_list:
    root=ROOTS[ds]
    if not os.path.isdir(root): print(ds,"SKIP no local images at",root); continue
    idx=build_index(root,HINT.get(ds)); print(ds,"indexed keys",len(idx),flush=True)
    for split in ("train","test"):
        src=f"{M}/data/MARS/rl_data/{ds}/{split}.parquet"; d=pd.read_parquet(src)
        new_imgs=[]; ok_rows=0; miss=[]
        for ims in d["images"]:
            row=[]; ok=True
            for im in ims:
                p=resolve(idx,im["path"])
                if p is None or not os.path.isfile(p) or os.path.getsize(p)==0: ok=False; miss.append(im["path"]); p=im["path"]
                row.append({"bytes":None,"path":p})
            ok_rows+=ok; new_imgs.append(row)
        d["images"]=new_imgs
        out=f"{M}/data/MARS/rl_data_local/{ds}/{split}.parquet"; os.makedirs(os.path.dirname(out),exist_ok=True)
        d.to_parquet(out)
        print(f"{ds}/{split}: rows={len(d)} fully_local={ok_rows} ({100*ok_rows/len(d):.1f}%) missing_imgs={len(miss)} ex={miss[:2]} -> {out}",flush=True)

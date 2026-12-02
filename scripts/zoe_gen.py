#!/usr/bin/env python
"""Generate SpatialQA depth maps (sa1b_d/kitti_d/2d3ds_d) like SpatialBot zoe.py:
ZoeD_NK (HF Intel/zoedepth-nyu-kitti), flip-aug + padding as infer_pil, depth at original (H,W),
depth*1000 -> mm, clipped to [0,65535], uint16 16-bit PNG."""
import os,sys,time,glob,numpy as np,torch
from PIL import Image
from transformers import ZoeDepthForDepthEstimation, ZoeDepthImageProcessor
M="/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"; ROOT=M+"/data/images/SpatialQA"; MODEL=M+"/models/zoedepth-nyu-kitti"
need=[l.strip() for l in open(M+"/data/spatialqa_needed.txt") if l.strip()]
jobs=[]
for p in need:
    s=p.split("/")
    if s[0]=="rl" and s[1] in ("sa1b_d","kitti_d","2d3ds_d"):
        stem=os.path.splitext(s[2])[0]; sub=s[1][:-2]
        c=[f for f in glob.glob(f"{ROOT}/rl/{sub}/{stem}.*")]
        jobs.append((c[0] if len(c)==1 else None, f"{ROOT}/{p}"))
if len(sys.argv)>1 and sys.argv[1]=="test": jobs=[(a,b.replace("/rl/","/zoe_test/")) for a,b in jobs if a][:int(sys.argv[2])]
miss=[b for a,b in jobs if a is None]; print("jobs",len(jobs),"rgb missing",len(miss),flush=True)
proc=ZoeDepthImageProcessor.from_pretrained(MODEL); model=ZoeDepthForDepthEstimation.from_pretrained(MODEL).cuda().eval()
t0=time.time(); done=0; over=0; tot=0
for rgb,out in jobs:
    if rgb is None or (os.path.exists(out) and os.path.getsize(out)>0): continue
    img=Image.open(rgb).convert("RGB"); W,H=img.size
    inp=proc(images=img,return_tensors="pt").to("cuda")
    with torch.no_grad():
        o=model(**inp); of=model(pixel_values=torch.flip(inp.pixel_values,dims=[3]))
    d=proc.post_process_depth_estimation(o,source_sizes=[(H,W)],target_sizes=[(H,W)],outputs_flipped=of,do_remove_padding=True)[0]["predicted_depth"]
    d=d.float().cpu().numpy()*1000.0
    over+=int((d>65535).sum()); tot+=d.size
    a=np.clip(d,0,65535).astype(np.uint16)
    os.makedirs(os.path.dirname(out),exist_ok=True); tmp=out+".tmp.png"
    Image.fromarray(a).save(tmp); os.replace(tmp,out); done+=1
    if done%100==0: print("done",done,round(time.time()-t0),"s",flush=True)
print("GEN_DONE",done,"in",round(time.time()-t0),"s; clipped px frac",over/max(tot,1),flush=True)

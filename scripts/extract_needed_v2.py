
import os,json,glob,zipfile,time,pandas as pd
from concurrent.futures import ThreadPoolExecutor
import threading,sys
TL=threading.local()
M="/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
def need(ds,qname):
    ps=[]
    for f in glob.glob(f"{M}/data/MARS/rl_data/{ds}/*.parquet"):
        for ims in pd.read_parquet(f)["images"]: ps+=[im["path"] for im in ims]
    q=json.load(open(f"{M}/MARS/data/questions/{qname}"))
    s=json.dumps(q)
    import re; ps+=re.findall(r'"(data/images/[^"]+)"',s)
    return ps
JOBS=[("nuscenes","nuscenes_eval.json",f"{M}/data/raw/M4/nuscenes.zip",f"{M}/data/images/sel/nuscenes"),
      ("llvip","llvip_eval.json",f"{M}/data/raw/LLVIP/LLVIP.zip",f"{M}/data/images/sel/LLVIP")]
for ds,qn,zp,out in [j for j in JOBS if j[0] in sys.argv[1:]]:
    ps=need(ds,qn); z=zipfile.ZipFile(zp); names=[n for n in z.namelist() if not n.endswith("/")]
    idx={}
    for n in names:
        parts=n.split("/")
        for k in (1,2,3): idx.setdefault("/".join(parts[-k:]),[]).append(n)
    want=set(); unres=0
    for p in ps:
        parts=p.split("/"); hit=None
        for k in (3,2,1):
            c=idx.get("/".join(parts[-k:]),[])
            if len(c)==1: hit=c[0]; break
        if hit: want.add(hit)
        else: unres+=1
    print(ds,"refs",len(ps),"unique members",len(want),"unresolved",unres,"zip files",len(names),"ex",list(want)[:2],flush=True)
    def one(n):
        dst=os.path.join(out,n)
        if os.path.exists(dst) and os.path.getsize(dst)>0: return
        os.makedirs(os.path.dirname(dst),exist_ok=True)
        zz=getattr(TL,zp,None)
        if zz is None: zz=zipfile.ZipFile(zp); setattr(TL,zp,zz)
        tmp=dst+'.tmp'+str(threading.get_ident())
        with zz.open(n) as src, open(tmp,'wb') as f: f.write(src.read())
        os.replace(tmp,dst)
    t=time.time(); done=0
    with ThreadPoolExecutor(32) as pool:
        for _ in pool.map(one,sorted(want)):
            done+=1
            if done%1000==0: print(ds,done,"/",len(want),round(time.time()-t),"s",flush=True)
    print(ds,"EXTRACTED",len(want),round(time.time()-t),"s",flush=True)
print("DONE",flush=True)

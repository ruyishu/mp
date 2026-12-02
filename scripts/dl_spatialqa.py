
import os,time,tarfile
from huggingface_hub import hf_hub_download
for fn in ["sa1b-1.tar","sa1b-2.tar","sa1b-3.tar","sa1b-4.tar"]:
    print("start",fn,time.ctime(),flush=True)
    p=hf_hub_download("RussRobin/SpatialQA",fn,repo_type="dataset",local_dir="/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/data/raw/SpatialQA")
    print("downloaded",p,os.path.getsize(p),time.ctime(),flush=True)
    t=tarfile.open(p); names=t.getnames(); print("members",len(names),names[:5],flush=True)
    t.extractall("/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/data/images/SpatialQA"); print("extracted",fn,time.ctime(),flush=True)
print("DONE",flush=True)

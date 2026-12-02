
import os,time,zipfile
from huggingface_hub import hf_hub_download
for fn in ["nyudepthv2_d.zip","nyudepthv2.zip","2d3ds.zip","kitti.zip"]:
    print("start",fn,time.ctime(),flush=True)
    p=hf_hub_download("RussRobin/SpatialQA",fn,repo_type="dataset",local_dir="/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/data/raw/SpatialQA")
    z=zipfile.ZipFile(p); n=z.namelist(); print("downloaded",fn,os.path.getsize(p),"members",len(n),n[:4],time.ctime(),flush=True)
    z.extractall("/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/data/images/SpatialQA"); print("extracted",fn,time.ctime(),flush=True)
print("DONE",flush=True)

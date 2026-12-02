
import os,time,zipfile
from huggingface_hub import hf_hub_download
print("start",time.ctime(),flush=True)
p=hf_hub_download("UserNae3/LLVIP","LLVIP.zip",repo_type="dataset",local_dir="/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/data/raw/LLVIP")
print("downloaded",p,os.path.getsize(p),time.ctime(),flush=True)
zipfile.ZipFile(p).extractall("/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/data/images/LLVIP_unz")
print("extracted",time.ctime(),flush=True); print("DONE",flush=True)


import os,time,zipfile
from huggingface_hub import hf_hub_download
for fn in ["OCR-VQA.zip","nuscenes.zip"]:
    print("start",fn,time.ctime(),flush=True)
    p=hf_hub_download("lmms-lab/M4-Instruct-Data",fn,repo_type="dataset",local_dir="/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/data/raw/M4")
    print("downloaded",p,os.path.getsize(p),time.ctime(),flush=True)
    os.makedirs("/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/data/images/M4",exist_ok=True)
    zipfile.ZipFile(p).extractall("/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/data/images/M4")
    print("extracted",fn,time.ctime(),flush=True)
print("DONE",time.ctime(),flush=True)

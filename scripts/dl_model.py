
import os,time
from huggingface_hub import snapshot_download
print("start",time.ctime(),os.environ.get("HF_ENDPOINT","")[:40],flush=True)
p=snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct",local_dir="/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/models/Qwen2.5-VL-3B-Instruct",max_workers=8)
print("DONE",p,time.ctime(),flush=True)

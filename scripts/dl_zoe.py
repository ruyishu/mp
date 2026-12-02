
from huggingface_hub import snapshot_download
p=snapshot_download("Intel/zoedepth-nyu-kitti",local_dir="/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/models/zoedepth-nyu-kitti"); print("DONE",p)

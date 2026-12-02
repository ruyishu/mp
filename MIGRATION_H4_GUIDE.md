# MP (`Coop-MARS / MVC-RL`) -> H4 (H200) Zero-to-Running Migration Guide

## 1. Directory Layout on H4
- **Code & Logs**: `/workspace/qr/zhangkun/mp`
- **Datasets, Images, Base Models & Checkpoints**: `/workspace/fudan/zhangkun/mp`
- **Allowed GPUs**: Check `nvidia-smi` first and explicitly export `CUDA_VISIBLE_DEVICES=4,5,6,7` (or single H200 `CUDA_VISIBLE_DEVICES=4`).

## 2. Clone & Environment Setup on H4
```bash
mkdir -p /workspace/qr/zhangkun /workspace/fudan/zhangkun/mp/{models,data,runs_v43}
cd /workspace/qr/zhangkun
git clone https://github.com/ruyishu/mp.git
cd mp

# Create isolated Python 3.12 virtual environment (NEVER modify global system Python!)
uv venv /workspace/qr/zhangkun/envs/mp_env --python 3.12
source /workspace/qr/zhangkun/envs/mp_env/bin/activate
uv pip install torch torchvision torchaudio vllm ray transformers accelerate datasets qwen-vl-utils pillow pyarrow pandas
uv pip install -e ./MARS --no-build-isolation --no-deps

# Install v4.3 hooks into MARS trainer & run CPU regression check:
python v4_3_mainline/trainer_integration_v43.py --mars-root ./MARS
python v4_3_mainline/test_v43_cpu_regression.py
```

## 3. Download Official Base Models Directly on H4
```bash
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir /workspace/fudan/zhangkun/mp/models/Qwen2.5-VL-3B-Instruct
hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir /workspace/fudan/zhangkun/mp/models/Qwen2.5-VL-7B-Instruct
hf download Intel/zoedepth-nyu-kitti    --local-dir /workspace/fudan/zhangkun/mp/models/zoedepth-nyu-kitti
ln -sfn /workspace/fudan/zhangkun/mp/models /workspace/qr/zhangkun/mp/models
```

## 4. Transfer Datasets & Trained Checkpoints from H1 (`/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp`)
- **Evaluation question JSONs (`MARS/data/questions/*.json`)**: **Already inside this GitHub repo!**
- **Image folders & Parquet training files (`mp/data/{images, MARS, v43_title_haystack}`)**:
  1. Pack on H1 (or upload directly via `hf upload` to a private dataset repo):
     ```bash
     # On H1 / H8:
     unset HF_ENDPOINT
     HF_TOKEN=<YOUR_HF_WRITE_TOKEN> hf upload <your_hf_user>/mp-private-data        /data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/data data        --repo-type dataset --private

     # On H4:
     HF_TOKEN=<YOUR_HF_READ_TOKEN> hf download <your_hf_user>/mp-private-data        --repo-type dataset --local-dir /workspace/fudan/zhangkun/mp
     ln -sfn /workspace/fudan/zhangkun/mp/data /workspace/qr/zhangkun/mp/data
     # Rewrite absolute image paths inside parquets from /data/tripplanner-gps-share/... to /workspace/fudan/zhangkun/mp/data/...:
     python scripts/rewrite_parquet_paths.py
     ```
- **Trained Checkpoints (`runs_v43/*`, `runs_v4/*`, `runs_v3/*`)**:
  - Upload only final merged HuggingFace model folders (exclude `optimizer.pt` / Ray FSDP shards if merged HF weights exist) to `<your_hf_user>/mp-private-ckpts` (`--private`), then download into `/workspace/fudan/zhangkun/mp/runs_v43/`.

#!/bin/bash
set -x
M=/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp
UV=/data/tripplanner-gps-share/qyc/ccot/env/bootstrap/bin/uv
IDX=${MIRROR_OR_PROXY_URL:-}
export UV_CACHE_DIR=/tmp/mp_uvcache UV_PYTHON_DOWNLOADS=never TMPDIR=/tmp/mp_tmp UV_HTTP_TIMEOUT=300 UV_INDEX_STRATEGY=unsafe-best-match
mkdir -p $UV_CACHE_DIR $TMPDIR $M/env_pack
date
$UV venv /tmp/mp_env --python /opt/app/conda/envs/py3.12/bin/python --seed || exit 1
P=/tmp/mp_env/bin/python
$UV pip install --python $P --index-url $IDX --link-mode=copy \
  torch==2.7.0+cu128 torchvision==0.22.0+cu128 torchaudio==2.7.0+cu128 \
  vllm==0.9.0.1 transformers==4.51.3 tokenizers==0.21.4 \
  "ray[default]>=2.41,<2.47" "tensordict>=0.8.0,<=0.9.1,!=0.9.0" \
  accelerate codetiming datasets dill hydra-core omegaconf "numpy<2.0.0" pandas peft "pyarrow>=19.0.0" pybind11 pylatexenc torchdata wandb packaging \
  qwen-vl-utils==0.0.11 mathruler math-verify liger-kernel ninja einops pillow psutil setuptools wheel || { echo PIP1_FAIL; exit 1; }
echo PIP1_OK; date
$UV pip install --python $P --index-url $IDX --link-mode=copy --no-deps -e $M/MARS && echo MARS_OK
date
export MAX_JOBS=16 FLASH_ATTN_CUDA_ARCHS=90 FLASH_ATTENTION_FORCE_BUILD=TRUE CUDA_HOME=/usr/local/cuda NVCC_THREADS=4
$UV pip install --python $P --index-url $IDX --link-mode=copy --no-build-isolation flash-attn==2.7.4.post1 && echo FA_OK || echo FA_FAIL
date
$P - <<'EOF'
import torch,vllm,transformers,verl,ray,qwen_vl_utils,tensordict
print("torch",torch.__version__,torch.version.cuda,torch.cuda.is_available(),torch.cuda.get_device_name(0))
x=torch.randn(1024,1024,device="cuda",dtype=torch.bfloat16);print("matmul",(x@x).float().abs().mean().item())
print("vllm",vllm.__version__,"tf",transformers.__version__,"ray",ray.__version__,"tensordict",tensordict.__version__)
print("verl",verl.__file__)
try:
    import flash_attn;from flash_attn import flash_attn_func
    q=torch.randn(1,128,8,64,device="cuda",dtype=torch.bfloat16);print("flash_attn",flash_attn.__version__,flash_attn_func(q,q,q).shape)
except Exception as e: print("flash_attn ERR",e)
EOF
echo VERIFY_DONE; date
cd /tmp && tar czf $M/env_pack/mp_env.tar.gz.part mp_env && mv $M/env_pack/mp_env.tar.gz.part $M/env_pack/mp_env.tar.gz && ls -la $M/env_pack && echo PACK_OK
echo ALL_DONE; date

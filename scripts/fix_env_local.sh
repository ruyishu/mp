#!/bin/bash
M=/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp
while ! grep -q ALL_DONE $M/logs/build_env_local.log; do sleep 10; done
export UV_CACHE_DIR=/tmp/mp_uvcache UV_PYTHON_DOWNLOADS=never TMPDIR=/tmp/mp_tmp UV_INDEX_STRATEGY=unsafe-best-match
UV=/data/tripplanner-gps-share/qyc/ccot/env/bootstrap/bin/uv
IDX=${MIRROR_OR_PROXY_URL:-}
$UV pip install --python /tmp/mp_env/bin/python --index-url $IDX --link-mode=copy "pyarrow==20.0.0" "pandas==2.3.2" "datasets==3.6.0" "numpy<2.0.0" && echo FIX_OK
cd /tmp
/tmp/mp_env/bin/python - <<'EOF'
import numpy,pyarrow,pandas,datasets,torch,vllm,flash_attn,transformers,ray,tensordict
import verl.trainer.main_ppo, verl.trainer.ppo.ray_trainer, verl.workers.fsdp_workers
import verl.workers.rollout.vllm_rollout
from verl.utils.reward_score import grounding, vqa
import recipe.dapo.main_dapo
print("numpy",numpy.__version__,"pyarrow",pyarrow.__version__,"pandas",pandas.__version__,"datasets",datasets.__version__)
print("FULL_IMPORT_OK torch",torch.__version__,"vllm",vllm.__version__,"fa",flash_attn.__version__,"tf",transformers.__version__,"ray",ray.__version__,"td",tensordict.__version__,torch.cuda.is_available())
EOF
cd /tmp && rm -f $M/env_pack/mp_env.tar.gz.part && tar czf $M/env_pack/mp_env.tar.gz.part mp_env && mv -f $M/env_pack/mp_env.tar.gz.part $M/env_pack/mp_env.tar.gz && ls -la $M/env_pack && echo REPACK_OK

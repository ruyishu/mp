#!/bin/bash
# Restore local venv /tmp/mp_env from JuiceFS pack (needed after container restart wipes /tmp).
# Base interpreter: /opt/app/conda/envs/py3.12 (from image).
set -e
if [ -x /tmp/mp_env/bin/python ] && /tmp/mp_env/bin/python -c "import torch,vllm,verl,flash_attn" 2>/dev/null; then echo "mp_env OK"; exit 0; fi
cd /tmp && tar xzf /data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/env_pack/mp_env.tar.gz && /tmp/mp_env/bin/python -c "import torch,vllm,verl,flash_attn;print('restored',torch.__version__,vllm.__version__,flash_attn.__version__)"

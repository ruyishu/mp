import os

PPO_RAY_RUNTIME_ENV = {
    "env_vars": {
        "TOKENIZERS_PARALLELISM": "true",
        "NCCL_DEBUG": "WARN",
        "VLLM_LOGGING_LEVEL": "WARN",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
        "OTEL_SDK_DISABLED": "true",
        "HF_HOME": os.environ.get("HF_HOME", "/tmp/hf_cache"),
        "HF_DATASETS_CACHE": os.environ.get("HF_DATASETS_CACHE", "/tmp/hf_cache/datasets"),
        "WANDB_DIR": os.environ.get("WANDB_DIR", "/tmp/wandb"),
        "WANDB_MODE": os.environ.get("WANDB_MODE", "offline"),
        **({"MAX_PIXELS": os.environ["MAX_PIXELS"]} if "MAX_PIXELS" in os.environ else {}),
    },
}

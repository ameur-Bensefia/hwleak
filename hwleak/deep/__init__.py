"""Deep-learning pipelines (require PyTorch + torchvision).

On Apple-silicon Macs the GPU is used through MPS; operations that MPS does not support fall back to the CPU.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

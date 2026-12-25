import os, platform, shutil, subprocess, sys

print("=== System & Python ===")
print("Python:", sys.version)
print("CPU cores:", os.cpu_count())
total, used, free = shutil.disk_usage("/content")
print(f"Disk /content: total={total/1e9:.1f}GB, used={used/1e9:.1f}GB, free={free/1e9:.1f}GB")

print("\n=== nvidia-smi ===")
print(subprocess.check_output(["nvidia-smi"], text=True))

print("=== nvcc ===")
try:
    print(subprocess.check_output(["nvcc", "--version"], text=True))
except Exception as e:
    print("nvcc error:", e)

print("=== PyTorch & Packages ===")
import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "available:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, VRAM: {props.total_memory/1024**3:.2f} GiB, CC: {props.major}.{props.minor}")
    print("BF16 supported:", torch.cuda.is_bf16_supported())

for pkg in ["triton", "transformers", "accelerate", "flash_attn", "flashinfer", "fitz", "qwen_vl_utils", "vllm_flash_attn"]:
    try:
        m = __import__(pkg)
        print(f"{pkg}: {getattr(m, '__version__', 'installed')}")
    except Exception as e:
        print(f"{pkg}: NOT INSTALLED ({type(e).__name__})")

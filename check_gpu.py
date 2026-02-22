import torch

print("="*60)
print("GPU CHECK")
print("="*60)

cuda_available = torch.cuda.is_available()
print(f"CUDA Available: {cuda_available}")

if cuda_available:
    print(f"CUDA Device Count: {torch.cuda.device_count()}")
    print(f"Current Device: {torch.cuda.current_device()}")
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
else:
    print("\n⚠️  GPU NOT DETECTED!")
    print("Possible reasons:")
    print("  1. PyTorch installed without CUDA support")
    print("  2. NVIDIA drivers not installed")
    print("  3. CUDA toolkit not installed")
    print("\nTo install PyTorch with CUDA support:")
    print("  pip uninstall torch torchvision")
    print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")

print("="*60)

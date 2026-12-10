!pip -q install "gdown>=5.2,<6" "pycocotools>=2.0.7" "pyyaml>=6" "pandas>=2" requests opencv-python-headless

import torch, torchvision, cv2, sys

print('Torch:', torch.__version__)
print('Torchvision:', torchvision.__version__)

if not torch.cuda.is_available():
    raise RuntimeError('CUDA GPU tidak tersedia.')

gpu_name = torch.cuda.get_device_name(0)

print('CUDA:', torch.cuda.is_available())
print('GPU:', gpu_name)
print('VRAM:', round(
    torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
), 'GiB')

assert 'L4' in gpu_name, (
    f'GPU harus NVIDIA L4 untuk eksperimen ini, '
    f'tetapi ditemukan {gpu_name}'
)

print('PASS: NVIDIA L4 ready.')

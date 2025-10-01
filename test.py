import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.utils import save_image
import random
from Train import Generator        # file model định nghĩa Generator
from Train import SRDataset       # file dataset xử lý ảnh
import glob
from sklearn.model_selection import train_test_split
import cv2

# Cấu hình
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
generator   = Generator().to(DEVICE)

GEN_WEIGHTS = 'model.pth'
NUM_RES_BLOCKS = 16

# Đường dẫn dữ liệu
lr_paths = sorted(glob.glob('data/lr_images/*'))[:5000]
hr_paths = sorted(glob.glob('data/hr_images/*'))[:5000]
_, lr_test_p, _, hr_test_p = train_test_split(lr_paths, hr_paths, test_size=0.33, random_state=42)

# Dataset test
test_ds = SRDataset(lr_test_p, hr_test_p, augment=False)

# Load Generator
generator = Generator(NUM_RES_BLOCKS).to(DEVICE)
generator.load_state_dict(torch.load(GEN_WEIGHTS, map_location=DEVICE))
generator.eval()

# Chọn 1 ảnh ngẫu nhiên từ test set
idx = random.randint(0, len(test_ds) - 1)
lr_tensor, hr_tensor = test_ds[idx]          # (C,H,W) [0-1]

# Suy diễn
with torch.no_grad():
    sr_tensor = generator(lr_tensor.unsqueeze(0).to(DEVICE))
sr_tensor = sr_tensor.squeeze(0).cpu().clamp(0, 1)

# Chuyển sang numpy
def to_np(t): return t.permute(1, 2, 0).numpy()   # (C,H,W) → (H,W,C)
lr_np  = to_np(lr_tensor)
sr_np  = to_np(sr_tensor)
hr_np  = to_np(hr_tensor)

# Hiển thị kết quả
plt.figure(figsize=(16, 8))
plt.subplot(1, 3, 1); plt.title("LR Image");  plt.imshow(lr_np); plt.axis('off')
plt.subplot(1, 3, 2); plt.title("SRGAN"); plt.imshow(sr_np); plt.axis('off')
plt.subplot(1, 3, 3); plt.title(" HR Image"); plt.imshow(hr_np); plt.axis('off')
plt.tight_layout()
plt.show()


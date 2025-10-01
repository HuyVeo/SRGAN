import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from Train import Generator

# ---- Load Generator ----
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
generator = Generator().to(DEVICE)
generator.load_state_dict(torch.load("model.pth", map_location=DEVICE))
generator.eval()

# ---- Danh sách ảnh HR cần test ----
img_paths = sorted(glob("data/test_images/*.png"))   # Thư mục ảnh gốc chất lượng cao
save_dir = "output_sr_results"
os.makedirs(save_dir, exist_ok=True)

# ---- Lặp qua từng ảnh ----
for idx, path in enumerate(img_paths):
    # Đọc và xử lý ảnh HR
    img_hr = cv2.imread(path)
    img_hr = cv2.cvtColor(img_hr, cv2.COLOR_BGR2RGB)
    img_hr = cv2.resize(img_hr, (128, 128))
    img_hr_f = img_hr / 255.0

    # Tạo ảnh LR bằng cách downsample
    img_lr = cv2.resize(img_hr, (32, 32))
    img_lr_up = cv2.resize(img_lr, (128, 128), interpolation=cv2.INTER_NEAREST)

    # Chuyển ảnh LR thành tensor
    lr_tensor = torch.from_numpy(img_lr / 255.0).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)

    # Sinh ảnh SR bằng Generator
    with torch.no_grad():
        sr_tensor = generator(lr_tensor).clamp(0, 1)
    sr_img = sr_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

    # Hiển thị hoặc lưu kết quả
    plt.figure(figsize=(16, 8))
    plt.subplot(1, 3, 1); plt.title("lR Image");
    plt.imshow(img_lr_up);
    plt.axis('off')
    plt.subplot(1, 3, 2); plt.title("SRGAN Image");
    plt.imshow(sr_img);
    plt.axis('off')
    plt.subplot(1, 3, 3); plt.title("HR Image ");
    plt.imshow(img_hr);
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/result_{idx+1}.png")
    plt.show()

import os, random, glob
import cv2
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import vgg19
from sklearn.model_selection import train_test_split
import torch, numpy as np
from tqdm import tqdm
BATCH_SIZE     = 16
NUM_RES_BLOCKS = 16
LR_IMG_SIZE    = 32
HR_IMG_SIZE    = 128
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class ResidualBlock(nn.Module):
    def __init__(self, channels=64, momentum=0.5):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            # nn.BatchNorm2d(channels, momentum=momentum),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            # nn.BatchNorm2d(channels, momentum=momentum)
        )

    def forward(self, x):
        return x + self.block(x)

class UpscaleBlock(nn.Module):
    def __init__(self, in_channels, scale_factor=2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * scale_factor ** 2, kernel_size=3, stride=1, padding=1),
            nn.PixelShuffle(scale_factor),
            nn.PReLU()
        )

    def forward(self, x):
        return self.block(x)


class Generator(nn.Module):
    def __init__(self, num_res_blocks=16):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=9, stride=1, padding=4),
            nn.PReLU()
        )

        self.res_blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(num_res_blocks)])

        self.post_res = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64, momentum=0.5)
        )

        self.upsample = nn.Sequential(
            UpscaleBlock(64),
            UpscaleBlock(64)
        )

        self.final = nn.Conv2d(64, 3, kernel_size=9, stride=1, padding=4)

    def forward(self, x):
        x1 = self.initial(x)
        x2 = self.res_blocks(x1)
        x2 = self.post_res(x2)
        x = x1 + x2
        x = self.upsample(x)
        x = self.final(x)
        return torch.tanh(x)

def discriminator_block(in_filters, out_filters, stride=1, bn=True):
    layers = [
        nn.Conv2d(in_filters, out_filters, kernel_size=3, stride=stride, padding=1)
    ]
    if bn:
        layers.append(nn.BatchNorm2d(out_filters, momentum=0.8))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)

class Discriminator(nn.Module):
    def __init__(self,input_shape=(3, 128, 128)):
        super().__init__()
        df = 64
        in_channels = input_shape[0]
        self.model = nn.Sequential(
            discriminator_block(in_channels, df, bn=False),
            discriminator_block(df, df, stride=2),
            discriminator_block(df, df*2),
            discriminator_block(df*2, df*2, stride=2),
            discriminator_block(df*2, df*4),
            discriminator_block(df*4, df*4, stride=2),
            discriminator_block(df*4, df*8),
            discriminator_block(df*8, df*8, stride=2),
        )

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(df*8 * 8 * 8, df*16)  # Giả sử đầu vào ảnh là 68*8*
        self.act1 = nn.LeakyReLU(0.2, inplace=True)
        self.fc2 = nn.Linear(df*16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.model(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.act1(x)
        x = self.fc2(x)
        return x

class VGGFeatureExtractor(nn.Module):
    """Lấy đặc trưng sau conv cuối của block 3 (trước MaxPool3)."""
    def __init__(self):
        super().__init__()
        vgg_features = vgg19(weights='IMAGENET1K_V1').features
        # conv3_4 ở index 16; MaxPool3 ở index 17 -> lấy đến 16
        self.slice = nn.Sequential(*list(vgg_features.children())[:16])
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.slice(x)

class SRDataset(Dataset):
    def __init__(self, lr_files, hr_files, augment=False):
        self.lr_files, self.hr_files = lr_files, hr_files
        self.aug = augment
        self.to_tensor = transforms.ToTensor()   # (H,W,C)→(C,H,W), scale 0‑1

    def __len__(self): return len(self.lr_files)

    def __getitem__(self, idx):
        lr = cv2.cvtColor(cv2.imread(self.lr_files[idx]), cv2.COLOR_BGR2RGB)
        hr = cv2.cvtColor(cv2.imread(self.hr_files[idx]), cv2.COLOR_BGR2RGB)
        lr = cv2.resize(lr, (LR_IMG_SIZE, LR_IMG_SIZE))
        hr = cv2.resize(hr, (HR_IMG_SIZE, HR_IMG_SIZE))

        if self.aug and random.random() < .5:
            lr, hr = np.fliplr(lr).copy(), np.fliplr(hr).copy()

        lr = self.to_tensor(lr)
        hr = self.to_tensor(hr)
        return lr, hr

lr_paths = sorted(glob.glob('data/lr_images/*'))[:5000]
hr_paths = sorted(glob.glob('data/hr_images/*'))[:5000]

lr_train_p, lr_test_p, hr_train_p, hr_test_p = train_test_split(lr_paths, hr_paths, test_size=0.33, random_state=42)

train_ds = SRDataset(lr_train_p, hr_train_p, augment=True)
test_ds  = SRDataset(lr_test_p, hr_test_p, augment=False)

train_loader = DataLoader(
    dataset=train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=True)
test_loader  = DataLoader(
    dataset=test_ds,
    batch_size=1,
    shuffle=False)

generator     = Generator(NUM_RES_BLOCKS).to(DEVICE)
discriminator = Discriminator().to(DEVICE)
vgg           = VGGFeatureExtractor().to(DEVICE)
criterion_adv = nn.BCEWithLogitsLoss()
criterion_con = nn.MSELoss()
optimizer_G = optim.Adam(generator.parameters(), lr=1e-4, betas=(0.9, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.9, 0.999))


EPOCHS      = 10
BATCH_SIZE  = train_loader.batch_size
def train():
    for epoch in range(EPOCHS):
        g_losses, d_losses = [], []
        generator.train(); discriminator.train()
        for lr_imgs, hr_imgs in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):

            lr_imgs = lr_imgs.to(DEVICE)
            hr_imgs = hr_imgs.to(DEVICE)

            fake_label = torch.zeros((lr_imgs.size(0), 1), device=DEVICE)
            real_label = torch.ones((lr_imgs.size(0), 1),  device=DEVICE)

            # ---------- Train Discriminator ----------
            with torch.no_grad():
                fake_imgs = generator(lr_imgs)

            discriminator.train()      # bật grad
            optimizer_D.zero_grad()

            d_loss_fake = criterion_adv(discriminator(fake_imgs.detach()), fake_label)
            d_loss_real = criterion_adv(discriminator(hr_imgs),              real_label)
            d_loss = 0.5 * (d_loss_fake + d_loss_real)
            d_loss.backward()
            optimizer_D.step()

            # ---------- Train Generator ----------
            discriminator.eval()       #dong bang lai ko cap nhat
            optimizer_G.zero_grad()
            fake_imgs = generator(lr_imgs)
            adv_loss  = criterion_adv(discriminator(fake_imgs), real_label)

            # Content loss dùng VGG feature
            vgg_fake  = vgg(fake_imgs)
            with torch.no_grad():
                vgg_real = vgg(hr_imgs)
            con_loss  = criterion_con(vgg_fake, vgg_real)

            g_loss = con_loss + 1e-3 * adv_loss
            g_loss.backward()
            optimizer_G.step()

            # ---------- Lưu số liệu ----------
            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())

        # ------ Báo cáo mỗi epoch ------
        g_loss_mean = np.mean(g_losses)
        d_loss_mean = np.mean(d_losses)
        print(f"Epoch {epoch+1}: g_loss={g_loss_mean:.4f}  d_loss={d_loss_mean:.4f}")

        # ------ Lưu mô hình ------

        torch.save(generator.state_dict(), "gen_latest_new.pth")

if __name__ == '__main__':
    train()
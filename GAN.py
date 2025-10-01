import torch
from torch import nn, Tensor
import numpy as np
from torchvision.utils import save_image
import torchvision
import os

device = "cuda" if torch.cuda.is_available() else "cpu"


img_size = 32

transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((img_size, img_size)),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=[0.5], std=[0.5])
])

images = torchvision.datasets.MNIST(root='./mnist_data', train=True,
                                    download=True, transform=transform)

BATCH_SIZE = 64
dataloader = torch.utils.data.DataLoader(images, batch_size=BATCH_SIZE, shuffle=True)

channels = 1
img_shape = (channels, img_size, img_size)
latent_dim = 100


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256),
            # nn.BatchNorm1d(128),
            # nn.LeakyReLU(0.2, inplace=True),
            # nn.Linear(128, 256),
            nn.BatchNorm1d(256, ),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(1024, int(np.prod(img_shape))),
            nn.Tanh()
        )

    def forward(self, z):
        img = self.model(z)
        img = img.view(img.size(0), *img_shape)
        return img


class Descriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(int(np.prod(img_shape)), 512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        img_flat = img.view(img.size(0), -1)
        validity = self.model(img_flat)
        return validity

generator = Generator()
discriminator = Descriminator()

generator.to(device)

discriminator.to(device)


os.makedirs("images", exist_ok=True)

save_interval = 10

EPOCHS = 200

optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0001)
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002)

criterion = nn.BCELoss()

hist = {
    "train_G_loss": [],
    "train_D_loss": [],
}

for epoch in range(EPOCHS):
    running_G_loss = 0.0
    running_D_loss = 0.0

    for i, (imgs, _) in enumerate(dataloader):
        real_imgs = imgs.to(device)
        real_labels = torch.ones(imgs.shape[0], 1).to(device)
        fake_labels = torch.zeros(imgs.shape[0], 1).to(device)

        # --- Train Generator ---
        optimizer_G.zero_grad()

        # Noise input for Generator
        z = torch.randn((imgs.shape[0], latent_dim)).to(device)

        gen_imgs = generator(z)
        G_loss = criterion(discriminator(gen_imgs), real_labels)
        running_G_loss += G_loss.item()

        G_loss.backward()
        optimizer_G.step()

        # --- Train Discriminator ---
        optimizer_D.zero_grad()
        real_loss = criterion(discriminator(real_imgs), real_labels)
        fake_loss = criterion(discriminator(gen_imgs.detach()), fake_labels)
        D_loss = (real_loss + fake_loss) / 2
        running_D_loss += D_loss.item()

        D_loss.backward()
        optimizer_D.step()

    epoch_G_loss = running_G_loss / len(dataloader)
    epoch_D_loss = running_D_loss / len(dataloader)

    print(f"Epoch [{epoch + 1}/{EPOCHS}], Train G Loss: {epoch_G_loss:.4f}, Train D Loss: {epoch_D_loss:.4f}")

    hist["train_G_loss"].append(epoch_G_loss)
    hist["train_D_loss"].append(epoch_D_loss)

    if epoch % save_interval == 0:
        save_image(gen_imgs.data[:25], f"images/epoch_{epoch}.png", nrow=5, normalize=True)


# C:\Users\ADMIN\anaconda3\python.exe "C:\Users\ADMIN\OneDrive\Máy tính\GAN\BTL_SRGAN\GAN.py"
# Epoch [1/200], Train G Loss: 9.8100, Train D Loss: 0.0514
# Epoch [2/200], Train G Loss: 7.1537, Train D Loss: 0.0562
# Epoch [3/200], Train G Loss: 7.3800, Train D Loss: 0.0438
# Epoch [4/200], Train G Loss: 7.0135, Train D Loss: 0.0560
# Epoch [5/200], Train G Loss: 6.6788, Train D Loss: 0.0571
# Epoch [6/200], Train G Loss: 7.0287, Train D Loss: 0.0695
# Epoch [7/200], Train G Loss: 6.6204, Train D Loss: 0.0751
# Epoch [8/200], Train G Loss: 6.3514, Train D Loss: 0.0904
# Epoch [9/200], Train G Loss: 6.2002, Train D Loss: 0.0933
# Epoch [10/200], Train G Loss: 6.0714, Train D Loss: 0.1036
# Epoch [11/200], Train G Loss: 5.7017, Train D Loss: 0.1128
# Epoch [12/200], Train G Loss: 5.6789, Train D Loss: 0.1187
# Epoch [13/200], Train G Loss: 5.3492, Train D Loss: 0.1227
# Epoch [14/200], Train G Loss: 5.4631, Train D Loss: 0.1255
# Epoch [15/200], Train G Loss: 5.1621, Train D Loss: 0.1459
# Epoch [16/200], Train G Loss: 4.5911, Train D Loss: 0.1545
# Epoch [17/200], Train G Loss: 4.7492, Train D Loss: 0.1675
# Epoch [18/200], Train G Loss: 4.1775, Train D Loss: 0.1872
# Epoch [19/200], Train G Loss: 3.9419, Train D Loss: 0.2006
# Epoch [20/200], Train G Loss: 4.0081, Train D Loss: 0.2068
# Epoch [21/200], Train G Loss: 3.6036, Train D Loss: 0.2371
# Epoch [22/200], Train G Loss: 3.6260, Train D Loss: 0.2375
# Epoch [23/200], Train G Loss: 3.6230, Train D Loss: 0.2424
# Epoch [24/200], Train G Loss: 3.3598, Train D Loss: 0.2479
# Epoch [25/200], Train G Loss: 3.1431, Train D Loss: 0.2684
# Epoch [26/200], Train G Loss: 3.1081, Train D Loss: 0.2703
# Epoch [27/200], Train G Loss: 3.0829, Train D Loss: 0.2764
# Epoch [28/200], Train G Loss: 3.0423, Train D Loss: 0.2894
# Epoch [29/200], Train G Loss: 2.9856, Train D Loss: 0.2916
# Epoch [30/200], Train G Loss: 2.9462, Train D Loss: 0.2860
# Epoch [31/200], Train G Loss: 2.8636, Train D Loss: 0.2975
# Epoch [32/200], Train G Loss: 2.7556, Train D Loss: 0.3074
# Epoch [33/200], Train G Loss: 2.6754, Train D Loss: 0.3137
# Epoch [34/200], Train G Loss: 2.6165, Train D Loss: 0.3197
# Epoch [35/200], Train G Loss: 2.6000, Train D Loss: 0.3186
# Epoch [36/200], Train G Loss: 2.5354, Train D Loss: 0.3245
# Epoch [37/200], Train G Loss: 2.5578, Train D Loss: 0.3226
# Epoch [38/200], Train G Loss: 2.4485, Train D Loss: 0.3436
# Epoch [39/200], Train G Loss: 2.4490, Train D Loss: 0.3310
# Epoch [40/200], Train G Loss: 2.3880, Train D Loss: 0.3314
# Epoch [41/200], Train G Loss: 2.2993, Train D Loss: 0.3555
# Epoch [42/200], Train G Loss: 2.3336, Train D Loss: 0.3415
# Epoch [43/200], Train G Loss: 2.2702, Train D Loss: 0.3520
# Epoch [44/200], Train G Loss: 2.2383, Train D Loss: 0.3579
# Epoch [45/200], Train G Loss: 2.2461, Train D Loss: 0.3642
# Epoch [46/200], Train G Loss: 2.2165, Train D Loss: 0.3577
# Epoch [47/200], Train G Loss: 2.1986, Train D Loss: 0.3710
# Epoch [48/200], Train G Loss: 2.1347, Train D Loss: 0.3801
# Epoch [49/200], Train G Loss: 2.1351, Train D Loss: 0.3763
# Epoch [50/200], Train G Loss: 2.1343, Train D Loss: 0.3775
# Epoch [51/200], Train G Loss: 2.1909, Train D Loss: 0.3660
# Epoch [52/200], Train G Loss: 2.1139, Train D Loss: 0.3722
# Epoch [53/200], Train G Loss: 2.1536, Train D Loss: 0.3669
# Epoch [54/200], Train G Loss: 2.1375, Train D Loss: 0.3821
# Epoch [55/200], Train G Loss: 2.1167, Train D Loss: 0.3913
# Epoch [56/200], Train G Loss: 2.1178, Train D Loss: 0.3938
# Epoch [57/200], Train G Loss: 2.1128, Train D Loss: 0.3824
# Epoch [58/200], Train G Loss: 2.0725, Train D Loss: 0.3869
# Epoch [59/200], Train G Loss: 2.1162, Train D Loss: 0.3902
# Epoch [60/200], Train G Loss: 2.1116, Train D Loss: 0.3949
# Epoch [61/200], Train G Loss: 2.0479, Train D Loss: 0.3957
# Epoch [62/200], Train G Loss: 2.0534, Train D Loss: 0.3872
# Epoch [63/200], Train G Loss: 2.0863, Train D Loss: 0.3876
# Epoch [64/200], Train G Loss: 2.0729, Train D Loss: 0.3930
# Epoch [65/200], Train G Loss: 2.0563, Train D Loss: 0.3881
# Epoch [66/200], Train G Loss: 2.0252, Train D Loss: 0.3919
# Epoch [67/200], Train G Loss: 2.0892, Train D Loss: 0.3781
# Epoch [68/200], Train G Loss: 2.1056, Train D Loss: 0.3919
# Epoch [69/200], Train G Loss: 2.0411, Train D Loss: 0.3992
# Epoch [70/200], Train G Loss: 2.0814, Train D Loss: 0.4034
# Epoch [71/200], Train G Loss: 2.0963, Train D Loss: 0.3914
# Epoch [72/200], Train G Loss: 2.0893, Train D Loss: 0.3888
# Epoch [73/200], Train G Loss: 2.0831, Train D Loss: 0.3835
# Epoch [74/200], Train G Loss: 2.1143, Train D Loss: 0.3909
# Epoch [75/200], Train G Loss: 2.0994, Train D Loss: 0.3820
# Epoch [76/200], Train G Loss: 2.1138, Train D Loss: 0.3794
# Epoch [77/200], Train G Loss: 2.1381, Train D Loss: 0.3884
# Epoch [78/200], Train G Loss: 2.1625, Train D Loss: 0.3645
# Epoch [79/200], Train G Loss: 2.1871, Train D Loss: 0.3723
# Epoch [80/200], Train G Loss: 2.1559, Train D Loss: 0.3885
# Epoch [81/200], Train G Loss: 2.1958, Train D Loss: 0.3664
# Epoch [82/200], Train G Loss: 2.1948, Train D Loss: 0.3744
# Epoch [83/200], Train G Loss: 2.1743, Train D Loss: 0.3750
# Epoch [84/200], Train G Loss: 2.1898, Train D Loss: 0.3766
# Epoch [85/200], Train G Loss: 2.2083, Train D Loss: 0.3945
# Epoch [86/200], Train G Loss: 2.1976, Train D Loss: 0.3892
# Epoch [87/200], Train G Loss: 2.2124, Train D Loss: 0.3722
# Epoch [88/200], Train G Loss: 2.1812, Train D Loss: 0.3725
# Epoch [89/200], Train G Loss: 2.2500, Train D Loss: 0.3534
# Epoch [90/200], Train G Loss: 2.2958, Train D Loss: 0.3530
# Epoch [91/200], Train G Loss: 2.3339, Train D Loss: 0.3476
# Epoch [92/200], Train G Loss: 2.3216, Train D Loss: 0.3435
# Epoch [93/200], Train G Loss: 2.3297, Train D Loss: 0.3564
# Epoch [94/200], Train G Loss: 2.3747, Train D Loss: 0.3849
# Epoch [95/200], Train G Loss: 2.3013, Train D Loss: 0.3726
# Epoch [96/200], Train G Loss: 2.2989, Train D Loss: 0.3710
# Epoch [97/200], Train G Loss: 2.3474, Train D Loss: 0.3544
# Epoch [98/200], Train G Loss: 2.3566, Train D Loss: 0.3614
# Epoch [99/200], Train G Loss: 2.3382, Train D Loss: 0.3564
# Epoch [100/200], Train G Loss: 2.3622, Train D Loss: 0.3461
# Epoch [101/200], Train G Loss: 2.3724, Train D Loss: 0.3448
# Epoch [102/200], Train G Loss: 2.4248, Train D Loss: 0.3490
# Epoch [103/200], Train G Loss: 2.3932, Train D Loss: 0.3472
# Epoch [104/200], Train G Loss: 2.4426, Train D Loss: 0.3382
# Epoch [105/200], Train G Loss: 2.4802, Train D Loss: 0.3257
# Epoch [106/200], Train G Loss: 2.5002, Train D Loss: 0.3432
# Epoch [107/200], Train G Loss: 2.5318, Train D Loss: 0.3170
# Epoch [108/200], Train G Loss: 2.5824, Train D Loss: 0.3182
# Epoch [109/200], Train G Loss: 2.5998, Train D Loss: 0.3240
# Epoch [110/200], Train G Loss: 2.5983, Train D Loss: 0.3171
# Epoch [111/200], Train G Loss: 2.6554, Train D Loss: 0.3091
# Epoch [112/200], Train G Loss: 2.6678, Train D Loss: 0.3021
# Epoch [113/200], Train G Loss: 2.6947, Train D Loss: 0.3036
# Epoch [114/200], Train G Loss: 2.7214, Train D Loss: 0.3022
# Epoch [115/200], Train G Loss: 2.7401, Train D Loss: 0.3010
# Epoch [116/200], Train G Loss: 2.7759, Train D Loss: 0.3049
# Epoch [117/200], Train G Loss: 2.7890, Train D Loss: 0.2928
# Epoch [118/200], Train G Loss: 2.8172, Train D Loss: 0.2993
# Epoch [119/200], Train G Loss: 2.7876, Train D Loss: 0.2887
# Epoch [120/200], Train G Loss: 2.8550, Train D Loss: 0.2845
# Epoch [121/200], Train G Loss: 2.8834, Train D Loss: 0.2863
# Epoch [122/200], Train G Loss: 2.9076, Train D Loss: 0.2735
# Epoch [123/200], Train G Loss: 2.9896, Train D Loss: 0.2889
# Epoch [124/200], Train G Loss: 2.9572, Train D Loss: 0.2677
# Epoch [125/200], Train G Loss: 2.9838, Train D Loss: 0.2802
# Epoch [126/200], Train G Loss: 3.0088, Train D Loss: 0.2766
# Epoch [127/200], Train G Loss: 2.9865, Train D Loss: 0.2729
# Epoch [128/200], Train G Loss: 3.0552, Train D Loss: 0.2539
# Epoch [129/200], Train G Loss: 3.0759, Train D Loss: 0.2830
# Epoch [130/200], Train G Loss: 3.0393, Train D Loss: 0.2571
# Epoch [131/200], Train G Loss: 3.1223, Train D Loss: 0.2589
# Epoch [132/200], Train G Loss: 3.1715, Train D Loss: 0.2690
# Epoch [133/200], Train G Loss: 3.1742, Train D Loss: 0.2625
# Epoch [134/200], Train G Loss: 3.1534, Train D Loss: 0.2699
# Epoch [135/200], Train G Loss: 3.1495, Train D Loss: 0.2543
# Epoch [136/200], Train G Loss: 3.1832, Train D Loss: 0.2632
# Epoch [137/200], Train G Loss: 3.1788, Train D Loss: 0.2542
# Epoch [138/200], Train G Loss: 3.2039, Train D Loss: 0.2480
# Epoch [139/200], Train G Loss: 3.2634, Train D Loss: 0.2564
# Epoch [140/200], Train G Loss: 3.2317, Train D Loss: 0.2486
# Epoch [141/200], Train G Loss: 3.3602, Train D Loss: 0.2298
# Epoch [142/200], Train G Loss: 3.3212, Train D Loss: 0.2459
# Epoch [143/200], Train G Loss: 3.3481, Train D Loss: 0.2524
# Epoch [144/200], Train G Loss: 3.3169, Train D Loss: 0.2251
# Epoch [145/200], Train G Loss: 3.3884, Train D Loss: 0.2461
# Epoch [146/200], Train G Loss: 3.3412, Train D Loss: 0.2580
# Epoch [147/200], Train G Loss: 3.3399, Train D Loss: 0.2535
# Epoch [148/200], Train G Loss: 3.2992, Train D Loss: 0.2407
# Epoch [149/200], Train G Loss: 3.3650, Train D Loss: 0.2318
# Epoch [150/200], Train G Loss: 3.3568, Train D Loss: 0.2486
# Epoch [151/200], Train G Loss: 3.3826, Train D Loss: 0.2371
# Epoch [152/200], Train G Loss: 3.4134, Train D Loss: 0.2424
# Epoch [153/200], Train G Loss: 3.4288, Train D Loss: 0.2534
# Epoch [154/200], Train G Loss: 3.4058, Train D Loss: 0.2383
# Epoch [155/200], Train G Loss: 3.4069, Train D Loss: 0.2446
# Epoch [156/200], Train G Loss: 3.3281, Train D Loss: 0.2266
# Epoch [157/200], Train G Loss: 3.4948, Train D Loss: 0.2429
# Epoch [158/200], Train G Loss: 3.4836, Train D Loss: 0.2156
# Epoch [159/200], Train G Loss: 3.5299, Train D Loss: 0.2187
# Epoch [160/200], Train G Loss: 3.5914, Train D Loss: 0.2240
# Epoch [161/200], Train G Loss: 3.5392, Train D Loss: 0.2217
# Epoch [162/200], Train G Loss: 3.5280, Train D Loss: 0.2380
# Epoch [163/200], Train G Loss: 3.4920, Train D Loss: 0.2281
# Epoch [164/200], Train G Loss: 3.5772, Train D Loss: 0.2098
# Epoch [165/200], Train G Loss: 3.5085, Train D Loss: 0.2288
# Epoch [166/200], Train G Loss: 3.6663, Train D Loss: 0.2015
# Epoch [167/200], Train G Loss: 3.5294, Train D Loss: 0.2501
# Epoch [168/200], Train G Loss: 3.5891, Train D Loss: 0.2101
# Epoch [169/200], Train G Loss: 3.6417, Train D Loss: 0.2117
# Epoch [170/200], Train G Loss: 3.5807, Train D Loss: 0.2279
# Epoch [171/200], Train G Loss: 3.5658, Train D Loss: 0.2108
# Epoch [172/200], Train G Loss: 3.6547, Train D Loss: 0.2106
# Epoch [173/200], Train G Loss: 3.6914, Train D Loss: 0.2189
# Epoch [174/200], Train G Loss: 3.5953, Train D Loss: 0.2461
# Epoch [175/200], Train G Loss: 3.6153, Train D Loss: 0.2034
# Epoch [176/200], Train G Loss: 3.6508, Train D Loss: 0.2325
# Epoch [177/200], Train G Loss: 3.6223, Train D Loss: 0.2026
# Epoch [178/200], Train G Loss: 3.6672, Train D Loss: 0.1961
# Epoch [179/200], Train G Loss: 3.6339, Train D Loss: 0.2054
# Epoch [180/200], Train G Loss: 3.7470, Train D Loss: 0.2126
# Epoch [181/200], Train G Loss: 3.7289, Train D Loss: 0.2124
# Epoch [182/200], Train G Loss: 3.6688, Train D Loss: 0.2195
# Epoch [183/200], Train G Loss: 3.6399, Train D Loss: 0.2080
# Epoch [184/200], Train G Loss: 3.7236, Train D Loss: 0.2027
# Epoch [185/200], Train G Loss: 3.7447, Train D Loss: 0.2097
# Epoch [186/200], Train G Loss: 3.7531, Train D Loss: 0.2114
# Epoch [187/200], Train G Loss: 3.6614, Train D Loss: 0.2193
# Epoch [188/200], Train G Loss: 3.6910, Train D Loss: 0.2263
# Epoch [189/200], Train G Loss: 3.7514, Train D Loss: 0.1933
# Epoch [190/200], Train G Loss: 3.6585, Train D Loss: 0.2140
# Epoch [191/200], Train G Loss: 3.7347, Train D Loss: 0.2003
# Epoch [192/200], Train G Loss: 3.8475, Train D Loss: 0.1986
# Epoch [193/200], Train G Loss: 3.7579, Train D Loss: 0.2141
# Epoch [194/200], Train G Loss: 3.6714, Train D Loss: 0.2047
# Epoch [195/200], Train G Loss: 3.6819, Train D Loss: 0.2087
# Epoch [196/200], Train G Loss: 3.6795, Train D Loss: 0.2161
# Epoch [197/200], Train G Loss: 3.7337, Train D Loss: 0.2163
# Epoch [198/200], Train G Loss: 3.6791, Train D Loss: 0.2113
# Epoch [199/200], Train G Loss: 3.6708, Train D Loss: 0.2075
# Epoch [200/200], Train G Loss: 3.6970, Train D Loss: 0.2102
#
# Process finished with exit code 0

"""Eğitimde görülmemiş görüntülerde klasik yöntemlerle karşılaştırma."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from iyilestir import yukle, iyilestir
from veri import temiz_goruntuler, boz


def gri_dunya(x):
    return np.clip(x * (x.mean() / (x.mean((0, 1)) + 1e-6)), 0, 1)


def clahe(x):
    lab = cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255


net = yukle()
yontem = {"Bozuk girdi": lambda x: x, "Gri dünya": gri_dunya, "CLAHE": clahe,
          "SualtiNet": lambda x: iyilestir(net, x)}
_, test = temiz_goruntuler()
rng = np.random.default_rng(123)
skor = {k: [] for k in yontem}
satirlar = []
for ad, temiz in test.items():
    for i in range(10):
        bozuk = boz(temiz, rng)
        for k, f in yontem.items():
            c = f(bozuk).astype(np.float32)
            skor[k].append((psnr(temiz, c, data_range=1), ssim(temiz, c, channel_axis=2, data_range=1)))
        if i == 0:
            satirlar.append([bozuk] + [f(bozuk) for k, f in yontem.items() if k != "Bozuk girdi"] + [temiz])

tablo = "| Yöntem | PSNR (dB) | SSIM |\n|---|---|---|\n"
for k, v in skor.items():
    p, s = np.mean(v, axis=0)
    tablo += f"| {k} | {p:.2f} | {s:.3f} |\n"
print(tablo)
open("sonuclar.md", "w").write(tablo)

basliklar = ["Bozuk girdi", "Gri dünya", "CLAHE", "SualtiNet", "Gerçek"]
fig, ax = plt.subplots(len(satirlar), 5, figsize=(15, 2.6 * len(satirlar)))
for r, satir in enumerate(satirlar):
    for c, im in enumerate(satir):
        ax[r, c].imshow(im); ax[r, c].axis("off")
        if r == 0:
            ax[r, c].set_title(basliklar[c])
plt.tight_layout()
plt.savefig("karsilastirma.png", dpi=100)

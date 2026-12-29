import sys
import time
import numpy as np
import torch
from model import SualtiNet
from veri import temiz_goruntuler, sahne, boz

torch.manual_seed(0)
rng = np.random.default_rng(0)
egitim, _ = temiz_goruntuler()
kaynak = list(egitim.values()) + [sahne(rng) for _ in range(300)]
gercek = len(egitim)


def parca(n=96):
    i = rng.integers(gercek) if rng.random() < .5 else rng.integers(gercek, len(kaynak))
    im = kaynak[i]
    # önce büyük bir bölge bozulur, ortalama/sapma girdisi için bağlam geniş kalsın
    y, x = rng.integers(0, im.shape[0] - n + 1), rng.integers(0, im.shape[1] - n + 1)
    p = im[y:y + n, x:x + n]
    if rng.random() < .5:
        p = p[:, ::-1].copy()
    return boz(p, rng), p


def yigin(b=12):
    a, c = zip(*(parca() for _ in range(b)))
    t = lambda z: torch.from_numpy(np.stack(z).copy()).permute(0, 3, 1, 2)
    return t(a), t(c)


net = SualtiNet()
if "--devam" in sys.argv:
    net.load_state_dict(torch.load("sualti.pt", weights_only=True))
    rng = np.random.default_rng(1)
opt = torch.optim.Adam(net.parameters(), 8e-4 if "--devam" in sys.argv else 2e-3)
ADIM = 2000
plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ADIM)
bas = time.time()
for adim in range(1, ADIM + 1):
    x, y = yigin()
    kayip = (net(x) - y).abs().mean()
    opt.zero_grad(); kayip.backward(); opt.step(); plan.step()
    if adim % 250 == 0:
        print(f"adım {adim}  L1 {kayip.item():.4f}  süre {time.time() - bas:.0f} sn", flush=True)
    if time.time() - bas > 520:
        break
torch.save(net.state_dict(), "sualti.pt")
print("kaydedildi, adım:", adim, "parametre:", sum(p.numel() for p in net.parameters()))

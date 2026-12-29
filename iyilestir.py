"""Kullanım: python iyilestir.py girdi.jpg cikti.jpg  (video için .mp4)"""
import sys
import cv2
import numpy as np
import torch
from model import SualtiNet


def yukle():
    net = SualtiNet()
    net.load_state_dict(torch.load("sualti.pt", map_location="cpu", weights_only=True))
    return net.eval()


@torch.no_grad()
def iyilestir(net, rgb):
    """rgb: [0,1] aralığında HxWx3 float32."""
    x = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None]
    return net(x)[0].permute(1, 2, 0).clamp(0, 1).numpy()


def kare(net, bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return cv2.cvtColor((iyilestir(net, rgb) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    girdi, cikti = sys.argv[1:]
    net = yukle()
    im = cv2.imread(girdi)
    if im is not None and not girdi.lower().endswith((".mp4", ".avi", ".mov")):
        if not cv2.imwrite(cikti, kare(net, im)):
            sys.exit("Çıktı yazılamadı.")
    else:
        v = cv2.VideoCapture(girdi)
        ok, f = v.read()
        if not ok:
            sys.exit("Girdi okunamadı.")
        boyut = (f.shape[1], f.shape[0])
        yaz = cv2.VideoWriter(cikti, cv2.VideoWriter_fourcc(*"mp4v"), v.get(cv2.CAP_PROP_FPS) or 30, boyut)
        while ok:
            yaz.write(kare(net, f))
            ok, f = v.read()
        yaz.release()
    print("Bitti:", cikti)

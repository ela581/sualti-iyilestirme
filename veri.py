"""Temiz görüntüler ve sentetik sualtı bozulması."""
import cv2
import numpy as np
from skimage import data
from sklearn.datasets import load_sample_image

TEST_ADLARI = ["coffee", "flower", "chelsea"]  # eğitimde hiç kullanılmaz


def temiz_goruntuler():
    g = {ad: getattr(data, ad)() for ad in
         ["astronaut", "coffee", "chelsea", "rocket", "hubble_deep_field", "immunohistochemistry", "retina"]}
    g["china"] = load_sample_image("china.jpg")
    g["flower"] = load_sample_image("flower.jpg")
    for ad, im in g.items():
        k = 384 / max(im.shape[:2])
        g[ad] = cv2.resize(im[..., :3], None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    test = {a: g.pop(a) for a in TEST_ADLARI}
    return g, test


def sahne(rng, n=256):
    """Kapı, boru ve şekillerden oluşan rastgele yapay sahne."""
    renk = lambda: tuple(float(x) for x in rng.random(3))
    im = np.zeros((n, n, 3), np.float32) + np.array(renk(), np.float32)
    for _ in range(int(rng.integers(8, 25))):
        x, y = (int(v) for v in rng.integers(0, n, 2))
        w, h = (int(v) for v in rng.integers(8, n // 2, 2))
        tur = rng.integers(4)
        if tur == 0:
            cv2.rectangle(im, (x, y), (x + w, y + h), renk(), -1)
        elif tur == 1:
            cv2.circle(im, (x, y), w // 2, renk(), -1)
        elif tur == 2:
            cv2.line(im, (x, y), (x + w, y + h - n // 4), renk(), int(rng.integers(3, 18)))
        else:
            cv2.rectangle(im, (x, y), (x + w, y + h), renk(), int(rng.integers(4, 12)))
    return im


def boz(temiz, rng):
    """I = J*t + B*(1-t), t = exp(-beta*d). Kırmızı en hızlı sönümlenir."""
    h, w = temiz.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    aci = rng.random() * 2 * np.pi
    egim = (xx / w - .5) * np.cos(aci) + (yy / h - .5) * np.sin(aci)
    d = np.clip(rng.uniform(1, 4) + rng.uniform(0, 2) * egim, .3, None)[..., None]
    beta = np.array([rng.uniform(.35, .75), rng.uniform(.07, .25), rng.uniform(.05, .3)], np.float32)
    isik = np.array([rng.uniform(.02, .25), rng.uniform(.35, .75), rng.uniform(.35, .8)], np.float32)
    t = np.exp(-beta * d)
    im = temiz * t + isik * (1 - t)
    im = cv2.GaussianBlur(im, (0, 0), rng.uniform(.1, 1.0))
    im += rng.normal(0, rng.uniform(0, .02), im.shape)
    return np.clip(im, 0, 1).astype(np.float32)

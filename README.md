# SualtiNet: sualtı görüntüsü iyileştirme

## Problem
Su, ışığın özellikle kırmızı bileşenini yutar. Görüntüler mavi-yeşil, puslu ve düşük kontrastlı olur; bu da sualtı aracında nesne algılamayı zorlaştırır.

## Çözüm
Yaklaşık 50 bin parametreli küçük bir evrişimli ağ (genişletilmiş evrişim + artık bağlantı). Gerçek eşli veri yerine, fiziksel modelle sentetik bozulma üretilir: `I = J·e^(-βd) + B·(1 - e^(-βd))`, ek olarak bulanıklık ve gürültü.

## Sonuçlar
Eğitimde kullanılmayan 3 görüntü, her biri 10 rastgele bozulma ile:

| Yöntem | PSNR (dB) | SSIM |
|---|---|---|
| Bozuk girdi | 14.43 | 0.656 |
| Gri dünya | 16.17 | 0.675 |
| CLAHE | 14.04 | 0.640 |
| SualtiNet | 20.34 | 0.738 |

![karşılaştırma](karsilastirma.png)

## Sınırlar
- Eğitim ve test verisi sentetiktir. **Gerçek sualtı görüntülerindeki başarısı ölçülmedi.**
- Test seti küçüktür (3 görüntü), sayılar bir ön göstergedir.
- Bazı görüntülerde kırmızıyı fazla ekliyor (örnekteki kedi).
- Nesne algılamayı iyileştirip iyileştirmediği ayrıca test edilmelidir.

## Çalıştırma
```
pip install -r requirements.txt
python iyilestir.py girdi.jpg cikti.jpg   # hazır model ile (video için .mp4)
python degerlendir.py                     # tablo ve görsel
python egit.py && python egit.py --devam  # baştan eğitim (CPU'da yaklaşık 20 dk)
```

## Sonraki adımlar
1. Havuzda çekilmiş gerçek görüntülerle deneme.
2. UIEB veya EUVP gibi gerçek sualtı veri setleriyle ince ayar.
3. Algılama modelinin başarısını iyileştirmeli ve iyileştirmesiz karşılaştırma.

Örnek görüntüler scikit-image ve scikit-learn veri setlerindendir.

---
Yapay zeka desteğiyle geliştirildi.

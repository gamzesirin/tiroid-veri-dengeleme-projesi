# Dengesiz tiroid verisinde dengeleme yöntemlerinin PR-AUC'a etkisi

Bu klasör, makaledeki bütün sayıları yeniden üreten kodu ve çıktıları içerir.

## İçerik

| Dosya | Açıklama |
| --- | --- |
| `deney.py` | Deneyin tamamı: veri hazırlama, bölme, çapraz doğrulama, seçim, test, sentetik kayıt analizi |
| `requirements.txt` | Sabitlenmiş paket sürümleri (`uv pip freeze`) |
| `veri/` | UCI Thyroid Disease, `allhypo.data`, `allhypo.test`, `allhypo.names` (değiştirilmemiş) |
| `sonuclar/veri_ozeti.json` | Kayıt sayıları, eksik değerler, paket sürümleri |
| `sonuclar/cv_kat_sonuclari.csv` | Her tekrar × kat × koşul × model için doğrulama ölçütleri |
| `sonuclar/dogrulama_ozeti.csv` | Yapılandırma başına doğrulama özeti, eşik ve Orijinal'e göre fark |
| `sonuclar/secim.json` | Yalnızca doğrulamaya göre seçilen yapılandırma |
| `sonuclar/test_sonuclari.csv` | Bütün yapılandırmaların test sonuçları ve bootstrap güven aralıkları |
| `sonuclar/ek_analizler.json` | Teste bakarak seçim benzetimi ve sentetik kayıt analizi |
| `sonuclar/altgrup.csv` | Seçilen modelin cinsiyet ve yaş alt gruplarındaki test sonuçları |

## Çalıştırma

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python deney.py            # tam koşu
.venv/bin/python deney.py --hizli    # kodu denemek için kısa koşu (sonuçlar farklıdır)
```

Veri kaynağı: https://archive.ics.uci.edu/dataset/102/thyroid+disease
(doğrudan dosyalar: `https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/`).

## Tohumlar

| Amaç | Tohum |
| --- | --- |
| Geliştirme / test ayrımı | 42 |
| Çapraz doğrulama tekrarları | 11, 22, 33 |
| Kat içi dengeleme ve modeller | `1000 × tekrar tohumu + kat numarası` |
| Son modeller ve son dengeleme | 2024 |
| Bootstrap | 7 |

## Sızıntı kontrolü

- Tam kopya satırlar bölmeden önce silinir.
- Test kümesi en başta ayrılır; seçim `secim.json` dosyasına yazıldıktan sonra kullanılır.
- Eksik değer doldurma, ölçekleme ve dengeleme yalnızca eğitim katında öğrenilir.
- Doğrulama ve test kayıtlarına sentetik kayıt eklenmez.

Not: CTGAN eğitimi tek iş parçacığında ve sabit tohumla yapılır; yine de farklı
işlemci veya PyTorch sürümlerinde son ondalık basamaklarda küçük farklar görülebilir.

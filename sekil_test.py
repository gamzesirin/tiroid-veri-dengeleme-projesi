"""Şekil 2 (test PR eğrileri) ve Şekil 3 (LR kalibrasyon eğrileri).
Girdi: sonuclar/test_tahminleri.csv  ->  Kullanım: python sekil_test.py [csv_yolu]"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve

yol = sys.argv[1] if len(sys.argv) > 1 else "sonuclar/test_tahminleri.csv"
d = pd.read_csv(yol)
y = d["y"].values
virgul = plt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

def bicim(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="0.9", lw=0.8); ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(virgul); ax.yaxis.set_major_formatter(virgul)

def sayi(v, n=3):
    return f"{v:.{n}f}".replace(".", ",")

# ---- Şekil 2: Tablo 3'teki yapılandırmaların test PR eğrileri ----
pr = [
    ("RAO|1.0|RF|yaprak=1",   "RF + RAÖ 1,0 (seçilen)",  "#1f4e79", "-"),
    ("Orijinal|0.0|RF|yaprak=1", "RF + Orijinal",        "#6fa8dc", "--"),
    ("SMOTENC|1.0|MLP|64-32", "MLP + SMOTENC 1,0",       "#2e8b57", "-"),
    ("Orijinal|0.0|LR|C=10",  "LR + Orijinal",           "#b03a2e", "-"),
]
fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=300)
for kol, ad, renk, cizgi in pr:
    k, du, _ = precision_recall_curve(y, d[kol])
    ax.step(du, k, where="post", color=renk, ls=cizgi, lw=1.6,
            label=f"{ad}  (PR-AUC {sayi(average_precision_score(y, d[kol]), 4 if 'RF' in kol else 3)})")
ax.axhline(y.mean(), color="0.4", ls=":", lw=1.2, label=f"Pozitif oranı ({sayi(y.mean())})")
ax.set_xlabel("Duyarlılık"); ax.set_ylabel("Kesinlik")
ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.03)
bicim(ax); ax.legend(frameon=False, fontsize=8.5, loc="lower left")
fig.tight_layout(); fig.savefig("sekil2_test_pr_egrileri.png"); plt.close(fig)

# ---- Şekil 3: LR (C=10) kalibrasyonu, oran 1,0 ----
kal = [
    ("Orijinal|0.0|LR|C=10", "Orijinal", "#333333", "o"),
    ("RAO|1.0|LR|C=10",      "RAÖ",      "#1f4e79", "s"),
    ("SMOTENC|1.0|LR|C=10",  "SMOTENC",  "#2e8b57", "D"),
    ("CTGAN|1.0|LR|C=10",    "CTGAN",    "#b03a2e", "^"),
]
fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=300)
ax.plot([0, 1], [0, 1], color="0.5", ls="--", lw=1, label="Mükemmel kalibrasyon")
for kol, ad, renk, m in kal:
    gercek, tahmin = calibration_curve(y, d[kol], n_bins=5, strategy="uniform")
    ax.plot(tahmin, gercek, marker=m, color=renk, lw=1.4, ms=5,
            label=f"{ad}  (Brier {sayi(brier_score_loss(y, d[kol]), 4)})")
ax.set_xlabel("Ortalama tahmin olasılığı"); ax.set_ylabel("Gözlenen pozitif oranı")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
bicim(ax); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.tight_layout(); fig.savefig("sekil3_lr_kalibrasyon.png"); plt.close(fig)

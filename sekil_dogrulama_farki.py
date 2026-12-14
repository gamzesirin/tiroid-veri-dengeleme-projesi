"""Şekil 1: Dengeleme yöntemlerinin Orijinal koşula göre doğrulama PR-AUC farkı (%95 GA).
Değerler makaledeki Tablo 1'den (sonuclar/dogrulama_ozeti.csv) alınmıştır."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.formatter.use_locale": False})

# (aile, yöntem, fark, alt, üst)
veri = [
    ("LR",  "RAÖ",     -0.006, -0.017, 0.005),
    ("LR",  "SMOTENC", -0.010, -0.025, 0.005),
    ("LR",  "CTGAN",   -0.031, -0.071, 0.009),
    ("MLP", "RAÖ",      0.001, -0.013, 0.015),
    ("MLP", "SMOTENC",  0.001, -0.011, 0.013),
    ("MLP", "CTGAN",   -0.014, -0.044, 0.016),
    ("RF",  "RAÖ",      0.002, -0.003, 0.007),
    ("RF",  "SMOTENC",  0.002, -0.005, 0.008),
    ("RF",  "CTGAN",   -0.015, -0.045, 0.014),
]
isaret = {"RAÖ": ("o", "#1f4e79"), "SMOTENC": ("s", "#2e8b57"), "CTGAN": ("^", "#b03a2e")}

fig, ax = plt.subplots(figsize=(6.3, 3.9), dpi=300)
y, etiketler, ypos = 0, [], []
onceki = None
for aile, yontem, f, a, u in veri:
    if onceki and aile != onceki:
        y += 0.6
    m, c = isaret[yontem]
    ax.errorbar(f, -y, xerr=[[f - a], [u - f]], fmt=m, color=c, ms=6,
                capsize=3, lw=1.4, label=yontem if aile == "LR" else None)
    etiketler.append(f"{aile} – {yontem}"); ypos.append(-y)
    onceki = aile; y += 1

ax.axvline(0, color="0.3", ls="--", lw=1)
ax.set_yticks(ypos, etiketler)
ax.set_xlabel("Orijinal koşula göre doğrulama PR-AUC farkı (%95 GA)")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="0.9", lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", fontsize=9)
fig.tight_layout()
fig.savefig("sekil1_dogrulama_farki.png")

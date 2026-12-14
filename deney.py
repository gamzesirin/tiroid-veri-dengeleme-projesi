"""
Dengesiz tiroid verisinde (UCI Thyroid Disease, allhypo) veri dengeleme
yontemlerinin PR-AUC'a etkisi -- sizinti kontrollu deney.

Calistirma:  .venv/bin/python deney.py
Ciktilar:    sonuclar/ klasoru (CSV ve JSON)

Tasarim ozeti
- allhypo.data + allhypo.test birlestirilir, tam kopya satirlar silinir.
- %20 bagimsiz test kumesi (tabakali, tohum 42) bir kez ayrilir.
- Gelistirme kumesinde 3 tekrar x 5 kat tabakali capraz dogrulama.
- Eksik veri doldurma, olcekleme ve DENGELEME yalnizca egitim katinda
  ogrenilir/uygulanir; dogrulama ve test kayitlarina hic dokunulmaz.
- Secim yalnizca dogrulama PR-AUC'una gore yapilir ve secim.json'a yazilir;
  test kumesi ancak bundan sonra acilir.
"""
import json
import os
os.environ.setdefault("PYTHONWARNINGS", "ignore")  # alt surecler icin
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

KOK = Path(__file__).resolve().parent
VERI = KOK / "veri"
CIKTI = KOK / "sonuclar"
CIKTI.mkdir(exist_ok=True)

# ----------------------------------------------------------------- tohumlar
TOHUM_TEST = 42                 # gelistirme / test ayrimi
TOHUM_TEKRAR = [11, 22, 33]     # capraz dogrulama tekrarlari
TOHUM_SON = 2024                # son modelin egitimi ve dengelemesi
TOHUM_BOOT = 7                  # bootstrap
N_KAT = 5
N_BOOT = 2000
HIZLI = "--hizli" in sys.argv   # kod denemesi icin kisa kosu

SUTUNLAR = ["age", "sex", "on_thyroxine", "query_on_thyroxine",
            "on_antithyroid_medication", "sick", "pregnant", "thyroid_surgery",
            "I131_treatment", "query_hypothyroid", "query_hyperthyroid",
            "lithium", "goitre", "tumor", "hypopituitary", "psych",
            "TSH_measured", "TSH", "T3_measured", "T3", "TT4_measured", "TT4",
            "T4U_measured", "T4U", "FTI_measured", "FTI", "TBG_measured", "TBG",
            "referral_source", "label"]
SAYISAL = ["age", "TSH", "T3", "TT4", "T4U", "FTI"]
IKILI = ["on_thyroxine", "query_on_thyroxine", "on_antithyroid_medication",
         "sick", "pregnant", "thyroid_surgery", "I131_treatment",
         "query_hypothyroid", "query_hyperthyroid", "lithium", "goitre",
         "tumor", "hypopituitary", "psych", "TSH_measured", "T3_measured",
         "TT4_measured", "T4U_measured", "FTI_measured"]
KATEGORIK = IKILI + ["sex", "referral_source"]
# Kategori duzeyleri veri sozlugunden (allhypo.names) sabitlenir; veriden
# ogrenilmedigi icin sizinti kaynagi degildir. "U" = cinsiyet bilinmiyor.
DUZEYLER = {c: ["f", "t"] for c in IKILI}
DUZEYLER["sex"] = ["F", "M", "U"]
DUZEYLER["referral_source"] = ["WEST", "STMW", "SVHC", "SVI", "SVHD", "other"]
OLCUM = {"TSH": "TSH_measured", "T3": "T3_measured", "TT4": "TT4_measured",
         "T4U": "T4U_measured", "FTI": "FTI_measured"}


# ------------------------------------------------------------- veri yukleme
def veri_yukle():
    parcalar = []
    for ad in ["allhypo.data", "allhypo.test"]:
        d = pd.read_csv(VERI / ad, header=None, names=SUTUNLAR, na_values="?")
        d["label"] = d["label"].str.split("|").str[0].str.rstrip(".")
        parcalar.append(d)
    df = pd.concat(parcalar, ignore_index=True)
    ozet = {"ham_kayit": int(len(df)),
            "ham_etiket": df["label"].value_counts().to_dict()}
    df = df.drop(columns=["TBG", "TBG_measured"])       # TBG tumuyle eksik
    df.loc[df["age"] > 120, "age"] = np.nan             # 455 yas: giris hatasi
    df["y"] = (df["label"] != "negative").astype(int)
    onceki = len(df)
    df = df.drop_duplicates(subset=SAYISAL + KATEGORIK + ["y"]).reset_index(drop=True)
    ozet["silinen_kopya"] = int(onceki - len(df))
    ozet["kayit"] = int(len(df))
    ozet["pozitif"] = int(df["y"].sum())
    ozet["eksik"] = df[SAYISAL + ["sex"]].isna().sum().to_dict()
    return df, ozet


# -------------------------------------------------------------- on isleme
class OnIsleme:
    """Yalnizca egitim verisinde ogrenilen doldurma + olcekleme."""

    def fit(self, df):
        x = df[SAYISAL].copy()
        x["TSH"] = np.log1p(x["TSH"])
        self.medyan = x.median()
        x = x.fillna(self.medyan)
        self.ort = x.mean()
        self.ss = x.std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, df):
        x = df[SAYISAL].copy()
        x["TSH"] = np.log1p(x["TSH"])
        x = (x.fillna(self.medyan) - self.ort) / self.ss
        k = df[KATEGORIK].copy()
        k["sex"] = k["sex"].fillna("U")
        return pd.concat([x, k], axis=1).reset_index(drop=True)

    def ham_birim(self, X):
        """Olcekli sayisal sutunlari ham klinik birimlere cevirir."""
        x = X[SAYISAL] * self.ss + self.ort
        x["TSH"] = np.expm1(x["TSH"])
        return x


def tek_sicak(X):
    parcalar = [X[SAYISAL].to_numpy(dtype=float)]
    for c in KATEGORIK:
        duz = DUZEYLER[c]
        m = np.zeros((len(X), len(duz)))
        for j, d in enumerate(duz):
            m[:, j] = (X[c].to_numpy() == d)
        parcalar.append(m[:, 1:] if len(duz) == 2 else m)
    return np.hstack(parcalar)


# ---------------------------------------------------------------- dengeleme
ORANLAR = [0.5, 1.0]   # hedef pozitif/negatif orani


def n_yeni(y, oran):
    n_neg, n_poz = int((y == 0).sum()), int((y == 1).sum())
    return max(int(round(oran * n_neg)) - n_poz, 0)


def rao(X, y, oran, tohum):
    rng = np.random.default_rng(tohum)
    poz = np.flatnonzero(y == 1)
    sec = rng.choice(poz, size=n_yeni(y, oran), replace=True)
    return X.iloc[sec].reset_index(drop=True)


def smotenc(X, y, oran, tohum):
    from imblearn.over_sampling import SMOTENC
    kat_idx = [X.columns.get_loc(c) for c in KATEGORIK]
    n_neg = int((y == 0).sum())
    hedef = {1: int(round(oran * n_neg))}
    s = SMOTENC(categorical_features=kat_idx, sampling_strategy=hedef,
                k_neighbors=5, random_state=tohum)
    Xr, yr = s.fit_resample(X, y)
    return Xr.iloc[len(X):].reset_index(drop=True)   # yalniz sentetikler


def ctgan_uret(X, y, n, tohum, epochs=500):
    import torch
    from ctgan import CTGAN
    torch.set_num_threads(1)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    azinlik = X[y == 1].reset_index(drop=True)
    m = CTGAN(epochs=epochs, batch_size=50, pac=10, verbose=False,
              enable_gpu=False)
    m.set_random_state(tohum)
    m.fit(azinlik, discrete_columns=KATEGORIK)
    s = m.sample(n)
    return s[X.columns].reset_index(drop=True)


def kosullari_kur(X, y, tohum, ctgan_epochs=500):
    """Her kosul icin (X_egitim, y_egitim, sentetik_sayisi) dondurur."""
    y = np.asarray(y)
    kosul = {("Orijinal", 0.0): (X, y, 0)}
    ct_hepsi = ctgan_uret(X, y, n_yeni(y, max(ORANLAR)), tohum, ctgan_epochs)
    for oran in ORANLAR:
        n = n_yeni(y, oran)
        ekler = {"RAO": rao(X, y, oran, tohum),
                 "SMOTENC": smotenc(X, y, oran, tohum),
                 "CTGAN": ct_hepsi.iloc[:n].reset_index(drop=True)}
        for ad, ek in ekler.items():
            Xb = pd.concat([X, ek], ignore_index=True)
            yb = np.concatenate([y, np.ones(len(ek), dtype=int)])
            kosul[(ad, oran)] = (Xb, yb, len(ek))
    return kosul


# ------------------------------------------------------------------ modeller
def model_izgarasi(tohum):
    return {
        ("LR", "C=0.1"): LogisticRegression(C=0.1, max_iter=5000),
        ("LR", "C=1"): LogisticRegression(C=1.0, max_iter=5000),
        ("LR", "C=10"): LogisticRegression(C=10.0, max_iter=5000),
        ("RF", "yaprak=1"): RandomForestClassifier(
            n_estimators=300, min_samples_leaf=1, random_state=tohum, n_jobs=1),
        ("RF", "yaprak=5"): RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=tohum, n_jobs=1),
        ("MLP", "32"): MLPClassifier(hidden_layer_sizes=(32,), alpha=1e-3,
                                     max_iter=500, random_state=tohum),
        ("MLP", "64-32"): MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                        max_iter=500, random_state=tohum),
    }


def esik_olcut(y, p, esik):
    t = (p >= esik).astype(int)
    tp = int(((t == 1) & (y == 1)).sum())
    fp = int(((t == 1) & (y == 0)).sum())
    fn = int(((t == 0) & (y == 1)).sum())
    duy = tp / (tp + fn) if tp + fn else np.nan
    kes = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    return duy, kes, f1


# ------------------------------------------------------- capraz dogrulama
def kat_calistir(gel, tekrar, kat, egt_idx, dog_idx, ctgan_epochs):
    tohum = 1000 * TOHUM_TEKRAR[tekrar] + kat
    egt, dog = gel.iloc[egt_idx], gel.iloc[dog_idx]
    oi = OnIsleme().fit(egt)                 # yalniz egitim kati
    Xe, Xd = oi.transform(egt), oi.transform(dog)
    ye, yd = egt["y"].to_numpy(), dog["y"].to_numpy()
    Zd = tek_sicak(Xd)
    kayit, tahmin = [], {}
    for (yontem, oran), (Xb, yb, n_sent) in kosullari_kur(Xe, ye, tohum, ctgan_epochs).items():
        Zb = tek_sicak(Xb)
        for (aile, ayar), model in model_izgarasi(tohum).items():
            model.fit(Zb, yb)
            p = model.predict_proba(Zd)[:, 1]
            duy, kes, f1 = esik_olcut(yd, p, 0.5)
            kayit.append(dict(
                tekrar=tekrar, kat=kat, yontem=yontem, oran=oran, aile=aile,
                ayar=ayar, n_sentetik=n_sent,
                pr_auc=average_precision_score(yd, p),
                roc_auc=roc_auc_score(yd, p), brier=brier_score_loss(yd, p),
                ort_olasilik=float(p.mean()), duy05=duy, kes05=kes, f105=f1))
            tahmin[(yontem, oran, aile, ayar, tekrar)] = (dog_idx, p)
    return kayit, tahmin


def duzeltilmis_ga(fark, oran_test_egitim=1 / (N_KAT - 1)):
    """Nadeau & Bengio (2003) duzeltilmis yeniden ornekleme t araligi."""
    fark = np.asarray(fark)
    J = len(fark)
    ort, s2 = fark.mean(), fark.var(ddof=1)
    if s2 == 0:
        return ort, ort, ort
    se = np.sqrt((1 / J + oran_test_egitim) * s2)
    t = stats.t.ppf(0.975, J - 1)
    return ort, ort - t * se, ort + t * se


def en_iyi_f1_esigi(y, p):
    kes, duy, esik = precision_recall_curve(y, p)
    f1 = 2 * kes[:-1] * duy[:-1] / np.clip(kes[:-1] + duy[:-1], 1e-12, None)
    return float(esik[int(np.argmax(f1))])


# --------------------------------------------------------- sentetik analiz
def gower_en_yakin(A, B, aralik, kendisi=False):
    """A'daki her kaydin B'deki en yakin kayda Gower uzakligi."""
    An, Bn = A[SAYISAL].to_numpy(float), B[SAYISAL].to_numpy(float)
    Ak, Bk = A[KATEGORIK].to_numpy(str), B[KATEGORIK].to_numpy(str)
    p = len(SAYISAL) + len(KATEGORIK)
    en = np.empty(len(A))
    for i in range(len(A)):
        d = (np.abs(Bn - An[i]) / aralik).sum(1) + (Bk != Ak[i]).sum(1)
        d = d / p
        if kendisi:
            d[i] = np.inf
        en[i] = d.min()
    return en


def gercekcilik(X, oi, gozlenen):
    """Ham birimlerde klinik tutarlilik kontrolleri (oranlar)."""
    h = oi.ham_birim(X)
    k = X[KATEGORIK]
    n = len(X)
    r = {}
    r["negatif_hormon"] = float((h[["TSH", "T3", "TT4", "T4U", "FTI"]] < 0).any(axis=1).mean())
    disinda = np.zeros(n, dtype=bool)
    for c in SAYISAL:
        lo, hi = gozlenen[c]
        disinda |= ((h[c] < lo - 1e-9) | (h[c] > hi + 1e-9)).to_numpy()
    r["gozlenen_aralik_disi"] = float(disinda.mean())
    r["gebe_erkek"] = float(((k["pregnant"] == "t") & (k["sex"] == "M")).mean())
    r["gebe_50_yas_ustu"] = float(((k["pregnant"] == "t") & (h["age"] > 50)).mean())
    # olculmedi (f) isaretli oldugu halde doldurma medyanindan farkli deger
    tutarsiz = np.zeros(n, dtype=bool)
    for c, bayrak in OLCUM.items():
        dolgu = (oi.medyan[c] - oi.ort[c]) / oi.ss[c]
        tutarsiz |= ((k[bayrak] == "f") & (np.abs(X[c] - dolgu) > 1e-6)).to_numpy()
    r["olculmedi_ama_deger_var"] = float(tutarsiz.mean())
    # FTI ~ TT4 / T4U iliskisi (uc olcum de mevcutsa)
    m = ((k["TT4_measured"] == "t") & (k["T4U_measured"] == "t") &
         (k["FTI_measured"] == "t")).to_numpy()
    if m.sum():
        beklenen = h["TT4"][m] / h["T4U"][m].clip(lower=1e-6)
        sapma = np.abs(h["FTI"][m] - beklenen) / beklenen.abs().clip(lower=1e-6)
        r["fti_tutarsiz_%10"] = float((sapma > 0.10).mean())
        r["fti_n"] = int(m.sum())
    # hipotiroidi icin TSH yuksekligi beklenir
    mt = (k["TSH_measured"] == "t").to_numpy()
    r["tsh_olculmus_ve_6dan_kucuk"] = float((h["TSH"][mt] < 6.0).mean()) if mt.sum() else None
    r["tsh_olculmemis"] = float((~mt).mean())
    r["n"] = int(n)
    return r


# -------------------------------------------------------------------- ana
def main():
    import ctgan
    import imblearn
    import sklearn
    import torch
    df, veri_ozet = veri_yukle()
    gel, test = train_test_split(df, test_size=0.20, stratify=df["y"],
                                 random_state=TOHUM_TEST)
    gel, test = gel.reset_index(drop=True), test.reset_index(drop=True)
    veri_ozet.update(gelistirme=int(len(gel)), gelistirme_pozitif=int(gel.y.sum()),
                     test=int(len(test)), test_pozitif=int(test.y.sum()),
                     surumler=dict(python=sys.version.split()[0], numpy=np.__version__,
                                   pandas=pd.__version__, sklearn=sklearn.__version__,
                                   imblearn=imblearn.__version__, ctgan=ctgan.__version__,
                                   torch=torch.__version__))
    json.dump(veri_ozet, open(CIKTI / "veri_ozeti.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(veri_ozet, indent=2, ensure_ascii=False))

    ctgan_epochs = 20 if HIZLI else 500
    tekrarlar = range(1 if HIZLI else len(TOHUM_TEKRAR))

    # ---------------- 1) capraz dogrulama (test kumesi KULLANILMAZ)
    isler = []
    for t in tekrarlar:
        skf = StratifiedKFold(N_KAT, shuffle=True, random_state=TOHUM_TEKRAR[t])
        for k, (ei, di) in enumerate(skf.split(gel, gel["y"])):
            isler.append((t, k, ei, di))
    cikti = Parallel(n_jobs=min(8, os.cpu_count()))(
        delayed(kat_calistir)(gel, t, k, ei, di, ctgan_epochs) for t, k, ei, di in isler)
    kayitlar = [r for c in cikti for r in c[0]]
    tahminler = {}
    for c in cikti:
        for anahtar, (idx, p) in c[1].items():
            tahminler.setdefault(anahtar, []).append((idx, p))
    cv = pd.DataFrame(kayitlar)
    cv.to_csv(CIKTI / "cv_kat_sonuclari.csv", index=False)

    anahtar = ["yontem", "oran", "aile", "ayar"]
    ozet = cv.groupby(anahtar).agg(
        pr_auc_ort=("pr_auc", "mean"), pr_auc_ss=("pr_auc", "std"),
        roc_auc_ort=("roc_auc", "mean"), brier_ort=("brier", "mean"),
        ort_olasilik=("ort_olasilik", "mean"), duy05=("duy05", "mean"),
        kes05=("kes05", "mean"), f105=("f105", "mean"),
        n_sentetik=("n_sentetik", "mean")).reset_index()

    # kat disi (OOF) tahminlerden esik ve esikteki olcutler
    yg = gel["y"].to_numpy()
    satirlar = []
    for _, r in ozet.iterrows():
        ys, ps = [], []
        for t in tekrarlar:
            for idx, p in tahminler[(r.yontem, r.oran, r.aile, r.ayar, t)]:
                ys.append(yg[idx]); ps.append(p)
        ys, ps = np.concatenate(ys), np.concatenate(ps)
        esik = en_iyi_f1_esigi(ys, ps)
        duy, kes, f1 = esik_olcut(ys, ps, esik)
        satirlar.append(dict(esik=esik, duy_esik=duy, kes_esik=kes, f1_esik=f1))
    ozet = pd.concat([ozet, pd.DataFrame(satirlar)], axis=1)

    # Orijinal kosula gore eslesmis PR-AUC farki (ayni aile+ayar, ayni katlar)
    taban = cv[cv.yontem == "Orijinal"].set_index(["aile", "ayar", "tekrar", "kat"])["pr_auc"]
    farklar = []
    for _, r in ozet.iterrows():
        alt = cv[(cv.yontem == r.yontem) & (cv.oran == r.oran) & (cv.aile == r.aile) &
                 (cv.ayar == r.ayar)].set_index(["aile", "ayar", "tekrar", "kat"])["pr_auc"]
        f = (alt - taban.reindex(alt.index)).to_numpy()
        farklar.append(dict(zip(["fark_ort", "fark_alt", "fark_ust"], duzeltilmis_ga(f))))
    ozet = pd.concat([ozet, pd.DataFrame(farklar)], axis=1)
    # RAO'ya gore eslesmis fark (ayni oran, aile, ayar, ayni katlar): AS4
    ix = ["oran", "aile", "ayar", "tekrar", "kat"]
    rao_t = cv[cv.yontem == "RAO"].set_index(ix)["pr_auc"]
    farklar = []
    for _, r in ozet.iterrows():
        if r.yontem not in ("SMOTENC", "CTGAN"):
            farklar.append(dict(rao_fark_ort=np.nan, rao_fark_alt=np.nan, rao_fark_ust=np.nan))
            continue
        alt = cv[(cv.yontem == r.yontem) & (cv.oran == r.oran) & (cv.aile == r.aile) &
                 (cv.ayar == r.ayar)].set_index(ix)["pr_auc"]
        f = (alt - rao_t.reindex(alt.index)).to_numpy()
        farklar.append(dict(zip(["rao_fark_ort", "rao_fark_alt", "rao_fark_ust"], duzeltilmis_ga(f))))
    ozet = pd.concat([ozet, pd.DataFrame(farklar)], axis=1)
    ozet.to_csv(CIKTI / "dogrulama_ozeti.csv", index=False)

    # ---------------- 2) secim: yalnizca dogrulama sonuclari
    # birincil: PR-AUC (3 ondaliga yuvarlanmis esitlik); sonra duyarlilik,
    # F1, daha az sentetik kayit.
    s = ozet.assign(pr3=ozet.pr_auc_ort.round(3), duy3=ozet.duy_esik.round(3),
                    f13=ozet.f1_esik.round(3))
    s = s.sort_values(["pr3", "duy3", "f13", "n_sentetik"],
                      ascending=[False, False, False, True])
    secilen = s.iloc[0]
    secim = {k: (secilen[k].item() if hasattr(secilen[k], "item") else secilen[k])
             for k in anahtar + ["pr_auc_ort", "pr_auc_ss", "esik", "duy_esik",
                                 "kes_esik", "f1_esik", "n_sentetik"]}
    json.dump(secim, open(CIKTI / "secim.json", "w"), indent=2, ensure_ascii=False)
    print("SECIM (yalniz dogrulama):", secim)

    # ---------------- 3) test kumesi: secim dondurulduktan sonra acilir
    oi = OnIsleme().fit(gel)
    Xg, Xt = oi.transform(gel), oi.transform(test)
    yt = test["y"].to_numpy()
    Zt = tek_sicak(Xt)
    kosullar = kosullari_kur(Xg, yg, TOHUM_SON, ctgan_epochs)
    test_p = {}
    for (yontem, oran), (Xb, yb, n_sent) in kosullar.items():
        Zb = tek_sicak(Xb)
        for (aile, ayar), model in model_izgarasi(TOHUM_SON).items():
            model.fit(Zb, yb)
            test_p[(yontem, oran, aile, ayar)] = model.predict_proba(Zt)[:, 1]

    rng = np.random.default_rng(TOHUM_BOOT)
    poz, neg = np.flatnonzero(yt == 1), np.flatnonzero(yt == 0)
    boot_idx = [np.concatenate([rng.choice(poz, len(poz)), rng.choice(neg, len(neg))])
                for _ in range(N_BOOT)]

    def ga(fonk):
        d = np.array([fonk(b) for b in boot_idx])
        return float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))

    esikler = ozet.set_index(anahtar)["esik"]
    tsat = []
    boot_ap = {}
    for a, p in test_p.items():
        e = float(esikler[a])
        duy, kes, f1 = esik_olcut(yt, p, e)
        boot_ap[a] = np.array([average_precision_score(yt[b], p[b]) for b in boot_idx])
        d = dict(zip(anahtar, a), pr_auc=average_precision_score(yt, p),
                 pr_alt=float(np.percentile(boot_ap[a], 2.5)),
                 pr_ust=float(np.percentile(boot_ap[a], 97.5)),
                 roc_auc=roc_auc_score(yt, p), brier=brier_score_loss(yt, p),
                 ort_olasilik=float(p.mean()), esik=e, duy=duy, kes=kes, f1=f1)
        for ad, j in [("duy", 0), ("kes", 1), ("f1", 2)]:
            d[ad + "_alt"], d[ad + "_ust"] = ga(lambda b, j=j: esik_olcut(yt[b], p[b], e)[j])
        tsat.append(d)
    tdf = pd.DataFrame(tsat)
    tdf.to_csv(CIKTI / "test_sonuclari.csv", index=False)

    sa = tuple(secim[k] for k in anahtar)
    ta = ("Orijinal", 0.0, sa[2], sa[3])
    ek = {"secilen": dict(zip(anahtar, sa)),
          "test_yaygınlik": float(yt.mean())}
    f = boot_ap[sa] - boot_ap[ta]
    ek["secilen_eksi_orijinal_test_pr_auc"] = dict(
        fark=float(average_precision_score(yt, test_p[sa]) - average_precision_score(yt, test_p[ta])),
        alt=float(np.percentile(f, 2.5)), ust=float(np.percentile(f, 97.5)))
    # teste bakarak secim yapilsaydi: iyimserlik tahmini
    M = np.vstack([boot_ap[a] for a in test_p])
    gercek_ap = {a: average_precision_score(yt, p) for a, p in test_p.items()}
    en_iyi_test = max(gercek_ap, key=gercek_ap.get)
    ek["teste_bakarak_secim"] = dict(
        en_iyi_test_yapilandirma=dict(zip(anahtar, en_iyi_test)),
        en_iyi_test_pr_auc=float(gercek_ap[en_iyi_test]),
        dogrulama_secimi_test_pr_auc=float(gercek_ap[sa]),
        bootstrap_ort_maks=float(M.max(0).mean()),
        bootstrap_ort_secilen=float(boot_ap[sa].mean()),
        bootstrap_iyimserlik=float((M.max(0) - boot_ap[sa]).mean()),
        iyimserlik_alt=float(np.percentile(M.max(0) - boot_ap[sa], 2.5)),
        iyimserlik_ust=float(np.percentile(M.max(0) - boot_ap[sa], 97.5)),
        dogrulama_test_siralama_spearman=float(stats.spearmanr(
            [ozet.set_index(anahtar).loc[a, "pr_auc_ort"] for a in test_p],
            [gercek_ap[a] for a in test_p]).statistic))

    # ayni benzetim her model ailesi icin ayri ayri
    sirali = s.set_index(anahtar)
    aile_b = {}
    for aile in ["LR", "RF", "MLP"]:
        adaylar = [a for a in test_p if a[2] == aile]
        dog_sec = next(a for a in sirali.index if a[2] == aile)   # dogrulama sirasi
        test_sec = max(adaylar, key=gercek_ap.get)
        Ma = np.vstack([boot_ap[a] for a in adaylar])
        iy = Ma.max(0) - boot_ap[dog_sec]
        aile_b[aile] = dict(
            dogrulama_secimi=dict(zip(anahtar, dog_sec)),
            dogrulama_pr_auc=float(sirali.loc[dog_sec, "pr_auc_ort"]),
            dogrulama_secimi_test_pr_auc=float(gercek_ap[dog_sec]),
            teste_gore_en_iyi=dict(zip(anahtar, test_sec)),
            teste_gore_en_iyi_pr_auc=float(gercek_ap[test_sec]),
            gozlenen_fark=float(gercek_ap[test_sec] - gercek_ap[dog_sec]),
            bootstrap_iyimserlik=float(iy.mean()),
            iyimserlik_alt=float(np.percentile(iy, 2.5)),
            iyimserlik_ust=float(np.percentile(iy, 97.5)))
    ek["aile_bazinda_teste_bakarak_secim"] = aile_b
    tp = pd.DataFrame({"|".join(map(str, a)): p for a, p in test_p.items()})
    tp.insert(0, "y", yt)
    tp.to_csv(CIKTI / "test_tahminleri.csv", index=False)

    # alt grup (secilen model, secilen esik)
    p, e = test_p[sa], float(esikler[sa])
    gruplar = {"Kadın": (test.sex == "F"), "Erkek": (test.sex == "M"),
               "Cinsiyet bilinmiyor": test.sex.isna(),
               "Yaş < 60": (test.age < 60), "Yaş ≥ 60": (test.age >= 60)}
    alt = []
    for ad, m in gruplar.items():
        m = m.to_numpy()
        duy, kes, f1 = esik_olcut(yt[m], p[m], e)
        alt.append(dict(grup=ad, n=int(m.sum()), pozitif=int(yt[m].sum()),
                        duy=duy, kes=kes, f1=f1,
                        pr_auc=average_precision_score(yt[m], p[m]) if yt[m].sum() >= 5 else np.nan,
                        yanlis_negatif=int(((p[m] < e) & (yt[m] == 1)).sum()),
                        yanlis_pozitif=int(((p[m] >= e) & (yt[m] == 0)).sum())))
    pd.DataFrame(alt).to_csv(CIKTI / "altgrup.csv", index=False)

    # ---------------- 4) sentetik kayitlarin incelenmesi (gelistirme kumesi)
    gp = Xg[yg == 1].reset_index(drop=True)
    n_poz = len(gp)
    ham_g = oi.ham_birim(Xg)
    gozlenen = {c: (float(ham_g[c].min()), float(ham_g[c].max())) for c in SAYISAL}
    aralik = (Xg[SAYISAL].max() - Xg[SAYISAL].min()).to_numpy()
    rf = RandomForestClassifier(n_estimators=300, random_state=TOHUM_SON).fit(tek_sicak(Xg), yg)
    sent = {"gercek_pozitif": gercekcilik(gp, oi, gozlenen)}
    gg = gower_en_yakin(gp, gp, aralik, kendisi=True)
    sent["gercek_pozitif"]["en_yakin_medyan"] = float(np.median(gg))
    sent["gercek_pozitif"]["en_yakin_p5"] = float(np.percentile(gg, 5))
    for yontem in ["SMOTENC", "CTGAN"]:
        Xb, yb, n_sent = kosullar[(yontem, 1.0)]
        S = Xb.iloc[len(Xg):].reset_index(drop=True)
        r = gercekcilik(S, oi, gozlenen)
        d = gower_en_yakin(S, gp, aralik)
        r["birebir_kopya"] = float((d < 1e-9).mean())
        r["en_yakin_medyan"] = float(np.median(d))
        r["en_yakin_p5"] = float(np.percentile(d, 5))
        r["gercekten_daha_yakin"] = float((d < np.median(gg)).mean())
        r["rf_pozitif_der"] = float((rf.predict_proba(tek_sicak(S))[:, 1] >= 0.5).mean())
        sent[yontem] = r
    ek["sentetik"] = sent
    ek["gelistirme_pozitif"] = n_poz
    json.dump(ek, open(CIKTI / "ek_analizler.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(ek, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

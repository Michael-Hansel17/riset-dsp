"""Memuat ESC-50, memilih klip kelas/derau/alarm palsu, dan menyimpan hasil praproses (cache .npz)."""
import numpy as np
import pandas as pd

from . import konfig as K
from .praproses import baca_mono, praproses


def meta_esc50():
    m = pd.read_csv(K.ESC50_META)
    m["kelas"] = m.category.map(K.ESC_KE_KELAS)
    return m


def pilih(m, peran):
    if peran == "kelas":
        return m[m.kelas.notna()].reset_index(drop=True)
    if peran == "derau":
        return m[m.category.isin(K.DERAU)].reset_index(drop=True)
    if peran == "alarm":
        return m[m.category.isin(K.ALARM_PALSU)].reset_index(drop=True)
    raise ValueError(peran)


def path_cache(peran, W, sr=K.SR):
    return K.PRAPROSES / f"{peran}_W{W:g}_sr{sr}.npz"


def bangun_cache(peran, W, sr=K.SR, paksa=False):
    p = path_cache(peran, W, sr)
    if p.exists() and not paksa:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    d = pilih(meta_esc50(), peran)
    X = np.stack([praproses(*baca_mono(K.ESC50_AUDIO / f), W, sr) for f in d.filename])
    y = d.kelas.map({k: i for i, k in enumerate(K.KELAS)}).fillna(-1).astype(int).values
    np.savez_compressed(p, X=X, y=y, fold=d.fold.values, filename=d.filename.values,
                        category=d.category.values, src_file=d.src_file.astype(str).values)
    return p


def muat(peran, W, sr=K.SR):
    z = np.load(bangun_cache(peran, W, sr), allow_pickle=True)
    return {k: z[k] for k in z.files}


def muat_fsd50k(W, sr=K.SR):
    """Klip FSD50K hasil kurasi untuk E4a (lima kelas yang sama), N klip per kelas = kelas terkecil.

    Membaca kurasi/e4_manifest.csv + kurasi/dataset_e4/. Satu jendela per klip (jendela pertama)."""
    import soundfile as sf
    man = pd.read_csv(K.KURASI / "e4_manifest.csv", encoding="utf-8-sig", dtype=str)
    man = man[man.split.eq("eval") & man.kelas.isin(K.KELAS)]
    man = man.sort_values(["kelas", "fname", "jendela"]).drop_duplicates(["kelas", "fname"])
    n = man.groupby("kelas").size().min()
    rng = np.random.RandomState(0)
    pilihan = pd.concat([g.iloc[rng.permutation(len(g))[:n]] for _, g in man.groupby("kelas")])
    X, y, nama = [], [], []
    for r in pilihan.itertuples():
        f = K.KURASI / "dataset_e4" / r.split / r.kelas / f"{r.fname}_{r.jendela}.wav"
        x, s = sf.read(str(f), dtype="float32", always_2d=True)
        X.append(praproses(x.mean(axis=1), s, W, sr))
        y.append(K.KELAS.index(r.kelas)); nama.append(f.name)
    return {"X": np.stack(X), "y": np.array(y), "filename": np.array(nama), "n_per_kelas": int(n)}

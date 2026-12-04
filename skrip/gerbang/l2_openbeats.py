"""L2 - Muat OpenBEATs-Base-i3 dan ekstrak embedding encoder beku.
Lolos jika berjalan tanpa galat, iterasi 3, bobot hanya pralatih.

Pemeriksaan:
- semua parameter encoder termuat dari checkpoint (tidak ada kunci hilang selain buffer padding yang
  memang dibekukan ke 1),
- checkpoint adalah pralatih: config.yaml memuat model: beats dan encoder_conf.is_pretraining: true,
  dan tidak ada kunci head klasifikasi,
- embedding 400 klip (W = 1,5 s sementara) keluar tanpa NaN, berdimensi 768, dan deterministik.
"""
import numpy as np
import torch

from eksperimen import konfig as K
from eksperimen.data import muat
from eksperimen.model.openbeats_model import DIR, OpenBEATs, baca_konfig, state_encoder
from ._umum import Catatan, W_terpilih


def main():
    c = Catatan("L2")
    bc, cfg = baca_konfig()
    full, ck = state_encoder()
    c(f"checkpoint: {DIR / 'epoch_latest.pt'} (kunci teratas: {list(ck)})")
    c(f"cfg di checkpoint: {ck['cfg']}")
    c(f"config.yaml: model={cfg.get('model')} encoder={cfg.get('encoder')} is_pretraining={cfg['encoder_conf'].get('is_pretraining')}")
    c(f"output_dir di config: {cfg.get('output_dir')}")
    c(f"kunci bobot: {len(full)}, prefiks: {sorted({k.split('.')[0] for k in full})}")
    ada_head = [k for k in full if any(s in k for s in ("predictor", "classifier", "fc_audioset", "head"))]
    c(f"kunci mirip head klasifikasi: {ada_head[:5]} ({len(ada_head)})")

    m = OpenBEATs()
    info = m.info_muat
    hilang = [k for k in info.missing_keys if not k.startswith(("patch_embedding_pad", "raw2fbank_pad"))]
    c(f"kunci hilang (selain buffer padding): {hilang}")
    c(f"kunci tak terpakai: {info.unexpected_keys[:10]} ({len(info.unexpected_keys)})")
    n_param = sum(p.numel() for p in m.parameters())
    c(f"parameter encoder: {n_param / 1e6:.2f} juta")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev).eval()
    W = W_terpilih()
    d = muat("kelas", W)
    emb = []
    with torch.no_grad():
        for i in range(0, len(d["X"]), 32):
            w = torch.from_numpy(d["X"][i:i + 32]).to(dev)
            emb.append(m.embed(m.fitur(w)).cpu().numpy())
        ulang = m.embed(m.fitur(torch.from_numpy(d["X"][:8]).to(dev))).cpu().numpy()
    emb = np.concatenate(emb)
    beda = float(np.abs(ulang - emb[:8]).max())
    c(f"embedding: {emb.shape}, NaN={np.isnan(emb).any()}, beda ulang={beda:.2e}, "
      f"rata-rata norma={np.linalg.norm(emb, axis=1).mean():.2f}")
    np.savez_compressed(c.dir / f"embedding_W{W:g}.npz", emb=emb, y=d["y"], fold=d["fold"], filename=d["filename"])

    # iterasi: nama repo HF = OpenBEATs-Base-i3; folder pelatihan di config menyebut "beats_iter2_base2"
    iterasi_catatan = ("Nama repo Hugging Face 'shikhar7ssu/OpenBEATs-Base-i3' menyatakan iterasi 3; "
                       "output_dir di config.yaml bernama 'beats_iter2_base2...'. Bila penomoran iterasi "
                       "di ESPnet dimulai dari 0/1 berbeda, keduanya bisa konsisten, tetapi ini tidak bisa "
                       "dipastikan dari berkas saja.")
    c(iterasi_catatan)
    lolos = (not hilang and not np.isnan(emb).any() and emb.shape == (400, 768) and beda < 1e-3
             and bool(cfg["encoder_conf"].get("is_pretraining")) and not ada_head)
    c.ringkasan(dict(lolos=bool(lolos), n_parameter=int(n_param), W=W, dimensi=list(emb.shape),
                     kunci_hilang=hilang, n_kunci_tak_terpakai=len(info.unexpected_keys),
                     is_pretraining=cfg["encoder_conf"].get("is_pretraining"), output_dir=cfg.get("output_dir"),
                     catatan_iterasi=iterasi_catatan))


if __name__ == "__main__":
    main()

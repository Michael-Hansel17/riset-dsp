"""Biaya model (bagian 4/8): jumlah parameter (dihitung dari model yang dimuat), ukuran berkas bobot,
latensi CPU dan GPU untuk satu klip W detik (median 50 kali setelah 10 pemanasan).

    .venv\\Scripts\\python.exe -m skrip.biaya
"""
import io
import json
import time

import numpy as np
import torch

from eksperimen import konfig as K
from .gerbang._umum import W_terpilih
from eksperimen.model import Klasifikasi


def latensi(model, w, n=50, pemanasan=10):
    t = []
    with torch.no_grad():
        for i in range(n + pemanasan):
            if w.is_cuda: torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(model.fitur(w))
            if w.is_cuda: torch.cuda.synchronize()
            if i >= pemanasan:
                t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1000)


def main():
    W = W_terpilih()
    hasil = {}
    for kode in ["A", "B", "C", "D"]:
        m = Klasifikasi(kode).eval()
        n_total = sum(p.numel() for p in m.parameters())
        n_latih = n_total if kode != "A" else sum(p.numel() for p in m.head.parameters())
        buf = io.BytesIO(); torch.save(m.state_dict(), buf)
        w = torch.randn(1, int(W * K.SR)) * 0.1
        cpu = latensi(m, w)
        gpu = latensi(m.cuda(), w.cuda()) if torch.cuda.is_available() else None
        hasil[kode] = dict(parameter=n_total, parameter_dilatih=n_latih, ukuran_mb=buf.tell() / 2 ** 20,
                           latensi_cpu_ms=cpu, latensi_gpu_ms=gpu)
        print(kode, hasil[kode])
        del m; torch.cuda.empty_cache()
    hasil["E"] = dict(parameter=128 * 5 + 5 + 2 * 128, catatan="regresi logistik 128 fitur x 5 kelas + scaler")
    p = K.HASIL / "biaya.json"; p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(dict(W=W, perangkat_gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                                 model=hasil), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

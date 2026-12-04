"""Pembantu bersama skrip gerbang: folder hasil, log, dan ringkasan JSON."""
import json
import sys
import time

from eksperimen import konfig as K


class Catatan:
    def __init__(self, gerbang):
        self.dir = K.HASIL / gerbang
        self.dir.mkdir(parents=True, exist_ok=True)
        self.f = open(self.dir / "log.txt", "a", encoding="utf-8")
        self(f"===== {gerbang} mulai {time.strftime('%Y-%m-%d %H:%M:%S')} =====")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n"); self.f.flush()

    def ringkasan(self, d):
        d = dict(d, waktu=time.strftime("%Y-%m-%d %H:%M:%S"))
        (self.dir / "ringkasan.json").write_text(json.dumps(d, indent=2, ensure_ascii=False, default=float),
                                                 encoding="utf-8")
        self(f"LOLOS = {d.get('lolos')}")
        return d


def baca_ringkasan(gerbang):
    p = K.HASIL / gerbang / "ringkasan.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def W_terpilih():
    r = baca_ringkasan("L4")
    if r and r.get("W_terpilih"):
        return float(r["W_terpilih"])
    print("Peringatan: L4 belum selesai; memakai W = 1.5 s sementara.", file=sys.stderr)
    return 1.5


def lr_terpilih(kode):
    r = baca_ringkasan("L3_lr") or {}
    return float(r.get(kode, {}).get("lr", 1e-4 if kode in ("A",) else 3e-5))

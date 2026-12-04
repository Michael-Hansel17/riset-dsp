// Membuat laporan_riset_dsp.docx dari berkas hasil/. Semua angka dibaca dari JSON, tidak diketik
// tangan, sehingga laporan selalu sama dengan hasil yang tersimpan.
//   cd laporan && npm install && node buat_laporan.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  HeadingLevel, WidthType, ShadingType, BorderStyle, LevelFormat, Footer, PageNumber, TabStopType,
} = require("docx");

const AKAR = path.resolve(__dirname, "..");
const baca = (p) => JSON.parse(fs.readFileSync(path.join(AKAR, "hasil", p), "utf8"));
const L10 = baca("L10/laporan.json");
const L11 = baca("L11/ringkasan.json");
const BIAYA = baca("biaya.json");
const G = Object.fromEntries(["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L9"].map((g) => [g, baca(`${g}/ringkasan.json`)]));
const LR = baca("L3_lr/ringkasan.json");

// ---- format angka gaya Indonesia (koma desimal) ------------------------------------------------
const f = (x, d = 3) => x.toFixed(d).replace(".", ",");
const pct = (x, d = 1) => f(x * 100, d) + "%";
const poin = (x, d = 1) => (x >= 0 ? "+" : "−") + f(Math.abs(x * 100), d);
const sel = ([a, b], d = 3) => `[${f(a, d)}; ${f(b, d)}]`;
const selPoin = ([a, b]) => `[${poin(a)}; ${poin(b)}]`;

const M = ["A", "B", "C", "D", "E"];
const NAMA = { A: "OpenBEATs Base, encoder beku + head linear", B: "OpenBEATs Base, fine-tune penuh",
  C: "EAT Base, fine-tune penuh", D: "PANNs Cnn14 (16 kHz), fine-tune penuh", E: "log-mel + regresi logistik" };
const D = L11.deskriptif, X = L11.eksploratif, B = L10.bersih, CMP = L10.E1_E2;

// ---- gaya ---------------------------------------------------------------------------------------
const FONT = "Calibri";
const LEBAR = 9026; // A4 dengan margin 1 inci, dalam DXA
const tepi = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const tepiSel = { top: tepi, bottom: tepi, left: tepi, right: tepi };

function runs(teks, opsi = {}) {
  // **tebal**, ~~miring~~, dan `kode` (huruf Consolas); garis bawah dibiarkan apa adanya
  const out = [];
  const re = /(\*\*[^*]+\*\*|~~[^~]+~~|`[^`]+`)/g;
  let i = 0, m;
  while ((m = re.exec(teks))) {
    if (m.index > i) out.push(new TextRun({ text: teks.slice(i, m.index), ...opsi }));
    const s = m[0];
    if (s.startsWith("**")) out.push(new TextRun({ text: s.slice(2, -2), bold: true, ...opsi }));
    else if (s.startsWith("~~")) out.push(new TextRun({ text: s.slice(2, -2), italics: true, ...opsi }));
    else out.push(new TextRun({ text: s.slice(1, -1), font: "Consolas", ...opsi, size: Math.round((opsi.size || 22) * 0.9) }));
    i = m.index + s.length;
  }
  if (i < teks.length) out.push(new TextRun({ text: teks.slice(i), ...opsi }));
  return out;
}
const P = (teks, opsi = {}) => new Paragraph({ children: runs(teks), spacing: { after: 120, line: 276 },
  alignment: AlignmentType.JUSTIFIED, ...opsi });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const butir = (t) => new Paragraph({ numbering: { reference: "butir", level: 0 }, children: runs(t),
  spacing: { after: 60, line: 276 } });
const nomor = (t) => new Paragraph({ numbering: { reference: "nomor", level: 0 }, children: runs(t),
  spacing: { after: 60, line: 276 } });
const keterangan = (t) => new Paragraph({ children: runs(t, { size: 18, color: "404040" }),
  spacing: { before: 60, after: 200 }, alignment: AlignmentType.LEFT });

function tabel(kepala, baris, lebar, catatan) {
  const total = lebar.reduce((a, b) => a + b, 0);
  const w = lebar.map((x) => Math.round((x / total) * LEBAR));
  w[w.length - 1] += LEBAR - w.reduce((a, b) => a + b, 0);
  const sel_ = (t, i, kepalaQ) => new TableCell({
    width: { size: w[i], type: WidthType.DXA }, borders: tepiSel,
    shading: kepalaQ ? { fill: "EEF3FA", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ children: runs(String(t), { size: 18, bold: kepalaQ }),
      alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER })],
  });
  const t = new Table({ width: { size: LEBAR, type: WidthType.DXA }, columnWidths: w,
    rows: [new TableRow({ tableHeader: true, children: kepala.map((k, i) => sel_(k, i, true)) }),
      ...baris.map((b) => new TableRow({ cantSplit: true, children: b.map((k, i) => sel_(k, i, false)) }))] });
  return catatan ? [t, keterangan(catatan)] : [t, new Paragraph({ spacing: { after: 120 }, children: [] })];
}

function gambar(nama, lebarInci, ket) {
  const buf = fs.readFileSync(path.join(AKAR, "hasil", "gambar", `${nama}.png`));
  const wPx = buf.readUInt32BE(16), hPx = buf.readUInt32BE(20);
  const w = lebarInci * 96, h = Math.round((w * hPx) / wPx);
  return [new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: w, height: h },
      altText: { title: nama, description: ket, name: nama } })] }), keterangan(ket)];
}

// ---- angka turunan ------------------------------------------------------------------------------
const BA = CMP["B-A"], BC = CMP["B-C"], BD = CMP["B-D"], BE = CMP["B-E"];
const e5 = L10.E5;
const terbaik = M.reduce((a, m) => (B[m].f1_gabungan > B[a].f1_gabungan ? m : a), "A");
const tgl = "Desember 2026";

// ---- isi ----------------------------------------------------------------------------------------
const isi = [];
isi.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun(
  "Mengenali Bunyi Aktivitas Malam di Dalam Rumah: Perbandingan Lima Model Audio dengan Protokol Gerbang Pra-registrasi")] }));
isi.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 240 },
  children: [new TextRun({ text: `Michael Hansel · ${tgl}`, color: "595959" })] }));

isi.push(H1("Abstrak"));
isi.push(P(`Penelitian ini membandingkan lima model klasifikasi audio untuk mengenali lima kelas bunyi di dalam rumah yang terkait aktivitas malam: langkah kaki, pintu, kaca pecah, aktivitas malam (siram toilet, menuang air), dan latar. Model yang diusulkan, OpenBEATs Base yang di-fine-tune penuh (B), dibandingkan dengan versi encoder beku (A), EAT Base (C), PANNs Cnn14 (D), dan log-mel dengan regresi logistik (E) pada 400 klip ESC-50 dengan 5 fold resmi dan 5 seed. Hipotesis, kriteria, dan aturan keputusan ditulis sebelum eksperimen dalam sepuluh gerbang pemeriksaan. Fine-tuning penuh menaikkan macro-F1 sebesar ${poin(BA.selisih)} poin dibanding encoder beku (H1 terdukung), tetapi B tidak mengungguli semua pembanding: EAT lebih baik dan Cnn14 tidak dapat dibedakan, sehingga H2 tidak terdukung. Derau yang tidak terlihat saat pelatihan tidak lebih merusak daripada derau yang terlihat (H3 tidak terdukung), dan penurunan skor di FSD50K tidak terbukti (H4). Temuan terpenting untuk penerapan adalah alarm palsu pada bunyi pengecoh: ${pct(e5[terbaik], 0)} klip pengecoh memicu alarm pada model terbaik (${terbaik}). Analisis eksploratif menunjukkan bahwa ambang keyakinan hanya menurunkannya menjadi ${pct(X[terbaik].rata_rata.e5_tau, 0)}, sehingga kelas penolakan perlu dimasukkan ke pelatihan.`));

isi.push(H1("1. Pendahuluan"));
isi.push(P("Sistem pemantau rumah pada malam hari perlu membedakan bunyi yang patut diwaspadai, seperti langkah kaki, pintu, atau kaca pecah, dari bunyi latar yang wajar, seperti dengkur, detak jam, dan napas. Model audio pralatih skala besar kini tersedia dan dapat di-fine-tune untuk tugas kecil seperti ini. Namun pada data sekecil 400 klip, selisih antar model mudah tampak berarti padahal hanya kebetulan, dan pilihan analisis yang dibuat setelah melihat hasil dapat membuat klaim terlalu optimistis."));
isi.push(P("Karena itu penelitian ini memakai protokol yang dikunci di awal. Dokumen desain eksperimen (versi 16 November 2026, terlampir di repositori sebagai `docs/desain_eksperimen.pdf`) menetapkan empat pertanyaan penelitian, empat hipotesis, aturan keputusan, dan sepuluh gerbang pemeriksaan L1–L10 sebelum gerbang L1 dijalankan. Hipotesisnya:"));
isi.push(butir("**H1.** Macro-F1 B lebih tinggi daripada A sebesar 2 poin atau lebih (RQ1: apakah fine-tuning penuh perlu)."));
isi.push(butir("**H2.** Macro-F1 B lebih tinggi daripada C, D, dan E sebesar 2 poin atau lebih (RQ2)."));
isi.push(butir("**H3.** Macro-F1 turun saat SNR turun, dan penurunan pada derau yang tidak terlihat saat pelatihan (E3b) lebih besar daripada pada derau yang terlihat (E3a) (RQ3)."));
isi.push(butir("**H4.** Macro-F1 di FSD50K lebih rendah daripada di ESC-50 untuk kelas yang sama (RQ4)."));
isi.push(P("Laporan ini memisahkan tiga jenis hasil: (1) **konfirmatori**, yaitu E1–E5 dengan aturan keputusan yang sudah ditetapkan; (2) **deskriptif**, yaitu pertanyaan yang ada di desain tetapi tanpa aturan keputusan (H3, H4, metrik pendukung); dan (3) **eksploratif**, yaitu analisis yang dirancang setelah melihat hasil E5. Hanya jenis pertama yang dipakai untuk menerima atau menolak H1 dan H2."));

isi.push(H1("2. Data"));
isi.push(P("**ESC-50** dipakai sebagai data latih dan uji utama. Sepuluh kategorinya dipetakan menjadi lima kelas (Tabel 1). Lima fold resmi dipakai apa adanya; fold resmi menjaga klip dari rekaman Freesound yang sama tetap berada dalam satu fold, dan gerbang L1 memastikan tidak ada `src_file` yang muncul di lebih dari satu fold."));
isi.push(...tabel(["Kelas", "Kategori ESC-50", "Klip", "Label FSD50K"], [
  ["langkah_kaki", "footsteps", "40", "Walk_and_footsteps"],
  ["pintu", "door_wood_knock, door_wood_creaks", "80", "Knock"],
  ["kaca_pecah", "glass_breaking", "40", "Shatter"],
  ["aktivitas_malam", "toilet_flush, pouring_water", "80", "Toilet_flush, Pour"],
  ["latar", "snoring, clock_tick, breathing, water_drops", "160", "Breathing, Tick, Tick-tock, Drip"],
], [1.4, 3, 0.6, 2.4], "Tabel 1. Pemetaan kelas. Empat kelas pertama dianggap berisiko; latar berarti tidak ada alarm."));
isi.push(P(`**Derau (E3)** juga diambil dari ESC-50: hujan dan angin dipakai saat pelatihan dan uji (derau terlihat), sedangkan mesin cuci dan vacuum cleaner hanya dipakai saat uji (derau tak terlihat), masing-masing 40 klip. Saat uji, derau dicampur dari klip derau milik fold uji yang sama, dengan SNR dihitung pada jendela aktif. **Pengecoh (E5)** adalah 160 klip ESC-50 dari empat kategori yang tidak pernah dipakai saat latih: klik mouse, ketikan keyboard, tepuk tangan, dan buka kaleng.`));
isi.push(P(`**FSD50K (E4a)** dipakai hanya sebagai uji lintas dataset. Klip eval dengan satu label target dikurasi manual: setiap klip didengarkan dan diberi putusan layak atau tidak, klip yang \`src_file\`-nya ada di ESC-50 dibuang, lalu jumlah per kelas disamakan dengan kelas terkecil, sehingga dipakai ${D.A.H4.n_klip_fsd50k / 5} klip per kelas (${D.A.H4.n_klip_fsd50k} klip).`));
isi.push(P(`**Praproses** sama untuk semua model: potong nilai nol di awal dan akhir klip, ambil satu jendela W detik dengan energi terbesar, samakan RMS ke −20 dBFS, dan ubah ke 16 kHz. W = ${f(G.L4.W_terpilih, 1)} detik dipilih di gerbang L4 sebagai W terkecil yang F1 validasinya tidak lebih dari 2 poin di bawah W terbaik.`));

isi.push(H1("3. Metode"));
isi.push(H2("3.1 Model"));
isi.push(...tabel(["Kode", "Model", "Parameter (juta)", "Dilatih (juta)", "Laju belajar"], M.map((m) => [
  m, NAMA[m],
  m === "E" ? "0,0009" : f(BIAYA.model[m].parameter / 1e6, 1),
  m === "E" ? "0,0009" : f(BIAYA.model[m].parameter_dilatih / 1e6, m === "A" ? 4 : 1),
  m === "E" ? `C = ${f(LR.E.C, 0)}` : LR[m].lr.toExponential().replace("e-", "e−"),
]), [0.5, 3.4, 1.1, 1.1, 1.1], "Tabel 2. Lima model. Laju belajar dipilih sekali per model pada validasi fold 1 dari {1e-5; 3e-5; 1e-4} (head 10× lebih besar), lalu dikunci; untuk E dipilih kekuatan regularisasi C."));
isi.push(P("Setiap perbandingan menutup satu penjelasan alternatif: A memisahkan manfaat fine-tuning dari manfaat pralatih, C adalah transformer pralatih sejenis, D adalah CNN yang umum dipakai, dan E adalah batas bawah fitur sederhana."));
isi.push(H2("3.2 Protokol pelatihan"));
isi.push(P("Satu putaran adalah satu kombinasi model, fold uji, dan seed. Fold uji r memakai fold berikutnya (melingkar) sebagai validasi dan tiga fold sisanya sebagai latih. Pelatihan memakai AdamW (weight decay 0,01), batch 16, cross-entropy berbobot kelas, maksimal 30 epoch, dan berhenti bila F1 validasi tidak naik selama 5 epoch; bobot dengan F1 validasi terbaik yang dipakai. Augmentasi: SpecAugment, geser waktu melingkar sampai 20%, mixup (α = 0,2), dan derau hujan atau angin pada SNR 5–20 dB. Model A–D dilatih dengan 5 seed dan E dengan 1 seed (deterministik), sehingga ada 105 putaran. Setiap putaran menyimpan probabilitas per klip untuk semua kondisi uji, sehingga semua analisis di laporan ini dapat diulang tanpa melatih ulang."));
isi.push(H2("3.3 Statistik dan aturan keputusan"));
isi.push(P("Metrik utama adalah macro-F1, yaitu rata-rata F1 kelima kelas, sehingga kelas kecil berbobot sama dengan kelas besar. Unit analisis adalah fold: macro-F1 tiap model per fold adalah rata-rata 5 seed. Selang kepercayaan memakai bootstrap per klip 10.000 kali atas prediksi seluruh fold uji, dengan seed dirata-rata di dalam tiap sampel. E1 adalah satu perbandingan (selang 95%), sedangkan E2 tiga perbandingan sehingga selang diperlebar dengan koreksi Bonferroni menjadi 98,3%."));
isi.push(P("**Aturan keputusan:** B dinyatakan lebih baik hanya bila selang selisih tidak memuat 0 **dan** selisihnya paling sedikit 2 poin macro-F1. Di luar itu hasilnya ditulis \"tidak dapat dibedakan\", yang berarti tidak terbukti berbeda pada ukuran data ini, bukan setara."));
isi.push(H2("3.4 Gerbang pemeriksaan"));
isi.push(P(`Eksperimen penuh (L10) baru dimulai setelah L2–L9 lolos. Semua gerbang lolos kecuali **L9**: lebar selang bootstrap macro-F1 model A adalah ${f(G.L9.lebar_poin, 1)} poin, sedikit di atas batas 8 poin. Sesuai pilihan yang sudah disebut di desain ("tambah klip atau turunkan klaim"), kriterianya tidak diubah dan klaim diturunkan: selisih sejati di bawah kira-kira 4–6 poin hampir pasti berakhir "tidak dapat dibedakan". Status lengkap setiap gerbang ada di Lampiran A.`));

isi.push(H1("4. Hasil konfirmatori (E1–E5)"));
isi.push(H2("4.1 E1 dan E2: perbandingan model"));
isi.push(...gambar("gambar1_hasil_utama", 6.0, "Gambar 1. Macro-F1 pada ESC-50 bersih. Titik berwarna = gabungan 400 klip uji (rata-rata 5 seed), garis = selang bootstrap 95%, titik abu-abu = tiap fold."));
isi.push(...tabel(["Perbandingan", "Selisih (poin)", "Selang", "Putusan", "Hipotesis"], [
  ["B − A (E1, 95%)", poin(BA.selisih), selPoin(BA.selang), BA.putusan, "H1 terdukung"],
  ["B − C (E2, 98,3%)", poin(BC.selisih), selPoin(BC.selang), BC.putusan, "H2 tidak terdukung"],
  ["B − D (E2, 98,3%)", poin(BD.selisih), selPoin(BD.selang), BD.putusan, "H2 tidak terdukung"],
  ["B − E (E2, 98,3%)", poin(BE.selisih), selPoin(BE.selang), BE.putusan, "terdukung untuk E"],
], [1.7, 1.1, 1.5, 1.7, 1.6], "Tabel 3. Hasil E1 dan E2 dengan aturan keputusan bagian 3.3."));
isi.push(P(`Fine-tuning penuh jelas diperlukan: B mengungguli A sebesar ${poin(BA.selisih)} poin dengan selang yang jauh dari 0, sehingga **H1 terdukung**. **H2 tidak terdukung**: B memang jauh di atas baseline E, tetapi lebih rendah daripada EAT (C) dan tidak dapat dibedakan dari Cnn14 (D). Model dengan macro-F1 tertinggi adalah C (${f(B.C.f1_gabungan)}, selang ${sel(B.C.selang95)}).`));
isi.push(H2("4.2 E3: ketahanan terhadap derau"));
isi.push(...gambar("gambar2_derau", 6.2, "Gambar 2. Macro-F1 saat derau ditambahkan. Setiap titik adalah rata-rata dua jenis derau dan 5 seed."));
isi.push(P(`Semua model menurun saat SNR turun, dan model pralatih yang di-fine-tune (B–D) jauh lebih tahan daripada A dan E. Pada 0 dB, C masih mencapai ${f(L10.E3.C.E3b["0"].f1)} pada derau tak terlihat. Bagian kedua H3, bahwa derau tak terlihat lebih merusak, **tidak terdukung**; lihat bagian 5.1.`));
isi.push(H2("4.3 E4a: uji lintas dataset FSD50K"));
isi.push(P(`Tanpa pelatihan ulang, macro-F1 di FSD50K adalah ${M.map((m) => `${m} ${f(L10.E4a[m].f1)}`).join(", ")}. Urutan model sama dengan di ESC-50: C tetap tertinggi dan E tetap terendah. Perbandingan formal dengan ESC-50 (H4) ada di bagian 5.1.`));
isi.push(H2("4.4 E5: alarm palsu pada bunyi pengecoh"));
const kat = ["clapping", "keyboard_typing", "mouse_click", "can_opening"];
const katNama = { clapping: "Tepuk tangan", keyboard_typing: "Ketikan keyboard", mouse_click: "Klik mouse", can_opening: "Buka kaleng" };
isi.push(...tabel(["Model", "Semua pengecoh", ...kat.map((k) => katNama[k])], M.map((m) => [
  m, pct(e5[m], 0), ...kat.map((k) => pct(D[m].pendukung.e5_per_kategori[k], 0))]),
  [0.7, 1.3, 1.2, 1.4, 1.1, 1.1], "Tabel 4. Persentase klip pengecoh yang diprediksi sebagai salah satu kelas berisiko (alarm palsu), rata-rata semua model fold dan seed. Setiap kategori berisi 40 klip."));
isi.push(P(`Ini adalah kelemahan terbesar sistem. Pada model C, ${pct(e5.C, 0)} bunyi rumah tangga biasa memicu alarm, dan tepuk tangan serta ketikan keyboard hampir selalu memicunya. Alarm palsu ini paling sering jatuh ke langkah_kaki (${pct(D.C.pendukung.e5_ditebak_sebagai.langkah_kaki, 0)}) dan pintu (${pct(D.C.pendukung.e5_ditebak_sebagai.pintu, 0)}), yaitu kelas yang juga berisi bunyi ketukan pendek. Urutan model juga berbalik: D, yang tidak terbaik di E1–E2, memiliki alarm palsu terendah (${pct(e5.D, 0)}).`));
isi.push(H2("4.5 Biaya"));
isi.push(...gambar("gambar5_biaya", 5.0, `Gambar 3. Latensi per klip 1 detik vs macro-F1, diukur pada ${BIAYA.perangkat_gpu}.`));
isi.push(P(`Keempat model saraf berukuran serupa (${f(BIAYA.model.D.ukuran_mb, 0)}–${f(BIAYA.model.A.ukuran_mb, 0)} MB). C sekaligus paling akurat dan paling cepat di CPU (${f(BIAYA.model.C.latensi_cpu_ms, 0)} ms), sedangkan D paling cepat di GPU (${f(BIAYA.model.D.latensi_gpu_ms, 0)} ms). Semua model jauh di bawah satu detik per klip satu detik, sehingga dapat berjalan waktu nyata.`));

isi.push(H1("5. Analisis tambahan"));
isi.push(H2("5.1 Deskriptif: H3, H4, dan metrik pendukung"));
isi.push(P("Dokumen desain tidak menetapkan aturan keputusan untuk H3 dan H4, jadi keduanya dilaporkan dengan selang bootstrap 95% tanpa putusan formal."));
isi.push(...tabel(["Model", "E3a − E3b (poin)", "Selang", "FSD50K − ESC-50 (poin)", "Selang"], M.map((m) => [
  m, poin(D[m].H3.selisih_a_min_b), selPoin(D[m].H3.selang95), poin(D[m].H4.selisih_fsd_min_esc), selPoin(D[m].H4.selang95)]),
  [0.7, 1.4, 1.5, 1.7, 1.5], "Tabel 5. H3 memprediksi selisih E3a − E3b positif; H4 memprediksi selisih FSD50K − ESC-50 negatif. Rata-rata atas SNR 20/10/5/0 dB dan dua jenis derau per kelompok."));
isi.push(P(`**H3 tidak terdukung** untuk model A–D: selisihnya kecil dan selangnya memuat 0, kecuali A yang justru lebih baik pada derau tak terlihat. Hanya E yang sesuai dengan H3. Ketahanan model pralatih tampaknya berlaku umum, bukan hafalan atas hujan dan angin. **H4 tidak terbukti**: semua selang memuat 0, sebagian karena FSD50K hanya ${D.A.H4.n_klip_fsd50k} klip sehingga selangnya lebar.`));
isi.push(...tabel(["Model", "AUROC berisiko vs latar", "AUROC berisiko vs pengecoh", "mAP", "ECE", "Alarm palsu latar", "Lolos"], M.map((m) => [
  m, `${f(D[m].auroc.berisiko_vs_latar.auroc)}`, `${f(D[m].auroc.berisiko_vs_pengecoh.auroc)} ${sel(D[m].auroc.berisiko_vs_pengecoh.selang95)}`,
  f(D[m].map.mAP), f(D[m].kalibrasi.ECE), pct(D[m].pendukung.laju_alarm_palsu), pct(D[m].pendukung.laju_lolos)]),
  [0.6, 1.2, 1.9, 0.8, 0.8, 1.1, 0.8], "Tabel 6. Metrik tanpa ambang dan kalibrasi pada ESC-50 bersih, dengan kelima seed. Skor risiko = 1 − p(latar). Alarm palsu latar = klip latar yang diprediksi berisiko; lolos = klip berisiko yang diprediksi latar."));
isi.push(P(`Tiga hal tampak dari Tabel 6. Pertama, membedakan bunyi berisiko dari latar yang dikenal hampir sempurna untuk B–D (AUROC ≥ ${f(Math.min(...["B", "C", "D"].map((m) => D[m].auroc.berisiko_vs_latar.auroc)), 2)}), tetapi membedakannya dari pengecoh yang belum pernah dilihat jauh lebih sulit, dan di sini D (${f(D.D.auroc.berisiko_vs_pengecoh.auroc)}) lebih baik daripada C (${f(D.C.auroc.berisiko_vs_pengecoh.auroc)}). Kedua, kalibrasi sangat berbeda antar model: A sangat kurang yakin (ECE ${f(D.A.kalibrasi.ECE)}) sedangkan C paling terkalibrasi (Gambar 6, Lampiran B). Ketiga, tabel hasil utama L10 menghitung laju alarm palsu dan lolos dari seed 0 saja; dengan kelima seed, angkanya sedikit berbeda (misalnya C ${pct(D.C.pendukung.laju_alarm_palsu)} dibanding ${pct(B.C.laju_alarm_palsu)}), tetapi kesimpulannya tidak berubah.`));
isi.push(...gambar("gambar3_kebingungan", 6.2, "Gambar 4. Matriks kebingungan model terbaik (C) dan baseline (E), persen per baris, gabungan 5 fold dan semua seed."));
isi.push(P(`Pada C, kesalahan terbesar adalah langkah kaki yang tertukar dengan pintu dan sebaliknya, serta sebagian kecil latar yang dikira pintu atau aktivitas malam. Klip berisiko yang lolos sebagai latar sangat jarang (laju lolos ${pct(D.C.pendukung.laju_lolos)}).`));

isi.push(H2("5.2 Eksploratif: ambang penolakan"));
isi.push(P("~~Analisis ini dirancang setelah melihat hasil E5 dan tidak mengubah kesimpulan bagian 4.~~ Pertanyaannya: bila alarm hanya dibunyikan saat model cukup yakin (keyakinan maksimum ≥ τ), berapa banyak alarm palsu pengecoh yang hilang? Karena prediksi validasi tidak disimpan, τ untuk setiap fold uji dipilih dari prediksi ESC-50 fold uji lainnya (cross-fitting), dengan kriteria yang ditetapkan sebelum dihitung: τ terbesar yang menurunkan deteksi klip berisiko paling banyak 2 poin. Klip pengecoh tidak pernah dipakai untuk memilih τ."));
isi.push(...gambar("gambar4_pengecoh", 5.0, `Gambar 5. Pertukaran antara deteksi klip berisiko dan alarm palsu pengecoh saat τ digeser dari 0 sampai 1. Penanda kosong = tanpa ambang; penanda penuh = τ hasil cross-fitting. Penanda kosong D (${pct(X.D.rata_rata.deteksi_0, 0)}; ${pct(X.D.rata_rata.e5_0, 0)}) tertutup penanda penuh C karena posisinya hampir sama.`));
isi.push(...tabel(["Model", "τ", "Deteksi berisiko", "Alarm palsu pengecoh", "Turun (poin)", "Macro-F1"], M.map((m) => {
  const r = X[m].rata_rata;
  return [m, `${f(X[m].tau_min_maks[0], 2)}–${f(X[m].tau_min_maks[1], 2)}`, `${pct(r.deteksi_0)} → ${pct(r.deteksi_tau)}`,
    `${pct(r.e5_0)} → ${pct(r.e5_tau)}`, `${f(X[m].e5_turun * 100, 1)} ${selPoin(X[m].e5_turun_selang95).replace(/\+/g, "")}`, `${f(r.f1_0)} → ${f(r.f1_tau)}`];
}), [0.6, 0.9, 1.6, 1.6, 1.5, 1.3], "Tabel 7. Efek ambang penolakan, rata-rata atas 5 fold dan semua seed."));
isi.push(P(`Ambang menurunkan alarm palsu pengecoh sebanyak ${f(Math.min(...M.map((m) => X[m].e5_turun)) * 100, 0)}–${f(Math.max(...M.map((m) => X[m].e5_turun)) * 100, 0)} poin tanpa mengubah macro-F1 secara berarti, tetapi alarm palsu tetap tinggi (C ${pct(X.C.rata_rata.e5_tau, 0)}). Ambang juga tidak selalu stabil antar fold: pada B, τ berkisar ${f(X.B.tau_min_maks[0], 2)}–${f(X.B.tau_min_maks[1], 2)} dan deteksi turun lebih dari 2 poin pada fold uji. Kesimpulannya, ambang keyakinan saja tidak cukup; sebagian alarm palsu bahkan diberikan dengan keyakinan sangat tinggi.`));

isi.push(H1("6. Diskusi"));
isi.push(nomor(`**Fine-tuning penuh adalah faktor terbesar.** Selisih A–B (${poin(BA.selisih)} poin) jauh lebih besar daripada selisih antar model yang di-fine-tune, sehingga untuk tugas kecil ini cara melatih lebih menentukan daripada pilihan arsitektur.`));
isi.push(nomor("**Model yang diusulkan tidak terbaik.** EAT (C) unggul di ESC-50, FSD50K, dan kalibrasi. Hasil ini dilaporkan apa adanya sesuai tabel \"cara membaca hasil\" di dokumen desain."));
isi.push(nomor("**Ketahanan derau berlaku umum.** Derau tak terlihat tidak lebih merusak daripada derau terlihat untuk model pralatih, meskipun kedua jenis derau berasal dari dataset yang sama."));
isi.push(nomor("**Masalah utama adalah dunia terbuka (open-set).** Kelas latar hanya berisi empat jenis bunyi yang tenang, sehingga model belajar bahwa bunyi tajam berarti berisiko. Bunyi asing yang tajam, seperti tepuk tangan dan ketikan, lalu dipaksa masuk ke kelas berisiko. Peringkat model juga bergantung pada kriteria: C terbaik untuk akurasi, D terbaik untuk menolak pengecoh."));
isi.push(nomor("**Kalibrasi menentukan apakah ambang bisa dipakai.** Karena skala keyakinan tiap model sangat berbeda, ambang harus dipilih per model dan tidak bisa dipindahkan antar model."));

isi.push(H1("7. Batasan"));
isi.push(butir(`**Ukuran data.** 400 klip ESC-50 membuat selang lebar (L9 gagal, ${f(G.L9.lebar_poin, 1)} poin), dan FSD50K hanya ${D.A.H4.n_klip_fsd50k} klip.`));
isi.push(butir("**Bukan rekaman malam yang kontinu.** Data berupa klip pendek yang dipotong ke jendela 1 detik terkeras. Klaimnya adalah mengenali bunyi di dalam rumah yang terkait aktivitas malam, bukan mendeteksi di malam hari."));
isi.push(butir("**Tidak ada kelas penolakan,** sehingga alarm palsu pada bunyi baru tinggi (E5)."));
isi.push(butir("**Tumpang tindih data pralatih.** Pralatih OpenBEATs memuat Freesound, sumber yang sama dengan ESC-50 dan FSD50K; ini tidak bisa dihapus pada ESC-50 sendiri."));
isi.push(butir("**Jalan pintas.** Pilot di dokumen desain menunjukkan fitur panjang klip, kesenyapan, dan lebar pita saja mencapai F1 0,54 pada data mentah dan 0,48 setelah dinormalkan, sehingga sebagian skor mungkin bukan dari isi bunyi."));
isi.push(butir(`**Pilihan 16 kHz.** Semua model memakai 16 kHz agar adil. Di gerbang L5, Cnn14 32 kHz ${f(G.L5.selisih_poin, 1)} poin lebih baik pada fold 1, sehingga D mungkin dirugikan oleh pilihan ini.`));
isi.push(butir("**Derau sintetis dan kurasi satu orang.** Derau dicampur secara sintetis dari dataset yang sama, dan kurasi FSD50K dikerjakan satu orang."));
isi.push(butir("**Penomoran iterasi OpenBEATs** tidak dapat dipastikan dari berkas (nama repo menyebut iterasi 3, konfigurasi menyebut iter2; lihat L2)."));

isi.push(H1("8. Pekerjaan lanjutan"));
isi.push(butir("Melatih ulang dengan kelas \"bukan alarm\" yang beragam (misalnya kategori ESC-50 lain), sambil tetap menyisihkan empat kategori pengecoh E5 sebagai uji, lalu menggabungkannya dengan ambang keyakinan yang dipilih pada validasi."));
isi.push(butir("Menambah data atau memakai rekaman rumah yang kontinu agar selisih kecil dapat dibedakan dan derau rumah nyata teruji."));
isi.push(butir("Menjalankan E4b (dua kelas tambahan dari FSD50K) setelah klip benda_jatuh mencukupi."));

isi.push(H1("9. Reproduksi"));
isi.push(P("Kode, prediksi per klip dari 105 putaran, dan semua ringkasan gerbang ada di repositori. Audio dan bobot pralatih tidak disertakan karena lisensinya; sumber dan sidik jari SHA-256-nya ada di `docs/data_dan_bobot.md` dan `alat/checksum_data.sha256`. Tabel dan gambar di laporan ini dapat dibuat ulang tanpa GPU dan tanpa melatih ulang:"));
for (const c of ["python -m eksperimen.analisis", "python -m eksperimen.analisis_lanjut", "python -m eksperimen.gambar", "cd laporan && node buat_laporan.js"])
  isi.push(new Paragraph({ indent: { left: 360 }, spacing: { after: 40 }, keepNext: true, keepLines: true, children: [new TextRun({ text: c, font: "Consolas", size: 18 })] }));
isi.push(P("Lisensi ESC-50 adalah CC BY-NC 3.0, sehingga hasil penelitian ini hanya untuk keperluan non-komersial.", { spacing: { before: 120, after: 120 } }));

// ---- lampiran -----------------------------------------------------------------------------------
isi.push(new Paragraph({ pageBreakBefore: true, heading: HeadingLevel.HEADING_1, children: [new TextRun("Lampiran A. Status gerbang L1–L10")] }));
const L7 = G.L7, L6 = G.L6, L3 = G.L3, L5 = G.L5;
isi.push(...tabel(["Gerbang", "Kriteria lolos", "Hasil", "Status"], [
  ["L1 Praproses", "Proporsi sampel nol < 2%; jumlah klip benar; tidak ada kebocoran fold", `${G.L1.n_kelas} klip kelas, ${G.L1.n_derau} derau; ${G.L1.src_file_lintas_fold} src_file lintas fold`, "lolos"],
  ["L2 OpenBEATs", "Bobot termuat lengkap dan hanya pralatih", `kunci hilang ${G.L2.kunci_hilang.length}; embedding ${G.L2.dimensi.join("×")}`, "lolos"],
  ["L3 A dan E", "F1 validasi A > E; F1 uji A < 0,98", `validasi A ${f(L3.A.f1_val)} vs E ${f(L3.E.f1_val)}; uji A ${f(L3.A.f1_uji)}`, "lolos"],
  ["L4 Pilih W", "W terkecil dalam 2 poin dari W terbaik (validasi)", `W = ${f(G.L4.W_terpilih, 1)} detik`, "lolos"],
  ["L5 Cnn14 16/32 kHz", "Selisih dilaporkan; > 5 poin → 32 kHz tidak masuk utama", `selisih ${f(L5.selisih_poin, 1)} poin; konfigurasi mel cocok`, "lolos (32 kHz dikeluarkan)"],
  ["L6 Cek kode", "Label acak F1 0,15–0,35; 16 klip akurasi 100%; seed sama < 0,5 poin", `${f(L6.f1_label_acak)}; ${pct(L6.akurasi_16_klip, 0)}; ${f(L6.selisih_poin, 1)} poin`, "lolos"],
  ["L7 Derau", "Galat SNR < 0,1 dB; contoh terdengar wajar", `galat maks ${L7.galat_maks_db.toExponential(1).replace(".", ",")} dB; didengar`, "lolos"],
  ["L8 Kurasi FSD50K", "≥ 30 klip lolos per kelas (E4a)", "31–63 klip per kelas; E4b ditunda", "lolos"],
  ["L9 Bootstrap", "Lebar selang 95% < 8 poin", `${f(G.L9.lebar_poin, 1)} poin`, "gagal → klaim diturunkan"],
  ["L10 Eksperimen penuh", "L2–L9 lolos", "105 putaran selesai", "selesai"],
], [1.3, 2.6, 2.4, 1.3], "Tabel A1. Angka diambil dari `hasil/<gerbang>/ringkasan.json`."));
isi.push(H2("Ralat dokumen desain"));
isi.push(P("Tabel bagian 7 dokumen desain menulis 75 pelatihan untuk B, C, dan D. Dengan 5 fold × 5 seed, jumlah yang benar adalah 25 per model, sehingga totalnya 105 putaran (25 × 4 + 5). Protokolnya sendiri tidak berubah."));

isi.push(new Paragraph({ pageBreakBefore: true, heading: HeadingLevel.HEADING_1, children: [new TextRun("Lampiran B. Kalibrasi")] }));
isi.push(...gambar("gambar6_kalibrasi", 6.3, "Gambar 6. Diagram reliabilitas pada ESC-50 bersih (15 bin, semua seed). Batang di atas garis diagonal berarti model kurang yakin; di bawah garis berarti terlalu yakin."));

// ---- dokumen ------------------------------------------------------------------------------------
const doc = new Document({
  creator: "Michael Hansel", title: "Laporan Riset DSP", description: "Klasifikasi bunyi aktivitas malam di rumah",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 34, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 0, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, color: "2E5395" }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "butir", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "nomor", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "7F7F7F" })] })] }) },
    children: isi,
  }],
});

const keluar = path.join(__dirname, "laporan_riset_dsp.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(keluar, buf); console.log("ditulis", keluar); });

# Clash-Tactics

Sistem visi komputer berbasis YOLO11n untuk mendeteksi dan mengklasifikasikan struktur base Clash of Clans secara real-time, dirancang skalabel menuju modul analisis taktik dan pengambilan keputusan serangan.

## Struktur Proyek
- `detect.py` — Viewer real-time dengan menu launcher **A / B / C / D** dan filter klik di pojok kiri atas (`Defense`, `Mining`, `Non-Defense`, `Semua`).
- `window_capture.py` — Modul native Win32 API untuk memilih & menangkap jendela aplikasi tertentu ala Zoom (tanpa menangkap seluruh layar).
- `train.py` — Script training dan evaluasi offline menggunakan GPU CUDA lokal.
- `build_dataset.py` — Pipeline penggabungan, deduplikasi, dan pembersihan dataset ke 33 kelas standar.
- `Dataset/data.yaml` — Konfigurasi 33 kelas bangunan, pertahanan, dan hero *(gambar dataset lokal tidak di-commit ke Git)*.
- `Model/clash_tactics.pt` — Model terlatih siap pakai.
- `Result/` — Grafik training dan evaluasi test.

## Kategori Deteksi (33 Kelas)
- **Defense (20)**: `air_defense`, `air_sweeper`, `archer_tower`, `bomb_hive`, `bomb_tower`, `cannon`, `eagle_artillery`, `firespitter`, `inferno_tower`, `monolith`, `mortar`, `multi_archer_tower`, `multi_gear_tower`, `revenge_tower`, `ricochet_cannon`, `scattershot`, `spell_tower`, `super_wiz_tower`, `wizard_tower`, `x_bow`.
- **Mining (6)**: `gold_mine`, `gold_storage`, `elixir_collector`, `elixir_storage`, `dark_elixir_drill`, `dark_elixir_storage`.
- **Non-Defense (7)**: `town_hall`, `clan_castle`, `pet_house`, `barbarian_king`, `archer_queen`, `grand_warden`, `royal_champion`.

## Evaluasi Model (Test Split — 460 Gambar, 28.512 Objek)
- **Precision**: `96.2%` | **Recall**: `95.2%` | **mAP@50**: `97.2%` | **mAP@50-95**: `77.7%`

## Cara Menjalankan

```powershell
# Menu Launcher Interaktif (pilih langsung A / B / C / D lewat GUI)
python detect.py

# Versi A — Webcam ke layar HP (HD 1280x720)
python detect.py --source 0 --conf 0.25

# Versi B — Tangkap Layar Penuh (Entire / Full Screen)
python detect.py --source screen --conf 0.25

# Versi C — Pilih Jendela Aplikasi Tertentu ala Zoom (Chrome / scrcpy / Emulator)
python detect.py --source window --conf 0.25
# Atau langsung cocokkan nama jendela:
python detect.py --source "window:Chrome" --conf 0.25

# Versi D — File Gambar atau Video (buka dialog pilih file, atau langsung beri path)
python detect.py --source file
python detect.py --source "path\ke\gambar_atau_video.mp4" --show
```

**Kontrol di jendela viewer**: klik tombol kategori di pojok kiri atas atau tekan `1`–`4`, tekan `W` untuk ganti jendela aplikasi (pada mode C/B), `H` untuk sembunyikan/tampilkan ringkasan, `+`/`-` untuk atur confidence, dan `Q`/`ESC`/`X` untuk keluar.

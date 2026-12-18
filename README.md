# YOLOv8s vs YOLOv11s — Deteksi 17 Makanan Indonesia + Estimasi Gizi

Perbandingan **YOLOv8s** dan **YOLOv11s** untuk mendeteksi 17 jenis makanan Indonesia, lalu menampilkan retieval gizinya (kalori, protein, lemak, karbohidrat) dari database gizi.

## Hasil (validation set, 674 gambar)

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **YOLOv8s** | 0.892 | 0.847 | **0.913** | **0.703** |
| YOLOv11s | 0.879 | 0.838 | 0.896 | 0.679 |

Nilai diambil dari epoch terbaik (`results/*/results.csv`). Training: 100 epoch, imgsz 640, batch 16.
Kurva, confusion matrix, dan metrik lain ada di folder [`results/`](results/).

## 17 Kelas

nasi putih · nasi goreng · mie goreng · mie ayam · rendang · sate ayam · bakso · ikan goreng · tempe goreng · tahu goreng · telur dadar · telur rebus · capcay · tumis kangkung · kentang goreng · soto lamongan · bubur ayam

## Isi Repo

```
17kelasFINAL.ipynb      notebook utama (dataset, training, evaluasi, retrieval gizi)
weights/                model hasil training (best & last, YOLOv8s dan YOLOv11s)
CSV/
  database_gizi_17kelas.csv   gizi per 100 g untuk 17 kelas (TKPI Kemenkes, nilaigizi.com, fatsecret)
  database_gizi.csv           database gizi lengkap (1.346 makanan)
results/yolov8s, yolov11s/     kurva training, PR/F1, confusion matrix
```

## Dataset

`dataset_gabungan_17_balanced_v3`: format YOLO, 17 kelas, gabungan beberapa dataset Roboflow yang sudah diseimbangkan.

| Split | Gambar |
|---|---|
| train | 5.430 |
| valid | 674 |
| test | 691 |

Unduh zip-nya dari halaman **[Releases](https://github.com/Baskara19/indonesian-food-nutrition-yolov8s-vs-yolov11s/releases)**, ekstrak ke folder repo, lalu ubah `path:` di `data.yaml` sesuai lokasi folder di komputermu.

## Cara Pakai

```bash
pip install -r requirements.txt
```

```python
from ultralytics import YOLO
import pandas as pd

model = YOLO("weights/best_17kelas_balanced_v3_yolov8s.pt")
gizi = pd.read_csv("CSV/database_gizi_17kelas.csv").set_index("name")

for box in model("foto_makanan.jpg")[0].boxes:
    nama = model.names[int(box.cls)]
    print(nama, gizi.loc[nama, ["calories", "proteins", "fat", "carbohydrate"]].to_dict())
```

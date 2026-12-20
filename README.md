# ELPV Anomaly Segmentation & Pseudo-GT Pipeline

Hệ thống tạo **Pseudo Ground Truth** phân đoạn lỗi pin mặt trời ELPV bằng cách kết hợp nhiều mô hình unsupervised từ đơn giản đến nâng cao theo cơ chế **Plugin + Hiệu chuẩn riêng `mono`/`poly` + Bỏ phiếu có trọng số theo họ mô hình**.

---

## 1. Cài đặt nhanh với `uv sync` (cho cả nhóm)

Yêu cầu: cài [`uv`](https://docs.astral.sh/uv/) (Python `>=3.11,<3.14`).

```bash
# 1. Clone repo và đồng bộ môi trường chuẩn từ uv.lock
uv sync

# 2. (Tùy chọn) Cài thêm giao diện Web thử nghiệm (Streamlit)
uv sync --extra web

# 3. Chạy kiểm thử và lint
uv run pytest
uv run ruff check src tests
```

> **Lưu ý cho máy có GPU NVIDIA (CUDA):** Mặc định `uv sync` chạy rất nhẹ trên CPU. Nếu máy có GPU NVIDIA muốn tăng tốc, cài PyTorch CUDA sau `uv sync` hoặc dùng index CUDA của PyTorch theo cấu hình máy.

---

## 2. Kiến trúc hệ thống

```text
configs/
├── base.yaml                 # Đường dẫn, seed, tiền xử lý (bilateral/vignetting/CLAHE/sharpen), dead-cell
├── ensemble.yaml             # Calibration & voting riêng mono/poly, gating, anti-veto, hậu xử lý
└── models/*.yaml             # Bật/tắt, trọng số, tier & hyperparameters (mặc định bật 7 model chủ lực)
src/elpv_seg/
├── data/                     # Tải/verify ELPV, tiền xử lý giữ cạnh, tách normal train/val theo cell_type
├── models/
│   ├── base.py               # BaseAnomalyModel tự động tách nhánh mono & poly
│   ├── registry.py           # @register_model để cắm thêm model mới
│   ├── classical/            # crack_dark: Black-Hat đa tỷ lệ (ẩn busbar) + Local Dark Residual
│   ├── statistical/          # spatial_nb: Position-wise Gaussian Naive Bayes
│   ├── clustering/           # kmeans_patch: MiniBatchKMeans bình thường
│   ├── subspace/             # pca_patch: PCA Subspace Reconstruction
│   ├── one_class/            # ocsvm_patch: StandardScaler + RBF One-Class SVM (tùy chọn, mặc định tắt)
│   ├── knn/                  # patchcore: Greedy Coreset + Reflect-pad ResNet features
│   ├── quantum/              # quantum_kernel: Data re-uploading 6-qubit Fidelity Kernel
│   ├── reconstruction/       # conv_ae: Lightweight Fully-Conv AE (L1 + SSIM)
│   └── adversarial/          # gan_ae: f-AnoGAN-lite (tùy chọn, mặc định tắt để giảm tải CPU)
├── calibration/              # Chuẩn hóa từng (model, cell_type) dựa trên tập normal_val
├── ensemble/                 # Weighted consensus riêng mono/poly + Anti-veto + Gating + Auto-tune + Rescue
├── evaluation/               # Held-out AUROC (mono/poly) + Synthetic Defect Pixel Benchmark
├── visualization/            # Trực quan hóa từng giai đoạn (preprocessing, calibration, models, voting)
└── web/                      # Trang Web Streamlit tinh chỉnh trọng số, domain profile & Batch/Shuffle
```

---

## 3. Hướng dẫn chạy toàn bộ Pipeline (từ đầu tới cuối)

### Bước 0: Kiểm tra môi trường & danh sách mô hình
```bash
uv sync --extra web
uv run pytest -q
uv run elpv list-models
```

### Cách A — Chạy 1 lèo từ đầu tới cuối
```bash
# 1. Chạy prepare -> train -> infer -> vote -> eval
uv run elpv run-all

# 2. Xuất toàn bộ ảnh minh họa cho tiền xử lý, calibration, nội bộ model và voting
uv run elpv visualize --stage all
```
*(Nếu muốn chạy lại từ đầu kể cả đã có file cũ, thêm `--force`: `uv run elpv run-all --force`)*

### Cách B — Chạy từng bước (khuyên dùng để theo dõi & tinh chỉnh)

```bash
# Bước 1: Tiền xử lý nhẹ, phát hiện dead-cell và tách normal_train / normal_val (mono & poly)
uv run elpv prepare

# Bước 2: Huấn luyện tất cả mô hình đang bật (enabled: true) trong configs/models/
uv run elpv train

# Bước 3: Hiệu chuẩn ngưỡng (calibration) riêng mono/poly và sinh heatmap cho 2624 ảnh
uv run elpv infer

# Bước 4: Bỏ phiếu có trọng số theo họ mô hình và xuất bộ Pseudo-GT 300x300
uv run elpv vote

# Bước 5: Đánh giá Held-out AUROC (mono/poly), thống kê mask và Synthetic Pixel Benchmark
uv run elpv eval

# Bước 6: Xuất ảnh minh họa chi tiết từng giai đoạn
uv run elpv visualize --stage all
```

### Mở trang Web thử nghiệm trọng số & ngưỡng trực tiếp (sau khi đã chạy `infer`)
```bash
uv run elpv web
```
Trang Web gồm 2 tab chính:
- **Tổng quát nhiều ảnh (Batch & Shuffle)**: xem lưới 4–24 ảnh cùng lúc (có chế độ lấy mẫu cân bằng `Defect / Borderline / Normal` và nút **Shuffle lô ảnh mới**), kèm KPI **Defect bắt được** và **Normal bị dính (>0.5%)** để tránh tune lệch về 1 vài ảnh.
- **Soi chi tiết 1 ảnh**: xem 4 khung (*Ảnh gốc*, *Weighted Map*, *Hysteresis Stages*, *Pseudo-GT cuối*) và heatmap từng model, rồi bấm **Lưu cấu hình hiện tại vào `configs/`**.

> Xem hướng dẫn chi tiết từng bước cho cả nhóm tại [WEB_TUNING_GUIDE.md](WEB_TUNING_GUIDE.md) và lộ trình phát triển tiếp theo tại [PLAN.md](PLAN.md).

### Một số lệnh thử nghiệm nhanh (không cần train lại)
```bash
# Thử bật/chọn riêng một nhóm mô hình để so sánh (Leave-One-Out):
uv run elpv vote --models crack_dark,spatial_nb,kmeans_patch,patchcore,pca_patch,quantum_kernel,conv_ae
uv run elpv eval --models crack_dark,spatial_nb,kmeans_patch,patchcore,pca_patch,quantum_kernel,conv_ae

# Chạy máy tự tìm trọng số & ngưỡng gợi ý riêng mono/poly (--dry-run để xem thử không ghi đè):
uv run elpv auto-tune --trials 75 --dry-run

# Thử đổi trọng số vote trong vài giây (dùng lại heatmap đã lưu từ bước infer):
uv run elpv vote --weight patchcore=2.5 --weight crack_dark=2.5 --weight pca_patch=2.0
uv run elpv eval

# Soi trực quan các ảnh cụ thể hoặc từng giai đoạn riêng:
uv run elpv visualize --stage preprocessing --n 2
uv run elpv visualize --stage calibration
uv run elpv visualize --stage models --ids ELPV_01760.png ELPV_00477.png
uv run elpv visualize --stage voting --ids ELPV_01455.png ELPV_02445.png ELPV_02050.png
```

> **Hướng mở rộng sang huấn luyện Supervised (xem chi tiết ở [PLAN.md](PLAN.md)):** Ngoài `outputs/pseudo_gt/masks/*.png`, giai đoạn `vote` còn tạo được `weighted_map` liên tục `[0, 1]`, `seed_mask` và `kept_mask` để làm **Cleaned Soft Target**, **Tri-map 3 cấp độ**, **Confidence-Weighted Loss**, hoặc **Multi-task** (kết hợp nhãn `defect_probability`) nhằm giữ lại cả mức độ nặng/nhẹ của lỗi.

### Kết quả đầu ra trong `outputs/`
- `outputs/splits/` — danh sách ảnh (`dataset_manifest.csv`, `normal_train.csv`, `normal_val.csv`)
- `outputs/models/<model>/<mono|poly>/` — checkpoint & `training_report.json`
- `outputs/calibration/calibration.json` — ngưỡng `lo`, `hi`, `grow`, `seed` riêng từng `(model, cell_type)`
- `outputs/heatmaps/<model>/*.npy` — heatmap đã chuẩn hóa `[0, 1]`
- `outputs/pseudo_gt/masks/*.png` — **bộ Pseudo-GT mask cuối (`300×300`, `{0, 255}`)**
- `outputs/pseudo_gt/summary.csv` — thống kê diện tích mask & điểm số từng ảnh
- `outputs/evaluation/report.md` — báo cáo **Held-out AUROC (`mono`/`poly`)** & **Synthetic Pixel-Dice / IoU**
- `outputs/visualizations/{preprocessing,calibration,models,voting}/` — toàn bộ ảnh minh họa từng bước

---

## 4. Hướng dẫn thêm mô hình mới (3 bước)

1. Tạo file mới trong `src/elpv_seg/models/.../my_model.py`, kế thừa `BaseAnomalyModel` và gắn `@register_model("my_model")` (chỉ cần viết `_fit_domain`, `_predict_domain`, `_save_domain`, `_load_domain` — hệ thống tự động lo phần tách `mono`/`poly`).
2. Import class mới trong `src/elpv_seg/models/__init__.py`.
3. Thêm file `configs/models/my_model.yaml` (`enabled: true`, `tier`, `family`, `weight`, `params`). Pipeline `train / infer / vote / eval` sẽ tự nhận diện mà không cần sửa code lõi.

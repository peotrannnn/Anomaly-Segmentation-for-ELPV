# Hướng dẫn Tune Trọng số & Ngưỡng trên Web (ELPV Tuning Lab)

Tài liệu này giúp các thành viên trong nhóm kéo code về máy, mở giao diện **ELPV Pseudo-GT Tuning Lab** (Streamlit), tinh chỉnh tham số cho vừa mắt trên **nhiều ảnh cùng lúc**, rồi lưu lại cấu hình chuẩn vào `configs/`.

---

## 1. Chuẩn bị môi trường trên máy mới

Yêu cầu: đã cài [`uv`](https://docs.astral.sh/uv/) (Python `>=3.11,<3.14`).

```powershell
# 1. Vào thư mục dự án và cài đủ thư viện (bắt buộc thêm --extra web để có Streamlit)
uv sync --extra web

# 2. Kiểm tra nhanh CLI
uv run elpv list-models
```

### Dữ liệu cần có để mở được Web

Trang Web đọc trực tiếp kết quả đã suy luận từ thư mục `outputs/` (không chạy train lại khi kéo thanh trượt):
- `outputs/splits/dataset_manifest.csv`
- `outputs/calibration/calibration.json`
- `outputs/heatmaps/<model>/*.npy`
- *(Tùy chọn)* `outputs/pseudo_gt/summary.csv` (để lọc nhanh các ca `missed_defect`, `normal_fp`, `fallback`, `dead_cell`)

**Nếu máy bạn mới clone từ Git và chưa có `outputs/`**, chọn **1 trong 2 cách**:
- **Cách nhanh (khuyên dùng cho team):** Copy thư mục `outputs/` từ máy đã chạy `infer` sẵn chép vào đúng gốc dự án.
- **Cách tự chạy lại trên máy mình:**
  ```powershell
  uv run elpv prepare
  uv run elpv train
  uv run elpv infer
  ```

---

## 2. Mở Web Tuning Lab

```powershell
uv run elpv web
```

Mặc định trình duyệt mở tại `http://localhost:8501`. Nếu cổng `8501` đang bận:

```powershell
uv run elpv web --port 8502
```

---

## 3. Quy trình Tune chuẩn (tránh "được ca này mất ca kia")

Thay vì chỉ chỉnh dựa trên 1–2 ảnh cố định, bạn nên tune theo quy trình 4 bước ngay trên giao diện web:

### Bước 1: Dùng tab **Tổng quát nhiều ảnh (Batch & Shuffle)**
1. Chọn **Nguồn lô ảnh** = **`Cân bằng (Defect / Borderline / Normal)`**, đặt **Số ảnh xem cùng lúc** = `12` (hoặc `16`).
2. Quan sát 2 chỉ số KPI ở đầu trang:
   - **Defect bắt được (`area > 0`)**: càng cao càng tốt (mục tiêu bắt được vết lỗi mà không bỏ sót).
   - **Normal bị dính (`> 0.5%`)**: càng thấp càng tốt (tránh báo giả trên tấm pin bình thường).
3. Kéo các thanh trượt ở sidebar:
   - Lô ảnh đang hiển thị **được khóa theo `seed`** nên hình ảnh không bị nhảy lung tung khi bạn kéo thanh trượt — rất dễ so sánh trước/sau.
4. Khi thấy ổn trên lô hiện tại, bấm **`Shuffle lô ảnh mới`** vài lần để kiểm tra chéo trên nhiều nhóm ảnh khác nhau (có thể chọn kiểu hiển thị **`Ảnh gốc + Overlay`** để soi vết nứt mảnh dễ hơn).
5. Đổi **Loại cell** ở sidebar (`mono` / `poly` / `all`) để chắc chắn bộ tham số ổn trên cả 2 loại pin.

### Bước 2: Dùng tab **Soi chi tiết 1 ảnh** khi gặp ca khó
Khi phát hiện một ảnh trong lô bị sót vết nứt hoặc bị khoanh nhầm:
1. Chọn mã ảnh đó ở mục **1. Chọn mẫu kiểm tra** bên sidebar (hoặc dùng **Lọc ca đặc biệt**: `missed_defect`, `normal_fp`, `fallback`, `dead_cell`).
2. Chuyển sang tab **Soi chi tiết 1 ảnh** để xem 4 khung:
   - **1. Ảnh gốc**
   - **2. Weighted Map**: bản đồ nhiệt tổng hợp sau khi nhân trọng số.
   - **3. Đỏ=Seed | Vàng=Giữ | Xanh=Loại**:
     - *Đỏ (Seed)*: vùng lõi chắc chắn là lỗi.
     - *Vàng (Giữ)*: vùng rìa mọc lan ra nối vào Seed.
     - *Xanh (Loại)*: vùng rìa nghi ngờ nhưng không chạm được vào Seed nên bị bỏ.
   - **4. Pseudo-GT cuối**: mask sau hậu xử lý.
3. Mở mục **Xem Heatmap từng Model & Trọng số hiệu dụng** ở dưới để xem mô hình nào đang bắt tốt ca đó và mô hình nào đang gây nhiễu -> tăng/giảm trọng số tương ứng.

---

## 4. Ý nghĩa các nút vặn (Sidebar)

### Nhóm 2 — Trọng số & Bật/Tắt Model
- **Cân bằng theo family (`normalize_by_family`)**: chia đều ảnh hưởng theo họ mô hình để tránh 1 họ có nhiều model áp đảo họ khác.
- **Bật / Trọng số (`weight`)**: bật/tắt hoặc tăng giảm tiếng nói của từng mô hình (`crack_dark`, `patchcore`, `spatial_nb`, `kmeans_patch`, `ocsvm_patch`, `pca_patch`, `conv_ae`, `gan_ae`, `quantum_kernel`).
- **Dịch ngưỡng seed/grow (`off`)**: thanh trượt thử nghiệm nhanh để xem nếu mô hình đó nhạy hơn (`-`) hay khắt khe hơn (`+`) thì ra sao.
  > **Lưu ý:** `off` chỉ có tác dụng **xem thử trực tiếp trên web**, không ghi đè file `calibration.json` khi bấm Lưu.

### Nhóm 3 — Voting & Hysteresis
- **`min_seed_weight`**: tỷ lệ trọng số tối thiểu để 1 pixel được coi là **Seed** (lõi lỗi). *Giảm* -> dễ tạo Seed hơn (bắt crack yếu tốt hơn nhưng dễ dính nhiễu); *Tăng* -> chặt hơn.
- **`min_grow_weight`**: tỷ lệ trọng số tối thiểu để vùng rìa **Grow** lan rộng từ Seed. *Giảm* -> mask nở rộng/liền mạch hơn; *Tăng* -> mask gọn/khít hơn.
- **`soft_seed_threshold` / `soft_grow_threshold`**: ngưỡng điểm mềm bổ sung trên `Weighted Map`.
- **`grow_bridge_kernel`**: nối các đoạn vết nứt bị ngắt qua đường busbar tối (`0` = tắt, `3` / `5` / `7` = bán kính nối).
- **`Thin-Crack Rescue`**: cứu các vết nứt mảnh dài mà `crack_dark` (hoặc `rescue_model`) thấy rõ nhưng bị các model thô khác kéo tụt điểm:
  - `rescue_seed_threshold`: ngưỡng tin cậy để cứu làm Seed.
  - `rescue_min_grow_weight`: ngưỡng tối thiểu để các model khác giữ lại phần rìa của vết nứt được cứu.

### Nhóm 4 — Hậu xử lý Mask
- **`close_kernel_size` / `close_iterations`**: đóng các lỗ hổng nhỏ và làm liền nét mask.
- **`min_component_pixels`**: loại các đốm nhiễu nhỏ hơn số pixel này.
- **`min_crack_span`**: loại các đốm tròn nhỏ có kích thước (span ngang/dọc) nhỏ hơn ngưỡng này (giữ lại vết nứt mảnh có chiều dài).
- **`max_area_pct (fallback)`**: nếu mask vượt quá tỷ lệ diện tích này (ví dụ nhiễu tràn toàn ảnh), hệ thống kích hoạt fallback để tránh mask hỏng.

---

## 5. Lưu cấu hình & áp dụng cho toàn bộ 2624 ảnh

1. Khi đã ưng ý trên nhiều lô ảnh Shuffle, bấm nút **`Lưu cấu hình hiện tại vào configs/`** ở cuối trang Web.
   - Hệ thống sẽ cập nhật `configs/ensemble.yaml` và các file `configs/models/*.yaml` (`enabled`, `weight`).
2. Quay lại terminal chạy bước gộp mask và đánh giá toàn bộ tập dữ liệu:
   ```powershell
   uv run elpv vote
   uv run elpv eval
   uv run elpv visualize --stage all
   ```
3. Kiểm tra các file config vừa thay đổi trước khi push/chia sẻ cho nhóm:
   ```powershell
   git diff configs/
   ```

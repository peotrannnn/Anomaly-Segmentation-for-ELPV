# Kế hoạch phát triển tiếp theo (Roadmap)

Tài liệu này tổng hợp lộ trình công việc tiếp theo cho cả nhóm sau khi đã hoàn thiện hệ thống sinh **Pseudo-GT** đa mô hình và giao diện **Web Tuning Lab**.

---

## 1. Lộ trình thực hiện

### Giai đoạn 1 — Tiền xử lý nâng cao & chạy lại 7 mô hình chủ lực
- [x] Nâng cấp tiền xử lý trong `configs/base.yaml` (`bilateral`, cân bằng sáng/tối góc, `CLAHE`, làm nét nhẹ vết nứt mờ).
- [x] Rút gọn pipeline xuống **7 mô hình** (`crack_dark`, `spatial_nb`, `kmeans_patch`, `pca_patch`, `patchcore`, `quantum_kernel`, `conv_ae`; tạm tắt `gan_ae` & `ocsvm_patch`) và cân bằng lại trọng số + ngưỡng `mono`/`poly`.
- [ ] Chạy lại toàn bộ pipeline trên máy (`prepare --force -> train --force -> infer -> vote -> eval -> visualize`).

### Giai đoạn 2 — Tune trọng số & ngưỡng trên Web (hoặc Auto-Tune)
- [ ] Chạy `uv sync --extra web` và `uv run elpv web` (có thể chọn riêng hồ sơ `all`, `mono`, `poly`).
- [ ] Dùng tab **Tổng quát nhiều ảnh (Batch & Shuffle)** kiểm tra trên nhiều lô `mono`/`poly` cân bằng (`Defect / Borderline / Normal`), tối ưu đồng thời:
  - Bắt ổn định cả **crack mảnh, vết loang tối, mảnh vỡ/biến dạng**.
  - Giữ **Normal bị dính (`> 0.5%`)** ở mức thấp.
- [ ] *(Tùy chọn)* Dùng `uv run elpv auto-tune --dry-run` để tham khảo gợi ý từ máy trước khi chỉnh tay.
- [ ] Bấm **Lưu cấu hình hiện tại vào configs/**, sau đó chạy `uv run elpv vote`, `uv run elpv eval`, `uv run elpv visualize --stage all` và push `configs/` lên GitHub.

### Giai đoạn 3 — Đánh giá & chốt bộ Pseudo-GT
- [ ] Kiểm tra chỉ số trong `outputs/evaluation/report.md` (Held-out AUROC `mono`/`poly`, Normal FP Area và Synthetic Pixel-Dice / IoU).
- [ ] Duyệt ngẫu nhiên ảnh kết quả trong `outputs/visualizations/voting/` để xác nhận chất lượng bộ mask `outputs/pseudo_gt/masks/*.png`.

### Giai đoạn 4 — Huấn luyện mô hình Segmentation chính (Supervised) từ Pseudo-GT & Weighted Map
- [ ] Huấn luyện một mô hình segmentation duy nhất từ dữ liệu đã tạo để suy luận nhanh và mượt hơn ensemble nhiều mô hình.
- [ ] **Chiến lược nhãn đầu ra đề xuất (không chỉ dừng ở Mask nhị phân `{0, 255}`):**
  1. **Cleaned Soft Target (`Weighted Map` lọc nền):** giữ giá trị liên tục `[0, 1]` của `weighted_map` trong vùng lỗi (`grow_mask` / trên ngưỡng nền) và ép nền sạch về `0.0` — giúp mô hình học được **mức độ nặng/mờ của lỗi** (Knowledge Distillation).
  2. **Nhãn 3 cấp độ (`Tri-map`):** `0` = Nền, `1` = Vùng rìa (`kept_mask`), `2` = Lõi nặng (`seed_mask`) để phân tách tâm lỗi chắc chắn và vùng lan nhẹ.
  3. **Confidence-Weighted Loss:** dùng `weighted_map` hoặc độ đồng thuận (`seed_votes` / `grow_votes`) làm trọng số từng pixel khi tính Loss (giảm trọng số ở vùng rìa mập mờ, tránh học vẹt nhiễu Pseudo-GT).
  4. **Multi-Task (Mask + Severity + Nhãn cấp ảnh):** gắn thêm nhánh dự đoán đồng thời **Mask nhị phân** (`BCE + DiceLoss`), **Bản đồ mức độ sai** (`Weighted Map`), và **xác suất lỗi toàn ảnh `defect_probability`** từ nhãn thật ELPV.
- [ ] Lưu ý lọc dữ liệu: ưu tiên tập `defect` rõ + `normal` sạch (`mask = 0`), hạn chế đưa các ca `fallback` vào tập train chính.

---

## 2. Gợi ý các mô hình cho Giai đoạn 4 *(chỉ là gợi ý để nhóm tham khảo)*

Tùy vào tiêu chí ưu tiên (**độ nét vết nứt**, **dễ hiểu / dễ giải thích**, hay **chạy nhẹ trên CPU**), nhóm có thể chọn 1 trong các hướng sau:

| Nhóm | Mô hình gợi ý | Ưu điểm chính | Hạn chế cần lưu ý |
| :--- | :--- | :--- | :--- |
| **Cân bằng tốt nhất** *(khuyên cân nhắc)* | **U-Net** (thuần nhỏ hoặc backbone `ResNet18`) | Giữ nét vết nứt mảnh rất tốt nhờ *skip connections*; chuẩn mực dễ báo cáo; hỗ trợ **Grad-CAM** | Cần làm quen khái niệm skip connection (thực chất là `conv_ae` + đường nối tắt) |
| **Tăng khả năng giải thích** | **Attention U-Net** | Có *Attention Gate* tự lọc busbar/vân poly; vẽ được **Attention Map** minh họa vùng tập trung | Thêm chút tham số so với U-Net cơ bản |
| **Tối ưu tốc độ CPU** | **MobileNetV2-UNet** | Rất nhẹ, suy luận nhanh trên CPU | Độ chi tiết biên hơi kém hơn `ResNet18-UNet` một chút |
| **CNN đơn giản, quen thuộc** | **FCN** (`FCN-8s` / `ResNet`) | Cấu trúc thẳng từ `ResNet` quen thuộc, có sẵn trong `torchvision` | Vết nứt siêu mảnh 1–2 px dễ bị nhòe hơn U-Net |
| **Bắt vùng tối lớn tốt** | **DeepLabV3** (`MobileNetV3` / `ResNet`) | Có sẵn trong `torchvision`, nhìn ngữ cảnh rộng tốt | Giải thích tích chập giãn (ASPP) dài hơn; vết nứt mảnh kém sắc hơn U-Net |
| **Giải mã đa tỷ lệ gọn** | **FPN** (Feature Pyramid Network) | Gọn hơn U-Net ở decoder, cân bằng lỗi lớn và vết nứt vừa | Cần thêm thư viện hoặc tự ghép tầng đặc trưng |
| **ML cổ điển, dễ giải thích nhất** | **Random Forest / Logistic Regression** (theo pixel/patch) | Quen thuộc nhất, xem được **Feature Importance**, chạy nhẹ trên CPU | Thiếu ngữ cảnh rộng nên dễ nhầm vân poly hoặc mép cell lạ |

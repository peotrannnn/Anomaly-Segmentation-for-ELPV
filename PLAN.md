# Kế hoạch phát triển tiếp theo (Roadmap)

Tài liệu này tổng hợp lộ trình công việc tiếp theo cho cả nhóm sau khi đã hoàn thiện hệ thống sinh **Pseudo-GT** đa mô hình và giao diện **Web Tuning Lab**.

---

## 1. Lộ trình thực hiện

### Giai đoạn 1 — Cập nhật heatmap mới nhất *(đã hoàn thành trên máy chính)*
- [x] Cập nhật lại `crack_dark` và chạy `uv run elpv train --models crack_dark --force` + `uv run elpv infer`.
- [ ] Nếu thành viên khác chưa có thư mục `outputs/`, copy `outputs/` từ máy chính hoặc tự chạy lại `prepare -> train -> infer`.

### Giai đoạn 2 — Tune trọng số & ngưỡng trên Web
- [ ] Chạy `uv sync --extra web` và `uv run elpv web`.
- [ ] Dùng tab **Tổng quát nhiều ảnh (Batch & Shuffle)** kiểm tra trên nhiều lô `mono`/`poly` cân bằng (`Defect / Borderline / Normal`), tối ưu đồng thời:
  - Tăng **Defect bắt được (`area > 0`)** (giữ vết nứt mảnh, không bị thu nhỏ quá mức).
  - Giữ **Normal bị dính (`> 0.5%`)** ở mức thấp.
- [ ] Dùng tab **Soi chi tiết 1 ảnh** để kiểm tra các ca khó hoặc ảnh có viền/thiết kế lạ.
- [ ] Bấm **Lưu cấu hình hiện tại vào configs/**, sau đó chạy:
  ```powershell
  uv run elpv vote
  uv run elpv eval
  uv run elpv visualize --stage all
  ```
- [ ] Kiểm tra `git diff configs/` và push bộ config đã chốt lên GitHub.

### Giai đoạn 3 — Đánh giá & chốt bộ Pseudo-GT
- [ ] Kiểm tra chỉ số trong `outputs/evaluation/report.md` (Held-out AUROC `mono`/`poly` và Synthetic Pixel-Dice / IoU).
- [ ] Duyệt ngẫu nhiên ảnh kết quả trong `outputs/visualizations/voting/` để xác nhận chất lượng bộ mask `outputs/pseudo_gt/masks/*.png`.

### Giai đoạn 4 — Huấn luyện mô hình Segmentation chính (Supervised) từ Pseudo-GT
- [ ] Dùng cặp **(ảnh gốc, Pseudo-GT mask)** để huấn luyện một mô hình segmentation duy nhất cho giai đoạn suy luận thực tế (nhanh hơn và mượt hơn việc chạy ensemble nhiều mô hình).
- [ ] Lưu ý khi train: ưu tiên tập ảnh `defect` rõ + `normal` sạch (`mask = 0`), hạn chế đưa các ca `fallback` vào tập train; kết hợp `BCEWithLogitsLoss + DiceLoss` để tránh mất cân bằng lớp với vết nứt mảnh.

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

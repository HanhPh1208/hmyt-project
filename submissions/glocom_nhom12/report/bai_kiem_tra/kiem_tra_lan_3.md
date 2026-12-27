# Bài kiểm tra lần 3 — N12 — glocom

- Fork: https://github.com/HanhPh1208/hmyt-project
- Nhánh: `gd7-ieee-paper`, tạo ngày 27/12/2026 từ SHA M4 qua GitHub.
- Thành viên: 202414822 (mô hình, pipeline, tổng hợp); 202414869 (EDA, y văn, rà soát và đánh giá). Phân vai theo bảng đóng góp final, cần hai thành viên xác nhận.
- Đề tài đăng ký 2.3: tự động đo Cup-to-Disc Ratio trên ảnh đáy mắt. Thực nghiệm M4: phân loại glaucoma từ ảnh REFUGE bằng Hybrid ConvNeXt-Tiny + ResNet-RS50; phân tích vCDR tham chiếu riêng.
- SHA M4: `3adde6f1422d94ccaddd546a7249c271cc538e6a`; [PR #36](https://github.com/fossbk-spec/hmyt-project/pull/36).
- Bản KT1 và KT2 Word đã được thành viên cung cấp ngày 27/12/2026. SHA xác nhận nộp KT2 và link Teams/Drive gốc chưa được xác minh; candidate GitHub 583c1d4d20342f6e4cb8acde05d2f00a762392b9. Không dùng draft này để xác nhận đã nộp.
- Quy ước nguồn: **M4** là [thư mục chính thức tại SHA trên](https://github.com/HanhPh1208/hmyt-project/tree/3adde6f1422d94ccaddd546a7249c271cc538e6a/submissions/glocom_nhom12); **KT2-Git** là [bản lịch sử ngày 17/11](https://github.com/HanhPh1208/hmyt-project/blob/583c1d4d20342f6e4cb8acde05d2f00a762392b9/submissions/glaucoma_fundus_nhom12/report/Progress_Test_2_N12.md); **EDA** là [EDA_summary(2).txt](https://chatgpt.com/library?file_id=libfile_6ec7c6fb30608191b64115d2c451d049&account_id=personal).

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

Đã đối chiếu KT1 Answer Sheet (5 trang) và KT2 Word do thành viên cung cấp; KT2 Word cùng thực nghiệm và cùng số liệu B1 với KT2-Git. KT2-Git rút gọn B4 và C3, không hoàn toàn trùng bản Word; chưa xác minh SHA đã dùng khi xác nhận nộp.

| Cam kết | Nguồn | Nội dung đã cam kết / ghi nhận | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán | KT1 I; KT2-Git B1 | Ảnh đáy mắt RGB; phân đoạn 3 lớp OD/OC, sau đó đo CDR hỗ trợ sàng lọc | Đổi sang classifier X = crop RGB 384×384, Y = Label 0/1; không đo CDR tự động | M4 report/bao_cao_final.md:3–10 |
| Metric, chi phí FN/FP | KT1 I | FN bỏ sót glaucoma có hậu quả nghiêm trọng; ưu tiên độ nhạy, kiểm soát FP; Dice OD/OC cho phân đoạn | M4 ROC-AUC, AP, sensitivity, specificity, F1 và CI; cutoff chọn trên OOF có nguy cơ lạc quan | src/verified_metrics_summary.json, src/evaluate_refuge.py:16–25,39–41 |
| Gap G1 | KT2-Git A3:59–63 | Khó phân đoạn cup, cần báo riêng OD/OC | RIM-ONE test OD 0,890537, OC 0,462512; chưa giải quyết trên REFUGE | KT2-Git B1:113–121; M4 report/bao_cao_final.md:26 |
| Gap G2 | KT2-Git A3 | Mất cân bằng pixel, so CE/weighted CE/CE+Dice | Đã thử 3 cấu hình cũ; classifier M4 cân bằng lấy mẫu trên train; chưa cô lập đóng góp | KT2-Git B2:129–143; notebook cell 7 |
| Gap G3 | KT2-Git A3 | Khác dữ liệu/split/giao thức; so cùng split | 5-fold Label × Source seed42; AUC theo nguồn là nội bộ, không external | src/evaluate_refuge.py:35–46,62–64 |
| Baseline | KT1 II; KT2-Git B1 | U-Net chuẩn; U-Net+ResNet được đề cập ở bản nhóm, chưa có kết quả | Class-prior cùng fold AUC 0,5, AP0,1; chưa có vCDR-logistic/single-encoder thực | src/evaluate_refuge.py:43–47,60–61,65–79 |
| Leakage | KT1 IV; KT2-Git B5 | Tách bệnh nhân, fit trên train | Không có patient_id/eye_id; chỉ tách mức ảnh, train-only augmentation và sampler | src/evaluate_refuge.py:29–36,42; notebook cell 7 |
| PROBAST Participants | KT2 Word C3 | Tài liệu dữ liệu, kiểm tra split | 800 dev/400 test, bệnh nhân chưa xác minh | data/README.md |
| PROBAST Predictors | KT2 Word C3 | Đảm bảo preprocessing nhất quán | Mô tả crop/CLAHE/normalization; upstream crop chưa truy vết | notebook cells 4,5,7 |
| PROBAST Outcome | KT2 Word C3 | Audit mask, định nghĩa nhãn | Nhãn nhị phân, vCDR tham chiếu riêng; chưa có log QC mask đầy đủ | report/bao_cao_final.md:3,26 |
| PROBAST Analysis | KT2 Word C3 | Đối chứng kiểm soát, uncertainty | CI và class-prior có; chưa ablation, chưa group split | src/evaluate_refuge.py:42–64 |
| PROBAST Applicability | KT2-Git C3 | Kiểm định ngoài và CDR | Chưa hoàn thành; không thay thế bằng test không nhãn | report/bao_cao_final.md:26 |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi | So với | Lý do và bằng chứng |
|---|---|---|---|
| 1 | Đổi RIM-ONE DL sang REFUGE | KT1 III.1: 485; EDA training_set 339; KT2 B1 485 | KT1 báo 313 normal/172 glaucoma trên 485 ảnh; EDA 339 ảnh phát triển = 271+68; +146=485. REFUGE 800 dev+400 test là dataset khác, không phải lọc từ RIM-ONE DL. |
| 2 | U-Net phân đoạn → Hybrid phân loại trực tiếp | KT2-Git B1, B5 | OD Dice0,890537; OC Dice0,462512. M4 không có mask dự đoán/vCDR tự động. Không so AUC với Dice để kết luận cải thiện cùng nhiệm vụ. |
| 3 | 256px → crop RGB384px; split cố định → 5-fold | KT2-Git B1 | M4 notebook cells 2,4,5,7,13; Label×Source, seed42; nhóm bệnh nhân chưa xác minh. |
| 4 | Baseline phân đoạn → class-prior | KT2-Git B1 | M4 class-prior AUC0,5/AP0,1; không thay thế ablation. |
| 5 | Ngưỡng dự đoán | M4 Table XI | Dùng đúng 0,0427973084151744; số làm tròn chỉ dùng hiển thị. Ngưỡng không phải vCDR. |
| 6 | Các phiên bản KT2 khác nhau | KT2-Git và bản PDF lưu 09/11 (A2,B1,B2) | PDF ghi REFUGE MobileNetV3/MBG-Net, số liệu khác hẳn; không có log W&B kiểm chứng và chưa xác nhận đó là bản nộp chính thức. Những số này không được dùng làm kết quả thực nghiệm nhóm trong M4. |
| 7 | Ngày M4 và review | PR #36, commits 58f1fa9 và 3adde6f | M4 nộp tối 12/12, chỉnh metadata 13/12. 26/12 là review tự động, không phải ngày nộp M4. |
| 8 | Bổ sung y văn và kiểm toán | M4 references.bib, B2 | 40 mục BibTeX; bản local bổ sung ma trận/đối chiếu URL; chưa push. KT1 Answer Sheet chỉ nêu 8 trường và tiêu chuẩn; không có danh sách bài trong chính bài trả lời, chưa đối chiếu ma trận riêng để khẳng định thêm/bỏ. |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
    A["REFUGE 1200 ảnh"] --> B["800 development có nhãn"]
    A --> T["400 challenge test: thiếu nhãn chấm"]
    B --> C["Crops RGB; nguồn crop chưa truy vết"]
    B --> V["Mask tham chiếu → vCDR mô tả riêng"]
    C --> D["5-fold Label × Source, seed42; 640/160"]
    D --> E["Train: resize 384, CLAHE, ImageNet norm; augmentation + sampler"]
    D --> F["Val: resize, CLAHE, norm; TTA tất định"]
    D --> G["Class-prior fit trên train"]
    E --> H["Hybrid ConvNeXt-Tiny + ResNet-RS50; EMA"]
    H --> F
    F --> I["800 OOF scores"]
    G --> I
    I --> J["Metric + CI; cutoff chọn trên OOF"]
    J --> K["Bảng và hình M4; confusion matrix"]
    V --> K
    T --> L["Không có supervised test metric"]
```

| Bước | Script / notebook (M4) | Đầu vào | Đầu ra | Nhánh nguồn | Phụ trách theo bảng final |
|---|---|---|---|---|---|
| Kiểm kê | src/refuge_hybrid_training.ipynb cell 4 | REFUGE manifest/crops | 800 dev + 400 test | submit/glocom-nhom12 | 202414869 |
| vCDR | report/bao_cao_final.md:3; bảng VIII final | Mask tham chiếu | Median 0,4494/0,6485; CSV từng ảnh chưa phục hồi | submit/glocom-nhom12 | 202414869 |
| Split | notebook cell13:1–5; evaluate_refuge.py:35–46 | 800 ảnh / nhãn / split | 5 fold 640/160 | submit/glocom-nhom12 | 202414822 |
| Preprocess | notebook cells5,7 | Crop RGB | Tensor ảnh chuẩn hóa, biến đổi train-only | submit/glocom-nhom12 | 202414822 |
| Baseline | evaluate_refuge.py:43–47,60–61 | Nhãn train fold | Class-prior AUC0,5 | submit/glocom-nhom12 | 202414869 |
| Hybrid | notebook cells8,9,13,16 | 640 train/fold; 160 held-out | EMA, 800 OOF; không phát hành đầu ra từng ảnh | submit/glocom-nhom12 | 202414822 |
| Đánh giá | evaluate_refuge.py:16–64 | OOF CSV gốc có quyền | verified_metrics_summary.json (aggregate) | submit/glocom-nhom12 | N12 |
| Báo cáo | report/ET4248_N12_REFUGE_IEEE_Final.docx; bao_cao_final.md | Bảng tổng hợp | Report IEEE; PR #36 | submit/glocom-nhom12 | N12 |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit / áp dụng ở đâu | file:dòng |
|---|---|---|
| CLAHE L, clip2, tile8×8 | Áp dụng từng ảnh tất định; không học thống kê toàn dataset | notebook cell5:10 |
| Chuẩn hóa | Mean/SD cố định ImageNet, không fit từ val | notebook cell7:4 |
| Imputer / feature selection / SMOTE | Không áp dụng; không điền nhãn test; classifier học feature trực tiếp | notebook cells4,7,8 |
| Augmentation | Train fold, flip/affine/jitter/blur | notebook cell7:8–14; 27–42 |
| Oversampling | WeightedRandomSampler train indices | notebook cell7:27–32 |
| Siêu tham số | 30 epoch, seed; không có thí nghiệm cô lập siêu tham số | notebook cell2:25–26; 57–60; cell9:53–59 |
| Ngưỡng | Youden trên pooled OOF 800, không phải independent cutoff evaluation | evaluate_refuge.py:39–41 |
| baseline class prior | fit train fold | evaluate_refuge.py:43–47 |

Kiểm tra thực có ở src/evaluate_refuge.py:29–36 (800 ImgName duy nhất, split train/val, Label nhị phân, xác suất hữu hạn, đúng 80 dương tính và số mỗi strata). Không có patient_id để chứng minh train ∩ val ∩ test ở cấp bệnh nhân; không gọi thử nghiệm mẫu là đã thực thi.

```python
# Quy tắc kiểm tra dự kiến cho metadata nếu được cung cấp (chưa chạy)
assert train_patient_ids.isdisjoint(val_patient_ids)
assert train_patient_ids.isdisjoint(test_patient_ids)
assert val_patient_ids.isdisjoint(test_patient_ids)
```

T0 = lúc đưa crop RGB vào classifier. Image và nguồn cho chia tập là sẵn có; Label, mask tham chiếu và vCDR không đưa vào X. Nguồn tạo crop chưa được xác minh, do đó chưa chứng minh hoàn toàn không dùng thông tin ngoài T0. Augmentation chỉ trên train; TTA chỉ tại suy luận và không tạo mẫu độc lập.

### A3. Tái lập từ clone sạch

Lệnh có trong M4 README, từ thư mục nhóm:
```bash
python -m pip install -r src/requirements.txt
python src/evaluate_refuge.py /path/to/authorized_oof_predictions.csv --out aggregate_metrics.json
```
Pinned replay deps: numpy==2.3.5, pandas==2.2.3, scikit-learn==1.8.0. Seed CV/metric bootstrap 42 (evaluate_refuge.py:42,51). Python 3.12.16 khi chạy validator/review ngày 26/12 không đồng nghĩa phiên bản huấn luyện gốc. Không đủ dữ liệu, checkpoint, script crop, OOF gốc để train lại từ đầu bằng clone sạch; thời gian và GPU training gốc chưa xác minh. Các giá trị dưới đây lấy từ file aggregate đã kiểm chứng, không tuyên bố đã chạy lại model từ clone sạch.

| Chỉ số | KT2-Git B1 | M4 hiện tại | Chạy lại | Giải thích |
|---|---|---|---|---|
| OD/OC Dice test | 0,890537 / 0,462512 (146 ảnh) | Không áp dụng — phân loại | Chưa rerun | Khác dataset và nhiệm vụ |
| OOF ROC-AUC | Không áp dụng | 0,94890625; CI 0,910–0,980 theo báo cáo | Archive JSON; chưa replay fresh clone | Cần CSV gốc đúng thứ tự |
| AP | Không áp dụng | 0,86776548 | Archive JSON | AP không phải tích phân PR hình thang |
| Sens, Spec, F1 | Không áp dụng | 0,8875 / 0,96944444 / 0,82080925 | Tính từ TP71/FN9/FP22/TN698 | Cutoff đủ chính xác; CI phụ thuộc OOF |
| Baseline | U-Net CE | Class-prior AUC0,5 AP0,1 | Archive JSON | Không có ablation từng encoder |

## B. Review

### B1. Review tự động bằng công cụ của lớp (0.5 điểm)

- Fork: https://github.com/HanhPh1208/hmyt-project
- Nhánh M4 chính thức: `submit/glocom-nhom12`, SHA `3adde6f1422d94ccaddd546a7249c271cc538e6a` (giữ nguyên).
- Nhánh review cục bộ: `gd5-kt3-reproducibility`, SHA `70ffb72790eef9e563aad79a98320d05b0eefbe1` (chưa push).
- Thư mục: `submissions/glocom_nhom12`
- Thời điểm: 26/12/2026, validator 14:32:27 ICT; review online 14:32:27–14:34:17 ICT; Python 3.12.16; clone đầy đủ lịch sử.
- PR nộp M4: https://github.com/fossbk-spec/hmyt-project/pull/36. Kết quả sau sửa dưới đây là chạy cục bộ, không phải CI của giảng viên.

```text
python scripts/validate_submission.py submissions/glocom_nhom12
[PASSED] Nộp bài hợp lệ. (exit 0)

python scripts/review_project.py submissions/glocom_nhom12 --milestone m4 --online
(exit 0)
```

| Trạng thái | M4 gốc (12:52) | Bản sửa (14:34) | Thay đổi |
|---|---:|---:|---:|
| PASS | 21 | 24 | +3 |
| WARN | 5 | 4 | −1 |
| FAIL | 3 | 1 | −2 |
| MANUAL | 5 | 5 | 0 |
| NA | 6 | 6 | 0 |

Đã quét: 23 file, 4 .py, 1 notebook, 5 tài liệu báo cáo, 40 mục BibTeX. Không phát hiện mục critical bằng phân tích tĩnh; không phải chứng minh không rò rỉ dữ liệu.

#### Bảng rubric tự động trên bản sửa

| Mốc | Tiêu chí rubric | Điểm | Dự báo (tự động) | ✅ | ⚠️ | ❌ | 👤 |
|---|---|:---:|---|:---:|:---:|:---:|:---:|
| M0 | Cấu trúc & thông tin bài nộp | — | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 4 | 0 | 0 | 0 |
| M1 | Tính cấp thiết & phát biểu bài toán | 4 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M1 | Khảo sát y văn (Related Works) | 4 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 2 | 0 | 0 | 0 |
| M1 | Thẩm định & khám phá dữ liệu (EDA) | 5 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M1 | Kỷ luật Git & báo cáo tuần | 2 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M2 | Quy tắc thép chống rò rỉ (Zero-Leakage) | 8 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 3 | 0 | 0 | 0 |
| M2 | Kỹ thuật tiền xử lý đặc thù y sinh | 5 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M2 | Mô hình Baseline đối chứng | 5 | 🟡 Dấu hiệu mức Đạt (70–89%) | 1 | 1 | 0 | 0 |
| M2 | Quy trình Pull Request & Review | 2 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M3 | Tính sáng tạo & hợp lý của mô hình | 10 | 👤 GV đánh giá | 0 | 0 | 0 | 1 |
| M3 | Nghiên cứu loại bỏ (Ablation Study) | 8 | 🟡 Dấu hiệu mức Đạt (70–89%) | 0 | 1 | 0 | 0 |
| M3 | Kỹ thuật huấn luyện & chống quá khớp | 4 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M3 | Theo dõi huấn luyện (MLOps Tracking) | 3 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |
| M4 | Hệ thống đa độ đo y tế & khoảng tin cậy | 6 | 🔴 Nguy cơ < 70% | 4 | 0 | 1 | 0 |
| M4 | Khả năng giải thích y khoa (XAI) | 6 | 🟡 Dấu hiệu mức Đạt (70–89%) | 0 | 1 | 0 | 1 |
| M4 | Phân tích lỗi sai (Error Analysis) | 3 | 🟢 Dấu hiệu mức Xuất sắc (≥ 90%) | 1 | 0 | 0 | 0 |


**Cảnh báo khi diễn giải:** M4.METRICS chuyển PASS do tool nhận diện các thuật ngữ Dice/IoU/MAE/RMSE trong phần tổng quan và giới hạn. Đây là dương tính giả đối với kết quả thực nghiệm của nhóm, không phải đã chạy phân đoạn. M2.SPLIT_PATIENT/M2.SPLIT_ASSERT không chứng minh độc lập bệnh nhân; T.EXTERNAL không chứng minh đã đánh giá độc lập. Điểm do GV chấm.

### B2. Xử lý từng phát hiện (0.75 điểm)

| Mã check, mức độ gốc | Bằng chứng | Kết luận | Hành động / giải trình | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|
| M1.LIT_MATRIX — ❌ major | `report/literature_matrix.md:5` | Thiếu ma trận đầy đủ | Đã bổ sung 13 bài nghiên cứu gốc có DOI, dataset, kiến trúc, kết quả, XAI/giải thích và hạn chế; ghi rõ khác giao thức. Commit cục bộ `a6a063a707e8a51ce508ad03f7ea5e9373b8a520`. Một số bài kinh điển cũ hơn 5 năm; chưa xác minh quartile toàn bộ. | Dot hỗ trợ; N12 cần xác nhận | ✅ PASS |
| T.UNET_BASELINE — ⚠ minor | `report/bao_cao_final.md`; `report/kt3_reproducibility.md`; [KT2 lịch sử](https://github.com/HanhPh1208/hmyt-project/blob/gd5-proposed-model/submissions/glaucoma_fundus_nhom12/report/Progress_Test_2_N12.md#test-results) | Lỗi thật theo đề tài đăng ký 2.3 | Giải thích U-Net KT2 trên RIM-ONE DL (test OD Dice 0.890537, OC Dice 0.462512) là thực nghiệm riêng; không gán sang REFUGE. Không chạy lại U-Net. | N12 cần xác nhận | ⚠ WARN; còn thiếu baseline phân đoạn REFUGE |
| M3.ABLATION — ⚠ major | `report/kt3_reproducibility.md` & notebook gốc | Chưa thực hiện đủ đối chứng ConvNeXt-Tiny/ResNet-RS50 riêng | Lập bảng cấu hình đã có kết quả và còn thiếu; giữ trống số liệu hai mô hình đơn lẻ, không dùng baseline tỷ lệ lớp thay thế ablation. Commit `70ffb72790eef9e563aad79a98320d05b0eefbe1`. | Dot hỗ trợ; N12 cần xác nhận | ⚠ WARN; cần thí nghiệm thực |
| M3.TRACKING — ⚠ minor | `src/export_tensorboard_history.py:40,48`; `src/test_kt3_tools.py` | Thiếu dashboard | Tạo và chạy dashboard TensorBoard từ số liệu 5 fold đã lưu; 30 giá trị được xác minh với JSON gốc (6 metric × 5 fold), thử chống ghi đè và kiểm CSV: 2/2 test PASS. Có công cụ nạp lịch sử epoch gốc nếu được cung cấp. Không nhận là đã phục hồi learning curve vì 5 CSV epoch chưa có. Commit `70ffb72790eef9e563aad79a98320d05b0eefbe1`. | Dot hỗ trợ; N12 cần xác nhận | ✅ PASS tự động; dashboard final-fold đã kiểm chứng, lịch sử epoch còn thiếu |
| M4.METRICS — ⚠ major | `src/evaluate_refuge.py:17`; `report/kt3_reproducibility.md` | Thiếu MAE/RMSE vCDR dự đoán đối với đề tài 2.3 | Giải trình phân loại binary không sinh mask/vCDR ước lượng; không thể tính các độ đo từ nhãn tham chiếu. | N12 cần xác nhận | ✅ PASS theo tool; **dương tính giả, chưa khắc phục thực nghiệm** |
| T.DISC_CUP_SEPARATE — ❌ major | `report/bao_cao_final.md`; `report/kt3_reproducibility.md` | Lỗi thật theo rubric đề tài 2.3 | Không có mask OD/OC dự đoán trên REFUGE, duy trì khai báo phạm vi. Không bịa Dice/IoU. | N12 cần xác nhận | ❌ FAIL |
| M4.XAI — ❌ major | `src/explain_refuge.py:1`; `report/kt3_reproducibility.md:18` | Chưa có giải thích từng ca | Thêm hàm input-gradient saliency có kiểm replay xác suất OOF, bốn hướng TTA, không mở test, không huấn luyện; chỉ kiểm cú pháp, chưa chạy với trọng số/ảnh M4 gốc. Không dùng checkpoint F0 khác lineage; không có hình XAI thực. Commit `70ffb72790eef9e563aad79a98320d05b0eefbe1`. | Dot hỗ trợ; N12 cần xác nhận | ⚠ WARN; cần ≥3 TP và ≥2 FP/FN thực |
| I.CITATION_INTEGRITY — ⚠ minor | `report/references.bib`; `references/README.md`; `report/literature_matrix.md` | Thiếu DOI ResNet-RS: chưa xác định DOI nhà xuất bản; Phene: dương tính giả. Phát hiện thêm PDF Hemelings 2021 sai PMCID. | Sửa PDF Hemelings từ PMC8519914 (bài khí hậu) sang PMC8514536; thêm link proceedings chính thức ResNet-RS; giữ tiêu đề Phene đúng PubMed, không sửa giả để qua bộ kiểm. Commit `a6a063a707e8a51ce508ad03f7ea5e9373b8a520`. | Dot hỗ trợ; N12 cần xác nhận | ⚠ WARN; hai cảnh báo DOI vẫn hiện nhưng đã giải trình; URL sai đã sửa |

#### Phân biệt kết quả đã đo và chưa đo
Mô hình M4 vẫn có AUC OOF 0.94890625 (800 ảnh development), AP 0.86776548, độ nhạy 0.8875, đặc hiệu 0.96944444, F1 0.82080925, accuracy 0.96125. Không thay đổi các chỉ số, không huấn luyện lại, không sử dụng kết quả F0 mới để lấp chỗ trống.

### B3. Review nội bộ qua Pull Request trên fork (0.5 điểm)

Tính tới lúc kiểm tra, fork có 0 PR nội bộ. PR #36 ở repo lớp không thay thế PR nội bộ. Hai thay đổi thực tế đã được commit cục bộ và chuẩn bị theo hai nhánh ghép nối; GitHub chặn ghi nên chưa có link PR thật. Chưa có góp ý hay commit sửa theo góp ý của thành viên khác.

| PR dự kiến (chưa mở) | Thay đổi thật | Commit cục bộ | Reviewer | Comment/commit sửa theo review |
|---|---|---|---|---|
| gd5-kt3-literature → gd5-kt3-base | Ma trận nghiên cứu và sửa link trích dẫn | `a6a063a707e8a51ce508ad03f7ea5e9373b8a520` | Chưa review | Chưa có |
| gd5-kt3-reproducibility → gd5-kt3-literature | Export dashboard, mã XAI có điều kiện, giải trình scope và ablation | `70ffb72790eef9e563aad79a98320d05b0eefbe1` | Chưa review | Chưa có |

Sau khi push, mở PR nội bộ trên fork và thực hiện review chéo thật bằng hai tài khoản. Tác giả PR và reviewer không được trùng nhau. Chỉ sau khi nhận comment thực tế và có commit sửa do review mới điền cột link PR, reviewer, comment, SHA sửa và bài học. Không tạo review giả, không backdate, không giả mạo thành viên. Không merge vào nhánh M4 đã nộp và không gửi PR mới cho giảng viên ngoài yêu cầu.

### B4. Biomedical Reproducibility Checklist

Đúng 10 mục [mẫu PR lớp](https://github.com/HanhPh1208/hmyt-project/blob/3adde6f1422d94ccaddd546a7249c271cc538e6a/.github/PULL_REQUEST_TEMPLATE.md).

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Nguồn/phiên bản/quyền dùng/không định danh | Chưa đủ | data/README.md có nguồn và điều khoản; phiên bản/hash/crop lineage chưa có | Lập manifest/version, xác nhận quyền và metadata |
| Tách patient + assert | Chưa | evaluate_refuge.py:29–36 chỉ tên ảnh | Xin metadata group; nếu không có, giữ giới hạn |
| Fit-on-train-only | Đạt trong phạm vi code | notebook cell7; evaluate_refuge.py:43–47; imputer/SMOTE không áp dụng | Không áp dụng |
| Random seed | Đạt | notebook cell2:57–60, evaluate_refuge.py:42,51 | Không áp dụng |
| Pin deps và README lệnh | Chưa đủ | requirements.txt ghim 3 thư viện cho replay; thiếu môi trường train | Lưu training env, dữ liệu được phép và lệnh chạy |
| Sens/Spec/F1/ROC-AUC/PR + 95% CI | Chưa đủ | archive JSON có CI fixed-cutoff, AUC CI báo cáo; AP nhưng không CI AP | Báo đúng định nghĩa AP, CI nếu có CSV hợp lệ |
| XAI + error analysis | Chưa | confusion matrix có; input gradient local chưa chạy | Chạy trên checkpoint/crop M4 đúng lineage, không dùng test để tối ưu |
| Số liệu truy vết | Chưa đủ | src/verified_metrics_summary.json, audit 9/11 số khớp | Khôi phục OOF/CSV vCDR và lịch sử |
| BibTeX DOI | Chưa đủ | 39/40 DOI, báo cảnh báo và URL sai trong B2 | Kiểm lại primary PDFs, không bịa DOI |
| AI Disclosure | Đạt về tài liệu | docs/ai_disclosure_log.md; Phần F | Cập nhật trợ giúp KT3 |

### B5. Review lại y văn

- KT2-Git A2 có 11 nghiên cứu, thiếu trường protocol split và XAI chi tiết theo yêu cầu KT1; KT1 Answer Sheet không ghi danh sách từng bài nên chưa khẳng định các bài thêm/bỏ. KT2 Word do thành viên xác nhận chứa ma trận 11 bài; KT1 Answer Sheet không chứa danh sách cụ thể. Bản PDF khác về MBG-Net không dùng làm kết quả nhóm.
- Kiểm tra chọn ngẫu nhiên đã chạy: `sorted(random.Random(42).sample(range(1,12),3))` cho [1,2,11]. Đã kiểm tra 3 nguồn nguyên bản/phiên bản tác giả; ghi rõ mức kiểm chứng (PDF hay văn bản nhà xuất bản). Không giả định đã có đủ cả 3 PDF lưu trữ:
  
| Bài | Số liệu trong PDF KT2 (A2) | Vị trí PDF gốc | Khớp? |
|---|---|---|---|
| Orlando 2020, DOI 10.1016/j.media.2019.101570 | OD Dice 0,9602 | [PDF tác giả, Table 6, tr.22](https://arxiv.org/pdf/1910.03667#page=22) | Khớp CUHKMED OD 0,9602; OC 0,8826. Masker OC 0,8837, MAE 0,0414 khác đội |
| Yu 2019, DOI 10.1016/j.compmedimag.2019.02.005 | RIGA OD Dice97,31%, OC87,61% | [Abstract nhà xuất bản, tr.61 của bài 61–71](https://www.sciencedirect.com/science/article/abs/pii/S0895611118305573), [PubMed](https://pubmed.ncbi.nlm.nih.gov/31022592/) | Khớp số trên reserved RIGA; chưa kiểm PDF gốc hoặc xác nhận riêng Magrabi |
| Ma & Chen 2024, DOI 10.1049/ipr2.13115 | Tổng hợp OD>0,96, OC>0,88 | [Table 5, bản toàn văn nhà xuất bản](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/ipr2.13115) | Không phải một kết quả tổng hợp duy nhất: Zhang 2021 trên REFUGE 0,985/0,910 nhưng nhiều dòng OC dưới 0,88. Đính chính: có các phương pháp đạt ngưỡng, không phải tất cả. Chưa đối chiếu file PDF lưu. |

- Kiểm DOI qua review --online ngày 26/12: 39/40, thiếu DOI bản hội nghị ResNet-RS; Phene cảnh báo tiêu đề rút gọn; Hemelings có URL PMC sai đã sửa **bản local**. Chi tiết B2; giữ log đầy đủ ngoài bài.
- So sánh công bằng: M4 800 ảnh development OOF AUC0,9489/AP0,8678 không phải test 400 REFUGE; kết quả KT2 và công trình đo Dice/MAE vCDR không so trực tiếp với AUC. Khác camera, split, cohort, preprocessing, cutoffs, mục tiêu và hiệu chỉnh; không nhận vượt bài challenge nếu chưa chấm cùng protocol.

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

KT2 Word B4 xác nhận 11 tác vụ và trạng thái; bản GitHub B4 rút gọn thành 3 mốc. Giữ cả hai nguồn, không tự đặt ngày hoàn thành hoặc số ngày lệch khi thiếu log. Người phụ trách ở bản KT2 Word là Group N12 cho cả 11 việc; phân vai trong final chỉ là nguồn giai đoạn sau.

| Việc | Phụ trách | Mốc/dự kiến | Thực tế | Bằng chứng | Lệch |
|---|---|---|---|---|---|
| Literature review & gaps | N12 | M3 tuần10 | Completed tại KT2 | KT2 Word B4, A2/A3 | Không rõ ngày thực tế |
| RIM-ONE preparation/preprocessing | N12 | M3 tuần10 | Completed | KT2 Word B1/B4 | Không rõ ngày |
| Baseline U-Net | N12 | M3 tuần10 | Completed, mean Dice0,5661 | KT2 Word B1/B4 | Không rõ ngày |
| Weighted CE | N12 | M3 tuần10 | Completed, mean Dice0,6271 | KT2 Word B1/B4 | Không rõ ngày |
| Weighted CE + Dice | N12 | M4 tuần12 | Completed, mean Dice0,6727 val | KT2 Word B1/B4 | Không rõ ngày |
| Controlled ablation | N12 | M4 tuần12 | Pending, chưa matched single-encoder | KT2 Word B4; B2 review | Chưa hoàn thành |
| Patient split & leakage audit | N12 | M4 tuần12 | Pending; chưa xác minh | KT2 Word B4; M4 data/README.md | Chưa hoàn thành |
| CDR từ predicted masks | N12 | M4 tuần12 | Pending; chuyển hướng vCDR tham chiếu | KT2 Word B4; final report | Không giải quyết nhiệm vụ gốc |
| CDR MAE/RMSE | N12 | M4 tuần12 | Pending; chưa có kết quả | KT2 Word B4; T.DISC_CUP_SEPARATE | Chưa hoàn thành |
| Error analysis & segmentation visualization | N12 | Final tuần15 | In progress tại KT2; M4 confusion matrix, chưa XAI | KT2 Word B4; JSON | Một phần, chưa xác minh ngày |
| Final evaluation & report | N12 | Final tuần15 | In Progress tại KT2; M4 PR 12/12, metadata 13/12 | KT2 Word B4; PR #36 | Không tự tính lệch ngày |
| REFUGE Hybrid 5-fold | N12 | Phát sinh | M4 800 OOF | JSON | Không áp dụng |
| EDA vCDR, class prior, replay | N12 | Phát sinh | Có tổng hợp; thiếu CSV vCDR | final report; evaluate_refuge.py | Không áp dụng |
| Review KT3 | N12 | Phát sinh | 26/12 local; 27/12 rà hồ sơ | B1/B2 | Chưa push do 403 |

### C2. Kỷ luật Git

Git clone đủ lịch sử và `git ls-remote --heads` 27/12:
| Nhánh | Có? | SHA cuối |
|---|---|---|
| gd1–gd4 | Không | Không áp dụng |
| gd5-proposed-model | Có | 583c1d4d20342f6e4cb8acde05d2f00a762392b9 |
| gd6-evaluation-xai | Không | Không áp dụng |
| gd7-ieee-paper | Có (tạo ngày 27/12/2026) | 3adde6f1422d94ccaddd546a7249c271cc538e6a (SHA khởi tạo) |
| main | Có | 1e2caaeaf115a6efff055ca27a9d11c7dbd98f58 |
| submit/glocom-nhom12 | Có | 3adde6f1422d94ccaddd546a7249c271cc538e6a |

Commit đúng quy ước trên đường dẫn nộp M4: 0/2 = 0% (2 commit: `Prepare final REFUGE submission for group N12`, `Record M4 milestone and original submission date`). 
```bash
git log origin/submit/glocom-nhom12 --format='%s' -- submissions/glocom_nhom12
git shortlog -sn origin/submit/glocom-nhom12 -- submissions/glocom_nhom12
```
Shortlog thực: alias ET4248 Group N12=1, HAnh=1. Không tự quy về hai MSSV. Theo dõi tuần: chưa xác minh được số issue báo cáo tuần/tổng tuần; không nhập số 0 nếu chưa kiểm toàn bộ. Fork chưa có 2 PR được review thật (B3).

### C3. Vai trò và đóng góp

| Vai trò CRediT | MSSV / alias | Sản phẩm | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Conceptualization/Methodology | 202414822, phối hợp 202414869 | Hybrid & split | Final Table XVI; notebook | KT1 Answer Sheet không có bảng phân vai |
| Data curation/Formal analysis | 202414869, phối hợp 202414822 | EDA, OOF, vCDR mô tả | Table XVI; aggregate JSON | KT1 Answer Sheet không có bảng phân vai |
| Software/Validation | 202414822, phối hợp 202414869 | Notebook, replay | src/; PR #36 | KT1 Answer Sheet không có bảng phân vai |
| Writing/Visualization/Administration | Cả hai | IEEE report, poster, y văn | Table XVI; report/, slides/ | KT1 Answer Sheet không có bảng phân vai |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro KT2-Git B5 (KT2 Word và Git) | Thực tế | Xử lý | Bằng chứng |
|---|---|---|---|
| OC Dice thấp | 0,462512 test | Đổi classifier, không giải quyết đo CDR | KT2-Git B1 |
| Patient independence | Chưa xác minh REFUGE | Giới hạn split ảnh | evaluate_refuge.py:29–36,64 |
| Tính CDR dự đoán | Chưa | Chỉ vCDR tham chiếu | bao_cao_final.md:3,26 |
| MAE/RMSE CDR | Chưa | Không tuyên bố metric | bao_cao_final.md:26 |
| Loss/LR/epoch khác nhau | Không ablation kiểm soát | Class-prior, giữ giới hạn | KT2-Git B2; B2 |
| External validation | Chưa | Report nội bộ, không mở test để chọn | data/README.md |
| 4 mask nghi cup ngoài disc | KT2 Word B5 ghi flagged, chưa có quyết định xử lý | Kiểm QC; không kết luận 4 ca bị loại | KT2 Word B5; KT2-Git C1 |
| Uncertainty Dice | KT2 chưa tính CI Dice | M4 có CI AUC và fixed-cutoff; không thay thế CI Dice | KT2 Word B5; M4 JSON |

| Ngày/khung | Quyết định | Phương án | Lý do | Bằng chứng |
|---|---|---|---|---|
| Sau KT2, trước M4 12/12 | REFUGE classifier | Tiếp tục U-Net vs đổi hướng | OC Dice thấp, classifier có mục tiêu khác | KT2-Git B1; report final |
| Trước M4 | Stratified 5-fold | Split đơn vs OOF | 800 dev, Label×Source | evaluate_refuge.py:35–46 |
| Trước M4 | vCDR riêng, Youden OOF | Đưa mask/vCDR vào classifier vs chỉ ảnh | T0 không có mask, kiểm soát leakage; cutoff chỉ mô tả | bao_cao_final.md; evaluate_refuge.py:39–41 |

Rủi ro còn lại: thiếu patient ID/crop provenance/test nhãn/external/calibration/ablation/XAI; KT1–KT2 gốc và B3 chưa hoàn tất. Không tự xác nhận ngày quyết định ngoài bằng chứng commit.

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời 7 giai đoạn

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. DMP | Thiết kế chia tập, báo cáo FAIR/TRIPOD/PROBAST | KT2-Git C1–C4; M4 report/TRIPOD_AI_FAIR_PROBAST_AI.docx | DMP độc lập trước thu thập chưa có |
| 2. Thu thập | RIM-ONE KT1 báo 485, log EDA subset339, KT2-Git485; REFUGE1200 | EDA; KT2 B1; data/README.md | Patient/eye, demographics và version |
| 3. Xử lý/làm sạch | Resize RGB, CLAHE; mask tham chiếu vCDR riêng | notebook cell5,7; report final | Crop provenance; QC count thiếu |
| 4. Chuẩn hóa | ImageNet norm, train-only augmentation/sampler | notebook cell7 | Không chuẩn DICOM, ghi nhận metadata thiếu |
| 5. Phân tích | OOF 800, aggregate + CI | evaluate_refuge.py; JSON | Không clone-e2e, không test nhãn |
| 6. FAIR/chia sẻ | Code + số tổng hợp, nguồn REFUGE | data/README.md, PR #36 | Chưa có data version/hash; quyền phân phối lại chưa xác lập |
| 7. Lưu trữ và hủy | Repo evidence; dữ liệu chỉ nơi có quyền | README; D2 | Chính sách lưu/hủy cần phê duyệt |
| Quản trị | Hai thành viên, phân vai | Table XVI | 2 PR nội bộ chưa có |
| Bảo mật | Không đưa raw images, mask, CSV vào final M4 | file tree M4; data/README.md | Chưa có audit EXIF/PHI toàn bộ dữ liệu |
| Pháp lý/đạo đức | REFUGE terms và citation | data/README.md | Không tự coi giấy phép mở |
| Data Steward | 202414869 phụ trách EDA theo bảng final, 202414822 pipeline | Table XVI | Vai trò chính thức và định kỳ cần xác nhận |

### D2. DMP rút gọn

1. **Loại dữ liệu:** REFUGE 1.200 ảnh RGB (800 có nhãn development, 400 test thiếu nhãn chấm); mask tham chiếu dùng riêng cho phân tích vCDR. Dẫn xuất: cropped RGB, tensor 384×384, vector 2816 chiều trong RAM, EMA checkpoints 5 fold, OOF CSV 800 hàng, file aggregate JSON. Dung lượng và SHA-256 của dữ liệu/trọng số M4 chưa xác minh; không dùng kích cỡ checkpoint của một phiên bản khác.
2. **Công cụ:** PyTorch/timm/OpenCV/torchvision (phiên bản train gốc chưa ghi đủ); replay có numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0; Python 3.12.16 dùng review ngày 26/12, seed42. Code M4 tại src/.
3. **Chuẩn:** Không áp dụng DICOM/HL7/FHIR/ICD vì benchmark ảnh màu + CSV/mask thay bệnh án. Thiếu dữ liệu mã bệnh nhân, laterality, PixelSpacing; không quy đổi pixel → mm và không bảo đảm liên thông PACS.
4. **Bảo tồn:** GitHub lưu code/report/aggregate ở SHA M4; dữ liệu thô/ảnh crop/checkpoint phải lưu riêng theo quyền nhóm và quy định REFUGE. Chưa xác minh bản lưu đầy đủ/hash/dung lượng/log thời hạn. Không công khai ảnh/mask/OOF từng ảnh/weight. Sau học phần xử lý bản sao theo điều khoản nhà cung cấp và phê duyệt của nhóm, không tự ý xóa.
5. **Truy cập/tái sử dụng:** [REFUGE Rules](https://refuge.grand-challenge.org/Rules/) và [Orlando et al.](https://doi.org/10.1016/j.media.2019.101570). Không suy giấy phép redistribution từ DOI. Không có mã bệnh nhân trong bản lưu dùng nghiên cứu; vẫn có nguy cơ tái định danh qua ảnh võng mạc, EXIF và chữ in. Chỉ chia sẻ số tổng hợp; bổ sung kiểm EXIF/overlay trước chia sẻ.
6. **Giám sát:** Đề xuất 202414869 làm Data Steward, 202414822 kiểm manifests và score lineage; cần nhóm xác nhận chính thức. Kiểm tra license, hash và split mỗi lần đổi dataset; bằng chứng hiện có: validator PASS 26/12, README và review B1. Chưa có lịch giám sát định kỳ thực tế.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu |
|---|---|
| Protocol | KT2-Git C2; report/bao_cao_final.md (M4 phương pháp) |
| DMP | KT2-Git C1/C4, M4 data/README.md và D2 (bản rút gọn) |
| CRF / bảng biến | Không có CRF thực; manifest và OOF CSV schema từ evaluate_refuge.py:29–36 |

| Biến | Định nghĩa | Kiểu | Đơn vị | Miền | Có tại T0? | Nguồn | % thiếu |
|---|---|---|---|---|---|---|---|
| ImgName | ID tên ảnh | str | — | Duy nhất theo OOF | Có | manifest / CSV | 0% trong 800 |
| split | Nguồn phân hoạch | str | — | train/val/test | Có | manifest, notebook cell4 | 0% OOF |
| Label | Nhãn glaucoma tham chiếu | int | — | 0 normal, 1 glaucoma | Không | CSV | 0% dev; 100% nhãn chấm test theo bản lưu |
| image_path | Đường dẫn ảnh | str | — | Crop RGB | Có | notebook cell4:7–8 | Chưa audit đầy đủ |
| cropped_RGB | Đầu vào model | RGB/tensor | pixel | 384×384×3, chuẩn hóa ImageNet | Có | Images_Cropped, crop lineage chưa xác minh | Chưa audit raw |
| fold_id | ID fold | int | — | 0–4 nội bộ; 1–5 báo cáo | Không dùng tại inference | evaluate_refuge.py:38–46 | 800 gán fold theo code |
| OD/OC mask | Mask tham chiếu | integer mask | pixel | OD={1,2}, OC={2} theo encoding báo cáo | Không | mask REFUGE | Chưa xác minh tỷ lệ thiếu |
| vCDR | Dọc cup/disc từ mask | float | tỷ số | [0,1] | Không | phân tích riêng | Chưa có CSV |
| oof_prob | xác suất classifier held-out | float | [0,1] | cutoff0,0427973084151744 | Không | archive OOF | 0% theo code/aggregate đã kiểm |
| patient_id / eye_id | Định danh đối tượng | str | — | Không lưu trong dữ liệu nhóm | Chưa biết | không có metadata | Không có trường |

### D4. Truy vết nguồn gốc

![Luồng số lượng ở KT1, KT2-Git và M4](D4_Provenance_N12_HMYT_v2.png)

- KT1 Answer Sheet trang 3 nêu tổng 485 ảnh RIM-ONE DL, 313 normal/172 glaucoma. EDA_summary log subset training_set 339 ảnh, 219 normal/120 glaucoma; OD và OC 339/339, unreadable0. KT2 Word B1 và KT2-Git 485=271 train+68 val+146 test. Không hiểu nhầm 339 là tổng KT1. REFUGE 1200=800 dev+400 test; 5-fold 640/160, 800 OOF ID ảnh. Không đồng nhất n ảnh và n bệnh nhân. Hình phản ánh các số liệu khớp cả hai bản KT2 từ Word và Git; SHA nộp vẫn chưa xác minh.
- Phiên bản/hash raw/crop/checkpoint M4 chưa xác minh; không dùng SHA Git code thành checksum dữ liệu. Dataset README/KT2-Git C1.

| Quyết định làm sạch | Số mẫu ảnh hưởng | file:dòng | Lý do |
|---|---:|---|---|
| Kiểm tra ảnh/mask RIM-ONE | 339/339, 0 unreadable | EDA_summary(2).txt | Có dữ liệu đủ để tính vCDR ở EDA |
| QC bất thường mask RIM-ONE | 4 bị gắn cờ, chưa xác minh số ca loại thực | KT2 Word B5; KT2-Git C1 | Cần kiểm lại, không tự coi 4 mask loại |
| OD union, OC | Chưa xác minh số mask hợp lệ từng ảnh | M4 report Section II.C | vCDR tham chiếu |
| Resize/CLAHE | 800 ảnh development qua pipeline; test không có nhãn chấm | notebook cells5,7,16 | Chuẩn hóa đầu vào; ảnh cắt upstream chưa rõ |
| Kiểm tra OOF và strata | 800 ảnh; 360+360+40+40 | evaluate_refuge.py:29–36 | Không NaN, đúng tỷ lệ nhãn và nguồn |
| Không chấm test thiếu nhãn | 400 ảnh test | data/README.md | Không suy diễn nhãn |

### D5. Lỗi thượng nguồn

Lỗi thật: nguồn và phiên bản quy trình crop Images_Cropped không truy vết được; không có patient_id/eye_id. Phát hiện khi rà báo cáo final trước nộp và xác nhận lại 26–27/12 (report/bao_cao_final.md:7,26, data/README.md). Gốc ở thu thập metadata và chuẩn bị crop. Hệ quả: chưa tái lập từ ảnh thô, chưa loại trừ tương quan bệnh nhân, CI có nguy cơ lạc quan. Chi phí xử lý giờ công/commit chưa định lượng; không ghi số giả. DMP mục 1,4,6 lẽ ra bắt buộc manifest, version/hash, audit group. Code hiện chỉ chặn ImgName trùng và score lỗi, `assert np.bincount(s).tolist()==[360,360,40,40]` (evaluate_refuge.py:29–36).

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi | Gap | Phương pháp | Kết quả | Hạn chế |
|---|---|---|---|---|
| Có thể hỗ trợ sàng lọc glaucoma từ fundus và CDR? | Cup khó, chênh camera, leakage | KT2-Git U-Net; M4 Hybrid chỉ ảnh + vCDR tham chiếu riêng | KT2-Git OC Dice0,462512; M4 OOF AUC0,9489 (CI0,910–0,980), AP0,8678; Sens88,75% (CI82,50–95,00), Spec96,94% (CI95,56–98,19), F1 82,08% (CI76,44–87,57) | Không patient-group, thiếu crop lineage, cutoff same OOF, không test nhãn, không mask dự đoán |

M4 trả lời một phần câu hỏi phân loại nội bộ, chưa đáp ứng yêu cầu đo vCDR tự động/đề tài 2.3. Không phải hệ thống chẩn đoán.

### E2. PROBAST+AI lần 2

Mức cũ theo KT2 Word C3 do thành viên gửi: Unclear / Low / Unclear / High. Bản KT2-Git rút gọn đánh giá Some concerns / Low concern / Some concerns / Some concerns; chưa xác minh SHA nộp chính thức. Ghi sai khác tại Phần 0, không sửa lịch sử.
| Miền | Cũ | Hiện nay | Lý do | Bằng chứng |
|---|---|---|---|---|
| Participants/data | Unclear | Unclear | Không patient ID, thiếu demographics | data/README.md |
| Predictors | Low | Unclear | Crop-generation provenance thiếu | bao_cao_final.md:7–8 |
| Outcome | Unclear | Unclear | Nhãn dev, không có nhãn test, vCDR tham chiếu riêng | data/README.md |
| Analysis | High | High concern | Threshold chọn trên OOF, thiếu external/group/ablation | evaluate_refuge.py:39–46,64 |

### E3. Ba điểm yếu lớn nhất

| Điểm yếu | Bằng chứng | Ảnh hưởng | Hướng xử lý |
|---|---|---|---|
| Không có OD/OC prediction và vCDR tự động | T.DISC_CUP_SEPARATE FAIL; M4 report | Lệch scope đề tài 2.3 | Giải trình minh bạch; xin xác nhận đổi bài toán hoặc thực nghiệm segmentation |
| Patient/crop lineage | data README; evaluate_refuge.py:29–36,64 | Chưa loại trừ leakage và bias | Truy xuất nguồn và manifests, không tự thêm mã |
| Thiếu ablation/XAI/calibration/external | review warnings, report limits | Chưa chứng minh đóng góp từng backbone hay áp dụng ngoài | Thực nghiệm có kiểm soát, checkpoint hợp lệ, không mở test khi chọn |

## F. Khai báo dùng AI

| Công cụ | Phần sử dụng | Kiểm chứng |
|---|---|---|
| ChatGPT/Dot | Tổ chức báo cáo và hình, hỗ trợ code/review, so sánh đề KT3, chuyển Markdown, phân biệt evidence local/remote | Đối chiếu GitHub, EDA, archived JSON và kết quả review thực; các đoạn thiếu nguồn ghi rõ chưa xác minh. Nhóm phải đọc và tự xác nhận trước nộp. |
| validate_submission.py / review_project.py | Rà soát tự động và DOI | B1–B2, không thay cho kiểm tra khoa học |
| Colab/Python/PyTorch/GitHub | Thực nghiệm và quản lý mã nguồn (không phải AI soạn thảo) | Notebook/report, aggregate và commit nguồn; chưa xác minh tái lập từ clone sạch |

Không áp dụng điểm thưởng maDMP/review chéo khác nhóm vì chưa hoàn thành. N12 chịu trách nhiệm về nội dung và sẽ chỉ xác nhận nộp sau khi kiểm tra đúng bản gốc KT1/KT2, bổ sung hồ sơ và SHA thật.

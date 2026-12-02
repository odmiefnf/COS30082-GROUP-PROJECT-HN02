# Giải thích toàn bộ mã nguồn dự án COS30082 (Group HN02)

Tài liệu này giải thích vai trò, thành phần chính và cách liên kết của **tất cả các file mã nguồn** trong dự án *Facial Recognition with Emotion & Liveness*, giúp bạn nắm vững toàn bộ kiến trúc để ôn tập cho buổi phỏng vấn tuần 12.

---

## Tổng quan kiến trúc & Luồng dữ liệu

```mermaid
flowchart LR
    CAM["Webcam\n(video_stream.py)"] --> LOC["Định vị mặt YuNet/Haar\n(camera.py)"]
    CAM --> HAND["Định vị 21 khớp tay\nMediaPipe (hand_gesture/infer.py)"]
    HAND --> MLP["GestureMLP (74->5)\n(hand_gesture/model.py)"]
    MLP --> UI["Web App / Desktop UI\n(web.py / web_ui.py / gui.py)"]
    LOC --> QUAL["Lọc chất lượng\n(size, mờ, sáng)"]
    QUAL --> PAD["Liveness PAD\n(anti_spoofing/infer.py)"]
    QUAL --> EMO["Cảm xúc FER2013\n(emotion_recognition/infer.py)"]
    PAD -- "Passed" --> ID["Nhận diện ArcFace\n(attendance_app/recognition.py)"]
    ID --> SVC["Nghiệp vụ điểm danh & khóa tên\n(attendance_app/service.py)"]
    SVC --> DB["SQLite Profiles & Attendance\n(attendance_app/store.py)"]
    SVC --> UI
    EMO --> UI
```

Dự án được tổ chức thành **6 thư mục mã nguồn chính** + 1 file pipeline gốc:
1. **`face_verification/`** — Huấn luyện, kiểm tra dữ liệu và đánh giá mô hình nhận diện khuôn mặt (Phần 2 & 5).
2. **`anti_spoofing/`** — Huấn luyện, hiệu chỉnh ngưỡng và đánh giá chống giả mạo Liveness (Phần 3).
3. **`emotion_recognition/`** — Huấn luyện và suy luận nhận diện 7 biểu cảm FER2013 (Phần 4).
4. **`hand_gesture/`** — Tính năng sáng tạo cá nhân: nhận diện 5 cử chỉ tay không chạm (Phần 7).
5. **`attendance_app/`** — Ứng dụng điểm danh thực tế (Web App localhost + Desktop Tkinter, camera, SQLite, review thủ công, lịch sử/CSV).
6. **`tools/`** & **`tests/`** — Bộ công cụ tải dữ liệu/đo hiệu năng/xuất báo cáo/đóng gói nộp bài và bộ kiểm thử tự động.

---

## 1. Module nhận diện khuôn mặt — `face_verification/` (Phần 2 & 5)

Module này giải quyết bài toán **Face Verification (open-set)**: biến ảnh khuôn mặt RGB `64×64` thành vector đặc trưng **128 chiều chuẩn hóa đơn vị** (`||v|| = 1`), rồi so sánh bằng Cosine Similarity / Euclidean Distance.

| File | Vai trò & Chức năng chính |
|---|---|
| `face_verification/model.py` | Định nghĩa 2 kiến trúc encoder: `FaceEncoder` (CNN nhỏ gọn train từ đầu) và `ResNet18FaceEncoder` (ImageNet ResNet-18, bỏ `maxpool`, **đóng băng `conv1, bn1`**, fine-tune `layer1–layer4` + lớp chiếu `512→128`). Định nghĩa thêm `ArcFaceHead` (lề góc cộng `scale=32, margin=0.3`) và `FaceClassifier`. |
| `face_verification/data.py` | Đọc thư mục ảnh `classification_data/` (`FaceImageDataset`), tiền xử lý ảnh mặt RGB `64×64` chuẩn hóa về `[-1, 1]`, và sinh bộ ba `(anchor, positive, negative)` cho huấn luyện Triplet Loss (`TripletFaceDataset`). |
| `face_verification/train.py` | Huấn luyện encoder theo **Classification** (Cross-Entropy hoặc ArcFace) hoặc **Metric Learning (Triplet Loss)**, hỗ trợ random horizontal flip, mixed precision, lưu `best_model.pt` và `train_history.csv`. |
| `face_verification/metrics.py` | Tính đường cong **ROC** (`compute_roc`), **AUC** (`compute_auc`) thuần bằng NumPy và chọn ngưỡng tối ưu trên validation (`select_validation_threshold`). |
| `face_verification/evaluate.py` | Đọc file `verification_pairs_val.txt` (8.805 cặp gốc), nạp encoder đã train, tính điểm **Cosine** và **Euclidean** cho từng cặp, xuất `comparison.json`, `comparison.csv`, `pair_scores.csv` và biểu đồ `roc_curve.svg`. |
| `face_verification/verify.py` | API suy luận `FaceVerifier` để so sánh 2 ảnh khuôn mặt đơn lẻ bằng checkpoint và ngưỡng đã chọn. |
| `face_verification/check_data.py` | Kiểm tra cấu trúc dataset (`train_data`, `val_data`, `test_data`, `verification_data`, `verification_pairs_val.txt`) trước khi train. |
| `face_verification/import_data.py` | Nhập dataset từ file ZIP/thư mục gốc một cách an toàn mà không ghi đè hay làm thay đổi byte gốc. |
| `face_verification/audit_archive.py` & `audit_data.py` | Kiểm tra toàn vẹn file ZIP/thư mục bằng SHA-256 và hash pixel giải mã — chính 2 file này đã phát hiện **667 ảnh verification validation trùng pixel với tập train** để báo cáo trung thực. |
| `face_verification/image_cache.py` | Tạo bộ đệm ảnh `uint8` từ file ZIP để tăng tốc I/O khi huấn luyện 380.638 ảnh. |

---

## 2. Module chống giả mạo (Liveness / PAD) — `anti_spoofing/` (Phần 3)

Module này phân loại ảnh khuôn mặt thành **2 lớp chuẩn: `0 = spoof` (giả mạo) và `1 = live` (người thật)**, dùng để chặn ảnh in / màn hình điện thoại trước khi cho phép nhận diện danh tính.

| File | Vai trò & Chức năng chính |
|---|---|
| `anti_spoofing/model.py` | Định nghĩa `LivenessCNN` (train từ đầu, baseline) và `MobileNetV3Liveness` (ImageNet MobileNetV3-Large, **đóng băng 4 block đầu `features[:4]`**, fine-tune phần còn lại + lớp đầu ra 2 lớp `[spoof, live]`). |
| `anti_spoofing/data.py` | Đọc manifest CSV, cắt vùng mặt (`crop_liveness_image` hỗ trợ crop khít và crop rộng có bối cảnh `context_crop`/`crop_scale`), tiền xử lý ảnh RGB chuẩn hóa. |
| `anti_spoofing/augmentation.py` | Tăng cường dữ liệu **chỉ áp dụng lúc train** (`augment_camera_batch`: biến đổi độ sáng/tương phản, patch che nhẹ mô phỏng gọng kính). |
| `anti_spoofing/metrics.py` | Tính các chỉ số chuẩn ISO/IEC 30107 cho chống giả mạo: **APCER** (tỉ lệ ảnh giả bị lọt), **BPCER** (tỉ lệ người thật bị từ chối nhầm), **ACER** (trung bình APCER & BPCER), Accuracy, AUC và chọn ngưỡng **chỉ trên tập validation** (`calibrate_threshold`). |
| `anti_spoofing/train.py` | Huấn luyện mô hình Liveness, chọn epoch tốt nhất theo ACER validation, hiệu chỉnh ngưỡng trên toàn bộ tập validation và lưu `best_model.pt`, `calibration.json`, `history.csv`. |
| `anti_spoofing/evaluate.py` | Đánh giá mô hình đã hiệu chỉnh trên tập test (không thay đổi ngưỡng), xuất `metrics.json`, `predictions.csv` và `roc_curve.svg`. |
| `anti_spoofing/infer.py` | Lớp `LivenessDetector`: nạp checkpoint + ngưỡng hiệu chỉnh, trả về `{"is_live", "live_score", "spoof_score", "threshold", "status"}` cho 1 crop RGB. |
| `anti_spoofing/prepare_lcc_fasd.py` | Bộ chuyển đổi dữ liệu **LCC-FASD**: tạo manifest CSV và tự động loại bỏ ảnh trùng ID/trùng pixel giữa train, development và evaluation. |
| `anti_spoofing/prepare.py` & `check_data.py` | Bộ chuẩn bị cũ cho CelebA-Spoof (giữ lại tham khảo) và công cụ kiểm tra tính hợp lệ của manifest trước khi train. |
---

## 3. Module nhận diện biểu cảm — `emotion_recognition/` (Phần 4)

Phân loại khuôn mặt thành **7 biểu cảm cố định của FER2013**: `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`. Biểu cảm **chỉ dùng để hiển thị**, tuyệt đối không ảnh hưởng việc chấm công.

| File | Vai trò & Chức năng chính |
|---|---|
| `emotion_recognition/model.py` | Định nghĩa `EmotionCNN` (CNN xám `1×48×48` train từ đầu — 58.36%) và `EmotionMobileNetV3` (phóng ảnh xám lên `112×112` × 3 kênh bên trong mạng, **đóng băng 4 block đầu**, fine-tune từ ImageNet — đạt **64.20% accuracy, macro-F1 0.6284**). |
| `emotion_recognition/prepare.py` | Đọc bộ FER2013 gốc (35.887 ảnh), khôi phục đúng phân chia `Training / PublicTest / PrivateTest`, lọc ảnh trùng pixel và nhãn mâu thuẫn. |
| `emotion_recognition/data.py` | Tiền xử lý ảnh xám `1×48×48` về `[-1, 1]`, kiểm tra tính tách biệt các tập split (`EmotionDataset`). |
| `emotion_recognition/metrics.py` | Tính Accuracy, **Macro-F1**, Balanced Accuracy, Precision/Recall/F1 từng lớp và Confusion Matrix 7×7. |
| `emotion_recognition/train.py` | Huấn luyện với Cross-Entropy có trọng số lớp (`class weights` để chống mất cân bằng nhãn như `disgust`/`fear`), chọn checkpoint theo **validation macro-F1**. |
| `emotion_recognition/evaluate.py` | Chấm điểm 1 lần duy nhất trên `PrivateTest` (3.271 ảnh) và xuất `metrics.json`, `confusion_matrix.csv`. |
| `emotion_recognition/infer.py` | Lớp `EmotionRecognizer` phân loại 1 ảnh crop khuôn mặt trong RAM. |
| `emotion_recognition/webcam.py` | Demo webcam độc lập cho riêng phần 4 (đã thêm `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0`). |

---

## 4. Pipeline tích hợp dòng lệnh — `attendance_pipeline.py`

| File | Vai trò & Chức năng chính |
|---|---|
| `attendance_pipeline.py` | Tích hợp 3 mô hình ở mức API/CLI (`AttendanceVerificationPipeline`): chạy **Liveness trước** trên crop khuôn mặt; song song chạy **Emotion** (chỉ để hiển thị); **chỉ khi `is_live == True`** mới gọi `FaceVerifier` so sánh với ảnh mẫu tham chiếu. |
---

## 5. Module nhận diện cử chỉ tay không chạm — `hand_gesture/` (Tính năng sáng tạo cá nhân)

Tách biệt hoàn toàn **định vị khớp tay (MediaPipe)** với **phân loại cử chỉ (`GestureMLP` train từ đầu)** để điều khiển kiosk điểm danh không cần chạm chuột.

| File | Vai trò & Chức năng chính |
|---|---|
| `hand_gesture/data.py` | Định nghĩa 5 lớp (`thumbs_up`, `peace`, `open_palm`, `ok`, `fist`), hàm `extract_gesture_features()` biến 21 khớp tay thành **vector 74 chiều bất biến vị trí & kích thước** (63 tọa độ chuẩn hóa + 5 khoảng cách đầu ngón + 5 tỉ lệ gập ngón + 1 khoảng cách chụm ngón cái–trỏ cho dấu OK), cùng bộ sinh dữ liệu hình học `generate_synthetic_dataset()` và `GestureLandmarkDataset`. |
| `hand_gesture/model.py` | Mạng PyTorch **`GestureMLP`** 3 tầng (`74 → 128 → 64 → 5`, BatchNorm1d + ReLU + Dropout 0.25), khởi tạo ngẫu nhiên từ đầu (`random_from_scratch`). |
| `hand_gesture/train.py` | Huấn luyện `GestureMLP` (Adam `lr=0.001`, 25 epoch, chia 70/15/15 = 1.400 / 300 / 300 mẫu), chọn checkpoint theo validation macro-F1, lưu `best_model.pt`, `metrics.json`, `confusion_matrix.csv`, `history.csv` vào `results/hand_gesture/`. |
| `hand_gesture/infer.py` | Lớp `HandGestureRecognizer`: dùng MediaPipe `HandLandmarker` (`attendance_app/models/hand_landmarker.task`) trích 21 khớp tay + khung tay, rồi đưa vector 74 chiều vào `GestureMLP` dự đoán cử chỉ và độ tự tin. |

---

## 6. Ứng dụng điểm danh thời gian thực — `attendance_app/` (Phần 6 & 7)

Đây là phần "trái tim" chạy trực tiếp khi demo (gồm cả **Web App** và **Desktop Tkinter** dùng chung 1 lõi xử lý).

### 6.1 Lõi thu hình, định vị mặt & suy luận
| File | Vai trò & Chức năng chính |
|---|---|
| `attendance_app/video_stream.py` | Luồng đọc webcam riêng biệt (`LatestCamera`): tắt MSMF hardware-transform probing giúp mở cam ~1.4s, hỗ trợ `--camera-backend auto/dshow/msmf`, đặt `BUFFERSIZE=1`, luôn giữ duy nhất khung hình mới nhất (`put_latest`) để preview 30 FPS không bị trễ theo suy luận AI, và `thread.join(timeout=1.0)` khi đóng. |
| `attendance_app/camera.py` | `FaceLocator`: định vị khuôn mặt bằng **YuNet** (mặc định) hoặc **2 bộ Haar Cascade** (`--detector haar`), có warm-up khi khởi tạo và lọc gộp khung lồng nhau (`overlap/smaller >= 0.75`). `FrameProcessor`: kiểm tra chất lượng ảnh (kích thước `>= 80px`, không chạm mép, độ nét `sharpness >= 20`, độ sáng `20–235`), hỗ trợ chế độ **nhiều mặt tối đa 10 người** (`_process_many`, sắp theo diện tích lớn nhất trước). |
| `attendance_app/recognition.py` | Lớp `FaceRecognizer`: nạp checkpoint ArcFace/Triplet (kiểm tra SHA-256 fingerprint), trích xuất embedding chuẩn hóa và so khớp open-set với danh sách hồ sơ (`known / unknown / ambiguous` theo ngưỡng `0.5091` và `margin = 0.05`). |
| `attendance_app/templates.py` | Hàm `profile_similarity()`: so sánh một probe với nhiều diện mạo (*appearances*) của cùng 1 người, lấy điểm cao nhất trong từng người trước khi so sánh với người khác. |
| `attendance_app/device_check.py` | Công cụ `probe_camera()`: mở camera đọc đúng 1 frame kiểm tra thiết bị rồi nhả ngay, không chạy AI và không ghi database. |

### 6.2 Nghiệp vụ điểm danh, lưu trữ & kiểm duyệt
| File | Vai trò & Chức năng chính |
|---|---|
| `attendance_app/service.py` | Lớp `AttendanceService` — trung tâm điều phối logic: làm mượt điểm liveness theo cửa sổ `0.85s` (`_smooth_liveness`), yêu cầu 3 khung liên tiếp hợp lệ mới ghi điểm danh, **khóa tên độc lập theo từng người** (`face_locks` với ngưỡng liên tục `>= 0.72` + `anchor`), loại trùng `person_id` theo điểm cosine cao nhất trong chế độ nhiều mặt, quản lý đăng ký guided 10 tư thế, thêm diện mạo và gọi `ManualReview`. |
| `attendance_app/store.py` | Lớp `ProfileStore` quản lý cơ sở dữ liệu SQLite (`data/attendance/profiles.sqlite3`): lưu bảng `profiles`, `appearances`, `attendance` (ràng buộc mỗi người chỉ 1 dòng/buổi), khóa `encoder_sha256` để chống trộn embedding từ 2 model khác nhau, và tự động sao lưu trước khi đổi/xóa hồ sơ. |
| `attendance_app/review.py` | Lớp `ManualReview` (Phần 7): tạo vé xác nhận thủ công có thời hạn 30 giây cho trường hợp liveness đạt nhưng danh tính `unknown/ambiguous`, ghi đầy đủ người duyệt, lý do và nguồn `manual` vào lịch sử. |
| `attendance_app/reference_import.py` | Lớp `ReferenceImporter`: nhập 3–10 ảnh tĩnh có sẵn tạo hồ sơ mới hoặc thêm diện mạo (không ghi điểm danh). |
| `attendance_app/history.py` | Đọc lịch sử điểm danh ở chế độ read-only, lọc theo buổi/nguồn/tên và xuất CSV an toàn chống lỗi công thức Excel (`spreadsheet_text`). |
| `attendance_app/diagnostics.py` | Sinh hướng dẫn xử lý tình huống trực quan (ảnh mờ, tối, chói, nhiều mặt, liveness chưa đạt) và thông tin chẩn đoán kỹ thuật. |
| `attendance_app/model_testing.py` | So sánh 2 checkpoint PAD trực tiếp trên cùng luồng crop webcam mà không đụng vào database điểm danh. |
| `attendance_app/evaluation.py` | Ghi nhận và tổng hợp số liệu thử nghiệm webcam có gắn nhãn (dùng bản sao gallery tạm). |

### 6.3 Giao diện Web & Desktop
| File | Vai trò & Chức năng chính |
|---|---|
| `attendance_app/web.py` | Máy chủ HTTP nội bộ (`http://127.0.0.1:8000`, `_QuietThreadingHTTPServer` chặn log `WinError 10053/10054`). Quản lý luồng MJPEG `/api/video`, vẽ khung mặt thích ứng tốc độ CPU (`box_age_limit`), chạy suy luận **Hand Gesture** (~6–7 Hz, debounce 3 frame, cooldown 2s) và cung cấp toàn bộ REST API (`/api/state`, `/api/camera/*`, `/api/register/*`, `/api/profiles/*`, `/api/history/*`, `/api/settings`). |
| `attendance_app/web_ui.py` | Toàn bộ giao diện HTML/CSS/JS của Web App (5 trang: **Live**, **Register** 10 tư thế, **Profiles**, **Attendance**, **Settings & Info**), 4 thẻ KPI (Identity, Liveness, Expression, Hand Gesture) và hộp thoại xác nhận hủy 2 bước bằng cử chỉ (✋ $\rightarrow$ 👌 / ✊). |
| `attendance_app/gui.py` | Giao diện Desktop Tkinter (`AttendanceWindow`), `CameraWorker` (luồng suy luận dùng chung cho cả Web và Desktop), `EXPRESSION_ICONS` / `format_expression`, và cơ chế thoát sạch `force_exit()` dùng Win32 `TerminateProcess`. |
| `attendance_app/theme.py` & `*_dialog.py` | Bộ giao diện sáng tối giản (`theme.py`) cùng 6 cửa sổ phụ của bản Desktop: `appearance_dialog.py`, `diagnostics_dialog.py`, `history_dialog.py`, `model_test_dialog.py`, `profiles_dialog.py`, `review_dialog.py`. |

---

## 7. Công cụ hỗ trợ (`tools/`) & Kiểm thử tự động (`tests/`)

### 7.1 Nhóm công cụ trong `tools/`
* **Tải dữ liệu công khai:** `download_fer2013.py`, `download_lcc_fasd.py`, `download_celeba_spoof.py`.
* **Hiệu chỉnh ngưỡng & đánh giá mở rộng:** `calibrate_identity_app.py`, `calibrate_liveness_camera.py`, `evaluate_identity_open_set.py` (đánh giá 1:N), `compare_pad_context.py` (so sánh crop khít vs crop rộng 2×), `capture_pad_data.py` (thu mẫu PAD webcam), `collect_gesture_data.py` (thu tọa độ khớp tay CSV qua webcam).
* **Kiểm tra & đo hiệu năng:** `measure_app_pipeline.py` (đo YuNet vs Haar và độ trễ từng mạng), `profile_camera_performance.py`, `check_app_performance.py`, `check_attendance_models.py`, `check_camera_detection.py`, `check_fer_inference.py`, `check_liveness_camera.py`, `check_manual_review.py`, `check_reference_import.py`, `evaluate_webcam_trial.py`.
* **Xuất báo cáo & đóng gói nộp bài:** `build_group_report.py` (tạo báo cáo nhóm 12 trang), `build_individual_report.py` (tạo báo cáo cá nhân của bạn), `render_group_report.py`, `report_identity_results.py`, `report_lcc_results.py`, `report_fer_results.py`, `package_submission.py` (nén file ZIP sạch để nộp Canvas).

### 7.2 Bộ kiểm thử tự động trong `tests/`
Gồm hơn **270 bài unit tests** chạy hoàn toàn độc lập không cần webcam thật hay database thật, kiểm tra:
* **Mô hình & dữ liệu các phần 2–5:** `test_part2.py`, `test_part3.py`, `test_part4.py`, `test_part5.py`, `test_lcc_fasd.py`, `test_identity_cache.py`, `test_identity_calibration.py`, `test_identity_open_set.py`, `test_liveness_augmentation.py`, `test_liveness_camera_calibration.py`, `test_liveness_camera_comparison.py`, `test_liveness_training_options.py`, `test_capture_pad_data.py`.
* **Ứng dụng điểm danh, camera, giao diện & đa khuôn mặt (Phần 6–7):** `test_part6.py`, `test_part7.py`, `test_video_stream.py`, `test_camera_scheduling.py`, `test_face_locator.py`, `test_device_diagnostics.py`, `test_single_preview.py`, `test_preview_layout.py`, `test_web_server.py`, `test_appearance_service.py`, `test_appearance_store.py`, `test_capture_reliability.py`, `test_profile_management.py`, `test_attendance_history.py`, `test_model_testing.py`, `test_webcam_evaluation.py`, `test_submission_package.py`.
* **Tính năng sáng tạo Hand Gesture:** `test_hand_gesture.py` (kiểm tra bất biến vị trí/tỉ lệ 74 chiều, suy luận checkpoint 5 lớp, nạp MediaPipe `HandLandmarker`, debounce 3 frame, cooldown 2s và luồng xác nhận hủy 2 bước).

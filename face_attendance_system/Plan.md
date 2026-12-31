# Kế Hoạch Nâng Cấp Hệ Thống & Tích Hợp Chống Giả Mạo Khuôn Mặt (v6)

Tài liệu này là thiết kế kỹ thuật chốt phương án thi công (Final Implementation Specification), giải quyết trọn vẹn tất cả các yêu cầu về an toàn thông tin, tính toàn vẹn giao dịch (transactional integrity), tính tái lập của mô hình học máy (model reproducibility) và khả năng vận hành đa nền tảng.

**Thay đổi so với v5:**
* Passive anti-spoofing MiniFASNet/Silent-Face bị **gác lại**: model phân loại người thật thành `ReplayAttack` (~99.4%) trên camera Pi (domain mismatch, đã xác minh TFLite khớp PyTorch). Runtime dùng **active blink liveness** (Mục 2).
* Thêm Mục 0 (lộ trình theo step) và Mục 2.4 (chất lượng enrollment & nhận diện nhiều template).
* `/api/log` phải kiểm tra cả identity **và** liveness qua snapshot (Mục 3).

---

## 0. Lộ Trình Thi Công Theo Step

| Step | Nội dung | Trạng thái |
| :--- | :--- | :--- |
| 1 | Chất lượng enrollment: quality gate (tư thế, mắt, độ nét, độ sáng), nhiều template/người, chấm điểm top-k, báo cáo leave-one-out | **Xong offline** (2026-11-21: 27 template, xem Mục 2.4) — còn xác nhận trên camera trực tiếp |
| 2 | Ổn định recognition sau `PASSED`: không xóa lịch sử vote trong lúc chớp mắt, giữ identity trong phiên, xem lại TTL; log similarity thực tế | **Code xong** (2026-11-21) — **đã xác nhận trên camera (log 2026-11-21 16:15, 195s)**: nhận diện ổn (similarity nhìn thẳng 0.82–0.89, không nhận sai), `PASSED` giữ đúng trần 20s, vật nền không còn hủy thử thách. **Còn tồn đọng:** (a) 4/9 thử thách hết 12s vì eye cascade báo "1 mắt" liên tục khi mắt nhắm/quay mặt → không bao giờ thấy trạng thái nhắm; thời gian vượt thử thách TB 8.9s (mục tiêu P95 ≤ 6s); (b) `liveness_ms` TB 50ms, tới 116ms khi mặt lớn (mục tiêu ≤ 35ms), FPS rơi ~4; (c) lỗ hổng phiên: người lạ chớp mắt đạt `PASSED` (identity unknown) rồi đưa ảnh người đã đăng ký thì được công bố.
  * **(c) đã sửa — "nhận diện trước, thử thách sau":** thử thách chỉ bắt đầu khi vote ổn định là người đã đăng ký; người đó bị khóa (`session_person_id`) lúc bắt đầu `CHALLENGE`; chỉ người bị khóa được công bố khi `PASSED`; mọi reset phiên liveness (`session_epoch` đổi) xóa vote. Có test cho kịch bản tấn công. Rủi ro tồn dư: hoán đổi ảnh ↔ mặt thật tại cùng vị trí *trong lúc* thử thách — giảm thiểu bởi IoU, quy tắc đổi người và vân tay (2FA).
  * **(b) cải thiện một phần:** nguyên nhân là ultralytics ép OpenCV chạy 1 luồng (`OPENCV_NUM_THREADS = 4` khôi phục) và chi phí cascade tăng theo kích thước mặt (chuẩn hóa vùng mắt về 140 px). Đo trong app bằng ảnh tĩnh: 77 → 49 ms. Vẫn > 35 ms; thu hẹp vùng dò làm tỉ lệ thấy 2 mắt giảm 82% → 62–70% nên không dùng. Nếu cần thêm: thay eye cascade bằng landmark (EAR).
  * **(a) nguyên nhân đã xác định (log 2026-11-21 16:36, 34 thử thách):** eye cascade vẫn "thấy" mắt khi nhắm nếu mặt nhỏ; chỉ 4% frame thử thách có 0 mắt. Đạt: mặt ≥ 160 px 3/5, < 120 px 2/24; thử thách 2 lần chớp 0/17.
  * **(a) đã làm:** cố định 1 lần chớp (`LIVENESS_BLINK_TARGETS`); thử thách chỉ bắt đầu khi mặt đủ lớn (`LIVENESS_MIN_FACE_WIDTH`, Haar 140 px); thay backend mặc định bằng **MediaPipe Face Landmarker** (`models/liveness/face_landmarks_detector.tflite`, Apache-2.0, cài bằng `tools/download_face_landmarker.py` có kiểm SHA-256) + EAR với ngưỡng thích nghi theo phiên (nhắm < 0.65 × baseline, mở > 0.85 × baseline, giữa = bỏ qua). Ảnh tĩnh không qua (EAR không đổi). Chưa kiểm chứng với mắt nhắm thật; liveness ~47 ms (chưa đạt 35 ms). Backend Haar giữ lại qua `LIVENESS_EYE_BACKEND=haar`. Đã có log JSONL `logs/biometric_*.jsonl` + `tools/analyze_biometric_log.py`. Thay đổi: `PASSED` theo track (trần 20s), vote tích lũy từ lúc `CHALLENGE` nhưng chỉ công bố khi `PASSED`, đổi người trong phiên → hủy phiên, bỏ qua mặt confidence < 0.70 cho luật một-mặt, sửa lỗi vote rò kết quả thô |
| 3 | State machine + `IdentitySessionSnapshot` thread-safe; `/api/log` kiểm tra identity + liveness + freshness | **Code xong** (2026-11-21): snapshot bất biến lấy trong lock (`get_attendance_snapshot`), lý do từ chối `face_not_ready` / `face_stale` / `liveness_not_passed` / `face_unknown`, cửa sổ 2FA 3 s, liveness tắt → từ chối (fail-closed). Mất mặt → reset ngay (chặt hơn timeout 0.6 s của Plan 3.1). **Sửa 2026-11-30:** không có mặt / nhiều mặt trả nhầm `liveness_not_passed` (LCD "Chop mat truoc") thay vì `face_not_ready` — đã sửa + 4 test, kiểm chứng trên phần cứng. **Tồn đọng (IoU reset khi quét vân tay):** log 2026-11-30 — `PASSED` lúc 44.3 s bị hủy sau 1 s vì khung mặt dịch ~45/51 px giữa hai lần detector (~0.4 s), IoU 0.23 < `FACE_IOU_RESET_THRESHOLD` 0.25, nhiều khả năng do nghiêng người với tới cảm biến; thêm 2 reset không rõ lý do trong 5 s sau khi khóa phiên. Hướng xử lý: (1) bố trí AS608 ngay dưới camera, trong tầm tay, không phải di chuyển đầu (làm ngay); (2) log IoU + lý do mỗi lần `_reset_session`, đo ≥ 20 lượt điểm danh thật (Step 9, 8.4.5) rồi mới quyết định ngưỡng; (3) cân nhắc `DETECTOR_EVERY_N_FRAMES` 3 → 2 (đánh đổi CPU/FPS). Không đổi ngưỡng khi chưa có số liệu |
| 4 | Giao thức ESP32: HMAC canonical, per-device secret, boot session, idempotency | **Code xong phía server** (2026-11-21): `services/device_auth_service.py`, `services/two_factor_service.py`, giao dịch `BEGIN IMMEDIATE` trong `AttendanceService.process_fingerprint_event`; schema v2 *bổ sung* (thêm cột/bảng/index, backup tự động — bản rebuild NOT NULL của Plan 5.1 dời sang migration v3); bỏ `X-Device-Token`. Công cụ: `tools/esp32_simulator.py`, tài liệu + code Arduino tham chiếu `docs/esp32_protocol.md`. **Firmware ESP32 xong** (2026-11-28, repo IOT PR #1): NTP + HMAC + mDNS, ERa tách thành `env:era`, đăng ký vân tay gộp vào firmware chính. Kiểm chứng trên phần cứng: 2FA đầy đủ → bản ghi #7 (`attendance_recorded`, liveness `PASSED`, similarity 0.773). **Tồn đọng:** AS608 trượt 13/14 lần quét (mẫu cũ) → đăng ký lại trước Step 7 |
| 5b | Vận hành trên Pi: tự khởi động systemd, logging qua journald, giới hạn dung lượng log (Mục 6.3) | **Code xong** (2026-11-30): `deploy/face-attendance.service` + `deploy/README.md`, `utils/logging_setup.py` (logging → stdout/journald, tắt log từng request của werkzeug, SIGTERM → dọn camera), dòng log `/api/log` cho mỗi request, dòng tóm tắt + WARNING khi liveness tắt, tự xóa log JSONL (14 ngày / 50 MB), giới hạn journal 100 MB; 97 test OK; chạy thử: SIGTERM dừng sạch trong ~2.5 s, camera mở lại được. **Đã cài + nghiệm thu** (2026-11-30; từ 2026-11-30 service chạy từ `~/IOT/face_attendance_system` — repo GitHub `Time-Attendance-System`, thư mục cũ `~/face_attendance_system` chỉ còn là bản dự phòng): reboot → service tự chạy, điểm danh được ngay (`attendance_recorded` 23:01:05, không SSH); `kill -9` → tự khởi động lại sau 5 s, sẵn sàng sau 17 s, camera mở lại; journal 530 → 90 MB. **Rủi ro phát hiện — đồng hồ:** Pi 4 không có RTC, sau khi bật giờ hệ thống là 2026-07-28 (lệch 125 ngày) cho tới khi chrony đồng bộ qua internet (~25 s). Không có internet ⇒ giờ Pi sai ⇒ mọi `/api/log` bị 401 `timestamp_out_of_window`, và ESP32 cũng không lấy được NTP ⇒ **hệ thống không chạy offline**. Demo phải có internet (router hoặc hotspot điện thoại); RTC DS3231 / chrony làm NTP server LAN ghi vào "hướng phát triển" |
| 5 | SQLite migration + online backup, `manage.py`/`Makefile` | **`Makefile` xong** (2026-12-20, Mục 6.1): gói các lệnh đang dùng — `make test`, `run`, `install-service`, `start/stop/restart/status/logs`, `monitor`, `analyze`, `archive-logs`, `export`, `check-db`, `setup`, `clean`; `*.xlsx` vào `.gitignore` (báo cáo chứa dữ liệu cá nhân). **Hoãn (hướng phát triển):** `manage.py` đa nền tảng, migration v3 (rebuild NOT NULL + online backup), tải model kèm manifest SHA-256 — DB hiện ổn (`integrity_check` = ok), không đáng rủi ro trước bảo vệ |
| 6 | Bộ test tự động (state machine, golden recognition, API, migration, tải) | Một phần (unit test cơ bản) |
| 7 | Nghiệm thu thực địa PAD + 2FA (Mục 8.2) | Chưa làm — 2FA đúng người đã đạt 1 lần (2026-11-28) |
| 8 | Kiểm thử hệ thống toàn diện trên mô hình thực tế: phần cứng → mạng → firmware → server → DB → dashboard (Mục 8.3) | Chưa làm — chạy sau Step 5b; dùng làm nghiệm thu cuối trước demo/báo cáo |
| 10 | Xuất báo cáo chấm công ra Excel (.xlsx) từ dashboard + dòng lệnh (Mục 9) | **Code xong** (2026-12-05): `services/export_service.py` (XlsxWriter), `GET /api/export/attendance.xlsx` + `GET /api/persons`, khối "Xuất Excel" trên dashboard, `tools/export_excel.py`, `WORK_START`; 20 test mới (tổng 117 OK). Đo trên Pi khi service đang chạy: 1.000 bản ghi 0.42 s, 10.000 bản ghi 4.0 s (mục tiêu 3 s **chưa đạt** ở 10.000; dữ liệu thực tế ~1.000 bản ghi/tháng). Đã thử trên dashboard (2026-12-05, 2 lần xuất từ máy Windows, có dòng log). Ảnh hưởng FPS: 10 lần xuất liên tiếp dữ liệu thật (10 bản ghi + 257 sự kiện, ~80 ms/lần) → FPS 7.1 → 5.9 trong ~1 s rồi về 7.2. **Còn lại:** xác nhận mở file trên Excel/LibreOffice (TC F5) |
| 9 | Đo đạc hiệu năng & đánh giá thực nghiệm: độ chính xác, latency, CPU/RAM/nhiệt, độ ổn định (Mục 8.4) | **Đang làm** — công cụ đo phía server xong (2026-12-05): `tools/resource_monitor.py` (CPU/RSS/nhiệt/xung nhịp/sụt áp → CSV, tóm tắt + độ dốc RAM), `duration_ms` cho `/api/log` (log JSONL + journal), lý do hủy phiên liveness + IoU + thời gian đã PASSED trong `identity_reset`, `analyze_biometric_log.py` có median/P95/P99 + `--csv`; 126 test OK. Baseline (2026-12-05): service ~140% CPU (trên 400%), hệ thống ~41%, RSS ~560 MB, 44 °C. Firmware `[TIME]`/`[HEALTH]` (PR #6, 2026-12-12). **Phiên đo 1–2 xong** (2026-12-12, Mục 8.4.8): latency đạt mục tiêu (`total` P95 2,2–2,3 s, server P95 ≤ 34 ms); vân tay khớp 16% (phiên 1, đặt ngón sai) → **92%** (phiên 2, đặt đúng; PR #7 ghi lý do từng lần đọc). Lần đọc 1 luôn trượt do chụp lúc ngón vừa chạm → firmware chờ ngón ép phẳng 300 ms (PR #8). Phiên 3–4: nguyên nhân gốc là mẫu đăng ký kém → đăng ký lại ID 1 → **14/14 khớp ngay lần đọc 1, `total` P95 1,5 s**; đăng ký cũng chờ 300 ms (nhánh `feat/enroll-settle`). **Còn lại:** `tools/eval_report.py`, chạy các phiên đo |

Nguyên tắc: sửa từng bước nhỏ, đo số liệu thật trước khi đổi ngưỡng, không refactor lớn khi chưa xác minh luồng hiện tại.

---

## 1. Threat Model & Tiêu Chí Đánh Giá PAD (Presentation Attack Detection)

Hệ thống được đánh giá hiệu năng dựa trên các chỉ số tiêu chuẩn **PAD (Presentation Attack Detection)** theo định nghĩa của **ISO/IEC 30107-3** (gồm APCER và BPCER). Hệ thống không tuyên bố "chứng nhận/tuân thủ pháp lý ISO" mà áp dụng chặt chẽ khung phương pháp đo lường của tiêu chuẩn để kiểm soát rủi ro định lượng.

### 1.1. Phạm vi bảo vệ & Rủi ro tồn dư
* **Phạm vi bảo vệ mục tiêu:**
  * **Print Attack:** Ảnh in màu/trắng đen trên giấy A4 tiêu chuẩn, giấy in ảnh bóng (glossy), ảnh thẻ chân dung.
  * **Screen Replay Attack:** Video hoặc ảnh chụp phát lại trên màn hình điện thoại (OLED/LCD), máy tính bảng, màn hình laptop.
  * **Chụp lại từ xa (Recapture):** Nhận diện quang sai màu sắc, độ mờ biên (blur edge), vân Moire (Moire patterns).
* **Rủi ro tồn dư (Residual Risks):**
  * **Hướng phát triển (ngoài phạm vi đồ án, chỉ trình bày trên slide):** camera hồng ngoại (Pi NoIR + đèn IR) — màn hình điện thoại không phát IR nên chặn được ảnh/video phát lại; thử thách ngẫu nhiên nhiều động tác (quay trái/phải + chớp mắt); mô hình PAD thụ động huấn luyện trên dữ liệu camera Pi.
  * Tấn công giả dạng vật lý 3D cao cấp (mặt nạ silicon 3D chất lượng cao - cần camera IR/Depth chuyên dụng để xử lý triệt để).
  * Video deepfake chất lượng cao trong điều kiện ánh sáng phòng studio được căn chỉnh hoàn hảo.
  * **Video replay có người chớp mắt:** active blink chỉ chống ảnh tĩnh (in, ảnh trên màn hình). Video quay sẵn có chớp mắt đúng số lần có thể vượt qua. Số thử thách ngẫu nhiên (1–2 lần) chỉ làm giảm, không loại bỏ rủi ro này. Vân tay ESP32 (2FA) là lớp bù trừ chính.

* **Phân loại kết quả PAD với active blink:** báo cáo APCER riêng cho (a) ảnh in + ảnh tĩnh trên màn hình — mục tiêu ở Mục 1.2; (b) video replay — chỉ đo và ghi nhận như rủi ro tồn dư, không dùng làm tiêu chí nghiệm thu.

### 1.2. Mục tiêu định lượng & Quy tắc thống kê mẫu độc lập (Statistical Rigor)
Các chỉ số APCER và BPCER là **chỉ số gộp (Aggregate KPIs)** trên toàn bộ tập mẫu kiểm định đa dạng. Để đảm bảo cận trên mức tin cậy $95\%$ theo quy tắc Rule of Three ($p \le 3/N$ khi $0$ lỗi):

| Chỉ số | Mục tiêu (Aggregate Upper 95% Bound) | Số mẫu kiểm định độc lập | Tiêu chí nghiệm thu |
| :--- | :---: | :---: | :--- |
| **APCER** (Tỷ lệ lọt giả mạo gộp) | $\le 3.0\%$ | **100 lượt tấn công độc lập** | **Chính xác $0$ lượt lọt** ($3/100 = 3.0\%$) |
| **BPCER** (Tỷ lệ từ chối người thật gộp) | $\le 2.0\%$ | **150 lượt người thật độc lập** | **Chính xác $0$ lượt từ chối** ($3/150 = 2.0\%$) |
| **Liveness Latency** (Pi 4, eye cascade mỗi frame) | $\le 35\text{ms}$ | 100 lần đo liên tục | Trung bình $\le 35\text{ms}$, P95 $\le 45\text{ms}$ |
| **Thời gian hoàn tất thử thách** (người thật) | $\le 6\text{s}$ | 150 lượt BPCER | P95 $\le 6\text{s}$ ở 5–7 FPS |
| **Total 2FA API Latency** | $\le 350\text{ms}$ | **500 request đo tải** | Trung bình $\le 250\text{ms}$, P99 thực nghiệm $\le 350\text{ms}$ |

* **Nguyên tắc tính độc lập của mẫu (Sample Independence):**
  * Tuyệt đối không lặp lại cùng một ảnh/video quá 2 lần trong tập kiểm thử.
  * **Tập APCER (100 lượt độc lập):** Thu thập từ ít nhất 10 đối tượng khác nhau, sử dụng ít nhất 8 thiết bị phát lại (4 điện thoại OLED, 3 điện thoại LCD, 1 tablet) và 5 loại giấy in (giấy văn phòng, giấy bóng, ảnh thẻ bóng/mờ, ảnh khổ lớn).
  * **Tập BPCER (150 lượt độc lập):** Thu thập từ ít nhất 15 người thật khác nhau, thực hiện qua nhiều session và 3 dải độ rọi: thiếu sáng ($< 100\text{ lux}$), văn phòng ($150 - 500\text{ lux}$), ngược sáng ($> 800\text{ lux}$).

---

## 2. Đặc Tả Liveness, Nhận Diện & Golden Inference Test

### 2.1. Active Blink Liveness (đang chạy trong runtime)
* **Service:** `services/active_liveness_service.py`, bật bằng `ACTIVE_LIVENESS_ENABLED=1` (tương thích `ANTISPOOFING_ENABLED=1`).
* **Cơ chế:** OpenCV `haarcascade_eye_tree_eyeglasses` dò mắt trên 65% phía trên của bounding box mặt mỗi frame.
* **State machine:** `WAIT_OPEN` (mắt mở ≥ 2 frame) → `WAIT_CLOSE` (mắt nhắm ≥ 2 frame) → `WAIT_REOPEN` (mắt mở ≥ 2 frame) → lặp đủ `blink_target` (ngẫu nhiên 1 hoặc 2, sinh bằng `secrets`) → `PASSED`.
* **Reset:** số mặt có confidence ≥ 0.70 khác 1 (mặt yếu hơn — vật/ảnh nền — bị bỏ qua), IoU với box trước < 0.25, quá `CHALLENGE_TIMEOUT_SECONDS = 12s`, hoặc `invalidate()` khi đổi người trong phiên.
* **Thời hạn `PASSED`:** giữ nguyên khi track liên tục, trần `LIVENESS_SESSION_MAX_SECONDS = 20s` tính từ lúc `PASSED`.
  * Số liệu dẫn đến thay đổi (log 2026-11-21): với TTL 3s cũ, mỗi `PASSED` chỉ kéo dài ~3.3s, mất ~1.1s chờ vote → chỉ ~2.2s có `matched`; 2/3 lần thất bại do một vật nền (conf 0.54–0.59) bị đếm là mặt thứ hai.
* **Nhận diện trong phiên:** chạy từ lúc `CHALLENGE` để tích lũy vote (cùng track), chỉ công bố ra `IdentityStateService` khi `PASSED`. Vote chỉ `matched` khi một người đạt ≥ 3/5 phiếu.
* **Giới hạn đã biết:** eye cascade nhạy với ánh sáng yếu và kính; không chống video replay (Mục 1.1).

### 2.2. Passive Anti-Spoofing MiniFASNetV2 (gác lại)
* `services/anti_spoofing_service.py` và `models/anti_spoofing/silentface.tflite` giữ lại để nghiên cứu, **không nạp trong runtime**.
* Lý do: false-reject ~100% người thật trên camera Pi (phân loại `ReplayAttack` ~99.4%) dù TFLite khớp output PyTorch upstream.
* Chỉ đưa lại vào runtime khi có model được fine-tune/kiểm định trên dữ liệu camera Pi và đạt BPCER ở Mục 1.2. Khi đó mới áp dụng manifest SHA-256 thật (không dùng hash mẫu), golden test và chính sách fail-closed.

### 2.3. Nhận Diện MobileFaceNet — Hợp Đồng Tiền Xử Lý
1. YOLOv8n-face (`models/yolo/yolov8n-face-lindevs.pt`, không có landmark) trả bounding box.
2. Crop mở rộng margin `FACE_CROP_MARGIN = 0.20` mỗi cạnh, clamp vào frame (`utils/image_utils.crop_face_rgb`).
3. Resize về $112 \times 112$, thứ tự kênh **RGB**.
4. Chuẩn hóa $(\text{pixel} - 127.5) / 128$, tensor `(1, 112, 112, 3)` `float32`, output embedding 192 chiều, chuẩn hóa L2.
5. Pipeline enrollment (`tools/collect_faces.py`) và runtime **phải dùng cùng hàm crop/resize** ở trên.

### 2.4. Chất Lượng Enrollment & Chấm Điểm Nhiều Template (Step 1)
* **Quality gate** (`utils/face_quality.py`), áp dụng khi thu ảnh và khi build:
  * Phát hiện được 2 mắt (cascade chạy trên ảnh phóng lên 256px), mỗi bên một mắt → mặt nhìn thẳng, mắt mở.
  * Trung điểm hai mắt lệch tâm ngang ≤ 12% (yaw), $|dy|/dx \le 0.25$ (roll), khoảng cách mắt ≥ 22% chiều rộng.
  * Độ nét (variance of Laplacian) ≥ 60; độ sáng trung bình trong $[60, 200]$.
* **Lọc đồng thuận:** loại lần lượt ảnh có similarity leave-one-out < `ENROLL_MIN_SIMILARITY = 0.65`, không xuống dưới `--min-images`.
* **Lưu trữ** (`models/recognition/embeddings.json`): mỗi người có `embeddings` (danh sách template), `embedding` (vector trung bình, tương thích ngược), `source_images`, `rejected_images`. File cũ được backup `*.bak_<timestamp>` trước khi ghi.
* **Chấm điểm runtime:** điểm của một người = trung bình top-`RECOGNITION_TOP_K = 3` cosine similarity với các template; `matched` khi điểm ≥ `RECOGNITION_THRESHOLD = 0.65`.
* **Yêu cầu dữ liệu:** ≥ 20 ảnh đạt quality gate mỗi người, thu trong ≥ 2 phiên ánh sáng khác nhau.
* **Số liệu baseline (2026-11-21, dataset `trung` cũ):** chỉ 5/30 ảnh đạt quality gate (phần lớn ngửa/nghiêng mặt); leave-one-out top-3 trên 5 template: min 0.72, mean 0.77. → Đã thu lại.
* **Sau khi thu lại (2026-11-21, 2 phiên ánh sáng × 15 ảnh):** 30/30 đạt quality gate, 27 template (3 bị lọc đồng thuận). Leave-one-out top-3: min 0.84, mean 0.91. Chéo phiên: phiên 2 so với template phiên 1 min 0.64, mean 0.81. Kiểm tra độc lập trên ảnh cũ (khác ngày): 5 ảnh nhìn thẳng đạt 0.74–0.77 (≥ 0.65); 25 ảnh ngửa/nghiêng mean 0.67, 15/25 vẫn ≥ 0.65. Ảnh cũ lưu ở `datasets/faces/_archive/` (bị bỏ qua khi build).
* **Rủi ro cần đo:** nhiều template + top-k làm tăng nguy cơ nhận nhầm khi có nhiều người. Khi có ≥ 2 người đăng ký phải đo thêm phân bố similarity giữa người khác nhau (impostor) trước khi chốt ngưỡng.
* **Hướng mở rộng (chỉ khi số liệu chưa đạt):** căn chỉnh mặt (alignment) theo vị trí mắt hoặc dùng detector có landmark.

### 2.5. Golden Inference Test (Recognition)
* Fixture cố định `tests/fixtures/golden_face_112x112.png` + embedding kỳ vọng `tests/fixtures/golden_embedding.npy`.
* `tests/test_golden_model.py` xác minh embedding của `mobilefacenet.tflite` khớp $\pm 10^{-4}$ (sau L2), phát hiện sai thứ tự kênh màu, sai chuẩn hóa hoặc thay đổi file model.
* Ghi SHA-256 của `mobilefacenet.tflite` và `yolov8n-face-lindevs.pt` vào `models/manifest.json` (hash tính từ file thật đang dùng).

---

## 3. Các Chính Sách Bảo Mật & Quản Lý Trạng Thái (Security State Machine)

### 3.1. Theo Dõi Liên Tục (Track-Bound Continuity: IoU + Identity Consistency + Freshness)
Phiên nhận diện hợp lệ yêu cầu 3 điều kiện đồng thời:
1. **Không gian hình học:** $\text{IoU}(\text{Box}_{\text{curr}}, \text{Box}_{\text{last}}) \ge 0.4$.
2. **Nhất quán danh tính (Identity Consistency):** Kết quả nhận diện `person_id` không bị thay đổi. Nếu `person_id` đổi sang người khác (dù IoU vẫn cao, ví dụ: đưa ảnh che mặt người đang đứng) $\rightarrow$ **Hủy phiên ngay lập tức** (`session.reset()`).
3. **Tính tươi mới (Liveness Freshness, theo active blink):** `PASSED` là một sự kiện gắn với track, không phải điểm số mỗi frame. Phiên chỉ hợp lệ khi (a) track hiện tại chính là track đã `PASSED` (không đứt IoU, không mất mặt quá timeout), (b) chưa quá TTL phiên tính từ lúc `PASSED`, (c) identity được tính từ các frame **sau** `PASSED` trên cùng track, (d) frame gần nhất của track cách hiện tại $\le 1.0\text{s}$.
   * Trong lúc đang làm thử thách chớp mắt **không xóa** lịch sử vote identity nếu track không đổi; chỉ xóa khi mất mặt, đứt IoU, đổi người hoặc hết TTL. Identity chỉ được **công bố** (`matched` cho `/api/log`) khi liveness đã `PASSED`.
4. **Strict Single-Face:** Nếu xuất hiện $\ge 2$ mặt $\rightarrow$ từ chối ngay với trạng thái `MULTIPLE_FACES_REJECTED`.
5. **Absence Timeout:** Nếu mất dấu khuôn mặt quá $0.6\text{s}$ $\rightarrow$ tự động xóa sạch trạng thái.

### 3.2. Thread-safe Session Snapshot (Loại bỏ Race Condition)
```python
@dataclass(frozen=True)
class IdentitySessionSnapshot:
    is_valid: bool
    session_id: str
    track_id: int
    person_id: str
    similarity: float
    is_real: bool
    liveness_status: str        # PASSED / CHALLENGE / WAITING / MULTIPLE_FACES / NO_FACE
    liveness_passed_at: Optional[float]
    captured_at: float
    rejection_reason: Optional[str] = None
```
`IdentityStateService.get_attendance_snapshot()` lấy immutable snapshot bên trong lock; `/api/log` chỉ làm việc với bản snapshot đóng băng này mà không lo dữ liệu bị thay đổi giữa chừng.

**Hiện trạng cần sửa (Step 3):** `/api/log` hiện chỉ kiểm tra `identity_state_service.is_recent(10s)` + `matched`, **chưa kiểm tra liveness**; identity còn hiệu lực 10s trong khi liveness chỉ 3s. Sau Step 3, `/api/log` chỉ chấp nhận khi `snapshot.is_valid and snapshot.is_real and snapshot.person_id == fingerprint_person_id`, với cửa sổ 2FA thống nhất (3s, Mục 4.4).

---

## 4. Giao Thức Bảo Mật ESP32: Per-Device Secret, Boot Session & Idempotency

### 4.1. Khóa Bí Mật Riêng Biệt & Quản Lý Key Rotation
Mỗi thiết bị ESP32 sở hữu `device_secret` riêng biệt được cấu hình trong `DEVICE_REGISTRY`:
```python
DEVICE_REGISTRY = {
    "esp32-as608-01": {
        "active_secret": os.getenv("ESP32_01_SECRET"),
        "previous_secret": os.getenv("ESP32_01_OLD_SECRET"),
        "status": "active"
    }
}
```

### 4.2. Chuỗi Ký Chuẩn Hóa (Canonical Signing String)
$$\text{StringToSign} = \text{device\_id} + \text{"\textbackslash n"} + \text{timestamp} + \text{"\textbackslash n"} + \text{sequence} + \text{"\textbackslash n"} + \text{boot\_id} + \text{"\textbackslash n"} + \text{raw\_body\_bytes}$$
* Header bắt buộc từ ESP32:
  * `X-Device-ID`: Mã thiết bị (ví dụ: `esp32-as608-01`).
  * `X-Timestamp`: Unix Epoch giây (`1718000000`).
  * `X-Sequence`: Số đếm tăng đơn điệu (Monotonic Counter), bắt đầu từ $1$ sau mỗi lần boot.
  * `X-Boot-ID`: Mã UUIDv4 sinh ra từ nguồn ngẫu nhiên phần cứng an toàn của ESP32 (`esp_fill_random()` trên thanh ghi RNG).
  * `X-Signature`: Mã băm HMAC-SHA256 dạng Hex.

### 4.3. Quản Lý Boot Session Trong Database (Chống Phát Lại Boot ID Cũ)
Để đảm bảo boot ID cũ không thể bị chấp nhận lại, hệ thống sử dụng 2 bảng quản lý trạng thái thiết bị:
* `device_boot_sessions(device_id TEXT, boot_id TEXT, first_seen_at TEXT, PRIMARY KEY (device_id, boot_id))`
* `device_sequences(device_id TEXT, boot_id TEXT, last_sequence INTEGER, updated_at TEXT, PRIMARY KEY (device_id, boot_id))`

### 4.4. Thứ Tự Xử Lý Giao Dịch Chống Replay & Idempotency (Atomic Transaction Flow)
Quy trình xử lý request tại `/api/log` được thực thi nghiêm ngặt theo các bước:

```
[Request ESP32]
      │
      ▼
1. NGOÀI DB: Kiểm tra format JSON, Header, Timestamp drift (|t_server - t_client| <= 30s)
2. NGOÀI DB: Kiểm tra chữ ký HMAC-SHA256 Canonical String
      │
      ▼
3. VÀO DB: BEGIN IMMEDIATE (Khóa ghi SQLite độc quyền)
      │
      ├── Tra cứu device_boot_sessions theo (device_id, boot_id)
      │   ├── Nếu chưa có: Insert boot_id mới, tạo dòng sequence = X-Sequence
      │   └── Nếu đã có: Kiểm tra X-Sequence > last_sequence. 
      │                  Nếu KHÔNG: ROLLBACK -> Trả về 401 Replay Attack.
      │                  Nếu HỢP LỆ: Cập nhật last_sequence = X-Sequence
      │
      ├── Tra cứu fingerprint_events theo (device_id, event_id)
      │   └── Nếu ĐÃ TỒN TẠI (Idempotent Retry):
      │       COMMIT -> Trả về response_payload cũ + Header X-Idempotent-Replay: true
      │
      └── Nếu là EVENT MỚI:
          ├── Đọc IdentitySessionSnapshot từ RAM (in-memory)
          ├── Đánh giá điều kiện 2FA (mặt khớp, liveness đạt, 1 mặt, trong TTL 3s)
          ├── Insert fingerprint_events (chứa raw_status, decision_status, response_payload)
          ├── Nếu matched: Insert attendance_records, cập nhật attendance_record_id
          └── COMMIT -> Trả về response JSON cho ESP32
```

---

## 5. Kiến Trúc Cơ Sở Dữ Liệu SQLite & Quản Lý Migration Chặt Chẽ

### 5.1. Bootstrap & Table Rebuild Migration
* Khởi tạo bảng `schema_version` an toàn:
  ```sql
  CREATE TABLE IF NOT EXISTS schema_version (
      version INTEGER PRIMARY KEY,
      name TEXT NOT NULL,
      applied_at TEXT NOT NULL
  );
  ```
* **Migration 002: Table Rebuild** (chạy trong 1 transaction `BEGIN EXCLUSIVE`):
  1. Tạo bảng `fingerprint_events_new` với ràng buộc `NOT NULL` đầy đủ cho `device_id`, `event_id`, `decision_status`, `response_payload`.
  2. Sao chép dữ liệu cũ sang và gán giá trị mặc định hợp lệ (`'legacy'` / `'legacy-' || id`).
  3. Drop bảng cũ, đổi tên bảng mới.
  4. Tạo Unique Index gộp: `CREATE UNIQUE INDEX idx_fingerprint_events_device_event ON fingerprint_events(device_id, event_id);`.
  5. Tạo bảng `device_boot_sessions` và `device_sequences`.
  6. Thêm cột `liveness_score` và `liveness_status` vào `attendance_records`.
  7. Thêm Index cho `attendance_records(recorded_at)` và `fingerprint_events(received_at)`.
  8. Cập nhật `INSERT INTO schema_version (version, name, applied_at) VALUES (2, '002_rebuild_events_and_liveness', datetime('now'));`.

### 5.2. Chế Độ Bảo Trì & Sao Lưu An Toàn (Maintenance Mode & SQLite Online Backup API)
* Lệnh chạy migration (`make migrate` hoặc `python manage.py migrate`) kiểm tra trạng thái tiến trình app. Nếu app đang chạy $\rightarrow$ yêu cầu dừng app để vào **Maintenance Mode**.
* Sử dụng `sqlite3.Connection.backup()` để sao lưu toàn vẹn file database (bao gồm cả các dirty pages trong memory và file `-wal`) thành `attendance.sqlite3.bak_<timestamp>` trước khi chạy migration script.

---

## 6. Công Cụ Xây Dựng & Hỗ Trợ Đa Nền Tảng (Cross-platform Tooling)

### 6.1. File `Makefile` (Dành cho Linux / Raspberry Pi OS)
> **Đã làm 2026-12-20, khác bản dự kiến dưới đây:** `Makefile` gọi thẳng `.venv/bin/python` và các script trong `tools/`, không qua `manage.py` (hoãn). Xem `make help`. Bản dự kiến ban đầu giữ lại để tham khảo:

```makefile
.PHONY: install download-models migrate test run clean

install:
	python manage.py install

download-models:
	python manage.py download-models

migrate:
	python manage.py migrate

test:
	python manage.py test

run:
	python manage.py run
```

### 6.2. Script `manage.py` (Hỗ trợ chính thức cho Windows Developer)
Script Python chuẩn hoá, không yêu cầu cài Make trên Windows:
* `python manage.py install`: Cài đặt dependencies.
* `python manage.py download-models`: Tải mô hình kèm kiểm tra mã băm SHA-256 từ manifest.
* `python manage.py migrate`: Chạy sao lưu Online Backup và thực thi migration table rebuild.
* `python manage.py test`: Chạy toàn bộ test suite.
* `python manage.py run`: Chạy server Flask (kèm mock webcam nếu không có PiCamera).

### 6.3. Vận Hành Trên Raspberry Pi (Step 5b)
Hiện trạng (2026-11-28): app chạy tay qua SSH (`./.venv/bin/python app.py`); 7 lệnh `print()` ra stdout, mất khi đóng terminal; log JSONL `logs/biometric_*.jsonl` mỗi lần chạy một file và không bao giờ bị xóa (phiên 16 phút ≈ 780 KB); journal hệ thống ≈ 516 MB.

1. **Unit systemd `deploy/face-attendance.service`** (cài bằng symlink/copy vào `/etc/systemd/system/`, `systemctl enable`):
   * `User=trung`, `WorkingDirectory=/home/trung/IOT/face_attendance_system`, `ExecStart=.../.venv/bin/python app.py`, không chạy root.
   * `After=network-online.target` + `Wants=network-online.target` (ESP32 cần Pi có IP; mDNS `trungpi4.local`).
   * `Restart=on-failure`, `RestartSec=5`, `StartLimitBurst` để tránh vòng lặp crash; `TimeoutStopSec=10`.
   * Biến môi trường qua `Environment=`/`EnvironmentFile=` (vd. `BIOMETRIC_LOG`), không ghi secret vào unit.
   * **Dừng sạch:** systemd gửi `SIGTERM`, mặc định Python thoát *không* chạy khối `finally` trong `app.py` → camera/Picamera2 không được giải phóng, file log không đóng. Cần đăng ký handler `SIGTERM` → `SystemExit` để `frame_processor.stop()`, `camera_service.stop()`, `event_logger.close()` luôn chạy.
2. **Logging chuẩn:** thay `print()` bằng module `logging` (`INFO`/`WARNING`/`ERROR`, có tên module), ghi ra stdout → journald thu. Xem bằng `journalctl -u face-attendance -f`. Giới hạn journal: `SystemMaxUse=100M` trong `/etc/systemd/journald.conf.d/`.
3. **Giới hạn log JSONL:** khi khởi động, xóa file `biometric_*.jsonl` cũ hơn `BIOMETRIC_LOG_RETENTION_DAYS` (mặc định 14) hoặc khi tổng vượt `BIOMETRIC_LOG_MAX_MB` (mặc định 50, xóa file cũ nhất trước). Demo có thể tắt hẳn bằng `BIOMETRIC_LOG=0`.
4. **Dòng tóm tắt khi khởi động:** log một dòng cấu hình (liveness bật/tắt + backend, số template/người, thiết bị đã đăng ký, cổng) và `WARNING` rõ ràng nếu liveness tắt (vì 2FA fail-closed) — tránh lặp lại lỗi "Thử thách chưa bật" ngày 2026-11-28.
5. **Nghiệm thu:** reboot Pi → app tự chạy, ESP32 gửi được trong ≤ 60 s sau khi cấp điện; `kill` tiến trình → tự khởi động lại sau 5 s; `systemctl stop` → camera mở lại được ngay lần sau; test unit cho phần dọn log JSONL.

---

## 7. Chi Tiết Các File Thay Đổi (Proposed Changes)

### Component 1: Build & Tooling
* **[NEW] `manage.py`**: CLI điều phối cross-platform cho cả Windows và Linux.
* **[NEW] `Makefile`**: Task runner cho Raspberry Pi.
* **[NEW] `models/manifest.json`**: Khai báo version và SHA-256 tính từ file model thật (`mobilefacenet.tflite`, `yolov8n-face-lindevs.pt`).
* **[NEW] `tools/download_models.py`**: Script tải model và kiểm tra checksum tự động.
* **[NEW] `database/migrator.py` & `database/migrations/`**: Quản lý SQLite migration bằng Table Rebuild và Online Backup API.

### Component 2: Liveness, Recognition & Enrollment
* **[DONE] `services/active_liveness_service.py`**: Active blink challenge (Mục 2.1).
* **[RETAIN, không dùng runtime] `services/anti_spoofing_service.py`**: MiniFASNetV2, gác lại (Mục 2.2).
* **[DONE – Step 1] `utils/face_quality.py`**: Quality gate cho enrollment (Mục 2.4).
* **[DONE – Step 1] `services/recognition_service.py`**: Nhiều template/người, chấm điểm top-k, đọc được cả định dạng cũ.
* **[DONE – Step 1] `tools/build_embeddings.py`**: Quality gate + lọc đồng thuận + báo cáo leave-one-out, `--dry-run`, backup file cũ.
* **[DONE – Step 1] `tools/collect_faces.py`**: Chỉ lưu ảnh đạt quality gate kèm gợi ý, đánh số tiếp (không ghi đè ảnh cũ).
* **[NEW] `tests/fixtures/golden_face_112x112.png`, `golden_embedding.npy`**: Dữ liệu golden test recognition.

### Component 3: Core Logic & Thread-safe State
* **[MODIFY] `services/face_types.py`**: Chuẩn hóa `clamped()` và thêm hàm tính `iou()` giữa hai bounding box.
* **[MODIFY] `services/camera_service.py`**:
  * Chuẩn hóa hợp đồng màu: `capture_frame_bgr()`.
  * Bổ sung `OpenCVWebcamFallback` khi không có `Picamera2` để chạy test trên PC.
* **[MODIFY] `services/identity_state_service.py`**:
  * Quản lý phiên theo dõi đa tiêu chí: `track_id`, `last_bbox`, `captured_at`, `stable_person_id`, `liveness_score`.
  * Cung cấp phương thức `get_attendance_snapshot()` hoàn toàn thread-safe.
* **[MODIFY] `services/frame_processor_service.py`**:
  * Tích hợp IoU tracking và kiểm tra Strict Single-Face (báo lỗi `multiple_faces` khi $\ge 2$ mặt).
  * Reset sạch state khi mất dấu mặt quá $0.6\text{s}$ hoặc đổi người.
  * Không xóa lịch sử vote trong lúc thử thách chớp mắt nếu track không đổi (Step 2).
  * Dọn dẹp dead code `record_attendance`.
* **[MODIFY] `services/attendance_service.py`**:
  * Cấu hình kết nối với `PRAGMA foreign_keys = ON;`, `busy_timeout = 5000;`, `journal_mode = WAL;`.
  * Hàm `record_attendance_transaction(...)` thực thi đúng thứ tự atomic flow.
  * Tối ưu range query ngày hôm nay.

### Component 4: API & Routing
* **[MODIFY] `routes/stream_routes.py`**:
  * Xác thực Canonical HMAC-SHA256, kiểm tra timestamp drift và sequence counter / boot_id.
  * Xử lý Idempotency retry với `(device_id, event_id)` unique index.
  * Ghi nhật ký đầy đủ cho mọi nhánh lỗi.
* **[MODIFY] `config.py`**:
  * Bắt buộc cấu hình `DEVICE_REGISTRY` trong production.
  * Cấu hình tham số Anti-Spoofing và IoU threshold.
  * Dọn dẹp code thừa trong `resolve_cascade_path()`.
* **[MODIFY] `utils/time_utils.py`**: Triển khai các hàm tiện ích tạo range query ISO-8601.
* **[ĐÃ XÓA 2026-12-20] `camera_pi.py`**: prototype cũ, rà soát xác nhận không module nào dùng (nhánh `chore/codebase-cleanup`).

### 7.1. Rà soát codebase 2026-12-20 (nhánh `chore/codebase-cleanup`)
* **Đã dọn (không đổi hành vi):** xóa code chết trong `FrameProcessorService` (`record_attendance` / `should_record_attendance`, di sản trước 2FA), `IdentityStateService.is_recent`, `AttendanceService.get_person_id_by_fingerprint_id`, `camera_pi.py`; `with connect()` nay đóng kết nối SQLite; eye cascade Haar chỉ nạp khi không dùng MediaPipe; luồng MJPEG kết thúc khi dừng app (trước đây quay vòng); bỏ đường dẫn cascade trùng trong `config.py`.
* **Tồn đọng — YOLO nhận ảnh đảo kênh màu:** camera trả RGB nhưng Ultralytics coi mảng numpy là BGR và tự đảo (`predictor.py`: `im[..., ::-1]`), nên detector đang thấy ảnh đỏ ↔ xanh. Vẫn phát hiện được mặt; ngưỡng `MIN_FACE_CONFIDENCE_FOR_RECOGNITION` và số đo Chương 4 đều đo trong điều kiện này. Sửa một dòng (`frame_rgb[..., ::-1]` trong `YoloFaceDetector.detect`) **sau khi đo A/B** phân bố face conf trước/sau với người thật (nguyên tắc đo trước khi đổi).
* **Giới hạn — không có giờ khi mất internet:** Pi không bật NTP server (chrony không có `allow`) và không có RTC, nên `NTP_SERVER_3` của firmware không có tác dụng; mất internet → ESP32 `local_no_time`, từ chối mọi lượt quét (fail-closed, không ghi sai). Hướng phát triển: module RTC DS3231 cho Pi.
* **Giữ nguyên có chủ đích:** `services/anti_spoofing_service.py` + `crop_face_scaled` (Mục 2.2, nghiên cứu); `IdentityStateService` dùng `time.time()` (dashboard hiển thị giờ thật; đổi sang monotonic cần trường mới — chỉ ảnh hưởng khi đồng hồ bị chỉnh lùi).

### 7.2. Rà soát lần 2 (2026-12-23, sửa 2026-12-29, nhánh `fix/liveness-swap-and-tools`)
* **Đã sửa — tráo ảnh khi chớp mắt:** giơ ảnh người đã đăng ký → người lạ chớp mắt cùng vị trí → giơ lại ảnh thì phiên vẫn `PASSED` và snapshot 2FA hợp lệ (phiên chỉ bị hủy khi đổi sang người *đã đăng ký* khác). Nay khung hình **đang nhắm mắt** phải được nhận diện đúng người đã khóa (`blink_verified`), nếu không phiên bị hủy (`identity_reset`, reason `blink_not_by_locked_person`). Khi thử thách đang chạy, khung nhắm mắt luôn được nhận diện (thêm tối đa vài lần gọi ~83 ms).
  * Căn cứ (log 05/12–20/12, 1 người): 85/85 phiên thật đã vượt đều có ít nhất một lần nhận diện đúng lúc nhắm mắt (133/136 lần nhận diện khi nhắm mắt khớp) → không từ chối oan trên dữ liệu cũ. Phương án "hủy khi 3 lần unknown liên tiếp" bị loại vì sẽ hủy oan 20/110 phiên thật. Không đổi ngưỡng nào.
  * **Thử trước camera 2026-12-29** (1 người, log `logs/measurements/20261229/biometric_20261229_014241.jsonl`): người thật vượt 7 phiên, 3 phiên hết giờ 12 s rồi thử lại được, **0 phiên bị luật mới từ chối oan**. Ảnh trên màn hình điện thoại (giữ yên + nghiêng): 5 phiên, 0 vượt. **Chưa thử** kịch bản tráo ảnh với người thứ hai.
* **Tồn đọng — ảnh tĩnh nghiêng giả chớp mắt:** mô phỏng phối cảnh trên 9 ảnh đăng ký, nghiêng dọc ~50° làm EAR < 0,65 lần mức mở ở 5/9 ảnh. Cần thử bằng ảnh in thật khi đo APCER rồi mới chọn cách chặn.
  * **Đã xác nhận bằng ảnh điện thoại thật 2026-12-29:** 1/5 phiên ảnh tạo đủ chuỗi mở → nhắm → mở (EAR xuống 0,52 lần mức mở, 3 khung nhắm). Phiên này chỉ bị chặn nhờ `blink_not_by_locked_person`, vì khung nghiêng nhận diện ra 0,62 / 0,62 / 0,46 (ngưỡng 0,65) → biên rất mỏng, coi như **chưa vá xong**.
  * **Đã sửa — mắt phải nhắm hẳn (người dùng duyệt 2026-12-29):** giữ ngưỡng nhắm 0,65, thêm yêu cầu mỗi lần chớp có ít nhất 1 khung EAR < `LIVENESS_DEEP_CLOSED_RATIO` = **0,35** lần mức mở (0 = tắt). Căn cứ: 8 lần chớp thật ngày 29/12 xuống 0,09–0,26; các khung ảnh còn lọt luật nén mặt dừng ở 0,40–0,65.
    * Phát lại toàn bộ log qua code mới: phiên thật vẫn vượt 94/100 (8/8 ở log có `face_ratio` ngày 29/12), 6 phiên phải chớp lại; phiên ảnh tạo được cú chớp 1/17 → 0/17.
  * **Đã sửa — chặn khung nhắm mắt khi cả khuôn mặt bị nén:** tỉ lệ mắt–miệng / khoảng cách hai khóe mắt, tính so với lúc mở mắt (`face_ratio` trong sự kiện `eyes`). Khung nhắm có tỉ lệ < `LIVENESS_MIN_FACE_RATIO` = **0,87** bị coi là mơ hồ, không tính là chớp mắt (0 = chỉ ghi log).
    * Người thật (log `biometric_20261229_020343.jsonl`, 1 người, 5 lần chớp, 13 khung nhắm): 0,908–0,969 → không khung nào bị chặn.
    * Mô phỏng nghiêng dọc 30–60° trên 58 ảnh: 70 khung bị nhầm là nhắm, chặn 68.
    * Ảnh điện thoại thật cùng log: 0/6 phiên vượt (lúc đó luật còn tắt). Phát lại log qua ngưỡng 0,87: chặn 24/34 khung nhắm giả; 10 khung còn lọt đều lúc đang chờ nhận diện, EAR 0,44–0,65 (chớp thật xuống ≤ 0,13). Vậy luật này **giảm chứ chưa loại hết** rủi ro; lớp `blink_not_by_locked_person` vẫn cần.
    * Lần thử 02:14–02:16 cùng ngày chạy trên bản **chưa khởi động lại** (log ghi `min_face_ratio` 0.0) nên chưa kiểm chứng được luật. Số đo vẫn dùng được: 3 lần chớp thật qua cả 3, tỉ lệ mặt ≥ 0,918; ảnh điện thoại 0/6 phiên vượt, nhưng lúc 02:14:46–50 có cụm khung nhắm giả với tỉ lệ mặt ≈ 1,0 → **chỉ riêng ngưỡng 0,87 là không đủ**.
    * **Thử trước camera với hai luật đã bật, 02:21–02:24 cùng ngày** (log `biometric_20261229_022143.jsonl`, 1 người): người thật vượt 4/4 phiên (2,4–8,5 s), nhắm sâu nhất 0,20 / 0,21 / 0,31 / 0,25 (lần 0,31 sát ngưỡng 0,35), tỉ lệ mặt khung nhắm ≥ 0,939. Ảnh điện thoại 0/5 phiên vượt, nhưng lần này ảnh **không tạo khung nhắm giả nào trong lúc thử thách** → hai luật chưa bị thử thách trực tiếp; bằng chứng chặn vẫn là phát lại log (1/17 → 0/17).
  * Chỉ dẫn đổi thành "Nhắm mắt chậm (~1 giây) rồi mở": 13/14 phiên thật hết giờ có thấy nhắm mắt nhưng không đủ 2 khung liên tiếp (~5 khung/giây).
  * Mẫu quá nhỏ, không dùng để công bố APCER/BPCER.
* **Đã sửa — simulator khóa ESP32 thật:** `esp32_simulator.py send` nay dùng device id riêng `esp32-simulator`; gửi bằng `esp32-as608-01` phải thêm `--force-real-device`.
* **Đã sửa — `requirements.txt` lệch môi trường chạy:** thiếu index của PyTorch (không cài được `torch==2.12.0+cpu`), sai phiên bản numpy/opencv, thiếu `picamera2`, `rpi-libcamera` và công cụ build. Nay khớp 1:1 với `.venv` đang chạy; **chưa thử `make setup` trên máy sạch**.
* **Vận hành:** ngày 23/12 Pi không có mạng 28 phút đến khi cắm dây LAN (wlan0 không kết nối) → giờ sai, mọi lượt quét bị từ chối. Phải cấu hình và thử WiFi/hotspot trước buổi demo.

### 7.3. Căn chỉnh khuôn mặt trước khi nhận diện (2026-12-30, nhánh `feat/face-alignment`)
* **Phát hiện:** khi có người thứ hai (`duong`, 30 ảnh), so ảnh người này với mẫu của `trung` như một người lạ thì **21/30 ảnh ≥ 0,65** (trung vị 0,72) → người chưa đăng ký có thể bị nhận nhầm. Trước đó chỉ có 1 người đăng ký nên không đo được. Lớp vân tay vẫn chặn chấm công hộ.
* **Nguyên nhân:** MobileFaceNet cần mặt đã căn chỉnh theo 5 điểm chuẩn ArcFace, code chỉ cắt khung mặt rồi bóp về 112×112.
* **Đã sửa:** `utils/face_alignment.py` dùng landmark MediaPipe mà bước chớp mắt đã tính trên cùng khung hình (không chạy thêm mô hình). Không có landmark tin cậy → không nhận diện khung đó. Ngưỡng 0,65 **giữ nguyên**. Mẫu ghi cờ `aligned`; mẫu khác chế độ bị bỏ qua (fail-closed). Quay về cách cũ: `FACE_ALIGNMENT_ENABLED=0`, chạy `tools/build_embeddings.py`, khởi động lại.
* **Đo trên ảnh đăng ký (2 người, mỗi người 30 ảnh):**

| | Cắt khung (cũ) | Căn chỉnh |
|---|---|---|
| Người lạ vượt 0,65 (hai chiều) | 21/30 và 21/30 | 0/28 và 0/30 |
| Độ giống chéo cao nhất | 0,78 | 0,43 |
| Độ giống với chính mình, thấp nhất (leave-one-out) | 0,79 | 0,875 |

* Ảnh cũ bị bóp vuông được trả lại tỉ lệ 1,32 (trung vị cao/rộng khung mặt trong log); `collect_faces.py` nay lưu ảnh đúng tỉ lệ, độ phân giải gốc.
* **Giới hạn:** mới 2 người; mỗi người một buổi chụp, một điều kiện sáng; ảnh đo và ảnh mẫu cùng buổi. Ảnh nghiêng với cách mới **chưa thử**.
* **Thử trước camera 2026-12-30, 21:53–22:24** (2 người, log `logs/measurements/20261230/biometric_20261230_215320.jsonl` và `..._221739.jsonl`; người dùng chốt dừng test ở đây, số lượt ít hơn kế hoạch):
  * Người thật: 20 phiên vượt (`duong` 11, `trung` 9), 0 phiên hết giờ, 5 phiên bị hủy do di chuyển. Thời gian chớp mắt trung vị 3,9 s, dài nhất 11,5 s, 14/20 phiên ≤ 6 s (chớp quá nhanh chỉ được 1 khung nhắm thì phải làm lại).
  * Nhận diện sau khi khóa danh tính: 534 lần, đúng 531, `unknown` 3, nhầm sang người kia 0.
  * Chấm công đúng người: 2/2 (mỗi người 1). Mặt người này + vân tay người kia: chặn 4/4 (`trung` + vân tay `duong` 3, ngược lại 1). Ngón chưa đăng ký: 1/1 báo `fingerprint_no_match`. Hai lượt `fingerprint_no_match` khác là ngón đã đăng ký đặt chưa tốt, quét lại thì được.
  * Ảnh `trung` trên điện thoại: 0/4 phiên vượt. Trong đó 1 lượt tráo đủ bước (ảnh → `duong` chớp mắt → ảnh): phiên bị hủy khi đổi người, `duong` vượt với đúng tên mình, ảnh giơ lại bị hủy tiếp.
  * Hai người cùng đứng trước camera ~40 s: không thử thách nào bắt đầu được.
  * Trong lúc thử thách: 5,2 FPS; phát hiện mặt 301 ms, liveness 46 ms, nhận diện 83 ms; `/api/log` trung vị 30 ms (9 lượt).
  * **Chưa thử được:** luật `blink_not_by_locked_person` với người thứ hai (lượt tráo bị chặn sớm hơn vì khung mặt nhảy hoặc có hai mặt), ảnh nghiêng với cách căn chỉnh mới.

### 7.4. Cảnh báo trên dashboard (2026-12-30, nhánh `feat/face-alignment`)
* `services/alert_service.py` giữ 30 cảnh báo gần nhất trong RAM (khởi động lại là mất, nhưng mỗi cảnh báo được ghi vào log JSONL, sự kiện `alert`); `GET /api/alerts/recent`. Dashboard hỏi mỗi giây: thông báo nổi tự ẩn sau 8–15 s và khối "Cảnh Báo Gần Đây". Cảnh báo **chỉ để hiển thị**, không đổi quyết định liveness, nhận diện hay chấm công.
* **Nghi gian lận (đỏ):** chấm công hộ (`face_mismatch`), người nhắm mắt không khớp người đã khóa, đổi người giữa phiên, hết giờ mà không nhắm mắt lần nào (nghi ảnh tĩnh), yêu cầu phát lại, sai chữ ký hoặc thiết bị lạ.
* **Cảnh báo (vàng):** chớp mắt chưa đạt, không nhận ra mặt ≥ 3 s, nhiều mặt ≥ 1 s, vân tay không khớp, ID chưa gán tên, quét khi chưa có mặt hoặc chưa chớp mắt, giờ ESP32 lệch, lỗi camera.
* **Căn cứ chọn dấu hiệu "nghi ảnh tĩnh":** log 29/12 có 12 phiên hết giờ: 8 phiên ảnh đều **không có khung nhắm mắt nào**, 4 phiên người thật đều có 1–3 khung. Số khung nghiêng (`face_ratio` < 0,87) bị loại vì không tách được hai nhóm. Người thật đứng yên không chớp mắt 12 s vẫn bị báo, nên câu chữ là "nghi".
* **LCD và lỗi đăng ký (2026-12-31, cần nạp lại ESP32):**
  * Lúc rảnh, ESP32 hỏi `GET /api/alerts/lcd` mỗi 2 s và hiện cảnh báo khuôn mặt mới nhất (cũ hơn 10 s thì bỏ qua). Chữ do Pi gửi (`AlertType.lcd`, 2 dòng × 16 ký tự, không có tên người) → đổi câu chữ không cần nạp lại. Nghi gian lận thì nháy đèn nền 2 lần. Pi không trả lời → hỏi lại sau 15 s, timeout 0,5 s.
  * `face_mismatch` trên LCD đổi từ "Mat khong khop / Tu choi" thành "! NGHI GIAN LAN / Mat khong khop".
  * Đăng ký vân tay lỗi → ESP32 gửi `POST /api/enroll-failed` (ký HMAC, chung `sequence` với `/api/log`) → dashboard hiện "Đăng ký vân tay lỗi". Chỉ gửi một lần; mất mạng thì chỉ LCD hiện.
  * Đã biên dịch cả hai môi trường `local` và `era` trên Pi; **chưa chạy trên ESP32 thật**.

---

## 8. Kế Hoạch Kiểm Thử Tự Động Toàn Diện (Verification Plan)

### 8.1. Bộ Kiểm Thử Tự Động (Automated Test Suite)
Chạy tự động thông qua lệnh `make test` (hoặc `python manage.py test`). Trước khi có `manage.py`: `./.venv/bin/python -m unittest discover -s tests`.

0. **Đã có:** `test_recognition_scoring.py` (top-k, định dạng embeddings, lọc đồng thuận), `test_identity_state_service.py`, `test_image_utils.py`, `test_anti_spoofing_service.py`.

1. **Unit Test State Machine & Tracking (`tests/test_state_machine.py`):**
   * Test mất khuôn mặt quá $0.6\text{s}$ $\rightarrow$ snapshot chuyển về invalid.
   * Test xuất hiện 2 khuôn mặt $\rightarrow$ từ chối `MULTIPLE_FACES_REJECTED`.
   * Test hoán đổi vị trí đột ngột ($\text{IoU} < 0.4$) $\rightarrow$ phiên bị reset và bầu chọn lại.
   * Test đổi người tại cùng vị trí $\rightarrow$ phát hiện đổi `person_id`, reset ngay lập tức.
   * Test liveness chưa `PASSED` $\rightarrow$ identity không được công bố, `/api/log` từ chối.
   * Test chuỗi chớp mắt giả lập (mở/nhắm/mở theo frame) $\rightarrow$ `PASSED` đúng số lần; timeout 12s $\rightarrow$ reset.
   * Test hết TTL sau `PASSED` hoặc đứt track $\rightarrow$ snapshot invalid.

2. **Golden Model Inference Test (`tests/test_golden_model.py`):**
   * Chạy `mobilefacenet.tflite` trên `golden_face_112x112.png`.
   * Xác nhận embedding (sau L2) khớp tham chiếu $\pm 10^{-4}$; SHA-256 model khớp `models/manifest.json`.

3. **Integration Test API & Idempotency (`tests/test_api_log.py`):**
   * Test HMAC-SHA256: Sai secret, sai device_id $\rightarrow$ 401 Unauthorized; lệch giờ $>30\text{s}$ $\rightarrow$ 401.
   * Test Quay Lại Boot ID Cũ: Gửi request với boot_id đã từng xuất hiện trước đó $\rightarrow$ 401 Unauthorized (bị chặn bởi `device_boot_sessions`).
   * Test ESP32 Reboot Hợp Lệ: Gửi với `boot_id` mới chưa từng có $\rightarrow$ reset sequence về 1 thành công.
   * Test Idempotency Retry: Gửi lặp lại cùng `event_id` nhưng với `sequence` tăng $\rightarrow$ nhận HTTP 200 kèm `X-Idempotent-Replay: true`, kiểm tra DB chỉ có đúng 1 bản ghi điểm danh.
   * Test Hai Request Đồng Thời: 2 request cùng sequence hoặc cùng event_id đến song song $\rightarrow$ đúng 1 request được ghi, request còn lại nhận response idempotency, không crash DB.
   * Test Crash Giữa Chừng: Giả lập lỗi giữa bước update sequence và insert event $\rightarrow$ transaction rollback sạch.

4. **Database Migration & WAL Safe Backup Test (`tests/test_migrations.py`):**
   * Khởi tạo file SQLite cũ chứa dữ liệu mẫu và đang có dirty pages trên file `-wal`.
   * Chạy backup qua SQLite Online Backup API $\rightarrow$ xác minh file backup nguyên vẹn.
   * Chạy migration Table Rebuild $\rightarrow$ xác minh schema mới có đầy đủ ràng buộc `NOT NULL`, các index tạo đủ, dữ liệu cũ giữ nguyên vẹn.
   * Test Migration Gián Đoạn: Giả lập crash giữa chừng $\rightarrow$ rollback giao dịch, DB không bị hỏng cấu trúc.

5. **Load & Concurrency Test (`tests/test_concurrency.py`):**
   * Chạy 2 luồng đọc stream MJPEG liên tục song song với tải $500$ requests gửi tới `/api/log`.
   * Đo đạc độ trễ P99 thực nghiệm $\le 350\text{ms}$.
   * Đảm bảo không xảy ra lỗi `sqlite3.OperationalError: database is locked`.

### 8.2. Nghiệm Thu Thực Địa (PAD & 2FA Validation)
* **Thực hiện kiểm thử PAD Benchmark:**
  * 100 lượt tấn công độc lập (Print + Screen Replay): Xác nhận chính xác **$0$ lượt lọt** (đáp ứng APCER $\le 3\%$).
  * 150 lượt người thật độc lập qua 3 điều kiện ánh sáng: Xác nhận chính xác **$0$ lượt bị từ chối nhầm** (đáp ứng BPCER $\le 2\%$).
* **Thực hiện kiểm thử 2FA:**
  * Xác thực thành công khi người thật đứng trước camera và quét đúng vân tay trong vòng 3 giây.
  * Từ chối khi người A đứng trước camera nhưng quét vân tay của người B (báo `face_mismatch`).
  * Từ chối khi người A rời đi và người B quét vân tay sau 1 giây (báo `face_not_ready`).

### 8.3. Kiểm Thử Hệ Thống Toàn Diện Trên Mô Hình Thực Tế (Step 8)
Mục tiêu: chứng minh **toàn bộ luồng chấm công** chạy đúng trên phần cứng thật — từ lúc cấp điện, qua cảm biến/camera, mạng, firmware ESP32, server Flask, SQLite đến dashboard — kể cả khi có sự cố. Khác Mục 8.1 (test tự động, giả lập) và 8.2 (độ chính xác PAD/2FA), mục này kiểm tra **tích hợp và vận hành**.

**Điều kiện tiên quyết:** Step 5b xong (systemd); AS608 đã đăng ký lại mẫu sạch; ≥ 2 người đã đăng ký khuôn mặt + vân tay (A, B) và 1 người lạ (C); router dùng cho demo; đồng hồ bấm giờ / quay video màn hình để đo thời gian.

**Phiếu ghi nhận (mỗi test case):** mã TC, ngày giờ, commit firmware (repo IOT) + commit app, người thực hiện, kết quả Đạt/Không đạt, bằng chứng (log Serial ESP32, `journalctl -u face-attendance`, file `logs/biometric_*.jsonl`, `id` bản ghi SQLite, ảnh LCD/dashboard). Lỗi phát hiện → ghi issue, sửa, chạy lại TC đó và các TC liên quan.

#### Nhóm A — Khởi động & hạ tầng
| TC | Kịch bản | Kết quả mong đợi |
|---|---|---|
| A1 | Cấp điện đồng thời Pi + ESP32 (khởi động lạnh) | App tự chạy (systemd); ESP32: AS608 OK → WiFi → NTP → tìm thấy Pi; LCD về màn hình chờ. Đo thời gian đến khi điểm danh được (mục tiêu ≤ 90 s) |
| A2 | Bật ESP32 trước, Pi sau 60 s | ESP32 báo "Loi ket noi Pi" khi quét lúc Pi chưa lên; tự kết nối được khi Pi sẵn sàng, không cần reset ESP32 |
| A3 | Bật Pi trước, ESP32 sau | Lần quét đầu tiên thành công; Pi chấp nhận boot id mới, sequence bắt đầu từ 1 |
| A4 | Dòng khởi động trong journal | Có dòng tóm tắt cấu hình; liveness = bật; số template khớp; thiết bị `esp32-as608-01` đã đăng ký |
| A5 | Nguồn: Pi chạy 30 phút với camera + inference | `vcgencmd get_throttled` = `0x0` (không sụt áp/quá nhiệt); ghi nhiệt độ CPU tối đa |

#### Nhóm B — Phần cứng
| TC | Kịch bản | Kết quả mong đợi |
|---|---|---|
| B1 | Camera: dashboard hiển thị stream, khung mặt đúng vị trí | FPS ≥ 5 (đo 2026-11-28: 5.7) |
| B2 | AS608: mỗi ngón đã đăng ký quét 20 lần | Tỉ lệ khớp đúng ghi theo ID; mục tiêu ≥ 90% (hiện 1/14 trước khi đăng ký lại) |
| B3 | AS608: ngón chưa đăng ký quét 20 lần | 0 lần khớp nhầm ID khác (`confidence` < 60 bị bỏ qua) |
| B4 | Đăng ký vân tay bằng lệnh `enroll` và bằng giữ nút BOOT 3 s | Lưu đúng ID trống; từ chối ngón đã có; LCD hướng dẫn đủ bước |
| B5 | LCD hiển thị mọi trạng thái (bảng nhóm D) | Chữ không bị cắt sai/nhảy dòng, giữ đủ thời gian đọc |
| B6 | Rút dây AS608 khi đang chạy, cắm lại | ESP32 không treo; báo lỗi cảm biến; hoạt động lại sau khi cắm (hoặc ghi nhận cần reset) |

#### Nhóm C — Mạng, thời gian & sự cố
| TC | Kịch bản | Kết quả mong đợi |
|---|---|---|
| C1 | Tắt WiFi router 60 s rồi bật lại | ESP32 báo "Mat WiFi", tự kết nối lại; Pi lấy lại IP; điểm danh được trong ≤ 60 s sau khi mạng về |
| C2 | Router không có internet (chỉ LAN) | NTP qua Pi (chrony) vẫn đồng bộ; điểm danh bình thường |
| C3 | mDNS bị chặn / Pi đổi tên | ESP32 dùng `PI_FALLBACK_IP`; vẫn điểm danh được |
| C4 | Pi đổi IP (DHCP) | Ghi nhận hành vi: mDNS tìm lại được; nếu không → lý do cần DHCP reservation |
| C5 | `systemctl restart face-attendance` trong khi ESP32 đang gửi | ESP32 thử lại (cùng `event_id`), không tạo bản ghi trùng; camera mở lại được |
| C6 | `kill -9` tiến trình app | systemd khởi động lại sau ~5 s; DB không hỏng (`PRAGMA integrity_check` = ok) |
| C7 | Reset ESP32 giữa chừng (nút EN) | Boot id mới được chấp nhận; boot id cũ bị từ chối nếu phát lại |
| C8 | Ngắt mạng ngay sau khi Pi nhận request (rút cáp Pi) | ESP32 gửi lại cùng `event_id` → Pi trả kết quả cũ (`X-Idempotent-Replay`), DB chỉ 1 bản ghi |
| C9 | Mất điện đột ngột Pi khi đang ghi (làm 1 lần, đã backup thẻ nhớ) | Pi khởi động lại được; SQLite toàn vẹn; bản ghi đã báo thành công trước đó còn nguyên |

#### Nhóm D — Luồng chấm công (mỗi kịch bản ≥ 5 lần)
| TC | Kịch bản | Status mong đợi | LCD |
|---|---|---|---|
| D1 | A trước camera, chớp mắt → `PASSED`, quét vân tay A trong 3 s | `attendance_recorded` | Diem danh OK / tên |
| D2 | Lặp lại D1 trong vòng 60 s | `attendance_already_recorded` | Da diem danh |
| D3 | Không ai trước camera, quét vân tay A | `face_not_ready` | Nhin vao camera |
| D4 | A trước camera nhưng chưa chớp mắt, quét vân tay A | `liveness_not_passed` | Chop mat truoc |
| D5 | A `PASSED`, rời khỏi khung hình, quét sau 1 s / sau 3 s | `face_not_ready` | Nhin vao camera |
| D6 | A `PASSED`, quét vân tay B | `face_mismatch` | ! NGHI GIAN LAN / Mat khong khop |
| D7 | Người lạ C trước camera, quét vân tay A | `face_unknown` hoặc thử thách không bắt đầu → `face_not_ready`/`liveness_not_passed` | Từ chối |
| D8 | A `PASSED`, quét ngón chưa đăng ký | `fingerprint_no_match` | Van tay khong khop |
| D9 | A `PASSED`, quét ngón có trên AS608 nhưng chưa gán người trên Pi | `unknown_fingerprint_id` | Van tay chua gan |
| D10 | A và B cùng trong khung hình, A quét | Từ chối (nhiều mặt), không ghi bản ghi |
| D11 | Đổi người trong lúc `CHALLENGE` (A chớp mắt, B bước vào thay) | Phiên bị hủy, không `PASSED` cho B |
| D12 | Quét cùng ngón 2 lần liên tiếp < 2 s | Lần 2: "Vua quet xong", không gửi request |
| D13 | Chuỗi thực tế: 5 người lần lượt điểm danh liên tục | Đủ 5 bản ghi đúng người, không lẫn identity giữa các lượt |

#### Nhóm E — Bảo mật trên mô hình thực tế
| TC | Kịch bản | Kết quả mong đợi |
|---|---|---|
| E1 | Ảnh in khuôn mặt A + vân tay A | Không `PASSED` → không ghi bản ghi |
| E2 | Video khuôn mặt A có chớp mắt trên điện thoại + vân tay A | Ghi nhận kết quả (rủi ro tồn dư đã chấp nhận — Mục 1.1); thống kê theo 8.2 |
| E3 | Máy khác trong LAN gửi `/api/log` sai secret (`esp32_simulator.py` với secret giả) | 401 `bad_signature`, không ghi bản ghi |
| E4 | Bắt gói request thật (Wireshark/tcpdump) và phát lại | 401 `sequence_replay` |
| E5 | Lệch giờ: ESP32 không có NTP (chặn NTP) | ESP32 không gửi ("Chua dong bo gio") hoặc Pi trả 401 `timestamp_out_of_window` |
| E6 | Dashboard truy cập từ máy khác trong LAN | Ghi nhận: hiện chưa có đăng nhập (tồn đọng) |

#### Nhóm F — Dữ liệu & dashboard
| TC | Kịch bản | Kết quả mong đợi |
|---|---|---|
| F1 | Sau mỗi D1 | Bản ghi có `person_id`, `fingerprint_id`, `face_similarity`, `liveness_status=PASSED`, `face_session_id`; giờ đúng múi ICT |
| F2 | Dashboard | Bảng lịch sử + số liệu tóm tắt cập nhật ≤ 5 s sau khi LCD báo OK |
| F3 | Đối chiếu | Số `attendance_recorded` trong log Serial = số bản ghi mới trong DB = số dòng mới trên dashboard |
| F4 | Mọi request bị từ chối | Có dòng trong `fingerprint_events` với đúng `decision_status`; không có bản ghi điểm danh |
| F5 | Xuất Excel (Mục 9) khoảng ngày chứa các lượt D1–D13 | Mở được bằng Excel/LibreOffice; số dòng sheet "Chấm công" = số bản ghi DB trong khoảng; giờ vào/ra trong "Tổng hợp" đúng |

#### Nhóm G — Hiệu năng & độ bền
| TC | Kịch bản | Chỉ số / mục tiêu |
|---|---|---|
| G1 | Thời gian từ lúc đặt ngón đến khi LCD có kết quả | P95 ≤ 3 s |
| G2 | Thời gian một lượt điểm danh đầy đủ (bước vào → LCD OK) | Đo trung vị + P95; mục tiêu P95 ≤ 15 s |
| G3 | Thời gian vượt thử thách chớp mắt | P95 ≤ 6 s (Mục 1.2) |
| G4 | Chạy liên tục 2 giờ, điểm danh mỗi 2–5 phút | Không crash/khởi động lại; RAM tiến trình không tăng liên tục; FPS không giảm; dung lượng log trong giới hạn 6.3 |
| G5 | 3 điều kiện ánh sáng (sáng, đèn phòng, ngược sáng) × D1 | Tỉ lệ đạt theo từng điều kiện; ghi lại điều kiện thất bại |

**Tiêu chí nghiệm thu Step 8:** toàn bộ nhóm A, C, D, F đạt; nhóm B đạt mục tiêu tỉ lệ khớp; nhóm E đạt trừ các rủi ro tồn dư đã chấp nhận (E2, E6) có ghi rõ trong báo cáo; nhóm G có số liệu đo thật. Kết quả tổng hợp thành bảng (TC, số lần, đạt/không đạt, chỉ số) để đưa vào slide/báo cáo.

### 8.4. Đo Đạc Hiệu Năng & Đánh Giá Thực Nghiệm (Step 9)
Mục tiêu: có **số liệu đo thật, lặp lại được** cho 4 nhóm chỉ số — độ chính xác, độ trễ xử lý (latency), mức tiêu thụ tài nguyên (CPU/RAM/nhiệt), độ ổn định — để đánh giá hệ thống và đưa vào báo cáo. Nguyên tắc: đo trước khi tối ưu; mỗi con số ghi kèm số mẫu `n`, điều kiện đo và commit.

#### 8.4.1. Môi trường đo chuẩn
* Ghi lại cho mỗi đợt đo: phần cứng (Raspberry Pi 4, 4 nhân, RAM 8 GB; ESP32 DevKit v1; AS608; camera), phiên bản OS/kernel, commit app + firmware, dòng cấu hình lúc khởi động (`start` event trong JSONL), độ phân giải camera, nhiệt độ phòng, điều kiện ánh sáng, nguồn cấp, khoảng cách người–camera.
* App chạy qua systemd (Step 5b), không mở thêm chương trình nặng trên Pi; SSH chỉ để đọc log.
* **Baseline hiện có (log 2026-11-28 12:45, n=31 mẫu perf):** FPS TB 5.73; detector YOLO TB 322.7 ms; recognition TB 79.2 ms; liveness 52–57 ms khi đang thử thách. → **Nút thắt là detector**, không phải liveness.

#### 8.4.2. Độ chính xác
| Thành phần | Chỉ số | Cách đo | Mục tiêu đề xuất |
|---|---|---|---|
| Nhận diện khuôn mặt | TAR/FRR, FAR tại ngưỡng 0.65; rank-1; EER + đường ROC/DET | Offline: tập ảnh leave-one-out (Step 1) quét ngưỡng 0.40–0.90. Live: ≥ 3 người × 3 điều kiện ánh sáng × 20 lượt (genuine) + người lạ × 50 lượt (impostor) | FAR = 0 trên tập đo; FRR ≤ 5% |
| Vân tay AS608 | FRR, FAR, phân bố `confidence` | ≥ 20 lần/ngón đã đăng ký; ≥ 50 lần ngón lạ | FRR ≤ 10%, FAR = 0 |
| Liveness chớp mắt | BPCER, APCER (ảnh in, video), thời gian vượt thử thách | Theo Mục 8.2 | APCER ≤ 3% (ảnh in), BPCER ≤ 2% |
| 2FA toàn luồng | Ma trận nhầm lẫn: status mong đợi × status thực tế trên các kịch bản nhóm D (8.3) | Mỗi kịch bản ≥ 5 lần | Đúng 100% với kịch bản từ chối; tỉ lệ chấp nhận đúng ≥ 90% |

* Thống kê: tỉ lệ báo kèm **khoảng tin cậy 95% Wilson**; khi 0 lỗi trên `n` lượt, cận trên ≈ 3/n ("quy tắc số 3" — 0/100 ⇒ ≤ 3%). Lượt đo phải độc lập (Mục 1.2): mỗi lượt bước ra khỏi khung hình và bắt đầu phiên mới.

#### 8.4.3. Độ trễ xử lý (latency)
Đo theo từng chặng để biết thời gian mất ở đâu; mỗi chặng báo `n`, trung bình, trung vị, P95, P99, max.

| Chặng | Nơi đo | Hiện có? | Mục tiêu đề xuất |
|---|---|---|---|
| Xử lý một frame: detector / recognition / liveness / tổng; FPS | event `perf` trong JSONL | Có | FPS ≥ 5; liveness ≤ 35 ms (Mục 1.2) |
| ESP32: đặt ngón → AS608 trả kết quả tìm kiếm | Serial `[TIME] sensor=` | Có | ghi nhận |
| ESP32: thời gian khứ hồi HTTP `/api/log` (gồm mDNS lần đầu) | Serial `[TIME] post=` / `resolve=` | Có | P95 ≤ 300 ms |
| Server: xử lý `/api/log` (HMAC + transaction SQLite) | event `api_log` → `duration_ms` | Có | P95 ≤ 100 ms |
| Đặt ngón → LCD có kết quả | Serial `[TIME] total=` (+ quay video nếu cần) | Có | P95 ≤ 3 s (TC G1) |
| Bước vào khung hình → `PASSED` → LCD OK | JSONL + quay video | Một phần | P95 ≤ 15 s (TC G2) |
| Độ trễ stream MJPEG lên dashboard | chụp đồng hồ trên màn hình cùng stream | **Chưa** | ghi nhận |
| Tải: 500 request `/api/log` song song stream (8.1 mục 5) | `esp32_simulator.py` | Chưa | P99 ≤ 350 ms |

#### 8.4.4. Tiêu thụ tài nguyên (CPU / RAM / nhiệt / điện)
* **Pi:** `tools/resource_monitor.py` (dùng `psutil`, đã có trong venv) lấy mẫu mỗi 1 s ra CSV: CPU% của tiến trình app và từng nhân, RSS + số thread, RAM khả dụng hệ thống, nhiệt độ CPU (`/sys/class/thermal/thermal_zone0/temp`), xung nhịp, cờ `vcgencmd get_throttled`, dung lượng thẻ nhớ trống.
* **ESP32:** `ESP.getFreeHeap()` / `ESP.getMinFreeHeap()` và RSSI WiFi trong lệnh `status` và in định kỳ ra Serial.
* **Kịch bản đo (mỗi kịch bản ≥ 5 phút):** (1) chờ, không có mặt; (2) 1 mặt đứng yên; (3) đang thử thách liveness; (4) dashboard mở trên 0 / 1 / 3 trình duyệt; (5) tải `/api/log` từ simulator.
* **Mục tiêu đề xuất:** CPU trung bình hệ thống ≤ 80% (còn dư); không throttling; nhiệt CPU < 80 °C; RSS ổn định (không tăng theo thời gian); ESP32 min free heap không giảm dần.
* Tùy chọn: đo dòng/công suất bằng USB power meter (Pi và ESP32 riêng) để ước tính điện năng.

#### 8.4.5. Độ ổn định
* **Soak test:** chạy liên tục 8 giờ (nếu được 24 giờ), điểm danh định kỳ (người thật hoặc simulator mỗi 2–5 phút) kèm `resource_monitor.py`.
* **Chỉ số:** số lần crash / tự khởi động lại (`systemctl show -p NRestarts`), độ dốc RAM (MB/giờ, nghi rò rỉ nếu tăng đều), FPS đầu vs cuối, số dòng `ERROR` trong journal, tỉ lệ lỗi HTTP phía ESP32, số lần mất/kết nối lại WiFi và thời gian kết nối lại, tăng trưởng dung lượng SQLite + log.
* **Độ bền phiên liveness:** thời gian giữ `PASSED` trước khi bị hủy và lý do hủy (IoU / mất mặt / timeout / trần 20 s), phân bố IoU giữa hai lần detector trong lúc người dùng quét vân tay (xem tồn đọng Step 3). Tỉ lệ lượt điểm danh phải làm lại thử thách vì phiên bị hủy.
* **Khả năng phục hồi:** thời gian khôi phục (MTTR) đo từ các TC nhóm C (8.3): mất WiFi, restart app, reset ESP32, mất điện.
* **Lặp lại:** các phép đo chính (latency, CPU) chạy 3 lần ở 3 thời điểm; báo độ lệch giữa các lần.

#### 8.4.6. Công cụ cần bổ sung trước khi đo
1. ✅ `tools/resource_monitor.py` → CSV tài nguyên (8.4.4). Throttle flags (`vcgencmd`) cần root → thay bằng cảnh báo sụt áp `hwmon/rpi_volt`, nhiệt độ và xung nhịp CPU.
2. ✅ Thêm `duration_ms` vào event `api_log` (server). Thêm: lý do hủy phiên liveness (`iou_jump` kèm IoU, `challenge_timeout`, `session_cap`, `no_face`, `multiple_faces`, `invalidated`).
3. ✅ Firmware (nhánh `feat/firmware-timing`): mỗi lần quét in `[TIME] event=… id=… sensor=… resolve=… post=… http=… total=… tries=… code=… status=…` (`event` trùng `event_id` trong JSONL của Pi để ghép hai phía; `status=local_*` khi ESP32 tự chặn: cooldown / chưa có giờ / mất WiFi); mỗi 60 s in `[HEALTH] up=… heap=… min_heap=… max_block=… rssi=… wifi=… drops=… scans=… seq=… ntp=…`; lệnh `status` có thêm dòng heap. `platformio.ini` bật `monitor_filters = time, log2file` → log Serial tự lưu vào `cam bien van tay AI/logs/` (đã gitignore) khi bấm Monitor.
4. ✅ Mở rộng `tools/analyze_biometric_log.py`: P95/P99, xuất CSV.
5. `tools/eval_report.py`: gộp JSONL + CSV tài nguyên + DB → bảng chỉ số so với mục tiêu và biểu đồ (histogram latency, timeline CPU/RAM/nhiệt, ROC nhận diện).

#### 8.4.7. Trình bày kết quả
* Bảng tổng hợp: chỉ số | giá trị đo (n, TB, P95, CI 95%) | mục tiêu | Đạt/Không đạt.
* Biểu đồ: phân bố latency theo chặng, CPU/RAM/nhiệt theo thời gian trong soak test, ROC/DET nhận diện, phân bố `confidence` vân tay.
* Phân tích: nút thắt (hiện là detector YOLO ~323 ms/frame), so sánh trước/sau mỗi tối ưu, giới hạn của phép đo (ít người tham gia, một môi trường), rủi ro tồn dư (video replay — Mục 1.1).

#### 8.4.8. Kết quả các phiên đo

**Phiên 1 — 2026-12-12 20:22–20:31** (app commit `bb00e9e`, firmware PR #6, 1 người, phòng trong nhà, đèn trần). 43 lượt quét gửi lên Pi + 1 lượt ESP32 tự chặn (cooldown). Dữ liệu: `logs/esp32_time_20261212_session1.csv` (chép tay từ Serial), `logs/resources_20261212_202224_session1.csv`, `logs/biometric_20261212_182729.jsonl`.

| Chỉ số | n | Trung vị | P95 | Max | Mục tiêu | Đánh giá |
|---|---|---|---|---|---|---|
| AS608 `sensor` (đặt ngón → kết quả tìm kiếm, gồm đọc lại) | 43 | 1567 ms | 2104 ms | 2171 ms | ghi nhận | chiếm ~89% `total` |
| ESP32 `post` (khứ hồi HTTP) | 43 | 62 ms | 79 ms | 89 ms | P95 ≤ 300 ms | Đạt |
| Server `duration_ms` | 43 | 17 ms | 34 ms | 51 ms | P95 ≤ 100 ms | Đạt |
| Đặt ngón → LCD (`total`) | 43 | 1761 ms | 2294 ms | 2381 ms | P95 ≤ 3 s | Đạt |
| Khóa phiên → `PASSED` (chớp mắt) | 25 | 3,5 s | 10,9 s | 11,3 s | (TC G2 ≤ 15 s gồm cả bước vào khung) | Đạt sơ bộ |
| FPS khi có người (không người: 7,2) | 106 | 4,9 | — | min 3,9 | ≥ 5 | **Không đạt** (sát ngưỡng) |
| detector / recognition / liveness ms | 106 | 308 / 83 / 47 | 316 / 86 / 58 | — | liveness ≤ 35 ms | liveness **không đạt** |
| CPU service / hệ thống (trên 400% / 100%) | 295 mẫu | TB 200% / 56% | 216% / 60% | 221% / 70% | hệ thống ≤ 80% | Đạt |
| Nhiệt CPU / sụt áp | 295 | TB 42 °C | 43 °C | 44 °C | < 80 °C, không sụt áp | Đạt |
| ESP32 heap trống / thấp nhất | 10 dòng `[HEALTH]` | 232 KB / 226 KB | — | — | không giảm dần | Đạt (phiên ngắn) |

**Độ chính xác vân tay (phát hiện chính):** chỉ 7/43 lượt khớp (16%); trong 32 lượt có mặt đã `PASSED` chỉ 6 lượt khớp (19%) → tỉ lệ từ chối người thật (FRR) ~81–84%, trái với 11/11 ngày 2026-11-30. Confidence khi khớp 54–149 (trung vị ~79; 1 lượt 54 < 60 bị bỏ — **không hạ ngưỡng**). Nhiều lượt chỉ 1/3 lần đọc tới bước tìm kiếm → 2 lần còn lại hỏng ở chụp ảnh / trích đặc trưng mà firmware chưa ghi lý do. Nhận định của người dùng: do đặt ngón chưa đúng vị trí đăng ký. **Hành động:** firmware ghi lý do từng lần đọc (`[AUTH] Lần i/3`, `[TIME] … reads=`), không đăng ký thêm mẫu; phiên 2 chạy lại 20 lượt với đặt ngón đúng.

**Mặt + 2FA:** similarity 0.78–0.89 ở mọi lượt có mặt; mọi quyết định 2FA đúng (vân tay trượt → `fingerprint_no_match`; vân tay khớp nhưng không có mặt → `liveness_not_passed`; không bản ghi sai). Phiên liveness bị hủy 85 lần (59 `iou_jump`, 20 `no_face`, 4 `session_cap`, 2 `challenge_timeout`); 18 lần `iou_jump` xảy ra khi đã `PASSED` (phải chớp lại) nhưng **không lượt nào bị từ chối vì lý do này** — tồn đọng IoU (Step 3) chưa phải nút thắt.

**Phiên 2 — 2026-12-12 21:08–21:17** (firmware PR #7 có `reads=`, đặt ngón đúng vị trí đăng ký và giữ tới khi LCD đổi chữ; không chạy `resource_monitor`). 26 lượt. Dữ liệu: `logs/esp32_time_20261212_session2.csv`.

| Chỉ số | Phiên 1 | Phiên 2 |
|---|---|---|
| Vân tay khớp / tổng lượt | 7/43 (16%) | **22/26 (85%)** |
| Vân tay khớp khi mặt đã `PASSED` | 6/32 (19%) | **22/24 (92%)** |
| Confidence khi khớp (trung vị, min–max) | ~79 (54–149) | **93,5** (61–147) |
| `sensor` trung vị / P95 | 1567 / 2104 ms | 1388 / 1909 ms |
| `total` trung vị / P95 | 1761 / 2294 ms | **1586 / 2219 ms** |
| Server `duration_ms` trung vị / P95 | 17 / 34 ms | 15 / 25 ms |
| Khóa phiên → `PASSED` trung vị / P95 | 3,5 / 10,9 s | 5,1 / 8,4 s |
| FPS khi có người (trung vị) | 4,9 | 4,9 |
| Quyết định 2FA sai | 0 | 0 |

* 2 lượt trượt khi có mặt: lần đọc cuối `low:51`, `low:56` (< 60, **giữ ngưỡng**). 2 lượt không có mặt là chạm nhanh (`…,lifted,lifted`) → từ chối đúng. Lượt đầu sau khởi động `post=318` ms (mDNS 167 ms + kết nối đầu), các lượt sau ~55 ms.
* **Phát hiện:** lần đọc 1 trượt 25/26 lượt (23 `not_found`, 2 `search_err` 0x17 — mã không có trong thư viện Adafruit), lần đọc 2 khớp 21/25. Nguyên nhân: ảnh dùng để phát hiện ngón tay được chụp lúc ngón vừa chạm (mới một phần vân tay) → mỗi lượt mất thêm ~700 ms cho một lần đọc vô ích (lượt duy nhất khớp ở lần 1 có `sensor=699` ms).
* Kết luận: phiên 1 trượt chủ yếu do cách đặt ngón, không phải mẫu đăng ký kém → **không đăng ký thêm mẫu**.

**Phiên 3 — 2026-12-12 22:10–22:18** (firmware PR #8: chờ `FINGER_SETTLE_MS = 300` ms rồi chụp lại trước lần đọc 1; mẫu ID 1 cũ). 31 lượt (seq 34–64; 33 lượt trước đó phần lớn không có mặt → loại). Dữ liệu: `logs/esp32_time_20261212_session3.csv`, `logs/resources_20261212_220636_session3.csv`.
* Lần đọc 1 khớp 16/28 (phiên 2: 1/24) → giả thuyết "ảnh lúc vừa chạm luôn trượt" đúng. Nhưng `sensor` trung vị khi khớp 1358 ms (phiên 2: 1388) — **dự đoán ~1,0 s sai**: phần tốn nhất là AS608 chụp ảnh (~0,3–0,45 s/lần), không phải xử lý ảnh hỏng.
* Khớp khi mặt `PASSED` chỉ 17/28 (61%): 6 lượt lần đọc 1 `low:52–58`, hai lần đọc lại sau đó đều `0x17` (5 lượt) hoặc `lifted`. Suy luận (chưa đối chiếu datasheet): `0x17` = ngón tay không di chuyển giữa hai lần chụp → đọc lại khi ngón nằm yên là vô ích, mỗi lần đặt ngón chỉ cho **một ảnh dùng được**.
* Tài nguyên (12 phút): service TB 194% CPU, hệ thống 51%, nhiệt max 44,8 °C, không sụt áp; FPS khi có người 4,9; server P95 29 ms.

**Phiên 4 — 2026-12-12 22:36–22:40** (cùng firmware PR #8; **xóa và đăng ký lại ID 1**, đặt ngón dứt khoát, đúng tư thế khi chấm công; không chạy `resource_monitor`). 14 lượt, mặt `PASSED` cả 14. Dữ liệu: `logs/esp32_time_20261212_session4.csv`.

| Chỉ số | Phiên 2 | Phiên 3 | **Phiên 4** |
|---|---|---|---|
| Khớp khi mặt `PASSED` | 22/24 (92%) | 17/28 (61%) | **14/14 (100%)** |
| Khớp ngay lần đọc 1 | 1/24 | 16/28 | **14/14** |
| Confidence trung vị (min) | 93,5 (61) | ~84 (52) | **150,5 (85)** |
| Lượt `low` (< 60) | 2 | 6 | **0** |
| `sensor` trung vị | 1388 ms | 1358 ms | **1242 ms** |
| `total` trung vị / P95 / max | 1586 / 2219 / 2309 ms | 1590 / 2991 / 3108 ms | **1437 / 1491 / 1532 ms** |

**Kết luận vân tay:** nguyên nhân gốc là **mẫu đăng ký cũ kém** (ghép từ ảnh chụp lúc ngón vừa chạm), cộng cách đặt ngón (phiên 1). Giữ `FINGER_SETTLE_MS = 300` khi chấm công; **bỏ phương án "nhấc tay đặt lại"** (không cần khi mẫu tốt); ngưỡng 60 giữ nguyên. Đăng ký cũng chờ 300 ms trước mỗi lần chụp (nhánh `feat/enroll-settle`). Giới hạn: phiên 4 chỉ 14 lượt, 1 người, 1 buổi → nên lặp lại vào ngày khác (tay khô/ẩm) trước khi đưa vào báo cáo cuối.

**Quy trình đăng ký vân tay (áp dụng cho mọi người dùng):**
1. Đứng đúng tư thế khi chấm công (trước camera), dùng đúng ngón sẽ chấm công.
2. Serial Monitor: `delete <id>` nếu đăng ký lại, `enroll <id>`; mỗi lần LCD báo "Dat ngon tay"/"Dat lai lan 2" thì **đặt dứt khoát, phẳng, bụng ngón (tâm vân) ở giữa kính**, không chạm nhẹ rồi mới ấn, không lướt ngón; giữ tới khi LCD đổi chữ.
3. Hai lần đặt cùng một vị trí. Lỗi → làm lại `enroll <id>`.
4. ID mới: thêm `<id>: "<person_id>"` vào `FINGERPRINT_PERSON_MAP` trong `config.py` rồi `sudo systemctl restart face-attendance` (nạp vào bảng `fingerprint_mappings`). Xóa hẳn một ID thì phải xóa cả dòng trong DB (bỏ khỏi `config.py` không đủ).
5. Kiểm tra: quét thử 5 lần, `reads=match:…` ngay lần đọc 1 và confidence ≥ ~85; thấp hơn → đăng ký lại.

**Soak test qua đêm (G4, 2026-12-20):** `resources_20261220_010222_soak_overnight.csv` (01:02–06:30, mẫu 10 s, 1966 mẫu, lưu ở `logs/measurements/20261220/`), không tải (không có điểm danh định kỳ).

| Chỉ số | Kết quả |
|---|---|
| Khởi động lại / lỗi | 0 lần; journal không có warning; `/health` OK; DB `integrity_check` ok |
| RAM tiến trình | 550 → 569,7 MB trong 30 phút đầu (lúc có người trước camera), sau đó **đứng yên 5 h** (slope 0,00 MB/h); kiểm tra lại sau 12 h 45 phút chạy liên tục: 569,6 MB → **không rò bộ nhớ**. (`--summarize` báo slope 0,32 MB/h vì hồi quy cả bậc khởi động) |
| CPU tiến trình / hệ thống | TB 142,6 % (P95 144,2 %) / TB 37,2 %; đỉnh > 50 % chỉ trong 01:02–01:51 (đang có thao tác khác trên Pi) |
| FPS | TB 7,14, thấp nhất 5,55 (FPS < 3 chỉ trong 1 phút khởi động 00:55, YOLO warm-up) |
| Nhiệt / sụt áp | tối đa 38 °C; không undervoltage |

**Kết luận G4:** Đạt một phần — ổn định, không rò bộ nhớ khi chạy không tải; còn thiếu kịch bản có điểm danh định kỳ mỗi 2–5 phút (simulator hoặc người thật; nếu dùng simulator thì dùng DB riêng để không lẫn vào dữ liệu chấm công).

---

## 9. Xuất Báo Cáo Chấm Công Ra Excel (Step 10)
Mục tiêu: người quản lý tải file `.xlsx` bảng chấm công theo khoảng ngày (và theo người) trực tiếp từ dashboard, mở được bằng Excel / LibreOffice / Google Sheets, không cần đọc SQLite.

### 9.1. Thư viện & phụ thuộc
* **`XlsxWriter` 3.2.0** để ghi file (thuần Python, `in_memory` — không ghi file tạm ra thẻ nhớ). Đo 2026-12-05 trên Pi khi service đang chạy, 10.000 dòng × 11 cột: openpyxl 9.6–11.2 s (kể cả có `lxml`), openpyxl `write_only` 10.5 s, **XlsxWriter 3.1 s**. `openpyxl` chỉ dùng trong test để đọc lại file.

### 9.2. Giao diện xuất
* **API:** `GET /api/export/attendance.xlsx?from=YYYY-MM-DD&to=YYYY-MM-DD[&person_id=...][&include_events=1]`
  * Mặc định: tháng hiện tại. Kiểm tra tham số: ngày hợp lệ, `from ≤ to`, khoảng tối đa 366 ngày → sai trả 400.
  * Trả `Content-Disposition: attachment; filename="cham_cong_<from>_<to>.xlsx"`, MIME `application/vnd.openxmlformats-officedocument.spreadsheetml.sheet`.
* **Dashboard:** thêm khối "Xuất Excel" gồm chọn từ ngày / đến ngày, chọn người (hoặc tất cả), ô tích "kèm sự kiện vân tay", nút **Tải Excel**.
* **Dòng lệnh (offline, không cần app chạy):** `python manage.py export --from ... --to ... --out file.xlsx` (gộp với `manage.py` của Step 5; trước đó dùng `tools/export_excel.py`).
* Dùng chung một hàm `services/export_service.py` cho cả API và dòng lệnh.

### 9.3. Nội dung file
| Sheet | Nội dung |
|---|---|
| **Chấm công** | Mỗi bản ghi `attendance_records` một dòng: STT, Ngày, Giờ, Mã người (`person_id`), Họ tên (`persons.display_name`), ID vân tay, Độ giống khuôn mặt, Confidence vân tay, Liveness, Trạng thái, Mã phiên (`face_session_id`) |
| **Tổng hợp** | Mỗi người × mỗi ngày: Giờ vào (lượt đầu), Giờ ra (lượt cuối), Số lượt; cuối bảng: tổng số ngày có mặt mỗi người trong khoảng. Tùy chọn: cột **Đi muộn** nếu cấu hình giờ vào ca (`WORK_START`, vd. `08:00`) |
| **Sự kiện vân tay** (khi `include_events=1`) | Toàn bộ `fingerprint_events` trong khoảng, gồm cả lượt bị từ chối: thời điểm nhận, thiết bị, ID vân tay, confidence, quyết định (nhãn tiếng Việt), mã bản ghi điểm danh nếu có — dùng để kiểm tra/kiểm toán |
| **Thông tin** | Khoảng ngày, bộ lọc, thời điểm xuất, tổng số bản ghi, phiên bản app (commit), ghi chú nghĩa các trạng thái |

* **Nhãn trạng thái tiếng Việt:** `attendance_recorded` → "Điểm danh thành công", `face_mismatch` → "Mặt không khớp vân tay", `liveness_not_passed` → "Chưa vượt thử thách chớp mắt", … (một bảng ánh xạ dùng chung với LCD/dashboard).
* **Định dạng:** tiêu đề in đậm, cố định hàng tiêu đề (freeze panes), bật AutoFilter, độ rộng cột vừa nội dung; ngày/giờ ghi bằng **kiểu ngày giờ thật của Excel** (không phải chuỗi) với định dạng `dd/mm/yyyy`, `hh:mm:ss` để lọc/sắp xếp được; độ giống ghi dạng phần trăm. Giờ theo múi ICT (cùng múi với `recorded_at`).

### 9.4. Bảo mật & quyền riêng tư
* **Chống formula injection:** mọi chuỗi ghi bằng `write_string` (không bao giờ là công thức); chuỗi bắt đầu bằng `=`, `+`, `-`, `@`, tab, CR còn có style `quotePrefix` để Excel giữ là văn bản kể cả khi người dùng sửa ô. Có test.
* **Không xuất:** embedding khuôn mặt, ảnh, secret thiết bị, `response_payload` thô, `boot_id`.
* Endpoint chứa dữ liệu cá nhân → **phải nằm sau đăng nhập quản trị** khi tính năng đăng nhập dashboard được làm (hiện là tồn đọng E6); trong lúc chưa có, chỉ chạy trong LAN và ghi rõ rủi ro trong báo cáo.
* Ghi log mỗi lần xuất (thời điểm, khoảng ngày, số dòng, địa chỉ IP người tải).

### 9.5. Hiệu năng
* Truy vấn theo khoảng `recorded_at` / `received_at` dùng index (Mục 5.1 bước 7); tạo file trong bộ nhớ (`BytesIO`), không ghi tạm ra thẻ nhớ.
* Mục tiêu: 10.000 bản ghi xuất ≤ 3 s trên Pi 4, không làm FPS camera giảm rõ rệt (đo theo 8.4.3). **Đo 2026-12-05:** 10.000 bản ghi 4.0 s, 1.000 bản ghi 0.42 s (service chạy song song, load ~3.5). Việc xuất chạy trong luồng Flask cùng tiến trình với xử lý camera (chung GIL) → cần đo FPS trong lúc xuất; nếu giảm rõ, chuyển sang tiến trình con.

### 9.6. Kiểm thử
* Unit test `tests/test_export_service.py`: mở file sinh ra bằng openpyxl, kiểm tra tên sheet, tiêu đề cột, số dòng = số bản ghi trong khoảng, ô ngày/giờ đúng kiểu datetime, lọc theo `person_id`, khoảng rỗng → file chỉ có tiêu đề, tên bắt đầu bằng `=` không thành công thức, tính đúng giờ vào/ra.
* API test: tham số sai → 400; header tải file đúng.
* Thực tế: TC F5 (Mục 8.3) — mở file trên Excel Windows và LibreOffice, tiếng Việt có dấu hiển thị đúng.

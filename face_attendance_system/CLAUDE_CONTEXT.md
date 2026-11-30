# Bối cảnh dự án Face Attendance System

## Mục tiêu

Dự án `face_attendance_system` chạy trên Raspberry Pi 4, dùng để điểm danh bằng khuôn mặt qua camera Pi.

- Camera stream trực tiếp trên web dashboard.
- Phát hiện khuôn mặt bằng YOLO.
- Nhận diện nhân sự bằng MobileFaceNet/embedding.
- Chỉ cho phép nhận diện/điểm danh sau khi xác thực người thật.
- Về sau tích hợp ESP32/fingerprint với bảo mật HMAC, SQLite migration và test đầy đủ.

## Cấu trúc mã nguồn chính

- `app.py`: Khởi tạo Flask, camera, detector, recognition và active liveness.
- `config.py`: Biến môi trường và các ngưỡng nhận diện.
- `services/camera_service.py`: Tích hợp Picamera2.
- `services/frame_processor_service.py`: Pipeline xử lý frame: detect → liveness → recognition → vẽ overlay.
- `services/active_liveness_service.py`: Liveness chủ động bằng thử thách chớp mắt.
- `services/identity_state_service.py`: Lưu trạng thái nhận diện hiện tại.
- `routes/stream_routes.py`: MJPEG stream, `/health`, API biometric/liveness.
- `templates/index.html`: Dashboard web.
- `Plan.md`: Kế hoạch triển khai tổng thể.

## Những phần đã hoàn thành

1. Camera Pi và web stream chạy ổn, khoảng 5–7 FPS.
2. YOLO phát hiện khuôn mặt hoạt động.
3. MobileFaceNet nhận diện cơ bản hoạt động, nhưng độ tương đồng hiện thấy khoảng 0.57–0.66 nên đôi khi vẫn là `unknown`.
4. Đã thử passive anti-spoofing bằng Silent-Face TFLite nhưng model luôn phân loại người thật thành `ReplayAttack` / `SPOOF` (~99.4%). Đã xác minh TFLite khớp output PyTorch upstream, nên đây là giới hạn/domain mismatch của model, không phải lỗi code.
5. Đã chuyển sang active liveness: yêu cầu người dùng chớp mắt ngẫu nhiên 1 hoặc 2 lần.
6. API active liveness hoạt động:
   - `GET /api/liveness/current`
   - `GET /api/biometric/current`
   Khi chớp mắt đúng, API trả `status: "PASSED"`.
7. Dashboard đã hiển thị trạng thái thử thách liveness và polling nhanh hơn (700 ms).
8. Đã sửa lỗi `IdentityStateService` thiếu hàm `reset()`.

## Lệnh chạy hiện tại

```bash
ACTIVE_LIVENESS_ENABLED=1 ./.venv/bin/python app.py
```

Biến tương thích cũ cũng hoạt động:

```bash
ANTISPOOFING_ENABLED=1 ./.venv/bin/python app.py
```

## Luồng hoạt động mong muốn

1. Đưa đúng một khuôn mặt vào camera.
2. UI yêu cầu: “Nhắm rồi mở mắt (n lần)”.
3. Người dùng chớp mắt đủ số lần.
4. Liveness chuyển sang `PASSED`.
5. Trong thời gian `PASSED`, recognition phải ổn định và trả `person_id: "trung"`, `matched: true`.
6. Sau đó mới cho phép điểm danh.

## Đang dừng ở đâu trong kế hoạch

Đang ở giữa phần 2–3 của `Plan.md`:

- Phần model và liveness đã được thử nghiệm.
- Passive anti-spoofing đã loại khỏi luồng chạy vì false-reject toàn bộ người thật.
- Active blink liveness đã chạy được.
- Hiện cần ổn định recognition sau khi liveness `PASSED`.

## Vấn đề cần xử lý ngay

- Sau liveness, màn hình đôi lúc vẫn hiện `unknown 0.66` hoặc dashboard reset về `unknown`.
- Recognition cần nhiều mẫu để ổn định; code đã đổi để chạy recognition mỗi 2 frame khi bật active liveness, nhưng chưa kiểm thử lại đầy đủ sau thay đổi.
- `PASSED` hiện giữ khoảng 3 giây, có thể quá ngắn trong điều kiện FPS 5–7.
- Cần kiểm tra trọn luồng: detect → blink `PASSED` → recognition ổn định → matched → attendance.
- Có thể cần tăng thời gian `PASSED` hoặc tinh chỉnh ngưỡng/logic stable identity, nhưng không nên giảm ngưỡng tùy tiện khi chưa đo dữ liệu thật.

## Các bước tiếp theo theo kế hoạch

1. Hoàn thiện state machine bảo mật: một khuôn mặt, theo dõi IoU, timeout, snapshot identity/liveness, freshness.
2. Ổn định recognition sau `PASSED` và xác minh điểm danh chỉ xảy ra khi identity + liveness hợp lệ.
3. Tích hợp ESP32/fingerprint: HMAC, device secret, boot session, idempotency.
4. SQLite migration/backup.
5. Golden inference test, integration test, load test và kiểm thử PAD thực tế.

## Lưu ý kỹ thuật

- Không dùng lại passive Silent-Face TFLite trong runtime ở thời điểm hiện tại.
- Active blink challenge chỉ chống ảnh tĩnh ở mức cơ bản; không chống chắc chắn video replay có người chớp mắt.
- Ưu tiên sửa từng bước nhỏ, không refactor lớn khi chưa xác minh luồng hiện tại.

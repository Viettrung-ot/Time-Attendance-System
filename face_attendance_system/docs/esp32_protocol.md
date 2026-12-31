# Giao thức ESP32 → Raspberry Pi (`POST /api/log`)

Áp dụng từ Step 4 của Plan.md. Giao thức cũ (`X-Device-Token`) **không còn được chấp nhận**: server trả 401.

## 1. Chuẩn bị secret

Trên Raspberry Pi:

```bash
./.venv/bin/python tools/esp32_simulator.py init
```

Lệnh này tạo file `device_secrets.json`. File đã nằm trong `.gitignore` và có quyền 600. Lệnh cũng in ra `DEVICE_ID` và `DEVICE_SECRET` để nạp vào firmware. Sau đó khởi động lại `app.py`.

Muốn đổi khóa (key rotation), chạy `init --rotate`. Khóa cũ được giữ làm `previous_secret`, nên ESP32 chưa cập nhật vẫn hoạt động. Khi đã nạp khóa mới vào ESP32 thì xóa `previous_secret` trong file JSON.

## 2. Request

| Header | Giá trị |
|---|---|
| `X-Device-ID` | `esp32-as608-01` |
| `X-Timestamp` | Unix epoch (giây, UTC). ESP32 **phải đồng bộ NTP**; lệch > 30 s → 401 |
| `X-Sequence` | Bộ đếm tăng dần, bắt đầu từ 1 sau mỗi lần boot; **mỗi request (kể cả gửi lại) dùng số mới** |
| `X-Boot-ID` | UUIDv4 dạng chữ thường, sinh bằng `esp_fill_random()` khi boot |
| `X-Signature` | hex HMAC-SHA256 |

Body JSON (đúng các byte đã ký):

```json
{"event_id":"3f9a1c2e-7","id":1,"confidence":87,"time":"07:59:30","date":"2026-11-21"}
```

* `event_id`: định danh **một lần quét vân tay**, gồm 1–64 ký tự `[A-Za-z0-9_-]`. Gợi ý: 8 ký tự đầu của boot id + số thứ tự lần quét. Khi gửi lại do lỗi mạng thì **giữ nguyên `event_id`**, nhưng dùng `X-Sequence` mới và ký lại.
* `id`: ID vân tay của AS608. `0` nghĩa là không khớp.

Chuỗi ký (`\n` là ký tự xuống dòng; khóa HMAC là **chuỗi hex của secret**, dùng nguyên từng ký tự làm byte khóa):

```
device_id \n timestamp \n sequence \n boot_id \n raw_body
```

## 3. Response

HTTP 200 kèm JSON. ESP32 hiển thị `name` và dựa vào `matched` / `status`:

| `status` | Ý nghĩa |
|---|---|
| `attendance_recorded` | Mặt + vân tay khớp, liveness đạt → đã ghi điểm danh |
| `attendance_already_recorded` | Khớp, nhưng người này vừa điểm danh trong 60 s |
| `face_not_ready` | Không có mặt trước camera, hoặc mặt chưa được xác nhận trong 3 s gần nhất |
| `liveness_not_passed` | Chưa hoàn thành thử thách chớp mắt |
| `face_unknown` | Mặt không thuộc người đã đăng ký |
| `face_mismatch` | Mặt là người khác với chủ vân tay |
| `fingerprint_no_match` / `unknown_fingerprint_id` | Vân tay không khớp / chưa gán người |

Header `X-Idempotent-Replay: true` cho biết đây là kết quả đã lưu của một `event_id` cũ (gửi lại). Không có bản ghi điểm danh nào được tạo thêm.

Lỗi: 401 `{"error":"unauthorized","reason":...}` với `reason` là một trong `bad_signature`, `timestamp_out_of_window`, `sequence_replay`, `stale_boot_id`, `unknown_device`, `invalid_*`. Ngoài ra có 400 (payload sai) và 503 (server chưa cấu hình secret).

### Hai endpoint phụ

* `GET /api/alerts/lcd` (không cần ký): cảnh báo khuôn mặt mới nhất cho LCD. Không có thì `{"key": null}`.

  ```json
  {"key": "0da9c0c6-4-1", "age": 1.2, "level": "danger", "line1": "! NGHI DUNG ANH", "line2": "Hay chop mat"}
  ```

  `key` đổi khi có cảnh báo mới; `age` tính bằng giây. Chỉ để hiển thị, không dùng để quyết định chấm công.
* `POST /api/enroll-failed`: báo lỗi đăng ký vân tay. Header và chữ ký giống `/api/log`, dùng chung `X-Sequence`. Body: `{"type": "enroll_failed", "enroll_id": 2, "error": "mismatch"}`; mã `error` xem `ENROLL_ERRORS` trong `services/alert_service.py`.

## 4. Code tham chiếu (Arduino core cho ESP32)

```cpp
#include <WiFi.h>
#include <HTTPClient.h>
#include <time.h>
#include "mbedtls/md.h"
#include "esp_random.h"

const char* DEVICE_ID     = "esp32-as608-01";
const char* DEVICE_SECRET = "<64 ký tự hex từ esp32_simulator.py init>";
const char* SERVER_URL    = "http://<IP_RASPBERRY_PI>:5000/api/log";

char bootId[37];
uint32_t sequenceCounter = 0;
uint32_t scanCounter = 0;

void makeBootId() {                       // UUIDv4 từ RNG phần cứng
  uint8_t b[16];
  esp_fill_random(b, sizeof(b));
  b[6] = (b[6] & 0x0F) | 0x40;
  b[8] = (b[8] & 0x3F) | 0x80;
  snprintf(bootId, sizeof(bootId),
    "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
    b[0],b[1],b[2],b[3],b[4],b[5],b[6],b[7],b[8],b[9],b[10],b[11],b[12],b[13],b[14],b[15]);
}

void waitForNtp() {
  configTime(0, 0, "pool.ntp.org", "time.google.com");
  while (time(nullptr) < 1700000000) delay(200);
}

String hmacSha256Hex(const String& message) {
  uint8_t out[32];
  mbedtls_md_context_t ctx;
  mbedtls_md_init(&ctx);
  mbedtls_md_setup(&ctx, mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), 1);
  mbedtls_md_hmac_starts(&ctx, (const uint8_t*)DEVICE_SECRET, strlen(DEVICE_SECRET));
  mbedtls_md_hmac_update(&ctx, (const uint8_t*)message.c_str(), message.length());
  mbedtls_md_hmac_finish(&ctx, out);
  mbedtls_md_free(&ctx);
  char hex[65];
  for (int i = 0; i < 32; i++) sprintf(hex + 2 * i, "%02x", out[i]);
  return String(hex);
}

// Gửi một lần quét; thử lại tối đa 3 lần với CÙNG event_id.
int sendFingerprintEvent(int fingerId, int confidence, String& responseBody) {
  char eventId[32];
  snprintf(eventId, sizeof(eventId), "%.8s-%lu", bootId, (unsigned long)++scanCounter);

  for (int attempt = 0; attempt < 3; attempt++) {
    struct tm t; time_t now = time(nullptr); localtime_r(&now, &t);
    char body[160];
    snprintf(body, sizeof(body),
      "{\"event_id\":\"%s\",\"id\":%d,\"confidence\":%d,\"time\":\"%02d:%02d:%02d\",\"date\":\"%04d-%02d-%02d\"}",
      eventId, fingerId, confidence, t.tm_hour, t.tm_min, t.tm_sec,
      t.tm_year + 1900, t.tm_mon + 1, t.tm_mday);

    String ts  = String((unsigned long)now);
    String seq = String((unsigned long)++sequenceCounter);   // số mới cho mỗi lần gửi
    String toSign = String(DEVICE_ID) + "\n" + ts + "\n" + seq + "\n" + bootId + "\n" + body;

    HTTPClient http;
    http.begin(SERVER_URL);
    http.setTimeout(3000);
    http.addHeader("Content-Type", "application/json");
    http.addHeader("X-Device-ID", DEVICE_ID);
    http.addHeader("X-Timestamp", ts);
    http.addHeader("X-Sequence", seq);
    http.addHeader("X-Boot-ID", bootId);
    http.addHeader("X-Signature", hmacSha256Hex(toSign));
    int code = http.POST((uint8_t*)body, strlen(body));
    if (code > 0) {                       // có phản hồi từ server: không gửi lại
      responseBody = http.getString();
      http.end();
      return code;
    }
    http.end();
    delay(500);                           // lỗi mạng: gửi lại cùng event_id
  }
  return -1;
}

void setup() {
  // ... WiFi.begin(...), khởi tạo AS608 ...
  waitForNtp();
  makeBootId();
}
```

`sequenceCounter` và `bootId` chỉ nằm trong RAM. Sau khi reboot, ESP32 có boot id mới và đếm lại từ 1. Server chấp nhận boot id mới và từ chối mọi boot id cũ.

## 5. Kiểm thử không cần ESP32

```bash
# Một lần: tạo khóa cho thiết bị giả lập (không dùng khóa của ESP32 thật), rồi khởi động lại server
./.venv/bin/python tools/esp32_simulator.py init --device esp32-simulator

./.venv/bin/python tools/esp32_simulator.py send --id 1                 # quét vân tay ID 1
./.venv/bin/python tools/esp32_simulator.py send --id 1 --repeat-event  # gửi lại → X-Idempotent-Replay
./.venv/bin/python tools/esp32_simulator.py send --id 1 --replay        # trùng sequence → 401
./.venv/bin/python tools/esp32_simulator.py send --id 1 --reboot        # boot id mới
./.venv/bin/python tools/esp32_simulator.py send --id 1 --clock-offset 60  # lệch giờ → 401
```

Simulator gửi bằng device id riêng `esp32-simulator`. Server chỉ chấp nhận boot id mới nhất của mỗi thiết bị, nên nếu gửi bằng `esp32-as608-01` thì ESP32 thật sẽ bị 401 `stale_boot_id` cho tới khi reset (phải thêm `--force-real-device` mới gửi được). Sự kiện giả lập vẫn ghi vào database của server đích. Kiểm thử xong nên xóa mục `esp32-simulator` khỏi `device_secrets.json` và khởi động lại server.

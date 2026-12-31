/*************************************************************
  Project: SmartGuard - ESP32 + AS608 fingerprint terminal
           (yếu tố thứ 2 của hệ thống chấm công 2FA trên Raspberry Pi)

  Môi trường build (platformio.ini):
    env:local  USE_ERA=0  chỉ ESP32 <-> Raspberry Pi (mặc định, dùng khi demo)
    env:era    USE_ERA=1  thêm app E-Ra; chỉ gửi TRẠNG THÁI, không gửi ID vân tay

  Giao thức với Pi: face_attendance_system/docs/esp32_protocol.md
    POST http://<pi>:5000/api/log, ký HMAC-SHA256, chống replay
    (timestamp NTP + boot id + sequence), gửi lại cùng event_id khi lỗi mạng.

  Đăng ký vân tay (không cần nạp sketch riêng):
    - Serial Monitor (115200): gõ "enroll" (ID trống đầu tiên) hoặc
      "enroll 5" / "5" (ID cụ thể); "help" để xem lệnh khác.
    - Không cần laptop: giữ nút BOOT (GPIO0) 3 giây -> tự chọn ID trống.
    Mẫu vân tay lưu trong flash của AS608, nạp lại firmware không bị mất.
 *************************************************************/

#include <Arduino.h>
#include "secrets.h"

#ifndef USE_ERA
#define USE_ERA 0
#endif

#if USE_ERA
#ifndef ERA_AUTH_TOKEN
#error "env:era cần ERA_AUTH_TOKEN trong secrets.h"
#endif
#define ERA_DEBUG
#define DEFAULT_MQTT_HOST "mqtt1.eoh.io"
#include <ERa.hpp>
#else
#include <WiFi.h>
#endif

#include <ESPmDNS.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <time.h>
#include <esp_system.h>
#if __has_include(<esp_random.h>)
#include <esp_random.h>
#endif
#include "mbedtls/md.h"
#include <Adafruit_Fingerprint.h>
#include <LiquidCrystal_I2C.h>

// --- CẤU HÌNH TỪ secrets.h ---
#if !defined(DEVICE_ID) || !defined(DEVICE_SECRET)
#error "secrets.h thiếu DEVICE_ID / DEVICE_SECRET (xem include/secrets.example.h)"
#endif
#ifndef PI_FALLBACK_IP
#error "secrets.h thiếu PI_FALLBACK_IP (xem include/secrets.example.h)"
#endif
#ifndef PI_HOSTNAME
#define PI_HOSTNAME "trungpi4"
#endif
#ifndef PI_PORT
#define PI_PORT 5000
#endif
#ifndef TZ_INFO
#define TZ_INFO "ICT-7" // Việt Nam, UTC+7
#endif
#ifndef NTP_SERVER_1
#define NTP_SERVER_1 "pool.ntp.org"
#endif
#ifndef NTP_SERVER_2
#define NTP_SERVER_2 "time.google.com"
#endif
// Chỉ có tác dụng nếu Pi bật chế độ NTP server (chrony "allow"); mặc định Pi
// KHÔNG phát giờ. Pi không có RTC nên khi mất internet cả hai đều không có giờ
// đúng -> ESP32 báo local_no_time và từ chối quét (an toàn). Cần module RTC.
#define NTP_SERVER_3 PI_FALLBACK_IP

static_assert(sizeof(DEVICE_SECRET) - 1 >= 32,
              "DEVICE_SECRET quá ngắn: dán chuỗi 64 ký tự hex từ esp32_simulator.py init");

const char ssid[] = WIFI_SSID;
const char pass[] = WIFI_PASSWORD;

// --- PHẦN CỨNG ---
#define FINGERPRINT_RX_PIN 16
#define FINGERPRINT_TX_PIN 17
#define ENROLL_BUTTON_PIN 0 // nút BOOT trên board DOIT devkit

// --- THÔNG SỐ ---
#define CONFIDENCE_THRESHOLD 60     // độ tin cậy tối thiểu của AS608
#define MAX_RETRY_ATTEMPTS 3        // số lần thử đọc lại khi quét
#define RETRY_DELAY_MS 100
#define FINGER_SETTLE_MS 300       // chờ ngón ép phẳng trước lần chụp đầu (phiên đo 2: ảnh lúc vừa chạm luôn trượt)
#define MAX_FINGER_ID 127           // server chấp nhận ID 0..127 (0 = không khớp)
#define FINGER_POLL_MS 200
#define SAME_ID_COOLDOWN_MS 2000
#define HTTP_ATTEMPTS 3             // gửi lại cùng event_id khi lỗi mạng
#define HTTP_TIMEOUT_MS 3000
#define MDNS_TIMEOUT_MS 1500
#define WIFI_RETRY_MS 10000
#define ENROLL_HOLD_MS 3000
#define ENROLL_STEP_TIMEOUT_MS 15000
#define IDLE_SCREEN_MS 4000
#define HEALTH_LOG_MS 60000        // in dòng [HEALTH] (heap, RSSI) mỗi 60 s
#define ALERT_POLL_MS 2000         // lúc rảnh, hỏi Pi có cảnh báo khuôn mặt mới không
#define ALERT_RETRY_MS 15000       // Pi không trả lời: hỏi thưa lại
#define ALERT_HTTP_TIMEOUT_MS 500  // ngắn, để không làm chậm việc phát hiện ngón tay
#define ALERT_MAX_AGE_S 10         // cảnh báo cũ hơn thì không hiện nữa
#define MIN_VALID_EPOCH 1700000000L // trước thời điểm này = chưa đồng bộ NTP

// --- ĐỐI TƯỢNG ---
LiquidCrystal_I2C lcd(0x27, 16, 2);
HardwareSerial mySerial(2);
Adafruit_Fingerprint finger = Adafruit_Fingerprint(&mySerial);
#if USE_ERA
WiFiClient mbTcpClient;
#endif

// --- TRẠNG THÁI ---
char bootId[37];
uint32_t sequenceCounter = 0;
uint32_t scanCounter = 0;

IPAddress piAddress;
bool piAddressFromMdns = false;
bool piAddressKnown = false;

bool wifiWasConnected = false;
unsigned long lastWifiAttempt = 0;

unsigned long lcdHoldUntil = 0;
unsigned long lastIdleScreen = 0;
uint8_t idleScreenIndex = 0;

unsigned long lastFingerPoll = 0;
uint16_t lastSentId = 0xFFFF;
unsigned long lastSentAt = 0;

unsigned long buttonPressedAt = 0;
unsigned long lastHealthLog = 0;
uint32_t wifiDropCount = 0;      // số lần mất WiFi kể từ khi khởi động
bool buttonFired = false;

unsigned long lastAlertPoll = 0;
unsigned long alertPollInterval = ALERT_POLL_MS;
bool alertPollFailed = false;
String lastAlertKey; // cảnh báo đã xử lý, để không hiện lại

String serialLine;

struct FingerprintAuth
{
  uint16_t id;
  uint16_t confidence;
  bool isValid;
  char reads[64]; // kết quả từng lần đọc, vd "messy,not_found,match:87"
};

struct PiResult
{
  int httpCode;     // <= 0: lỗi mạng
  String status;    // trường "status" của /api/log
  String name;
  String reason;    // lý do khi 401
  bool idempotent;  // X-Idempotent-Replay: true
  String eventId;   // để đối chiếu với log JSONL trên Pi
  uint8_t attempts; // số lần POST đã thử
  unsigned long resolveMs; // tổng thời gian tìm địa chỉ Pi (mDNS)
  unsigned long postMs;    // thời gian POST lần cuối (gửi -> nhận xong phản hồi)
};

// ===================== LCD =====================

String asciiOnly(const String &text)
{
  String out;
  for (size_t i = 0; i < text.length(); i++)
  {
    char c = text[i];
    if (c >= 32 && c <= 126)
      out += c;
  }
  return out;
}

void lcdLine(uint8_t row, const String &text)
{
  String t = asciiOnly(text);
  if (t.length() > 16)
    t = t.substring(0, 16);
  while (t.length() < 16)
    t += ' ';
  lcd.setCursor(0, row);
  lcd.print(t);
}

// holdMs = thời gian giữ thông báo trước khi màn hình chờ hiện lại
void lcdShow(const String &line1, const String &line2, unsigned long holdMs = 3000)
{
  lcdLine(0, line1);
  lcdLine(1, line2);
  lcdHoldUntil = millis() + holdMs;
  lastIdleScreen = millis();
}

// Nghi gian lận: nháy đèn nền 2 lần (~0,5 s) để người đứng gần chú ý.
void lcdShowDanger(const String &line1, const String &line2, unsigned long holdMs = 4000)
{
  lcdShow(line1, line2, holdMs);
  for (int i = 0; i < 2; i++)
  {
    lcd.noBacklight();
    delay(120);
    lcd.backlight();
    delay(120);
  }
}

// ===================== NỀN (WiFi / ERa) =====================

void serviceBackground()
{
#if USE_ERA
  ERa.run();
#endif
}

#if USE_ERA
ERA_CONNECTED()
{
  ERA_LOG(ERA_PSTR("ERa"), ERA_PSTR("Connected!"));
}
ERA_DISCONNECTED()
{
  ERA_LOG(ERA_PSTR("ERa"), ERA_PSTR("Disconnected!"));
}
#endif

void startNetwork()
{
#if USE_ERA
  // ERa tự quản lý kết nối WiFi và tự kết nối lại.
  ERa.setModbusClient(mbTcpClient);
  ERa.setScanWiFi(true);
  ERa.begin(ssid, pass);
#else
  WiFi.mode(WIFI_STA);
  WiFi.setHostname("smartguard-esp32");
  WiFi.setAutoReconnect(true);
  WiFi.begin(ssid, pass);
  lastWifiAttempt = millis();
#endif
  // Múi giờ chỉ ảnh hưởng chuỗi time/date hiển thị; X-Timestamp luôn là UTC.
  configTzTime(TZ_INFO, NTP_SERVER_1, NTP_SERVER_2, NTP_SERVER_3);
}

void maintainNetwork()
{
  bool connected = WiFi.isConnected();
#if !USE_ERA
  if (!connected && millis() - lastWifiAttempt >= WIFI_RETRY_MS)
  {
    Serial.println("[WiFi] Mất kết nối, thử lại...");
    WiFi.reconnect();
    lastWifiAttempt = millis();
  }
#endif
  if (!connected && wifiWasConnected)
    wifiDropCount++;
  if (connected && !wifiWasConnected)
  {
    Serial.printf("[WiFi] Đã kết nối, IP ESP32: %s\n", WiFi.localIP().toString().c_str());
    MDNS.end();
    if (!MDNS.begin("smartguard-esp32"))
      Serial.println("[mDNS] Không khởi động được, sẽ dùng PI_FALLBACK_IP");
    piAddressKnown = false; // mạng mới: tìm lại địa chỉ Pi
  }
  wifiWasConnected = connected;
}

bool timeValid()
{
  return time(nullptr) >= MIN_VALID_EPOCH;
}

// Tìm Pi qua mDNS (PI_HOSTNAME.local), thất bại thì dùng PI_FALLBACK_IP.
IPAddress resolvePi(bool forceRefresh)
{
  if (piAddressKnown && !forceRefresh)
    return piAddress;

  char host[64];
  strncpy(host, PI_HOSTNAME, sizeof(host) - 1);
  host[sizeof(host) - 1] = '\0';
  IPAddress found = MDNS.queryHost(host, MDNS_TIMEOUT_MS);

  if (found != IPAddress(0, 0, 0, 0))
  {
    piAddress = found;
    piAddressFromMdns = true;
  }
  else
  {
    piAddress.fromString(PI_FALLBACK_IP);
    piAddressFromMdns = false;
  }
  piAddressKnown = true;
  Serial.printf("[PI] %s (%s)\n", piAddress.toString().c_str(),
                piAddressFromMdns ? "mDNS" : "IP du phong");
  return piAddress;
}

String piAddressLabel()
{
  if (!piAddressKnown)
    return String("Pi ") + PI_FALLBACK_IP;
  return piAddress.toString();
}

// ===================== GIAO THỨC HMAC =====================

void makeBootId()
{
  uint8_t b[16];
  esp_fill_random(b, sizeof(b));
  b[6] = (b[6] & 0x0F) | 0x40; // UUID version 4
  b[8] = (b[8] & 0x3F) | 0x80; // variant RFC 4122
  snprintf(bootId, sizeof(bootId),
           "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
           b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
           b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
}

String hmacSha256Hex(const String &message)
{
  uint8_t out[32];
  mbedtls_md_context_t ctx;
  mbedtls_md_init(&ctx);
  mbedtls_md_setup(&ctx, mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), 1);
  mbedtls_md_hmac_starts(&ctx, (const uint8_t *)DEVICE_SECRET, strlen(DEVICE_SECRET));
  mbedtls_md_hmac_update(&ctx, (const uint8_t *)message.c_str(), message.length());
  mbedtls_md_hmac_finish(&ctx, out);
  mbedtls_md_free(&ctx);
  char hex[65];
  for (int i = 0; i < 32; i++)
    sprintf(hex + 2 * i, "%02x", out[i]);
  return String(hex);
}

// Chuẩn bị một POST có chữ ký HMAC (chưa gửi); mỗi lần gọi dùng một sequence mới.
bool beginSignedPost(HTTPClient &http, WiFiClient &client, const IPAddress &ip,
                     const char *path, const char *body)
{
  String ts = String((unsigned long)time(nullptr));
  String seq = String((unsigned long)++sequenceCounter);
  String toSign = String(DEVICE_ID) + "\n" + ts + "\n" + seq + "\n" + bootId + "\n" + body;

  http.setConnectTimeout(HTTP_TIMEOUT_MS);
  http.setTimeout(HTTP_TIMEOUT_MS);
  if (!http.begin(client, ip.toString(), PI_PORT, path))
    return false;
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-ID", DEVICE_ID);
  http.addHeader("X-Timestamp", ts);
  http.addHeader("X-Sequence", seq);
  http.addHeader("X-Boot-ID", bootId);
  http.addHeader("X-Signature", hmacSha256Hex(toSign));
  return true;
}

// Gửi một lần quét. Lỗi mạng -> gửi lại với CÙNG event_id, sequence mới.
PiResult sendFingerprintEvent(uint16_t fingerId, uint16_t confidence)
{
  PiResult result = {-1, "", "", "", false, "", 0, 0, 0};

  char eventId[32];
  snprintf(eventId, sizeof(eventId), "%.8s-%lu", bootId, (unsigned long)++scanCounter);
  result.eventId = eventId;

  for (int attempt = 0; attempt < HTTP_ATTEMPTS; attempt++)
  {
    if (!WiFi.isConnected())
    {
      result.httpCode = -1;
      break;
    }
    result.attempts = attempt + 1;
    unsigned long resolveStart = millis();
    IPAddress ip = resolvePi(attempt > 0);
    result.resolveMs += millis() - resolveStart;

    time_t now = time(nullptr);
    struct tm local;
    localtime_r(&now, &local);
    char body[192];
    snprintf(body, sizeof(body),
             "{\"event_id\":\"%s\",\"id\":%u,\"confidence\":%u,"
             "\"time\":\"%02d:%02d:%02d\",\"date\":\"%04d-%02d-%02d\"}",
             eventId, fingerId, confidence,
             local.tm_hour, local.tm_min, local.tm_sec,
             local.tm_year + 1900, local.tm_mon + 1, local.tm_mday);

    WiFiClient client;
    HTTPClient http;
    if (!beginSignedPost(http, client, ip, "/api/log", body))
    {
      result.httpCode = -1;
      continue;
    }
    const char *wantedHeaders[] = {"X-Idempotent-Replay"};
    http.collectHeaders(wantedHeaders, 1);

    Serial.printf("[HTTP] POST %s:%d seq=%lu event=%s id=%u\n", ip.toString().c_str(),
                  PI_PORT, (unsigned long)sequenceCounter, eventId, fingerId);
    unsigned long postStart = millis();
    int code = http.POST((uint8_t *)body, strlen(body));
    result.httpCode = code;

    if (code > 0) // server đã trả lời: không gửi lại
    {
      String response = http.getString();
      result.postMs = millis() - postStart;
      result.idempotent = http.header("X-Idempotent-Replay") == "true";
      http.end();
      Serial.printf("[HTTP] %d %s%s\n", code, response.c_str(),
                    result.idempotent ? " (idempotent replay)" : "");

      JsonDocument doc;
      if (deserializeJson(doc, response) == DeserializationError::Ok)
      {
        result.status = (const char *)(doc["status"] | "");
        result.name = (const char *)(doc["name"] | "");
        result.reason = (const char *)(doc["reason"] | "");
      }
      return result;
    }

    result.postMs = millis() - postStart;
    Serial.printf("[HTTP] Lỗi mạng (%s), thử lại %d/%d\n",
                  HTTPClient::errorToString(code).c_str(), attempt + 1, HTTP_ATTEMPTS);
    http.end();
    delay(300);
    serviceBackground();
  }
  return result;
}

// Báo lỗi đăng ký vân tay để Pi hiện lên dashboard. Chỉ gửi một lần: LCD đã
// hiện lỗi rồi, mất mạng thì bỏ qua. Mã lỗi: ENROLL_ERRORS trong alert_service.py.
void reportEnrollFailure(const char *error, uint16_t id)
{
  if (!WiFi.isConnected() || !timeValid())
    return;
  char body[96];
  snprintf(body, sizeof(body),
           "{\"type\":\"enroll_failed\",\"enroll_id\":%u,\"error\":\"%s\"}", id, error);
  WiFiClient client;
  HTTPClient http;
  if (!beginSignedPost(http, client, resolvePi(false), "/api/enroll-failed", body))
    return;
  int code = http.POST((uint8_t *)body, strlen(body));
  http.end();
  Serial.printf("[ENROLL] Báo lỗi cho Pi: HTTP %d\n", code);
}

// Hiện cảnh báo khuôn mặt của Pi (nghi dùng ảnh, tráo người, nhiều mặt...).
// Chữ hiển thị do Pi gửi, nên đổi câu chữ không cần nạp lại ESP32. Chỉ để
// hiển thị: không ảnh hưởng quyết định chấm công.
void pollPiAlert()
{
  if (millis() < lcdHoldUntil || millis() - lastAlertPoll < alertPollInterval ||
      !WiFi.isConnected())
    return;

  WiFiClient client;
  HTTPClient http;
  http.setConnectTimeout(ALERT_HTTP_TIMEOUT_MS);
  http.setTimeout(ALERT_HTTP_TIMEOUT_MS);
  int code = -1;
  if (http.begin(client, resolvePi(alertPollFailed).toString(), PI_PORT, "/api/alerts/lcd"))
    code = http.GET();
  String response = code == HTTP_CODE_OK ? http.getString() : String();
  http.end();

  lastAlertPoll = millis();
  alertPollFailed = code <= 0; // lỗi mạng: lần sau tìm lại địa chỉ Pi
  alertPollInterval = code == HTTP_CODE_OK ? ALERT_POLL_MS : ALERT_RETRY_MS;

  JsonDocument doc;
  if (code != HTTP_CODE_OK || deserializeJson(doc, response) != DeserializationError::Ok)
    return;
  String key = (const char *)(doc["key"] | "");
  if (key.length() == 0 || key == lastAlertKey)
    return;
  lastAlertKey = key;
  if ((doc["age"] | 1000.0f) > ALERT_MAX_AGE_S)
    return;

  String line1 = (const char *)(doc["line1"] | "");
  String line2 = (const char *)(doc["line2"] | "");
  bool danger = strcmp(doc["level"] | "", "danger") == 0;
  Serial.printf("[ALERT] %s: %s / %s\n", danger ? "nghi gian lận" : "cảnh báo",
                line1.c_str(), line2.c_str());
  if (danger)
    lcdShowDanger(line1, line2);
  else
    lcdShow(line1, line2, 3000);
}

void showPiResult(const PiResult &r)
{
  if (r.httpCode <= 0)
  {
    lcdShow("Loi ket noi Pi", piAddressLabel(), 4000);
    return;
  }
  if (r.httpCode == 401)
  {
    if (r.reason == "timestamp_out_of_window")
      lcdShow("Loi xac thuc", "Lech gio NTP", 4000);
    else if (r.reason == "bad_signature" || r.reason == "unknown_device")
      lcdShow("Loi xac thuc", "Sai ID/secret", 4000);
    else
      lcdShow("Loi xac thuc", r.reason, 4000);
    return;
  }
  if (r.httpCode == 503)
  {
    lcdShow("Pi chua cau hinh", "device secret", 4000);
    return;
  }
  if (r.httpCode != 200)
  {
    lcdShow("Loi server", "HTTP " + String(r.httpCode), 4000);
    return;
  }

  const String &s = r.status;
  if (s == "attendance_recorded")
    lcdShow("Diem danh OK", r.name, 4000);
  else if (s == "attendance_already_recorded")
    lcdShow("Da diem danh", r.name, 3000);
  else if (s == "face_not_ready")
    lcdShow("Nhin vao camera", "roi quet lai", 3000);
  else if (s == "liveness_not_passed")
    lcdShow("Chop mat truoc", "roi quet lai", 3000);
  else if (s == "face_mismatch")
    lcdShowDanger("! NGHI GIAN LAN", "Mat khong khop");
  else if (s == "face_unknown")
    lcdShow("Mat chua dang ky", "Tu choi", 3000);
  else if (s == "fingerprint_no_match")
    lcdShow("Van tay", "khong khop", 3000);
  else if (s == "unknown_fingerprint_id")
    lcdShow("Van tay chua gan", "nguoi tren Pi", 3000);
  else
    lcdShow("Ket qua:", s, 3000);
}

void publishStatusToEra(const PiResult &r)
{
#if USE_ERA
  // Chỉ gửi trạng thái, không gửi ID vân tay lên cloud.
  String label = r.httpCode == 200 ? r.status : String("error_") + String(r.httpCode);
  ERa.virtualWrite(V0, label.c_str());
#else
  (void)r;
#endif
}

// ===================== VÂN TAY: KIỂM TRA =====================

// Tên ngắn cho mã lỗi AS608, để log [AUTH]/[TIME] phân biệt được
// "ảnh xấu do đặt ngón" với "ảnh tốt nhưng không khớp mẫu".
const char *imageReason(uint8_t code)
{
  switch (code)
  {
  case FINGERPRINT_NOFINGER: return "lifted";        // ngón tay đã nhấc ra
  case FINGERPRINT_IMAGEFAIL: return "image_fail";   // chụp ảnh lỗi
  case FINGERPRINT_PACKETRECIEVEERR: return "comm_err";
  default: return "image_err";
  }
}

const char *featureReason(uint8_t code)
{
  switch (code)
  {
  case FINGERPRINT_IMAGEMESS: return "messy";        // ảnh nhòe / quá ướt / quá khô
  case FINGERPRINT_FEATUREFAIL: return "few_features"; // ít đặc trưng (đặt lệch, chạm ít)
  case FINGERPRINT_INVALIDIMAGE: return "invalid_image";
  case FINGERPRINT_PACKETRECIEVEERR: return "comm_err";
  default: return "feature_err";
  }
}

void appendRead(FingerprintAuth &auth, const char *text)
{
  size_t used = strlen(auth.reads);
  if (used + 1 >= sizeof(auth.reads))
    return;
  snprintf(auth.reads + used, sizeof(auth.reads) - used, "%s%s", used ? "," : "", text);
}

FingerprintAuth authenticateFingerprint(uint8_t initialImageStatus)
{
  FingerprintAuth result = {0, 0, false, ""};
  uint8_t p = initialImageStatus;

  for (int attempt = 1; attempt <= MAX_RETRY_ATTEMPTS; attempt++)
  {
    if (attempt > 1)
    {
      delay(RETRY_DELAY_MS);
      p = finger.getImage();
    }
    if (p != FINGERPRINT_OK)
    {
      Serial.printf("[AUTH] Lần %d/%d: chụp ảnh lỗi %s (0x%02X)\n",
                    attempt, MAX_RETRY_ATTEMPTS, imageReason(p), p);
      appendRead(result, imageReason(p));
      continue;
    }
    p = finger.image2Tz();
    if (p != FINGERPRINT_OK)
    {
      Serial.printf("[AUTH] Lần %d/%d: ảnh không dùng được %s (0x%02X)\n",
                    attempt, MAX_RETRY_ATTEMPTS, featureReason(p), p);
      appendRead(result, featureReason(p));
      continue;
    }

    p = finger.fingerFastSearch();
    char item[24];
    if (p == FINGERPRINT_OK)
    {
      if (finger.confidence >= CONFIDENCE_THRESHOLD)
      {
        Serial.printf("[AUTH] Lần %d/%d: khớp ID %d, confidence %d\n",
                      attempt, MAX_RETRY_ATTEMPTS, finger.fingerID, finger.confidence);
        snprintf(item, sizeof(item), "match:%u", finger.confidence);
        appendRead(result, item);
        result.id = finger.fingerID;
        result.confidence = finger.confidence;
        result.isValid = true;
        return result;
      }
      Serial.printf("[AUTH] Lần %d/%d: bỏ qua ID %d, confidence %d < %d\n", attempt,
                    MAX_RETRY_ATTEMPTS, finger.fingerID, finger.confidence, CONFIDENCE_THRESHOLD);
      snprintf(item, sizeof(item), "low:%u", finger.confidence);
      appendRead(result, item);
    }
    else if (p == FINGERPRINT_NOTFOUND)
    {
      Serial.printf("[AUTH] Lần %d/%d: ảnh tốt nhưng không khớp mẫu nào\n",
                    attempt, MAX_RETRY_ATTEMPTS);
      appendRead(result, "not_found");
    }
    else
    {
      Serial.printf("[AUTH] Lần %d/%d: lỗi tìm kiếm 0x%02X\n", attempt, MAX_RETRY_ATTEMPTS, p);
      appendRead(result, "search_err");
    }
  }
  return result;
}

bool waitFingerRemoved(unsigned long timeoutMs)
{
  unsigned long start = millis();
  while (millis() - start < timeoutMs)
  {
    if (finger.getImage() == FINGERPRINT_NOFINGER)
      return true;
    delay(50);
    serviceBackground();
  }
  return false;
}

// Một dòng [TIME] cho mỗi lần quét, để đo độ trễ (Plan Mục 8.4):
//   sensor  = chụp ảnh + so khớp trên AS608 (kể cả đọc lại)
//   resolve = tìm địa chỉ Pi (mDNS; ~0 khi đã biết)
//   post    = POST /api/log lần cuối, gửi -> nhận xong phản hồi
//   http    = cả hàm gửi, gồm ký HMAC, các lần thử lại và chờ giữa chúng
//   total   = từ lúc có ảnh ngón tay đến lúc LCD hiện kết quả
//   reads   = kết quả từng lần đọc AS608 (lifted / messy / few_features / not_found / low:c / match:c)
void logScanTiming(uint16_t id, unsigned long sensorMs, const PiResult *r,
                   unsigned long httpMs, unsigned long totalMs, const char *localStatus,
                   const char *reads)
{
  if (r == nullptr)
  {
    Serial.printf("[TIME] event=- id=%u sensor=%lu resolve=0 post=0 http=0 total=%lu "
                  "tries=0 code=0 status=%s reads=%s\n",
                  id, sensorMs, totalMs, localStatus, reads);
    return;
  }
  Serial.printf("[TIME] event=%s id=%u sensor=%lu resolve=%lu post=%lu http=%lu total=%lu "
                "tries=%u code=%d status=%s reads=%s\n",
                r->eventId.c_str(), id, sensorMs, r->resolveMs, r->postMs, httpMs, totalMs,
                r->attempts, r->httpCode,
                r->status.length() ? r->status.c_str() : (r->httpCode > 0 ? "-" : "network_error"),
                reads);
}

void checkFingerprint()
{
  unsigned long scanStart = millis();
  uint8_t p = finger.getImage();
  if (p != FINGERPRINT_OK)
    return; // không có ngón tay hoặc ảnh lỗi

  Serial.println("[DETECT] Có ngón tay");
  lcdShow("Dang xac thuc", "Giu yen ngon tay", 10000);

  // Ảnh dùng để phát hiện được chụp lúc ngón tay vừa chạm (mới một phần vân tay).
  // Đợi ngón ép phẳng rồi chụp lại; nếu ngón đã nhấc ra thì lần đọc 1 ghi "lifted".
  delay(FINGER_SETTLE_MS);
  p = finger.getImage();

  FingerprintAuth auth = authenticateFingerprint(p);
  uint16_t id = auth.isValid ? auth.id : 0; // 0 = không khớp
  uint16_t confidence = auth.isValid ? auth.confidence : 0;
  unsigned long sensorMs = millis() - scanStart;

  if (id == lastSentId && millis() - lastSentAt < SAME_ID_COOLDOWN_MS)
  {
    lcdShow("Vua quet xong", "Vui long cho", 2000);
    logScanTiming(id, sensorMs, nullptr, 0, millis() - scanStart, "local_cooldown", auth.reads);
    waitFingerRemoved(3000);
    return;
  }
  if (!timeValid())
  {
    // Không có giờ đúng thì chữ ký sẽ bị Pi từ chối (lệch > 30 s).
    lcdShow("Chua dong bo gio", "Kiem tra NTP", 3000);
    logScanTiming(id, sensorMs, nullptr, 0, millis() - scanStart, "local_no_time", auth.reads);
    waitFingerRemoved(3000);
    return;
  }
  if (!WiFi.isConnected())
  {
    lcdShow("Mat WiFi", "Dang ket noi lai", 3000);
    logScanTiming(id, sensorMs, nullptr, 0, millis() - scanStart, "local_no_wifi", auth.reads);
    waitFingerRemoved(3000);
    return;
  }

  lcdShow(auth.isValid ? String("Van tay ID ") + String(id) : String("Van tay la"),
          "Dang gui Pi...", 10000);
  unsigned long httpStart = millis();
  PiResult result = sendFingerprintEvent(id, confidence);
  unsigned long httpMs = millis() - httpStart;
  showPiResult(result);
  logScanTiming(id, sensorMs, &result, httpMs, millis() - scanStart, nullptr, auth.reads);
  publishStatusToEra(result);

  lastSentId = id;
  lastSentAt = millis();
  waitFingerRemoved(3000); // tránh gửi lặp khi ngón tay vẫn đặt trên cảm biến
}

// ===================== VÂN TAY: ĐĂNG KÝ =====================

// Dùng khi đăng ký: thấy ngón tay thì đợi FINGER_SETTLE_MS cho ngón ép phẳng
// rồi chụp lại (giống lúc chấm công), để mẫu không ghép từ ảnh lúc vừa chạm.
bool waitForFingerImage(unsigned long timeoutMs)
{
  unsigned long start = millis();
  while (millis() - start < timeoutMs)
  {
    if (finger.getImage() == FINGERPRINT_OK)
    {
      delay(FINGER_SETTLE_MS);
      if (finger.getImage() == FINGERPRINT_OK)
        return true;
      // ngón đã nhấc ra trong lúc đợi: chờ lần đặt tiếp theo
    }
    delay(50);
    serviceBackground();
  }
  return false;
}

// Trả về true nếu ô id đã có mẫu; *error = true nếu lỗi giao tiếp.
bool slotOccupied(uint16_t id, bool *error)
{
  uint8_t p = finger.loadModel(id);
  *error = (p == FINGERPRINT_PACKETRECIEVEERR);
  return p == FINGERPRINT_OK;
}

// ID trống đầu tiên trong 1..MAX_FINGER_ID, 0 nếu hết chỗ hoặc lỗi.
uint16_t findFreeId()
{
  for (uint16_t id = 1; id <= MAX_FINGER_ID; id++)
  {
    bool error = false;
    bool used = slotOccupied(id, &error);
    if (error)
      return 0; // không chắc ô có trống không -> không ghi đè
    if (!used)
      return id;
  }
  return 0;
}

// error = mã gửi cho Pi, reason = chữ trên LCD
bool enrollFail(const char *error, const String &reason, uint16_t id)
{
  Serial.println("[ENROLL] Thất bại: " + reason);
  lcdShow("Dang ky loi", reason, 4000);
  reportEnrollFailure(error, id);
  waitFingerRemoved(3000);
  return false;
}

// requestedId = 0 -> tự chọn ID trống đầu tiên.
bool enrollFingerprint(uint16_t requestedId)
{
  uint16_t id = requestedId;
  if (id == 0)
  {
    lcdShow("Dang ky", "Tim ID trong...", 10000);
    id = findFreeId();
    if (id == 0)
      return enrollFail("no_free_id", "Het ID / loi AS608", 0);
  }
  else
  {
    if (id > MAX_FINGER_ID)
      return enrollFail("invalid_id", "ID 1.." + String(MAX_FINGER_ID), 0);
    bool error = false;
    if (slotOccupied(id, &error))
    {
      Serial.printf("[ENROLL] ID %u đã có mẫu. Xóa trước bằng lệnh: delete %u\n", id, id);
      return enrollFail("id_used", "ID " + String(id) + " da co mau", id);
    }
    if (error)
      return enrollFail("comm_error", "Loi giao tiep", id);
  }

  Serial.printf("[ENROLL] Đăng ký ID %u: đặt ngón tay lên cảm biến\n", id);
  lcdShow("Dang ky ID " + String(id), "Dat ngon tay", ENROLL_STEP_TIMEOUT_MS);
  if (!waitForFingerImage(ENROLL_STEP_TIMEOUT_MS))
    return enrollFail("timeout", "Het thoi gian", id);
  if (finger.image2Tz(1) != FINGERPRINT_OK)
    return enrollFail("blurry", "Anh mo, thu lai", id);

  // Không cho một ngón tay chiếm 2 ID.
  if (finger.fingerFastSearch() == FINGERPRINT_OK)
    return enrollFail("finger_exists", "Da co: ID " + String(finger.fingerID), finger.fingerID);

  Serial.println("[ENROLL] Nhấc tay ra");
  lcdShow("Nhac tay ra", "", ENROLL_STEP_TIMEOUT_MS);
  waitFingerRemoved(ENROLL_STEP_TIMEOUT_MS);
  delay(500);

  Serial.println("[ENROLL] Đặt lại cùng ngón tay");
  lcdShow("Dat lai lan 2", "cung ngon tay", ENROLL_STEP_TIMEOUT_MS);
  if (!waitForFingerImage(ENROLL_STEP_TIMEOUT_MS))
    return enrollFail("timeout", "Het thoi gian", id);
  if (finger.image2Tz(2) != FINGERPRINT_OK)
    return enrollFail("blurry", "Anh mo, thu lai", id);

  uint8_t p = finger.createModel();
  if (p == FINGERPRINT_ENROLLMISMATCH)
    return enrollFail("mismatch", "2 lan khong khop", id);
  if (p != FINGERPRINT_OK)
    return enrollFail("create_error", "Loi tao mau", id);
  if (finger.storeModel(id) != FINGERPRINT_OK)
    return enrollFail("store_error", "Loi luu flash", id);

  finger.getTemplateCount();
  Serial.printf("[ENROLL] Đã lưu ID %u (tổng %u mẫu).\n", id, finger.templateCount);
  Serial.printf("[ENROLL] Nhớ gán ID %u cho người trên Pi (FINGERPRINT_PERSON_MAP).\n", id);
  lcdShow("Luu OK: ID " + String(id), "Gan nguoi tren Pi", 5000);
  waitFingerRemoved(5000);
  return true;
}

void listTemplates()
{
  Serial.print("[LIST] ID đã có mẫu:");
  int count = 0;
  for (uint16_t id = 1; id <= MAX_FINGER_ID; id++)
  {
    bool error = false;
    if (slotOccupied(id, &error))
    {
      Serial.printf(" %u", id);
      count++;
    }
    if (error)
    {
      Serial.printf(" (lỗi giao tiếp tại ID %u)", id);
      break;
    }
  }
  Serial.printf("\n[LIST] Tổng: %d\n", count);
}

// ===================== LỆNH SERIAL / NÚT BOOT =====================

void printHelp()
{
  Serial.println("Lệnh Serial (115200, kết thúc bằng Enter):");
  Serial.println("  enroll        đăng ký vào ID trống đầu tiên");
  Serial.println("  enroll <id>   đăng ký vào ID cụ thể (1..127); gõ mỗi số <id> cũng được");
  Serial.println("  delete <id>   xóa mẫu vân tay");
  Serial.println("  list          liệt kê ID đã có mẫu");
  Serial.println("  status        WiFi / Pi / NTP / boot id / heap");
  Serial.println("Không có laptop: giữ nút BOOT 3 giây để đăng ký vào ID trống.");
}

void printStatus()
{
  time_t now = time(nullptr);
  struct tm local;
  localtime_r(&now, &local);
  char clock[32];
  strftime(clock, sizeof(clock), "%Y-%m-%d %H:%M:%S", &local);
  Serial.printf("WiFi: %s  IP ESP32: %s  RSSI: %d\n",
                WiFi.isConnected() ? "OK" : "MAT", WiFi.localIP().toString().c_str(), WiFi.RSSI());
  Serial.printf("Pi: %s (%s), port %d\n", piAddressLabel().c_str(),
                piAddressKnown ? (piAddressFromMdns ? "mDNS" : "IP du phong") : "chua tim", PI_PORT);
  Serial.printf("Gio: %s (%s)\n", clock, timeValid() ? "da dong bo" : "CHUA dong bo NTP");
  Serial.printf("Device: %s  boot: %s  sequence: %lu\n", DEVICE_ID, bootId, (unsigned long)sequenceCounter);
  Serial.printf("AS608: %u mau  ERa: %s\n", finger.templateCount, USE_ERA ? "bat" : "tat");
  Serial.printf("Heap: free %u  min %u  max block %u  uptime %lu s  mat WiFi %lu lan\n",
                ESP.getFreeHeap(), ESP.getMinFreeHeap(), ESP.getMaxAllocHeap(),
                millis() / 1000, (unsigned long)wifiDropCount);
}

// Dòng [HEALTH] định kỳ để theo dõi độ ổn định khi chạy dài (Plan Mục 8.4):
// min_heap giảm dần theo thời gian = rò bộ nhớ.
void logHealth()
{
  if (millis() - lastHealthLog < HEALTH_LOG_MS)
    return;
  lastHealthLog = millis();
  Serial.printf("[HEALTH] up=%lu heap=%u min_heap=%u max_block=%u rssi=%d wifi=%s drops=%lu "
                "scans=%lu seq=%lu ntp=%s\n",
                millis() / 1000, ESP.getFreeHeap(), ESP.getMinFreeHeap(), ESP.getMaxAllocHeap(),
                WiFi.isConnected() ? WiFi.RSSI() : 0, WiFi.isConnected() ? "ok" : "down",
                (unsigned long)wifiDropCount, (unsigned long)scanCounter,
                (unsigned long)sequenceCounter, timeValid() ? "ok" : "no");
}

bool isNumber(const String &s)
{
  if (s.length() == 0)
    return false;
  for (size_t i = 0; i < s.length(); i++)
    if (!isDigit(s[i]))
      return false;
  return true;
}

void handleSerialCommand(String line)
{
  line.trim();
  if (line.length() == 0)
    return;
  int space = line.indexOf(' ');
  String cmd = space < 0 ? line : line.substring(0, space);
  String arg = space < 0 ? "" : line.substring(space + 1);
  cmd.toLowerCase();
  arg.trim();

  if (isNumber(cmd)) // tương thích sketch Enroll_Finger cũ: gõ số ID
  {
    arg = cmd;
    cmd = "enroll";
  }

  if (cmd == "enroll" || cmd == "e")
  {
    if (arg.length() > 0 && (!isNumber(arg) || arg.toInt() < 1 || arg.toInt() > MAX_FINGER_ID))
    {
      Serial.println("ID phải trong khoảng 1..127");
      return;
    }
    enrollFingerprint(arg.length() > 0 ? (uint16_t)arg.toInt() : 0);
  }
  else if (cmd == "delete" || cmd == "del")
  {
    if (!isNumber(arg) || arg.toInt() < 1 || arg.toInt() > MAX_FINGER_ID)
    {
      Serial.println("Cú pháp: delete <id>  (1..127)");
      return;
    }
    uint16_t id = arg.toInt();
    if (finger.deleteModel(id) == FINGERPRINT_OK)
    {
      finger.getTemplateCount();
      Serial.printf("[DELETE] Đã xóa ID %u. Nhớ bỏ ID này khỏi FINGERPRINT_PERSON_MAP trên Pi.\n", id);
      lcdShow("Da xoa ID " + String(id), "", 3000);
    }
    else
    {
      Serial.printf("[DELETE] Không xóa được ID %u\n", id);
    }
  }
  else if (cmd == "list")
    listTemplates();
  else if (cmd == "status")
    printStatus();
  else
    printHelp();
}

void pollSerial()
{
  while (Serial.available())
  {
    char c = (char)Serial.read();
    if (c == '\n' || c == '\r')
    {
      if (serialLine.length() > 0)
      {
        String line = serialLine;
        serialLine = "";
        handleSerialCommand(line);
      }
    }
    else if (serialLine.length() < 64)
    {
      serialLine += c;
    }
  }
}

void checkEnrollButton()
{
  bool pressed = digitalRead(ENROLL_BUTTON_PIN) == LOW;
  if (!pressed)
  {
    buttonPressedAt = 0;
    buttonFired = false;
    return;
  }
  if (buttonPressedAt == 0)
  {
    buttonPressedAt = millis();
    return;
  }
  if (!buttonFired && millis() - buttonPressedAt >= ENROLL_HOLD_MS)
  {
    buttonFired = true;
    Serial.println("[ENROLL] Nút BOOT: đăng ký vào ID trống");
    enrollFingerprint(0);
  }
}

// ===================== MÀN HÌNH CHỜ =====================

void updateIdleLcd()
{
  unsigned long now = millis();
  if (now < lcdHoldUntil || now - lastIdleScreen < IDLE_SCREEN_MS)
    return;
  lastIdleScreen = now;

  switch (idleScreenIndex)
  {
  case 0:
    lcdLine(0, "San sang");
    lcdLine(1, "Quet van tay");
    break;
  case 1:
  {
    String line1 = String("WiFi ") + (WiFi.isConnected() ? "OK" : "MAT");
#if USE_ERA
    line1 += String(" ERa ") + (ERa.connected() ? "OK" : "ERR");
#endif
    lcdLine(0, line1);
    lcdLine(1, piAddressLabel());
    break;
  }
  case 2:
    lcdLine(0, "Mau: " + String(finger.templateCount));
    lcdLine(1, "Nguong: " + String(CONFIDENCE_THRESHOLD));
    break;
  case 3:
  {
    if (timeValid())
    {
      time_t t = time(nullptr);
      struct tm local;
      localtime_r(&t, &local);
      char line[17];
      strftime(line, sizeof(line), "%H:%M  %d/%m/%Y", &local);
      lcdLine(0, line);
    }
    else
    {
      lcdLine(0, "Chua dong bo gio");
    }
    lcdLine(1, "SmartGuard 2FA");
    break;
  }
  }
  idleScreenIndex = (idleScreenIndex + 1) % 4;
}

// ===================== SETUP / LOOP =====================

void setup()
{
  Serial.begin(115200);
  pinMode(ENROLL_BUTTON_PIN, INPUT_PULLUP);

  lcd.init();
  lcd.backlight();
  lcdShow("SmartGuard 2FA", USE_ERA ? "Khoi dong (ERa)" : "Khoi dong", 2000);

  mySerial.begin(57600, SERIAL_8N1, FINGERPRINT_RX_PIN, FINGERPRINT_TX_PIN);
  finger.begin(57600);
  while (!finger.verifyPassword())
  {
    Serial.println("[AS608] Không tìm thấy cảm biến, kiểm tra dây RX/TX");
    lcdShow("Cam bien AS608", "LOI - kiem tra", 2000);
    delay(2000);
  }
  finger.getTemplateCount();
  Serial.printf("[AS608] OK, %u mẫu\n", finger.templateCount);

  makeBootId();
  Serial.printf("[BOOT] device=%s boot=%s\n", DEVICE_ID, bootId);

  lcdShow("Ket noi WiFi...", WIFI_SSID, 3000);
  startNetwork();
  printHelp();
}

void loop()
{
  serviceBackground();
  maintainNetwork();
  pollSerial();
  checkEnrollButton();

  if (millis() - lastFingerPoll >= FINGER_POLL_MS)
  {
    lastFingerPoll = millis();
    checkFingerprint();
  }
  pollPiAlert();
  updateIdleLcd();
  logHealth();
}

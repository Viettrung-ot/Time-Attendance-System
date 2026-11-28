#pragma once

// Copy file này thành secrets.h (đã nằm trong .gitignore) rồi điền giá trị thật.
// KHÔNG commit secrets.h.

// --- WiFi (cùng mạng LAN với Raspberry Pi) ---
#define WIFI_SSID "your-wifi-ssid"
#define WIFI_PASSWORD "your-wifi-password"

// --- Raspberry Pi (face_attendance_system) ---
#define PI_HOSTNAME "trungpi4"          // tìm qua mDNS trungpi4.local (không ghi ".local")
#define PI_FALLBACK_IP "192.168.16.103" // dùng khi mDNS thất bại; nên đặt DHCP reservation trên router
#define PI_PORT 5000

// --- Xác thực thiết bị (HMAC-SHA256) ---
// Tạo trên Pi: ./.venv/bin/python tools/esp32_simulator.py init
#define DEVICE_ID "esp32-as608-01"
#define DEVICE_SECRET "paste-64-hex-chars-here"

// --- Tùy chọn (bỏ comment để đổi giá trị mặc định) ---
// #define TZ_INFO "ICT-7"                 // múi giờ Việt Nam (UTC+7)
// #define NTP_SERVER_1 "pool.ntp.org"
// #define NTP_SERVER_2 "time.google.com"  // server thứ 3 luôn là PI_FALLBACK_IP

// --- Chỉ cần cho env:era ---
#define ERA_AUTH_TOKEN "your-era-auth-token"

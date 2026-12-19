# Chạy app như một service (systemd)

Pi bật lên là app tự chạy; app crash thì tự khởi động lại sau 5 s.

## Cài (một lần)

Dừng app đang chạy tay (Ctrl+C) trước, vì hai tiến trình không thể cùng mở camera và cổng 5000.

```bash
cd ~/IOT/face_attendance_system

# 1. Cài unit và bật tự khởi động
sudo cp deploy/face-attendance.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now face-attendance

# 2. Giới hạn journal 100 MB (hiện ~530 MB)
sudo mkdir -p /etc/systemd/journald.conf.d
sudo cp deploy/journald-face-attendance.conf /etc/systemd/journald.conf.d/50-face-attendance.conf
sudo systemctl restart systemd-journald
sudo journalctl --vacuum-size=100M
```

Muốn đổi biến môi trường: `cp deploy/face-attendance.env.example deploy/face-attendance.env`, sửa, rồi `sudo systemctl restart face-attendance`.

Sau khi sửa file `.service`: chép lại vào `/etc/systemd/system/` rồi `sudo systemctl daemon-reload && sudo systemctl restart face-attendance`.

## Dùng hằng ngày

Các lệnh thường dùng có sẵn trong `Makefile` (chạy trong thư mục `face_attendance_system`, `make help` để xem hết): `make status`, `make logs`, `make restart`, `make stop`, `make test`, `make check-db`, `make archive-logs`, `make export FROM=... TO=...`; cài service lần đầu: `make install-service`.

| Việc | Lệnh |
|---|---|
| Trạng thái | `systemctl status face-attendance` |
| Xem log trực tiếp | `journalctl -u face-attendance -f` |
| Log từ lần khởi động gần nhất | `journalctl -u face-attendance -b` |
| Chỉ cảnh báo/lỗi | `journalctl -u face-attendance -p warning` |
| Khởi động lại (sau khi sửa code) | `sudo systemctl restart face-attendance` |
| Dừng (để chạy tay khi debug) | `sudo systemctl stop face-attendance` |
| Tắt tự khởi động | `sudo systemctl disable face-attendance` |
| Số lần tự khởi động lại | `systemctl show -p NRestarts face-attendance` |

Khi đang có service, **đừng chạy `./.venv/bin/python app.py` song song**: stop service trước.

## Lưu ý

* **Đồng hồ:** Pi 4 không có pin RTC. Sau khi bật, giờ chỉ đúng khi chrony đồng bộ được NTP (cần internet). Nếu giờ Pi lệch > 30 s so với ESP32, `/api/log` trả 401 `timestamp_out_of_window`. Kiểm tra: `timedatectl` (dòng `System clock synchronized: yes`).
* **Log sinh trắc** `logs/biometric_*.jsonl`: tự xóa file cũ hơn 14 ngày và giữ tổng ≤ 50 MB mỗi lần app khởi động.
* **IP:** dashboard ở `http://trungpi4.local:5000`. IP do DHCP cấp có thể đổi sau khi khởi động lại; nên đặt DHCP reservation trên router.

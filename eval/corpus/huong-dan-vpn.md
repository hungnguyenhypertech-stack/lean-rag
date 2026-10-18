# Hướng dẫn kết nối VPN công ty — IT-GUI-014

Tài liệu của IT Helpdesk, SaoMai Tech. Cập nhật lần cuối: 10/02/2026.

## 1. Giới thiệu

VPN (Virtual Private Network) của công ty dùng giao thức WireGuard. Bắt buộc bật VPN khi truy cập hệ thống nội bộ (HRM, ePortal, Git, wiki) từ bên ngoài văn phòng hoặc khi dùng Wi-Fi công cộng.
Máy chủ VPN: `vpn.saomai.example`, cổng UDP 51820. Mỗi nhân viên được kết nối tối đa 2 thiết bị cùng lúc.

## 2. Cài đặt

### 2.1 Windows và macOS

1. Mở Company Portal (Windows) hoặc Self Service (macOS) và cài ứng dụng "SaoMai VPN".
2. Đăng nhập bằng email công ty và xác thực MFA trên Microsoft Authenticator.
3. Ứng dụng tự tải cấu hình; bấm "Kết nối".

### 2.2 Linux

Máy Linux cài WireGuard từ kho chính thức và nhập file cấu hình tải từ cổng IT portal:

```bash
sudo apt install wireguard
sudo cp ~/Downloads/saomai-wg0.conf /etc/wireguard/wg0.conf
sudo wg-quick up wg0
```

File cấu hình có hiệu lực 90 ngày; sau đó cần tải file mới từ IT portal.

## 3. Kiểm tra kết nối

Sau khi kết nối, truy cập `https://intranet.saomai.example/ping`. Trang hiển thị "OK – VPN" nghĩa là kết nối thành công. Trên Linux có thể chạy:

```bash
sudo wg show
ping -c 3 10.20.0.1
```

## 4. Xử lý lỗi thường gặp

| Mã lỗi | Ý nghĩa | Cách xử lý |
|---|---|---|
| E-401 | Sai thông tin đăng nhập hoặc MFA bị từ chối | Kiểm tra lại mật khẩu; duyệt yêu cầu trên Authenticator trong 60 giây |
| E-403 | Tài khoản chưa được cấp quyền VPN | Tạo ticket trên IT portal, chọn "VPN access" |
| E-409 | Đã kết nối đủ 2 thiết bị | Ngắt kết nối trên một thiết bị khác |
| E-504 | Không phản hồi từ máy chủ (timeout) | Kiểm tra Internet; mạng khách sạn có thể chặn UDP, thử chuyển sang chế độ TCP 443 trong ứng dụng |
| E-526 | Chứng chỉ hoặc file cấu hình hết hạn | Tải lại cấu hình từ IT portal |

Nếu lỗi vẫn còn, gọi IT Helpdesk số máy lẻ 1100 (từ 8:00 đến 20:00 các ngày làm việc) hoặc gửi email helpdesk@saomai.example kèm ảnh chụp màn hình mã lỗi.

## 5. Lưu ý bảo mật

Không chia sẻ file cấu hình WireGuard cho người khác: mỗi file gắn với một tài khoản. Khi mất máy tính, báo ngay IT Helpdesk để thu hồi khóa VPN của thiết bị đó.
Phiên VPN tự ngắt sau 12 giờ; cần đăng nhập lại kèm MFA.

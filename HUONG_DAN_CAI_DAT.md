# Hướng dẫn xem màn hình máy tính dạng 3D trên kính VR

Dùng **iw3-desktop** (bản `dev-jk`) để chuyển màn hình Windows sang 3D theo thời gian thực, rồi xem trên kính VR qua **Virtual Desktop**.

## Cần chuẩn bị

| Thứ cần có | Ghi chú |
|---|---|
| Windows 10 hoặc 11 | |
| Card NVIDIA RTX | Có card càng mạnh, FPS càng cao. |
| Không dùng card AMD | nunif chỉ hỗ trợ card AMD trên **Linux** (qua ROCm). Trên Windows, card AMD bị bỏ qua và iw3 chạy bằng CPU, quá chậm để xem trực tiếp. |
| Ổ đĩa trống khoảng 15 GB | Thư viện khoảng 6 GB, model khoảng 3 GB. |
| Kính VR | Pico 4 hoặc Meta Quest. |
| Ứng dụng Virtual Desktop | Ứng dụng trả phí, mua trên Pico Store hoặc Meta Store. |
| Router Wi-Fi 5 GHz hoặc 6 GHz | Máy tính nên cắm dây LAN vào router. |

---

## Phần 1: Cài trên máy tính

### Bước 1: Cài phần mềm nền

Cài lần lượt ba phần mềm sau, giữ mọi lựa chọn mặc định:

- Microsoft Visual C++ Redistributable: https://aka.ms/vc14/vc_redist.x64.exe
- Git for Windows: https://git-scm.com/download/win
- Driver NVIDIA mới nhất: https://www.nvidia.com/drivers

### Bước 2: Bật đường dẫn dài

Tải file [enable_long_path.reg](https://raw.githubusercontent.com/nagadomi/nunif/refs/heads/master/windows_package/torch_compile/enable_long_path.reg), bấm đúp để chạy, chọn **Yes**, rồi **khởi động lại máy**.

Bước này tránh lỗi `No module named ...` khi đường dẫn file quá dài.

### Bước 3: Tải mã nguồn

Mở **PowerShell** và chạy:

```powershell
git clone -b dev-jk https://github.com/tinigon89/nunif.git C:\nunif-jk
cd C:\nunif-jk
```

Nên để thư mục ở đường dẫn ngắn như `C:\nunif-jk`. Các bước sau đều chạy trong thư mục này.

### Bước 4: Trỏ file cấu hình về thư mục gốc

```powershell
(Get-Content windows_package\setenv.bat) -replace 'NUNIF_DIR=%ROOT_DIR%nunif', 'NUNIF_DIR=%ROOT_DIR%..' | Set-Content windows_package\setenv.bat
git update-index --skip-worktree windows_package/setenv.bat
```

Lệnh thứ hai giúp git bỏ qua thay đổi này khi cập nhật về sau.

### Bước 5: Cài Python riêng cho nunif

```powershell
cd windows_package
Invoke-WebRequest https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip -OutFile python.zip
Expand-Archive python.zip python -Force
Remove-Item python.zip
Add-Content -Path python\python312._pth -Value "..\..", "import site"
Invoke-WebRequest https://bootstrap.pypa.io/get-pip.py -OutFile python\get-pip.py
.\python\python.exe python\get-pip.py --no-warn-script-location
cd ..
```

Python này nằm riêng trong `windows_package\python`, không ảnh hưởng Python khác trên máy.

### Bước 6: Cài thư viện

Bước này tải khoảng 3 GB, mất 10 đến 20 phút tùy mạng:

```powershell
.\windows_package\python\python.exe -m pip install --no-cache-dir -r requirements-torch.txt
.\windows_package\python\python.exe -m pip install --no-cache-dir -r requirements.txt
.\windows_package\python\python.exe -m pip install --no-cache-dir -r requirements-gui.txt
```

### Bước 7: Tải mã nguồn model

```powershell
.\windows_package\python\python.exe -m iw3.update_hub
```

Nếu báo lỗi `KeyError: 'Authorization'`, nghĩa là GitHub đang giới hạn số lượt tải. Chờ 1 giờ rồi chạy lại lệnh này.

### Bước 8 (tùy chọn): Tải model Ultimate DAV2

Đây là model chất lượng tốt mà không chậm hơn model mặc định. Model chỉ được dùng phi thương mại.

Tải 3 file sau từ https://huggingface.co/Jokeru1983/Ultimate_DAV2_ViT-S_Gaming và chép vào `C:\nunif-jk\iw3\pretrained_models\hub\checkpoints`, giữ nguyên tên file:

- `ultimate_dav2_vits_INet_UL.safetensors`
- `ultimate_dav2_vits_INet_quality.safetensors`
- `ultimate_dav2_vitB_INet_quality.safetensors`

Nếu chưa có thư mục `checkpoints`, bạn tự tạo.

### Bước 9: Mở iw3-desktop

Bấm đúp `C:\nunif-jk\windows_package\iw3-desktop-gui.bat`.

Lần mở đầu tiên có thể mất 1 đến 2 phút. Lần bấm **Start** đầu tiên, iw3 sẽ tự tải model depth.

---

## Phần 2: Kết nối kính bằng Virtual Desktop

### Bước 1: Cài Virtual Desktop trên kính

Mở **Pico Store** hoặc **Meta Store** trên kính, mua và cài ứng dụng **Virtual Desktop**.

### Bước 2: Cài Virtual Desktop Streamer trên máy tính

Tải và cài từ https://www.vrdesktop.net.

Mở Streamer, nhập tên tài khoản của kính. Ứng dụng Virtual Desktop trên kính sẽ hiện đúng tên cần nhập.

### Bước 3: Chuẩn bị mạng

Máy tính cắm dây LAN vào router. Kính bắt Wi-Fi **5 GHz hoặc 6 GHz** của cùng router đó.

### Bước 4: Kết nối

Mở Virtual Desktop trên kính và chọn tên máy tính của bạn. Lúc này bạn sẽ thấy màn hình Windows trong kính.

### Bước 5: Chuẩn bị màn hình thứ hai

Cửa sổ 3D **không được nằm trên màn hình đang bị chụp**. Nếu không, iw3 sẽ chụp lại chính nó và tạo ra hình gương lặp vô tận.

- Nếu máy có 2 màn hình: phát phim trên màn 1, cửa sổ 3D để ở màn 2.
- Nếu máy chỉ có 1 màn hình: thêm một **màn hình ảo** (Virtual Monitor) trong cài đặt của Virtual Desktop.

### Bước 6: Cấu hình iw3-desktop

Trong cửa sổ iw3-desktop, chỉnh như sau:

| Mục | Giá trị |
|---|---|
| View Mode | `Local Viewer` |
| Screenshot | `wc_cuda` |
| Monitor Index | Số của màn hình đang phát phim, thường là `0` |
| Depth Model | `Ultimate_DAV2_B` nếu đã làm Bước 8 Phần 1, nếu không thì `Any_B`. Bỏ tick **List small model only** để thấy model này. |
| Method | `row_flow_v3_sym` |
| 3D Strength | `1.5` |
| Convergence Plane | `constant` và `0.5` |
| Synthetic View | `both` |
| Foreground Scale | `0` |
| Edge Fix | `2` và `1` |
| Flicker Reduction | Bật, `0.9` |
| Stereo Format | `Full SBS` |
| Streaming FPS | `60`. Nếu thấy giật thì giảm xuống `48`. |
| Streaming Resolution | `1080` |

### Bước 7: Bắt đầu

Bấm **Start**. Cửa sổ **Local Viewer** sẽ hiện ra. Kéo cửa sổ này sang màn hình thứ hai rồi nhấn **F11** để phóng toàn màn hình.

### Bước 8: Xem 3D trên kính

Trong Virtual Desktop trên kính, chuyển sang xem màn hình thứ hai. Sau đó bật chế độ **3D Side-by-Side** cho màn hình này trong phần cài đặt hiển thị của Virtual Desktop.

Tên mục cài đặt có thể khác nhau giữa các phiên bản Virtual Desktop. Hãy tìm mục có chữ **3D** hoặc **SBS**.

Giờ bạn có thể mở phim trên màn hình 1 và xem dạng 3D trong kính.

---

## Phím tắt trong lúc xem

| Phím | Tác dụng | Dùng được khi |
|---|---|---|
| `]` / `[` | Tăng hoặc giảm độ nổi 3D, mỗi lần 0.1 | Ở bất kỳ cửa sổ nào |
| `Alt+]` / `Alt+[` | Đẩy điểm hội tụ ra xa hoặc kéo lại gần, mỗi lần 0.1 | Ở bất kỳ cửa sổ nào |
| `Ctrl+]` / `Ctrl+[` | Tăng hoặc giảm độ nổi tiền cảnh, mỗi lần 0.5 | Ở bất kỳ cửa sổ nào |
| `F` | Bật hoặc tắt dòng hiển thị FPS | Đang chọn cửa sổ Local Viewer |
| `C` | Bật hoặc tắt chế độ click chuột xuyên qua cửa sổ 3D | Đang chọn cửa sổ Local Viewer |
| `F11` / `Esc` | Phóng toàn màn hình hoặc thoát toàn màn hình | Đang chọn cửa sổ Local Viewer |

- Mỗi lần bạn đổi thông số, giá trị mới hiện trên màn hình trong 3 giây. Giá trị được lưu cho lần mở sau.
- Các phím `[` `]` theo bố cục bàn phím US. Trong lúc iw3 đang chạy, ứng dụng khác sẽ không nhận được các phím này.
- Khi bật click xuyên qua, bấm chuột trong cửa sổ 3D sẽ bấm vào đúng vị trí tương ứng trên màn hình phim. Bấm vào nửa trái hay nửa phải đều được.

---

## Cập nhật bản mới

```powershell
cd C:\nunif-jk
git pull
.\windows_package\python\python.exe -m pip uninstall -y -r uninstall-packages.txt
.\windows_package\python\python.exe -m pip install --no-cache-dir --upgrade -r requirements-torch.txt
.\windows_package\python\python.exe -m pip install --no-cache-dir --upgrade -r requirements.txt
.\windows_package\python\python.exe -m pip install --no-cache-dir --upgrade -r requirements-gui.txt
.\windows_package\python\python.exe -m iw3.update_hub
```

**Không dùng `update.bat`, `install.bat` hay `update-installer.bat`** trong thư mục `windows_package`. Các file này dành cho bản gốc, sẽ ghi đè cấu hình và có thể xóa thay đổi của bạn.

---

## Sự cố thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Hình gương lặp vô tận | Cửa sổ Local Viewer đang nằm trên màn hình bị chụp. Kéo nó sang màn hình khác (xem Bước 5 Phần 2). |
| Giật hoặc FPS thấp | Nhấn `F` để xem FPS. Nếu số đầu thấp hơn số `capture`, máy đang thiếu sức GPU: giảm Streaming FPS xuống `48`, đổi Depth Model sang `Ultimate_DAV2_UL` hoặc `Any_V2_S`, hoặc tắt bớt ứng dụng dùng GPU. Nếu cả ba số cùng thấp, có thể chỉ là màn hình ít thay đổi. |
| Lỗi `Cannot find callable ... in hubconf` | Chạy lại Bước 7 Phần 1. |
| Lỗi `KeyError: 'Authorization'` khi cập nhật | GitHub đang giới hạn lượt tải. Chờ 1 giờ rồi chạy lại. |
| Lỗi `No module named ...` | Làm lại Bước 2 Phần 1 và khởi động lại máy. |
| Cắm thêm màn hình, hình bị đứng một chút | Bình thường. iw3 tự kết nối lại màn hình sau khoảng nửa giây. |
| Phím `[` `]` không có tác dụng | Kiểm tra bàn phím đang dùng bố cục US, và cửa sổ iw3-desktop đang ở trạng thái **Start**. |
| Muốn xóa cấu hình đã lưu | Xóa thư mục `C:\nunif-jk\tmp`. |

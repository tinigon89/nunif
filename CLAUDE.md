# CLAUDE.md — ghi chú cho fork nunif của tinigon89

Đọc thêm `AGENTS.md` của upstream (ruff, mypy, quy ước code). File này chỉ ghi những gì riêng của fork và máy này.

## Bố cục thư mục

- `E:\nunif-dev` là thư mục gốc **và** là git repo. Không có clone lồng trong `windows_package/nunif` nữa.
- Python đóng gói: `windows_package\python\python.exe` (Python 3.12 embeddable). File `windows_package\python\python312._pth` trỏ `..\..` nên import mã nguồn từ gốc.
- `windows_package\setenv.bat` đã sửa `NUNIF_DIR=%ROOT_DIR%..` và được đánh dấu `git update-index --skip-worktree`, không đưa vào commit.
- Model nằm ở `iw3\pretrained_models\hub\checkpoints`. Config GUI ở `tmp\iw3-desktop.cfg`. Không liệt kê hai thư mục này (xem AGENTS.md).
- Chạy lệnh bằng Python đóng gói từ thư mục gốc, ví dụ:
  `windows_package\python\python.exe -m iw3.desktop.gui`

## Nhánh git

| Nhánh  | Vai trò | Remote |
|--------|---------|--------|
| `dev`    | bản sao sạch của upstream, **không commit lên đây** | `origin/dev`, `upstream/dev` |
| `dev-jk` | dev + code riêng, dùng hằng ngày | `origin/dev-jk` |

- `origin` = fork https://github.com/tinigon89/nunif, `upstream` = nagadomi/nunif. Credential helper của repo là một helper nhỏ gọi `gh auth token --user tinigon89`, nên push vẫn đúng tài khoản dù gh đang active tài khoản khác (doopldeveloper). Nếu push báo `could not read Password`, kiểm tra `gh auth status` còn đăng nhập tinigon89.
- Đóng góp ngược: tạo nhánh từ `dev`, cherry-pick commit cần gửi, mở PR. Không gửi thẳng `dev-jk`.

### Quy trình lấy bản mới từ tác giả

```
git checkout dev
git pull --ff-only upstream dev
git push origin dev
git checkout dev-jk
git merge dev            # giải quyết xung đột nếu có, thường chỉ là định dạng
git push
```

Sau đó cài dependency **bằng pip**, không dùng `update.bat`:

```
windows_package\python\python.exe -m pip install --no-cache-dir --upgrade -r requirements-torch.txt
windows_package\python\python.exe -m pip install --no-cache-dir --upgrade -r requirements.txt
windows_package\python\python.exe -m pip install --no-cache-dir --upgrade -r requirements-gui.txt
```

**Cảnh báo:** `update.bat` chạy `git pull --ff` và nếu thất bại sẽ `git reset --hard`. Không bao giờ chạy nó khi đang merge dở hoặc có thay đổi chưa commit.

## Hub cache của torch

- Các repo code model (`nagadomi_Depth-Anything_iw3_main`, `..._Depth-Anything-3_iw3_main`, `..._Video-Depth-Anything_iw3_main`...) được torch.hub cache trong `iw3\pretrained_models\hub`. torch.hub **không tự cập nhật** cache này.
- Khi upstream đổi hub repo (ví dụ thêm Ultimate DAV2) sẽ gặp lỗi kiểu `Cannot find callable UltimateDAV2 in hubconf`. Cách sửa chuẩn: chạy `windows_package\python\python.exe -m iw3.update_hub` (lệnh mới từ 2026-10-16, chỉ làm mới cache hub; `update.bat` của upstream cũng gọi nó và không tải sẵn model nữa). Xóa thư mục cache rồi để torch.hub tải lại cũng được. Kiểm tra nhanh bằng cách so `hubconf.py` trong cache với bản raw trên GitHub.
- `update_hub` gọi GitHub API nhiều lần; hạn mức ẩn danh 60 lượt/giờ dễ cạn, khi đó torch.hub ném `KeyError: 'Authorization'` (lỗi của torch khi thử lại). Chạy kèm token: `GITHUB_TOKEN="$(gh auth token --user tinigon89)" windows_package/python/python.exe -m iw3.update_hub`.
- Ultimate DAV2 (cc-by-nc) đã tải ngày 2026-10-12 vào `checkpoints` với tên `ultimate_dav2_vits_INet_UL`, `ultimate_dav2_vits_INet_quality`, `ultimate_dav2_vitB_INet_quality` (.safetensors). Đo được UL 7.3 ms, S 8.0 ms, B 8.8 ms, pipeline 50 đến 56 fps, ngang Any_V2_S.

## Kiểm thử và lint

- Upstream dùng pytest, test nằm trong từng package (`pytest.ini`, `tests/README.md`). Test desktop của fork ở `iw3/tests/test_desktop_*.py`. pytest đã cài trong Python đóng gói:
  `windows_package\python\python.exe -m pytest iw3/tests -k desktop -q`
  (chạy cả bộ iw3: `-m pytest iw3/tests -m "not slow"`; các test smoke cần video mẫu và lâu).
- Lint: `windows_package\python\python.exe -m ruff check --fix <file>` rồi `ruff format <file>`. ruff đã cài trong Python đóng gói. `.flake8` cũ không còn là chuẩn.
- Đồng bộ upstream gần nhất: 2026-11-26 (upstream dev 9e1e1868), xung đột ở `iw3/desktop/utils.py` và `local_viewer.py`. Upstream đã tách hàm chính thành `init_desktop_pipeline` / `run_desktop_processing_loop`; phần riêng của fork trong `utils.py` chỉ còn: import `params`, `adjust_param`, cập nhật `args.state["fps_stats"]` trong vòng lặp, và khối tạo `LocalViewer`. Khi xung đột lần sau, lấy `utils.py` của upstream rồi gắn lại bốn phần này.
- `windows_package/setenv.bat` là skip-worktree; nếu upstream sửa file đó thì `git merge --ff-only` báo "local changes would be overwritten": `git update-index --no-skip-worktree`, `git stash push -- windows_package/setenv.bat`, merge, `git stash pop`, rồi `--skip-worktree` lại. Giữ stash trong lúc chuyển nhánh.
- Gỡ gói cũ khi đồng bộ: `python -m pip uninstall -y -r uninstall-packages.txt` trước khi cài requirements.
- E2E Local Viewer: chạy `python -u -m iw3.desktop --local-viewer --screenshot wc_cuda ...` rồi đọc dòng `Estimated FPS` (phân cách bằng `\r`). Bơm sự kiện giả qua `wx.CallAfter` thay vì gửi phím chuột thật để không bấm nhầm vào desktop.
- Có thể chụp framebuffer của viewer bằng `glReadPixels` sau `SetCurrent` để kiểm tra OSD bằng mắt.

## Tính năng riêng trên dev-jk (iw3/desktop)

- Hotkey chỉnh thông số, bước nhảy và dải trong `iw3/desktop/params.py`: `[` / `]` 3D Strength ±0.1; `Ctrl+[` / `Ctrl+]` Foreground Scale ±0.5 (cập nhật luôn `args.mapper`); `Alt+[` / `Alt+]` Convergence ±0.1. Cả sáu là **global hotkey** (RegisterHotKey) khi viewer đang chạy, nhận ở mọi cửa sổ và bị lấy khỏi app khác tới khi đóng viewer. Mã phím theo layout US (VK_OEM_4 / VK_OEM_6). `adjust_param` gọi `update_runtime_stream_settings` của upstream nên mapper và model hội tụ sod_v1 cùng được cập nhật; GUI tự đọc lại giá trị mỗi giây (cơ chế của upstream) nên fork không còn hook GUI riêng.
- `F` (viewer có focus) bật tắt OSD cố định `FPS 57 | capture 60 | render 57` = Estimated / Screenshot / Streaming FPS, cập nhật mỗi giây; OSD tạm 3 giây của phím khác được ưu tiên hiện trước rồi dòng FPS quay lại.
- Khung Điều chỉnh của GUI hiện hai dòng gợi ý phím tắt khi chạy Local Viewer, và tooltip trên ba ô số cùng hai nút. Chữ được tạo trong `iw3/desktop/hotkey_hints.py` từ `GLOBAL_HOTKEYS` và `ADJUSTABLE_PARAMS`, khoảng trắng trong mỗi mục là NBSP để `Wrap()` chỉ xuống dòng sau dấu "·". Fork thêm vài dòng vào `iw3/desktop/gui.py` (khối `try: from . import hotkey_hints` đặt **sau** toàn bộ import để không làm ruff sắp lại import của upstream).
- Bản dịch tiếng Việt: `iw3/locales/vi_VN.yml`, test `iw3/tests/test_locale_vi.py` quét mọi chuỗi `T("...")` của các GUI và `hotkey_hints.py`. "Depth" dịch là "Độ sâu:" vì code ghép `T("Depth") + " " + T("Resolution")`.
- "Giữ ổn định độ sâu" (Stable Depth, `iw3/depth_stabilizer.py`, 2026-12-23): ô trong khung Điều chỉnh, mặc định bật, đổi được khi đang chạy; CLI là `--stable-depth` (mặc định tắt). Khớp scale + shift của mỗi khung với khung trước rồi trôi về thang min/max (hằng số 0.55 giây), đặt lại khi chuyển cảnh (đổi histogram màu > 0.15 và đổi hình > 0.15), phần vượt thang được nén chứ không cắt phẳng. Khi bật thì decay của Giảm nhấp nháy không dùng tới. `update_depth_stabilizer` được gọi trước `process_image` trong vòng lặp desktop. Chỉ sửa thang, không sửa được chỗ model đoán sai hình dạng. Đo trên phim Hsin's Trail 25-95 s: vùng tranh con cáo nhảy tối đa 34 → 11 trong 0.2 s, FPS không đổi, độ trễ +1 ms.
- `C` bật tắt click-through, chỉ khi viewer có focus. Click trái, click phải, lăn chuột trong viewer được chuyển sang monitor đang capture qua SendInput (`iw3/desktop/click_through.py`). Gửi nhấn và nhả cùng lúc lúc nhả chuột, trả con trỏ và focus về viewer sau mỗi click. Tắt khi capture theo Window Name.
- OSD: `set_status` của cửa sổ viewer vẽ chữ đè lên khung hình 3 giây, mỗi mắt một lần (SBS hai nửa, TB trên dưới, anaglyph một lần). Viewer tự vẽ lại khung cuối khi OSD xuất hiện hoặc hết hạn.
- Capture tự mở lại: cả wc_cuda và wc_mp lặp lại khi phiên capture tự kết thúc (cắm thêm màn hình làm Windows Graphics Capture đóng phiên). Trước đây lỗi `RuntimeError: thread is dead`.

## Hiệu năng đã đo trên máy này (RTX 4090, màn 4K 120 Hz)

- Dùng `wc_cuda`. wc_mp chỉ 27 đến 35 fps vì copy CPU 35 ms mỗi khung 4K.
- Any_V2_S 10 ms, Any_B 9.6 ms, Any_V2_N_B 8.7 ms, Distill_Any_S 7.3 ms, VDA_Stream_S 14 ms, ZoeD_Any_N 24 ms, Any_V3_Mono 22 ms và pipeline chỉ 26 đến 28 fps dù hạ độ phân giải. Model Base chạy gần bằng Small ở độ phân giải 392.
- Local Viewer đạt 59 fps với torch 2.13 trở lên. Với torch 2.7.1 trước đây bị kẹt 45 fps do `SwapBuffers` chờ vsync giữ GIL.
- Sau đồng bộ 2026-11-26 (EcoQoS opt-out và các tối ưu của upstream), Estimated FPS với cửa sổ tự vẽ 60 Hz: Ultimate_DAV2_B constant 82 đến 86, Any_V2_S 75 đến 78; viewer giữ 59. Bảng GPU bên dưới đo trước đợt này.
- sod_v1 trước đây cắt đôi FPS (36 so với 58). Nguyên nhân chính: model SOD (U2NETP) phát 1188 kernel nhỏ mỗi lần gọi, tốn 14 ms thời gian CPU phát lệnh; phụ là `d[mask]` trong `depth_position_from_ratio` ép CPU chờ GPU. Đã sửa trên dev-jk: `depth_position_from_ratio` dùng `nanquantile` kích thước cố định, và `ConvergenceEstimator.cuda_graph` (bật trong `init_desktop_pipeline`, tắt mặc định cho video offline) replay model qua CUDA graph, tối đa `MAX_CUDA_GRAPHS` kích thước. Sau sửa: sod_v1 năng lực 57 đến 62, viewer 54.5; constant 73 đến 81, viewer 58. Kết quả giống hệt từng bit (test `iw3/tests/test_convergence_estimator.py`). Chưa gửi PR cho upstream theo yêu cầu người dùng.
- CUDA graph cho model depth (2026-12-23, `iw3/cuda_graph.py`, bật trong `init_desktop_pipeline`, tắt khi dùng torch.compile): Depth-Anything V1/V2 và Any_V3_S/B, kết quả giống hệt từng bit. Ghi graph sau 10 khung cùng kích thước, lỗi thì tự về chế độ thường. Phải `gc.collect()` và tắt gc trong lúc ghi: gc hủy một graph cũ giữa chừng sẽ làm hỏng graph đang ghi. Đo Ultimate_DAV2_B, 4K, Half SBS: row_flow_v3_sym viewer 54.7 → 59.1 fps, độ trễ 20 → 13 ms, CPU 116 → 63 % một nhân; mlbw_l4 29.4 → 32.1 fps, 43 → 39 ms. Khi GPU bão hòa thì gần như không lợi thêm.
- Khi bật graph với row_flow, `Estimated FPS` (ô đầu của dòng `F`) chỉ là thời gian CPU phát lệnh nên có thể hiện hơn 200. Xem số render / Streaming FPS.
- **mlbw_l4 ở 4K chỉ khoảng 30 fps** (mlbw_l2 khoảng 38) vì GPU bão hòa; row_flow_v3_sym giữ 59. Các bảng FPS ở file này đo với row_flow_v3_sym.
- Any_V3_S / Any_V3_B (thêm 2026-12-23) chỉ chạy phần depth của DA3 any-view, `depth_only()` vá model lúc nạp chứ không sửa hub cache. Nhìn mờ hơn DA2, người dùng vẫn muốn giữ để chọn.
- Hạ độ phân giải màn hình, giảm Depth Resolution, tắt Edge Fix, đổi stereo method đều không tăng FPS đáng kể. Không gợi ý những cách đó.
- torch.compile cần `windows_package\torch_compile\install_python_dev.bat` vì Python embeddable thiếu `Python.h`. Lợi ích thấp với V2_S.
- Virtual Desktop Streamer chạy nền và mã hóa 4K làm FPS tụt khoảng 15. Khi đó đặt Streaming FPS 48 cho phim 24 fps.

## GPU mỗi model khi chạy bình thường (đo 2026-10-13, 60 fps, màn hình luôn đổi khung, row_flow_v3_sym, Edge Fix 4)

| Cấu hình | GPU util | Công suất | FPS viewer |
|---|---|---|---|
| nền (chỉ DWM 4K 120 Hz + cửa sổ anim) | ~30 % | 65 W | |
| NULL depth + NULL method | 39 % | 118 W | 58 |
| NULL depth + row_flow_v3_sym | 40 % | 156 W | 57 |
| Ultimate_DAV2_UL | 62 % | 197 W | 57 |
| Ultimate_DAV2_S | 66 % | 198 W | 54 |
| Any_V2_S | 62 % | 200 W | 57 |
| Ultimate_DAV2_B | 80 % | 256 W | 51 |
| Any_B | 82 % | 268 W | 58 |
| Any_V2_N_B | 85 % | 267 W | 49 |
| VDA_Stream_S | 77 % | 223 W | 45 |
| Any_V3_Mono | 93 % | 315 W | 29 |

- Công suất là thước đo tin cậy hơn util %. Small tốn thêm ~135 W, Base ~190 W, V3 ~250 W so với nền.
- Muốn chừa GPU cho game thì dùng Small (UL hoặc Any_V2_S, ~62 %), Base chiếm ~80 % nên gần như không còn chỗ.

## Chạy song song với game (đo 2026-10-13, Ultimate_DAV2_B + row_flow_v3_sym, màn hình luôn đổi khung)

| GPU bị game chiếm | FPS iw3 |
|---|---|
| không | 58 |
| game 60 fps, ~8 ms GPU mỗi khung (~50 %) | 57 |
| game 60 fps, ~12 ms mỗi khung (~75 %) | 45 |
| game 120 fps, ~6 ms mỗi khung (~72 %) | 43 |
| GPU bão hòa 99 % | 27 đến 30 |

- iw3 cần khoảng 8 ms GPU rảnh trong mỗi 16.7 ms để giữ 60 fps. Game phải bị giới hạn fps và render đủ nhẹ để tổng tải còn dưới ~50 %.
- Khi GPU bão hòa, đổi model nhẹ hơn hay method monobw **không** giúp, vì nghẽn là chờ lát cắt GPU chứ không phải FLOPs.
- Đo bằng `scratchpad/gpu_load_duty.py` (tải theo chu kỳ) và `screen_anim.py` (cửa sổ tự vẽ 60 Hz để capture không bị giới hạn bởi màn hình tĩnh). Nếu Screenshot FPS ≈ Estimated FPS thì đang bị giới hạn bởi nội dung, không phải GPU.

## Người dùng

- Trao đổi bằng tiếng Việt. Chỉ dùng iw3-desktop (Local Viewer, Full SBS, Pico 4 qua Virtual Desktop).
- Khi sửa tính năng: thiết kế ngắn trong chat, chờ đồng ý, viết test trước, mỗi việc một commit trên `dev-jk`, push sau khi commit.

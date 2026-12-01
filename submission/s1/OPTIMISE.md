# S1 — Phân tích Profile & Nhật ký Tối ưu Pipeline trên Tesla T4

- **Phần cứng đo:** NVIDIA Tesla T4 (`15,360 MiB`, `sm_75`), 4 vCPU, PyTorch `2.11.0+cu130` ([env.json](../../results/env.json)).
- **Baseline profile:** [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json).
- **Lượt được export:** `amp_fp16` → [results/s1.json](../../results/s1.json).

---

## 1. Chẩn đoán nút thắt TRƯỚC khi sửa (từ `baseline` profile)

Kết quả `python run.py s1 profile --tag baseline` ([profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)):

- `data_wait_ms`: **6.76 ms / step** (~28.0% thời gian mỗi bước)
- `compute_ms`: **17.34 ms / step** (~72.0% thời gian mỗi bước)
- Kết quả `bench_baseline.json`: Train **817.4 img/s** (`loss_tail_mean = 1.8493`), Infer **1,565.1 img/s** (`batch = 16`, `p50 = 4.16 ms`, `p95 = 4.54 ms`, `cold = 0.197 s`, `agreement = 1.0000`).

**Ba nút thắt phát hiện trước khi sửa code:**
1. **Batch quá nhỏ (`16`) & đồng bộ CPU–GPU mỗi step:** Batch 16 chỉ chiếm một phần rất nhỏ VRAM 15 GiB của T4, khiến GPU thiếu song song (underutilized) và chịu overhead gọi kernel/đồng bộ `.item()` quá nhiều lần mỗi epoch.
2. **Đợi dữ liệu & truyền H2D tuần tự (`num_workers=0`, không `pin_memory`/`non_blocking`):** 28% thời gian step bị lãng phí để CPU decode/resize/normalize từng ảnh trên main thread trước khi đẩy sang GPU.
3. **Tiền xử lý ảnh trên CPU & tính toán FP32 thuần:** Ảnh 32×32 được phóng lên 64×64 và chuyển sang `float32` trên CPU rồi mới truyền qua PCIe (tốn băng thông gấp 4 lần `uint8`), đồng thời FP32 không tận dụng được **Turing Tensor Cores (FP16)** của Tesla T4.

---

## 2. Bảng tổng hợp các lượt đo (theo thứ tự thực hiện)

| Tag | File bằng chứng | Train (img/s) | Train Speed-up | Loss Tail | Infer (img/s) | Infer Speed-up | p50 (ms) | p95 (ms) | Cold (s) | Agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | [bench_baseline.json](../../results/s1/bench_baseline.json) | 817.4 | 1.00× | 1.8493 | 1,565.1 | 1.00× | 4.16 | 4.54 | 0.197 | 1.0000 |
| `batch64` | [bench_batch64.json](../../results/s1/bench_batch64.json) | 918.8 | 1.12× | 1.9659 | 2,188.5 | 1.40× | 11.07 | 13.62 | 0.240 | 1.0000 |
| `workers2_pin` | [bench_workers2_pin.json](../../results/s1/bench_workers2_pin.json) | 2,132.2 | 2.61× | 1.8647 | 4,130.0 | 2.64× | 11.14 | 11.30 | 0.351 | 1.0000 |
| `gpu_preprocess` | [bench_gpu_preprocess.json](../../results/s1/bench_gpu_preprocess.json) | 2,101.1 | 2.57× | 1.9537 | 8,629.7 | 5.51× | 13.29 | 13.67 | 0.257 | 0.9975 |
| **`amp_fp16` (chọn)** | [bench_amp_fp16.json](../../results/s1/bench_amp_fp16.json) | **2,787.3** | **3.41×** | **2.0783** | **21,431.4** | **13.69×** | **4.45** | **6.49** | **0.378** | **0.9945** |
| `workers8` *(không giúp)* | [bench_workers8.json](../../results/s1/bench_workers8.json) | 3,030.4 | 3.71× | 2.0783 | 18,999.8 | 12.14× | 5.13 | 9.50 | 0.356 | 0.9945 |

*Mọi lượt tối ưu đều giữ `agreement ≥ 0.9945` (vượt xa ngưỡng 0.98) và `loss_tail_mean ≤ 2.0783` (đạt ngưỡng `≤ 1.15 × 1.8493 = 2.1267`).*

---

## 3. Phân tích từng tag: Nút thắt → Thay đổi → Trước/Sau → Lý do

### Lượt 1: `batch64`
- **Nút thắt thấy được:** Batch 16 quá nhỏ so với 15 GiB VRAM của T4; overhead khởi chạy kernel và vòng lặp Python chiếm tỉ trọng lớn.
- **Thay đổi:** Tăng `BATCH_SIZE: 16 → 64` (train) và `INFER_BATCH: 16 → 128` (infer).
- **Trước → Sau:** Train `817.4 → 918.8 img/s` (**1.12×**); Infer `1,565.1 → 2,188.5 img/s` (**1.40×**); Infer p95 tăng `4.54 → 13.62 ms`.
- **Vì sao:** Batch lớn hơn giảm số lần gọi kernel trên mỗi epoch, nhưng mức tăng vẫn khiêm tốn vì luồng chính CPU (`num_workers=0`) vẫn phải chuẩn bị 64–128 ảnh tuần tự trước mỗi batch. p95 tăng vì mỗi batch giờ chứa 128 ảnh (gấp 8 lần) nên thời gian xử lý trọn 1 batch dài hơn — đúng đánh đổi giữa throughput và latency.

### Lượt 2: `workers2_pin`
- **Nút thắt thấy được:** Sau khi tăng batch, CPU data loading và copy H2D đồng bộ trở thành nút thắt chính khiến GPU phải chờ giữa các batch.
- **Thay đổi:** Bật `num_workers=2`, `pin_memory=True`, `persistent_workers=True` trong `DataLoader` và `non_blocking=True` khi gọi `.to(device)`.
- **Trước → Sau:** Train `918.8 → 2,132.2 img/s` (**2.32× so với `batch64`**, **2.61× so với baseline**); Infer `2,188.5 → 4,130.0 img/s` (**1.89× so với `batch64`**); Cold start tăng nhẹ `0.240 → 0.351 s`.
- **Vì sao:** 2 worker process chuẩn bị batch kế tiếp song song với GPU đang tính batch hiện tại; pinned (page-locked) memory cho phép GPU dùng DMA copy bất đồng bộ qua PCIe mà không cần bước copy trung gian qua staging buffer. Cold start tăng ~0.11 s do chi phí spawn 2 worker ở lần đọc đầu tiên.

### Lượt 3: `gpu_preprocess`
- **Nút thắt thấy được:** Ở inference (không có backward), tốc độ vẫn bị kìm ở `4,130 img/s` vì CPU phải resize 32×32 → 64×64 (`bilinear`) và chuyển sang `float32` cho từng ảnh, đồng thời đẩy lượng dữ liệu lớn qua PCIe.
- **Thay đổi:** Giữ ảnh dạng `uint8` trong `Dataset` (`ParcelImages`), chuyển toàn bộ `_prep()` (ép `float`, chia 255, `F.interpolate`, chuẩn hóa `MEAN/STD`) lên GPU theo cả batch.
- **Trước → Sau:** Infer nhảy vọt `4,130.0 → 8,629.7 img/s` (**2.09× so với `workers2_pin`**, **5.51× so với baseline**); Train giữ mức `2,101.1 img/s` (~tương đương `2,132.2`); `agreement = 0.9975`.
- **Vì sao:** Dung lượng truyền qua PCIe giảm **4×** (`uint8` 1 byte so với `float32` 4 byte) và phép nội suy bilinear được vector hóa song song trên hàng nghìn CUDA core của GPU thay vì chạy trên 2 core CPU. Riêng training không tăng thêm vì lúc này training đã chuyển từ data-bound sang **compute-bound (FP32)**.

### Lượt 4: `amp_fp16` *(Lượt tối ưu nhất — được export)*
- **Nút thắt thấy được:** Cả train (`2,101 img/s`) và infer (`8,630 img/s`) đều đang chạy FP32 nên chưa khai thác được Tensor Cores của Tesla T4; ngoài ra gọi `.item()` mỗi iteration gây đồng bộ ngầm CPU–GPU.
- **Thay đổi:**
  - Train: dùng `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler`, `opt.zero_grad(set_to_none=True)`, `memory_format=torch.channels_last`, giữ `loss.detach()` trên GPU rồi mới chuyển sang `float` cuối epoch.
  - Infer: chuyển model và input sang `dtype=torch.float16` + `torch.channels_last` trong `prepare_for_inference` và `infer_step`.
- **Trước → Sau:**
  - Train: `2,101.1 → 2,787.3 img/s` (**1.33×**, tổng **3.41×** so với baseline).
  - Infer: `8,629.7 → 21,431.4 img/s` (**2.48×**, tổng **13.69×** so với baseline).
  - Infer p95 latency giảm mạnh: `13.67 → 6.49 ms` (chỉ nhỉnh hơn baseline batch 16 đúng ~2 ms nhưng phục vụ gấp 8× ảnh mỗi batch!).
  - `agreement = 0.9945` (≥ 0.98), `cold_start_s = 0.378 s`.
- **Vì sao:** Tesla T4 (`sm_75`) có tốc độ FP16 Tensor Core cao gấp nhiều lần FP32; định dạng NHWC (`channels_last`) khớp với layout tối ưu của cuDNN cho Tensor Cores, giảm đáng kể băng thông bộ nhớ VRAM và thời gian chạy các lớp Conv2D trong ResNet-18.

### Lượt 5 (Thay đổi KHÔNG giúp ích cho serving): `workers8`
- **Giả thuyết ban đầu:** Tăng `NUM_WORKERS` từ `2 → 8` để nạp dữ liệu nhanh hơn nữa cho GPU đang chạy rất nhanh ở FP16.
- **Thay đổi:** Đổi `NUM_WORKERS: 2 → 8` trên cùng cấu hình `amp_fp16`.
- **Trước → Sau:**
  - Infer throughput **giảm**: `21,431.4 → 18,999.8 img/s` (**−11.3%**).
  - Infer p95 latency **tệ hơn**: `6.49 → 9.50 ms` (**+46.4%**).
  - Train nhích nhẹ `2,787.3 → 3,030.4 img/s` (+8.7%) nhưng đổi lại p95 inference tăng mạnh.
- **Vì sao không giúp ích:**
  1. Máy đo chỉ có **4 vCPU** (`cpu_count: 4` trong `env.json`). Tạo 8 DataLoader worker process gây quá tải lập lịch (CPU oversubscription / context switching) và tranh chấp bộ nhớ/IPC queue giữa 8 worker với main process.
  2. Sau bước `gpu_preprocess`, việc của mỗi worker trên CPU cực nhẹ (chỉ cắt mảng `uint8` từ RAM), nên 2 worker đã dư sức bão hòa đường nạp. Thêm worker không giảm thời gian chờ GPU mà chỉ tăng độ trễ đuôi (tail latency) cho inference.
- **Quyết định:** Giữ `NUM_WORKERS = 2` và export tag `amp_fp16` vào [results/s1.json](../../results/s1.json) (`X_gpu_img_s = 21,431.38 img/s`, `p95 = 6.49 ms`, `T_cold_s = 0.378 s`).

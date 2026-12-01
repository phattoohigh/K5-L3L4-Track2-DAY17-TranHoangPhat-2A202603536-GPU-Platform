# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Trần Hoàng Phát
- **MSSV:** `2A202603536` ([submission/student.txt](../../submission/student.txt))
- **Lớp:** K5 · L3/L4 · Track 2
- **Email:** `156787839+phattoohigh@users.noreply.github.com`
- **Link repo bài nộp:** https://github.com/phattoohigh/K5-L3L4-Track2-DAY17-TranHoangPhat-2A202603536-GPU-Platform
- **Ngày học Day17 theo lịch lớp:** Day17 (Track 2 — GPU Platform)
- **Môi trường S1 và laptop S2:**
  - **S1 (GPU):** NVIDIA Tesla T4 (`15,360 MiB`, `sm_75`), Driver `580.178.04`, CUDA `13.0`, cuDNN `92700`, PyTorch `2.11.0+cu130`, Python `3.13.16`, Linux `6.18.55+` (4 vCPU) — [results/env.json](../../results/env.json).
  - **S2 (Laptop):** macOS (`Darwin 27.0.0`, Apple Silicon `arm64`, 10 CPU cores, start method `spawn`) — [results/local.json](../../results/local.json).
- **Nguồn S1:** Số đo thực tế trên GPU NVIDIA Tesla T4 (`valid: true`, không dùng fixture dự phòng).

---

## 2. Tóm tắt cách làm

1. **CP1 (Chuẩn bị môi trường):** Khai báo `2A202603536` trong `submission/student.txt`, kiểm tra môi trường GPU (`results/env.json`) và laptop (`results/local.json`, gợi ý `n_workers = 8`).
2. **CP2 (S1 — Tối ưu 1 GPU):** Profile baseline trên Tesla T4 phát hiện 28% thời gian chờ dữ liệu (`data_wait_ms = 6.76 ms` vs `compute_ms = 17.34 ms`), batch nhỏ (16), tiền xử lý `float32` trên CPU và chưa dùng Tensor Cores FP16. Tối ưu từng bước độc lập qua 5 tag (`batch64` → `workers2_pin` → `gpu_preprocess` → `amp_fp16` → `workers8`), đạt **13.69×** tốc độ inference (`21,431.4 img/s`, `p95 = 6.49 ms`) và **3.41×** train (`2,787.3 img/s`, giữ `agreement = 0.9945`), đồng thời ghi nhận bước `workers8` làm tụt inference −11.3% trên máy 4 vCPU.
3. **CP3–CP4 (S2 — Cụm worker):** Lưu dự đoán cho `n_workers = 8` trước khi đo matrix; sửa lỗi `spawn` trong `demo_spawn.py`, sửa pickle `lambda` trong `run_processes` và viết `run_async` với `asyncio.Semaphore`; đo đủ 12/12 ô matrix và đường cong scaling W1 (`n = 1, 2, 4, 8`, Amdahl `s = 12.6%`). Sửa 2 lỗi sharding bằng `blake2b(parcel_id)` (`imbalance = 1.017×`, 0 mất/trùng). Thiết kế `policy_queue` dựa trên ước lượng tốc độ đến + xả hàng đợi + hysteresis theo `cold_s`, giảm `p95_wait` từ `182 s` (CPU HPA) xuống `1.0 s` và giảm tổng chi phí **86.6×**.
4. **CP5 (S3 — Thiết kế scale 100×):** Thiết kế hệ thống **LogiX-VN Parcel Vision Classifier** mở rộng từ 1 băng chuyền (120 req/s) lên 100 băng chuyền toàn quốc (`12,000 req/s peak`, SLO `120 ms`), liên kết trực tiếp số đo `X_gpu_img_s`, `T_cold_s` từ S1 và Amdahl `s`, sharding, queue autoscaling từ S2, hoàn thiện `design.yaml`, `DESIGN.md` và 3 Kubernetes manifests.

**Trạng thái hoàn thành:** Hoàn thành toàn bộ CP1–CP5 (`14/14` mục `status`, `22/22` mục `s3 check`, `67/67` điểm tự kiểm script, không vi phạm `FROZEN.sha256`).

---

## 3. Kết quả và bằng chứng

### S1 — GPU
- Phân tích stack & 2 câu hỏi tương thích: [submission/s1/STACK.md](../../submission/s1/STACK.md)
- Nhật ký tối ưu từng tag: [submission/s1/OPTIMISE.md](../../submission/s1/OPTIMISE.md)
- Kết quả export: [results/s1.json](../../results/s1.json) (từ tag `amp_fp16`)
- Bằng chứng raw:
  - Profile baseline: [results/s1/profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)
  - Baseline: [results/s1/bench_baseline.json](../../results/s1/bench_baseline.json) (`train 817.4`, `infer 1,565.1 img/s`, `p95 4.54 ms`)
  - `batch64`: [results/s1/bench_batch64.json](../../results/s1/bench_batch64.json) (`train 918.8`, `infer 2,188.5 img/s`)
  - `workers2_pin`: [results/s1/bench_workers2_pin.json](../../results/s1/bench_workers2_pin.json) (`train 2,132.2`, `infer 4,130.0 img/s`)
  - `gpu_preprocess`: [results/s1/bench_gpu_preprocess.json](../../results/s1/bench_gpu_preprocess.json) (`train 2,101.1`, `infer 8,629.7 img/s`)
  - **`amp_fp16` (chọn export):** [results/s1/bench_amp_fp16.json](../../results/s1/bench_amp_fp16.json) (`train 2,787.3` [3.41×], `infer 21,431.4 img/s` [13.69×], `p95 6.49 ms`, `cold 0.378 s`, `agreement 0.9945`)
  - `workers8` *(thay đổi không giúp ích cho inference)*: [results/s1/bench_workers8.json](../../results/s1/bench_workers8.json) (`infer` giảm còn `18,999.8 img/s` [−11.3%], `p95` tăng lên `9.50 ms` [+46.4%] do oversubscribe 8 worker trên máy 4 vCPU khi CPU prep đã chuyển lên GPU).

### S2 — Cụm worker
- Dự đoán ban đầu (lưu trước khi đo matrix): [submission/s2/predictions.yaml](../../submission/s2/predictions.yaml)
- Phân tích chi tiết (dự đoán vs đo, Amdahl `s`, shard, so sánh policy): [submission/s2/FINDINGS.md](../../submission/s2/FINDINGS.md)
- Kết quả export tổng hợp: [results/s2.json](../../results/s2.json)
- Bằng chứng từng bước:
  - Code đã sửa: [lab/s2/demo_spawn.py](../../lab/s2/demo_spawn.py), [lab/s2/executors.py](../../lab/s2/executors.py), [lab/s2/shard.py](../../lab/s2/shard.py), [lab/s2/policy.py](../../lab/s2/policy.py)
  - Matrix 12/12 ô: [results/s2/matrix.json](../../results/s2/matrix.json) (`W1 proc 3.18×`, `W2 threads 6.10×`, `W3 threads 7.88× / async 7.86×`)
  - Scaling W1: [results/s2/scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`s ≈ 0.126` → `12.6%`, `E(4) = 79.0%` vs `E(8) = 46.0%`)
  - Sharding: [results/s2/shard.json](../../results/s2/shard.json) (`6,000/6,000` đúng một lần, `imbalance = 1.017×`)
  - Autoscaler CPU vs Queue: [results/s2/autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 = 182 s`, `cost = 38,608.8`) vs [results/s2/autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 = 1.0 s`, `cost = 445.6`; tỉ số chi phí trên 6 seed công khai so với tham chiếu: `0.48×–0.86×`).

### S3 — Thiết kế scale
- Ứng dụng: **LogiX-VN Parcel Vision Classifier (100× National Hub Scale)** (`12,000 req/s peak`, SLO `120 ms`).
- Thiết kế máy đọc được: [submission/s3/design.yaml](../../submission/s3/design.yaml)
- Tài liệu thiết kế trả lời đủ 8 câu hỏi: [submission/s3/DESIGN.md](../../submission/s3/DESIGN.md)
- Kubernetes Manifests (3 file):
  - [submission/s3/manifests/01-gateway-deployment.yaml](../../submission/s3/manifests/01-gateway-deployment.yaml)
  - [submission/s3/manifests/02-gpu-inference-deployment.yaml](../../submission/s3/manifests/02-gpu-inference-deployment.yaml)
  - [submission/s3/manifests/03-keda-scaledobject.yaml](../../submission/s3/manifests/03-keda-scaledobject.yaml)

---

## 4. Quyết định kỹ thuật

1. **Chuyển tiền xử lý lên GPU + FP16 `channels_last` (`amp_fp16`) và giữ `NUM_WORKERS = 2`:**
   - Dữ liệu `uint8` qua PCIe giảm 4× băng thông; FP16 trên Tensor Cores Tesla T4 đẩy inference lên `21,431.4 img/s` và kéo `p95` từ `13.67 ms` xuống `6.49 ms`. Khi thử `NUM_WORKERS = 8` trên 4 vCPU, inference tụt 11.3% và p95 tăng 46.4%, nên giữ `NUM_WORKERS = 2`.
2. **Policy autoscaling dựa trên tốc độ đến + xả backlog (`lab/s2/policy.py`):**
   - Ban đầu lấy `max(needed_for_running, needed_for_queue)` khiến hàng đợi tồn đọng không được xả kịp khi `cold_s = 10 s` (chi phí tới `1.86×` tham chiếu). Chuyển sang ước lượng $\hat{\lambda} = \text{running} + \Delta \text{waiting}/\Delta t$ cộng tốc độ xả $\text{waiting}/H_{\text{drain}}$ kèm hysteresis theo `cold_s`, kéo chi phí xuống `0.48×–0.86×` tham chiếu trên mọi seed công khai.
3. **Một con số sẵn sàng bảo vệ trong vấn đáp:**
   - **`replicas_peak = 4` cho tầng `gpu-inference` trong S3 (`design.yaml`):**
     - *Nguồn:* Tính từ $\lceil \lambda_{\text{peak}} \cdot \text{share} / (X \cdot \rho) \rceil = \lceil 12{,}000 \times 1.0 / (5{,}000 \times 0.7) \rceil = \lceil 3.43 \rceil = 4$ replica (đơn vị: pod, mỗi pod 1 GPU Tesla T4). Giá trị $X = 5{,}000\text{ img/s}$ được chiết khấu bảo thủ từ mức đo thực tế $X_{\text{gpu}} = 21{,}431.4\text{ img/s}$ ở S1 (`results/s1.json`) để chừa biên cho gRPC, batch nhỏ hơn và tail latency.
     - *Tác động khi đầu vào đổi:* Nếu tải đỉnh tăng gấp đôi ($\lambda_{\text{peak}} = 24{,}000$) thì cần $\lceil 24{,}000 / 3{,}500 \rceil = 7$ replica (chi phí GPU tăng 1.75×); hoặc nếu giữ 4 replica mà tăng $X$ lên $9{,}000\text{ img/s}$ bằng batch lớn hơn thì chịu đánh đổi tăng `p95` batch wait.

---

## 5. Khó khăn và cách xử lý

1. **Môi trường Python trên macOS thiếu `PyYAML` ở bản `python3` mặc định (3.15):**
   - *Dấu hiệu:* `python3 run.py s3 check` báo `ModuleNotFoundError: No module named 'yaml'`.
   - *Cách xử lý:* Dùng `/opt/homebrew/bin/python3.11` đã cài sẵn `PyYAML` và `numpy`; chạy lại `s3 check` và `grade` thành công không lỗi.
2. **Chi phí `policy_queue` ban đầu vượt ngưỡng `1.25×` ở các kịch bản `cold_s = 10 s`:**
   - *Dấu hiệu:* `grade` báo `6/8` điểm với tỉ số `1.86×, 1.42×, 1.76×` trên các seed `11/10, 12/10, 13/10`.
   - *Cách xử lý:* Phân tích `sim.py` thấy lỗi lấy `max` thay vì tổng lưu lượng đến + xả tồn đọng. Sửa công thức trong `lab/s2/policy.py`, kiểm tra lại đạt `0.48×–0.86×` (`8/8` điểm) trên toàn bộ 6 kịch bản công khai.
3. **Chênh lệch dự đoán vs thực đo ở `processes` trên macOS `spawn`:**
   - *Dấu hiệu:* `W1/processes` đo được `3.18×` thay vì dự đoán `6.0×`.
   - *Cách xử lý:* Đối chiếu với đường cong scaling Amdahl (`s = 12.6%`) để giải thích định lượng tác động của chi phí khởi tạo `spawn` và pickle trên các tác vụ dưới 1 giây, giữ nguyên file dự đoán gốc theo đúng luật bài.

---

## 6. Tự đánh giá

- **Đối chiếu Checkpoints CP1–CP5:** Đạt 14/14 mục trên `python3.11 run.py status` và 22/22 mục trên `python3.11 run.py s3 check`.
- **Kết quả tự kiểm (`python3.11 run.py grade`):**
  - **S1:** `25/25` điểm script (lưu ý: ngưỡng GPU trong `grader/thresholds.py` là mục tiêu thực hành tạm thời trước khi hiệu chuẩn chính thức).
  - **S2:** `30/30` điểm script (predictions trước matrix, 12/12 ô matrix, `demo_spawn`, `shard` imbalance `1.017×`, `policy_queue` `8/8`, scaling curve W1).
  - **S3:** `12/12` điểm script (`22/22` consistency checks).
  - **Tổng điểm script ước tính:** **`67/67`** (phần điểm TA chấm `J` tối đa `33` điểm + vấn đáp 2 phút chưa được chấm).
  - **Kiểm tra FROZEN:** Không có cảnh báo thay đổi file trong `FROZEN.sha256`.
- **Sử dụng công cụ AI:** Có sử dụng trợ lý AI để rà soát thiếu sót trong repo, gợi ý cấu trúc tài liệu/manifest và cải tiến công thức `policy_queue`; toàn bộ mã nguồn, phép đo và kết quả kiểm tra (`s2 matrix`, `s2 autoscale`, `s3 check`, `grade`) đều được tự chạy và xác minh trực tiếp trên máy cá nhân.

---

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn trong repo đề bài: [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md), [RUBRIC.md](../../RUBRIC.md).
- PyTorch Automatic Mixed Precision (`torch.amp`) & Memory Formats (`channels_last`): https://pytorch.org/docs/stable/amp.html
- KEDA Redis Streams Scaler & Kubernetes Probes: https://keda.sh/docs/scalers/redis-streams/
- AWS EC2 G4dn (`Tesla T4`) pricing reference: https://aws.amazon.com/ec2/instance-types/g4/

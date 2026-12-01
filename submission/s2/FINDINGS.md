# S2 — Phân tích Concurrency, Amdahl Scaling, Sharding & Autoscaling

- **Môi trường đo (laptop):** macOS (`Darwin 27.0.0`, `arm64`, 10 CPU cores, Python `3.11`/`3.15`, start method `spawn`) — [results/local.json](../../results/local.json).
- **Bằng chứng tổng hợp:** [results/s2.json](../../results/s2.json).

---

## 1. Dự đoán vs. Số đo thực tế (`n_workers = 8`)

Dự đoán được lưu trước khi đo tại [predictions.yaml](predictions.yaml); kết quả đo lưu tại [matrix.json](../../results/s2/matrix.json).

| Workload | Bản chất | Mode | Thời gian (s) | Dự đoán (×) | Thực đo (×) | Chênh lệch | Đánh giá |
|---|---|---|---:|---:|---:|---:|---|
| **W1** (`route_cost`) | Python thuần (CPU-bound) | `sequential` | 0.957 | 1.0 | **1.00×** | — | Mốc chuẩn |
| | | `threads` | 0.900 | 1.0 | **1.06×** | +0.06× | Khớp (bị khóa bởi GIL) |
| | | `processes` | 0.301 | 6.0 | **3.18×** | **−2.82×** | **Đoán cao hơn thực tế** |
| | | `async` | 0.917 | 1.0 | **1.04×** | +0.04× | Khớp (không có `await`) |
| **W2** (`checksum`) | C extension (`sha256`, nhả GIL) | `sequential` | 0.772 | 1.0 | **1.00×** | — | Mốc chuẩn |
| | | `threads` | 0.126 | 5.5 | **6.10×** | +0.60× | Khớp tốt (`sha256` nhả GIL) |
| | | `processes` | 0.217 | 5.0 | **3.56×** | **−1.44×** | **Đoán cao hơn thực tế** |
| | | `async` | 0.774 | 1.0 | **1.00×** | 0.00× | Khớp (block event loop) |
| **W3** (`remote_call`) | IO-bound (60 ms latency) | `sequential` | 5.954 | 1.0 | **1.00×** | — | Mốc chuẩn |
| | | `threads` | 0.755 | 7.5 | **7.88×** | +0.38× | Khớp (gần tuyến tính 8×) |
| | | `processes` | 0.873 | 6.5 | **6.82×** | +0.32× | Khớp (nhanh nhưng tốn spawn) |
| | | `async` | 0.758 | 7.8 | **7.86×** | +0.06× | Khớp gần tuyệt đối |

### Giải thích các ô đoán sai và bài học chính

1. **Vì sao `W1 / processes` (dự đoán 6.0×, đo 3.18×) và `W2 / processes` (dự đoán 5.0×, đo 3.56×) thấp hơn dự đoán?**
   - Lab ép dùng start method `spawn` (chuẩn của macOS/Windows). Với `n = 8`, `ProcessPoolExecutor` phải khởi tạo 8 tiến trình Python mới, import lại module và pickle/unpickle danh sách task + kết quả qua pipe IPC.
   - Chi phí cố định (overhead) của `spawn` + IPC rơi vào khoảng `~0.10–0.15 s`. Vì tổng thời gian chạy tuần tự của W1 (`0.957 s`) và W2 (`0.772 s`) đều dưới 1 giây, phần overhead cố định này chiếm tới **~35–50% tổng thời gian chạy ở `n = 8`**, kéo speed-up xuống 3.18× và 3.56× thay vì 5–6×.
   - Ngược lại, ở **W2 / threads** (`6.10×`), `hashlib.sha256` nhả GIL trong thư viện C (`OpenSSL`) và threads dùng chung bộ nhớ, không phải trả chi phí `spawn` hay pickle nên nhanh gấp **1.71×** so với processes (`0.126 s` so với `0.217 s`).
2. **Sửa lỗi `spawn` và `executors.py`:**
   - Trong `lab/s2/demo_spawn.py`, cần bọc điểm khởi chạy `ProcessPoolExecutor` trong `if __name__ == "__main__":` để tránh tiến trình con import lại module và đệ quy sinh vô hạn process.
   - Trong `lab/s2/executors.py`, `run_processes` ban đầu dùng `lambda` không thể pickle được qua `spawn`; sửa bằng hàm top-level `_apply_task`. `run_async` dùng `asyncio.Semaphore(n)` kết hợp `asyncio.gather(...)` để giới hạn tối đa `n` coroutine chạy đồng thời mà vẫn giữ đúng thứ tự kết quả.

---

## 2. Đường cong Scaling W1 & Định luật Amdahl

Số liệu từ [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (W1, `mode=processes`, `n ∈ {1, 2, 4, 8}`):

| `n` (processes) | Thời gian `T(n)` (s) | Speed-up `S(n) = T(1)/T(n)` | Hiệu suất `E(n) = S(n)/n` | `s` theo từng điểm |
|---:|---:|---:|---:|---:|
| 1 | 1.1339 | 1.00× | 100.0% | — |
| 2 | 0.6130 | 1.85× | 92.5% | 0.081 (8.1%) |
| 4 | 0.3587 | 3.16× | 79.0% | 0.088 (8.8%) |
| 8 | 0.3083 | 3.68× | 46.0% | 0.168 (16.8%) |

Áp dụng định luật Amdahl:
$$S(n) = \frac{1}{s + \frac{1 - s}{n}} \implies \frac{1}{S(n)} - \frac{1}{n} = s\left(1 - \frac{1}{n}\right)$$

- **Giá trị `s` ước lượng (bình phương tối thiểu trên `n = 2, 4, 8`):** **`s ≈ 0.126` (12.6%)**.
- **Ý nghĩa của `s = 12.6%`:**
  - Phần không thể song song hóa (khởi tạo pool `spawn`, pickle/unpickle dữ liệu, đồng bộ hóa kết quả ở tiến trình cha, và độ lệch thời gian giữa các batch) chiếm khoảng **12.6%** thời gian chạy gốc.
  - Theo giới hạn Amdahl, dù tăng số core lên vô hạn (`n → ∞`), tốc độ tối đa lý thuyết cho workload ngắn này cũng chỉ đạt $1 / s \approx \mathbf{7.94\times}$.
  - Hơn nữa, `s` thực tế tăng từ `8.1%` (ở `n = 2`) lên `16.8%` (ở `n = 8`) do chi phí `spawn` tăng theo số worker và tranh chấp tài nguyên trên laptop (hiệu suất giảm từ 79.0% ở `n = 4` xuống còn 46.0% ở `n = 8`). Vì vậy trong thực tế (và ở thiết kế S3), chọn **4 process** cho tầng tiền xử lý Python đạt điểm cân bằng tốt nhất giữa tốc độ và hiệu suất CPU (~79%).

---

## 3. Chia dữ liệu (`shard.py`)

Kết quả [shard.json](../../results/s2/shard.json) trên 6,000 kiện hàng chia cho `n = 4` worker process:
- **Hai lỗi gốc đã sửa:**
  1. `hash()` mặc định của Python dùng `PYTHONHASHSEED` ngẫu nhiên trên mỗi process riêng biệt dưới `spawn`, dẫn đến cùng một kiện hàng bị nhiều worker cùng nhận (trùng) hoặc không worker nào nhận (mất).
  2. Chia theo trường `hub` (kho) gây lệch tải nặng vì kho lớn (ví dụ HCM) chiếm phần lớn kiện hàng.
- **Cách sửa:** Dùng hàm băm xác định giữa các process (`hashlib.blake2b` / `sha256`) trên khóa phân tán đều `parcel_id` rồi chia lấy dư theo `n_workers`.
- **Kết quả đo:** `processed_once = 6,000 / 6,000`, `duplicates = 0`, `missing = 0`, phân bổ `[1495, 1526, 1502, 1477]`, **`imbalance = 1.017×`** (đạt yêu cầu `≤ 1.25×`).

---

## 4. So sánh Policy A (`cpu`) vs. Policy B (`queue`)

Chạy cùng trace `seed = 1226`, `cold_s = 0.378 s` (lấy từ `results/s1.json`), `capacity = 8 tasks/s/worker`, `SLO = 2.0 s` ([autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json)):

| Chỉ số | Policy A (`cpu`, HPA kiểu chuẩn) | Policy B (`queue`, `lab/s2/policy.py`) | Chênh lệch / Nhận xét |
|---|---:|---:|---|
| `p95_wait_s` | **182.0 s** | **1.0 s** | Giảm **182×** (đạt SLO `≤ 2.0 s`) |
| `slo_violation_rate` | **95.28%** | **0.14%** | Gần như không còn vi phạm SLO |
| `worker_seconds` | 267.0 | 445.0 | Tăng +66.7% chi phí tài nguyên để phục vụ đỉnh tải |
| `late_task_seconds` | 191,709.0 | 3.0 | Giảm **63,903×** thời gian khách phải chờ quá SLO |
| **Tổng chi phí (`cost`)** | **38,608.8** | **445.6** | **Rẻ hơn 86.6×** |
| `scale_changes` | 0 | 9 | Policy CPU không hề scale lên một lần nào |

### Phân tích cơ chế và đánh đổi

1. **Vì sao Policy A (`cpu`) thất bại hoàn toàn?**
   - Công việc của worker là **IO-bound**: ngay cả khi 1 worker chạy 100% công suất (8 tasks/s) và hàng đợi phình tới `1,517` tác vụ, CPU của worker vẫn chỉ đạt tối đa **15%** (`CPU_PER_BUSY = 0.15`), thấp hơn rất xa ngưỡng mục tiêu `60%` của HPA.
   - Kết quả: `scale_changes = 0`, hệ thống giữ nguyên 1 worker suốt 267 giây, gây hàng đợi kéo dài với `p95 = 182 s`.
2. **Cách Policy B (`queue`) hoạt động (không hard-code seed):**
   - Ước lượng tốc độ đến hiện tại $\hat{\lambda} = \text{running} + \frac{\Delta \text{waiting}}{\Delta t}$ và cộng thêm tốc độ xả tồn đọng $\frac{\text{waiting}}{H_{\text{drain}}}$ (với $H_{\text{drain}} = \text{clamp}(2 + 0.1 T_{\text{cold}}, 2, 5)$ giây) rồi chia cho `capacity` để tính tổng số worker cần (`ready + starting`, tránh đếm thiếu hoặc đếm trùng worker đang khởi động).
   - Khi hàng đợi trống (`waiting == 0`), duy trì tải mục tiêu 85% (`running / (0.85 * capacity)`) kèm cửa sổ hysteresis giảm dần tỉ lệ với `cold_s` (`min(20s, 0.5 * cold_s)`) để không tắt worker quá vội rồi phải trả cold start lần nữa.
3. **Kiểm chứng trên 6 kịch bản công khai (`cold_s = 10 s` và `40 s`):**
   - Tỉ số chi phí so với policy tham chiếu trên các cặp `(seed/cold_s)`: `11/10: 0.59×`, `11/40: 0.84×`, `12/10: 0.48×`, `12/40: 0.86×`, `13/10: 0.66×`, `13/40: 0.84×` — mọi kịch bản đều tốt hơn mức tham chiếu (`≤ 1.0×`, đạt điểm tối đa ngưỡng `≤ 1.25×`).
   - **Đánh đổi:** Khi `T_cold` tăng từ `0.38 s` lên `40 s`, không có policy nào loại bỏ hoàn toàn hàng đợi khi đỉnh tải đến đột ngột; ta buộc phải đánh đổi giữa giữ thêm headroom (`λ · T_cold`) hoặc chấp nhận chi phí hàng đợi trong lúc chờ pod chuyển từ `Running` sang `Ready`.

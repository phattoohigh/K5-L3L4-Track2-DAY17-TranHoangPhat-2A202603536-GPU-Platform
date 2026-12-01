# LogiX-VN Parcel Vision Classifier — Thiết kế Scale 100×

> Mọi con số sizing, bằng chứng S1/S2, chi phí và failure mode trong tài liệu này khớp 1:1 với [design.yaml](design.yaml).

---

## 1. Ứng dụng và tải

- **Người dùng & bài toán:** Hệ thống thị giác máy tính gắn trên băng chuyền phân loại bưu kiện của **LogiX-VN**. Camera chụp ảnh từng kiện hàng, phân loại vào 10 nhóm tuyến/loại hàng (dùng chính kiến trúc ResNet-18 đã tối ưu ở S1) và gửi tín hiệu kích hoạt cần gạt (PLC diverter) đẩy kiện vào đúng máng.
- **Đường đi của 1 request:**
  `Camera băng chuyền (uint8 32×32/64×64) → API Gateway (xác thực, băm parcel_id, dynamic batching 15 ms) → Redis Stream / Queue → GPU Inference (tiền xử lý GPU + ResNet-18 FP16) → Routing Post-processor (tính tuyến & gọi PLC webhook)`.
- **Giả định tải (1× → 100×) và lý do tin vào giả định:**
  - **1× (hiện tại):** 1 băng chuyền tại 1 kho khu vực, tốc độ đỉnh **120 kiện/giây** trên 1 GPU cục bộ.
  - **100× (mục tiêu):** 100 băng chuyền tại các trung tâm khai thác toàn quốc (HCM, HN, ĐN, Cần Thơ, Hải Phòng) → **`peak_rps = 12,000 req/s`**.
  - **`peak_to_avg = 4.0`:** Lưu lượng trung bình cả ngày là **3,000 req/s** (~259.2 triệu kiện/ngày), tăng gấp 4 lần trong khung giờ cao điểm xả đơn Mega-Sale (11.11 / 12.12, khoảng 6 giờ/ngày).
  - **`slo_p95_ms = 120 ms`:** Cần gạt đặt cách camera 1.2 m trên băng chuyền chạy 1.5 m/s → ngân sách vật lý tối đa là **800 ms**. Sau khi trừ ~680 ms cho chụp ảnh, truyền mạng nội bộ kho và độ trễ cơ khí PLC, nền tảng AI còn tối đa **120 ms** ở p95.
  - *Kịch bản dự phòng nếu giả định sai (tải tăng gấp 2× lên 24,000 req/s):* Tầng `gpu-inference` mở rộng ngang tuyến tính lên 7–8 replica T4 (vì mỗi replica đạt 5,000 img/s), hoặc bật dynamic batch 128 sát mức đo S1 để tăng thông lượng mỗi GPU lên 10,000+ img/s trong khi p95 vẫn dưới 120 ms.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào?

| Tầng | Bản chất | Bằng chứng từ S1 / S2 | Kết luận thiết kế |
|---|---|---|---|
| **API Gateway & Batcher** | **IO-bound** | S2 W3 (`matrix.json`): `async` đạt **7.86×** và `threads` đạt **7.88×** với 8 worker; S2 `autoscale_cpu_sim.json`: worker IO-bound bão hòa vẫn chỉ dùng **15% CPU** khiến HPA CPU để `p95_wait = 182 s`. | Dùng async IO, giữ ảnh dạng `uint8` (nhỏ hơn 4× so với `float32` theo S1 `gpu_preprocess`) và **không** scale theo CPU mà scale theo `concurrency`. |
| **GPU Inference** | **GPU-bound** | S1 `results/s1.json` (`amp_fp16` trên Tesla T4): đạt **`X_gpu_img_s = 21,431.4 img/s`**, `p95 = 6.49 ms` (batch 128), `T_cold_s = 0.378 s`, tăng **13.69×** so với baseline. | Đưa resize/normalize lên GPU + FP16 `channels_last` để tận dụng Tensor Cores T4; giảm định mức sản xuất còn `5,000 img/s/replica` để chừa biên an toàn cho gRPC, batch nhỏ hơn và tail latency. Scale theo **`queue_depth`** (S2 chứng minh giảm p95 wait từ **182 s → 1.0 s**). |
| **Routing Post-proc** | **CPU-bound** | S2 W1 (`scale_w1_processes.json`): định luật Amdahl cho **`s = 12.6%`**; hiệu suất 4 process đạt **79.0%** (`3.16×`), tăng lên 8 process tụt còn **46.0%** (`3.68×`). S2 `shard.json`: băm `blake2b(parcel_id)` đạt `imbalance = 1.017×`. | Chạy đúng **4 process / pod** (4 vCPU) thay vì nhồi 8 process; chia tải bằng `blake2b(parcel_id)` và scale theo **CPU** vì đây là tầng duy nhất thật sự CPU-bound. |

---

## 3. Sizing (công thức khớp `design.yaml`)

Với $\lambda_{\text{peak}} = 12{,}000\text{ req/s}$, công thức $\text{replicas}_{\text{peak}} = \lceil \lambda \cdot \text{share} / (X \cdot \rho) \rceil$ và định luật Little $L = \lambda W$:

| Tầng | $\lambda \cdot \text{share}$ | $X$ (req/s/pod) | $\rho$ | `replicas_peak` | `replicas_min` | $W$ (s) | $L = \lambda W$ | $T_{\text{cold}}$ (s) | Headroom $\lambda \cdot T_{\text{cold}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `api-gateway` | 12,000 | 2,000 | 0.70 | $\lceil 8.57 \rceil = \mathbf{9}$ | 3 | 0.020 | **240.0** | 3.0 | 36,000 req |
| `gpu-inference` | 12,000 | 5,000 | 0.70 | $\lceil 3.43 \rceil = \mathbf{4}$ | 2 | 0.015 | **180.0** | 25.0 | 300,000 req |
| `routing-postproc` | 12,000 | 2,500 | 0.70 | $\lceil 6.86 \rceil = \mathbf{7}$ | 2 | 0.010 | **120.0** | 5.0 | 60,000 req |

- **Ngân sách độ trễ đầu-cuối:** $W_{\text{gateway}}(20\text{ ms}) + W_{\text{gpu}}(15\text{ ms}) + W_{\text{routing}}(10\text{ ms}) = \mathbf{45\text{ ms}}$ ở trạng thái ổn định, còn **75 ms** biên dự phòng cho jitter mạng và hàng đợi để giữ `p95 ≤ 120 ms`.
- **Ý nghĩa Headroom $\lambda \cdot T_{\text{cold}}$ ở tầng GPU:** Trong Kubernetes, cold start toàn phần của pod GPU là ~25 s (kéo/khởi tạo container + khởi tạo CUDA context + nạp weights + `0.378 s` warmup đo ở S1). Nếu scale từ 0 lúc đỉnh tải, hàng đợi sẽ tích tụ $12{,}000 \times 25 = 300{,}000$ kiện → vỡ SLO ngay lập tức. Vì vậy hệ thống **không scale-to-zero** mà giữ `replicas_min = 2` (đáp ứng 10,000 img/s thô, dư sức gánh 3,000 req/s trung bình và chịu được mất 1 AZ) kết hợp pre-scale theo lịch Mega-Sale.
- **Dự phòng N+1 ở peak:** Khi 1 trong 4 pod GPU hỏng, 3 pod còn lại vẫn đạt $3 \times 5{,}000 = 15{,}000 > 12{,}000\text{ req/s}$ ở tải 80%, không sập băng chuyền.

---

## 4. Kiến trúc hệ thống

```mermaid
flowchart LR
  CAM["100 Conveyor Cameras<br/>(uint8 frames, 12k req/s peak)"]
  GW["Tier 1: api-gateway<br/>Deployment · Async IO · 3–9 pods<br/>Scale: concurrency · Batch 15ms"]
  Q["Redis Streams / Kafka<br/>(Sharded by blake2b(parcel_id))"]
  GPU["Tier 2: gpu-inference<br/>InferenceService · 2–4× Tesla T4<br/>FP16 + GPU prep · Scale: KEDA queue_depth"]
  RT["Tier 3: routing-postproc<br/>Deployment · 4 procs/pod · 2–7 pods<br/>Scale: CPU 70%"]
  PLC["Warehouse PLC Diverters<br/>(SLO p95 ≤ 120 ms)"]
  PROM["Prometheus + DCGM + KEDA<br/>(Metrics, Alerts, Autoscaling)"]

  CAM --> GW --> Q --> GPU --> RT --> PLC
  Q -. queue_depth .-> PROM
  GPU -. DCGM / readyz .-> PROM
  PROM -. scale .-> GPU
  PROM -. scale .-> GW
  PROM -. scale .-> RT
```

- **Tại sao KHÔNG dùng CPU HPA cho `api-gateway` và `gpu-inference`?**
  Kết quả S2 (`autoscale_cpu_sim.json`) chứng minh trực tiếp: khi workload là IO-bound (hoặc bị giới hạn bởi GPU/queue thay vì CPU host), mức sử dụng CPU nằm quanh **15%** dù hàng đợi phình to hàng nghìn tác vụ. HPA dựa trên CPU sẽ không bao giờ scale-out (`scale_changes = 0`, `p95_wait = 182 s`). Dùng KEDA scale theo **`queue_depth`** cho GPU và **`concurrency`** cho Gateway giải quyết tận gốc vấn đề này (S2: `p95_wait` giảm xuống **1.0 s**).

---

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào?

- **Loại & số lượng:** **NVIDIA Tesla T4** (`15 GiB VRAM`, `sm_75`, Turing Tensor Cores) — `2` GPU ở mức tối thiểu (HA), `4` GPU ở peak (`1 GPU / replica`, số nguyên `nvidia.com/gpu: 1`).
- **Vì sao chọn `dedicated` thay vì time-slicing / MPS / MIG?**
  - **Không dùng MIG:** Tesla T4 (`sm_75`) **không hỗ trợ phần cứng MIG** (chỉ có từ Ampere A100/A30 trở lên).
  - **Không dùng time-slicing / MPS cho production serving:** Time-slicing gây context-switch GPU và tranh chấp băng thông VRAM giữa các pod (noisy neighbor), làm tăng đột biến tail latency p95 — rất rủi ro với SLO cứng 120 ms của băng chuyền. Ngoài ra, ResNet-18 FP16 batch 128 chỉ tốn < 1 GiB VRAM nhưng cần toàn bộ Tensor Core compute ở peak để giữ `p95 = 6.49 ms`.
- **Chia sẻ cụm giữa các team & Quota (Kueue):**
  - Nhóm Serving (production) sở hữu **ResourceQuota đảm bảo 4 GPU T4** ưu tiên cao (`PriorityClass: production-serving`).
  - Ban đêm / giờ thấp điểm (18 giờ/ngày khi chỉ chạy 2 replica), 2 GPU rảnh được trả về **Kueue `ClusterQueue`** cho nhóm Training / Offline Evaluation mượn dưới dạng preemptible batch jobs — khi có burst Mega-Sale, Kueue tự động thu hồi (preempt) batch job để nhường GPU cho production.

---

## 6. Manifests (trong `submission/s3/manifests/`)

3 file YAML hợp lệ triển khai các tầng cốt lõi:
1. [01-gateway-deployment.yaml](manifests/01-gateway-deployment.yaml): `Deployment` + `Service` cho `api-gateway` (async IO, 3–9 replicas, `readinessProbe`).
2. [02-gpu-inference-deployment.yaml](manifests/02-gpu-inference-deployment.yaml): `Deployment` + `Service` + `PodDisruptionBudget` cho `gpu-inference` với `nvidia.com/gpu: 1` (số nguyên), `readinessProbe` gọi `/readyz` **chỉ pass sau khi nạp model FP16 và chạy xong batch warmup** (tránh gửi traffic vào pod đang cold start).
3. [03-keda-scaledobject.yaml](manifests/03-keda-scaledobject.yaml): KEDA `ScaledObject` scale `gpu-inference` theo `queue_depth` (Redis Streams, `cooldownPeriod: 120s` để tránh thrashing qua cold start 25 s) và `HorizontalPodAutoscaler` cho `routing-postproc` theo CPU 70%.

---

## 7. Khi nó hỏng (4 tình huống đặc thù của LogiX-VN)

| # | Tình huống hỏng hóc | Phát hiện bằng metric nào (Detect) | Phản ứng tự động & vận hành (Respond) |
|---|---|---|---|
| **1** | **Mega-Sale burst vượt quá tốc độ cold start 25 s của pod GPU** (hàng đợi tăng đột biến trước khi pod mới Ready). | `redis_queue_depth > 5,000` hoặc `queue_p95_wait_ms > 40 ms` trong 10 s. | Pre-scale lên 4 pod GPU trước giờ Mega-Sale theo lịch; KEDA scale-out ngay lập tức; cắt tải (load shedding) các ảnh audit chất lượng không bắt buộc để giữ SLO `< 120 ms` cho luồng cần gạt chính. |
| **2** | **Lệch tải theo kho (Hub hotspot)** — kho HCM chiếm 60% lưu lượng làm quá tải 1 partition/worker. | `shard_imbalance_ratio > 1.25` hoặc độ trễ consumer lag lệch > 3× giữa các partition. | Bắt buộc băm xác định `blake2b(parcel_id)` thay vì băm theo `hub_id` (đã chứng minh giảm imbalance về `1.017×` ở S2) và kích hoạt rebalance consumer group. |
| **3** | **Ảnh camera mờ/hỏng hoặc sai số số học FP16** sinh `NaN` hoặc độ tự tin tụt mạnh, gây gạt nhầm kiện hàng. | Chạy shadow 1% lưu lượng qua bản tham chiếu FP32; cảnh báo khi `prediction_agreement < 0.98`, `nan_rate > 0.001` hoặc `p50_confidence < 0.70`. | Đẩy kiện hàng có confidence thấp sang máng kiểm tra thủ công (fail-safe chute); tự động chuyển pod inference sang chế độ dự phòng FP32. |
| **4** | **Pod GPU ở trạng thái `Running` nhưng chưa warmup xong hoặc gặp lỗi phần cứng CUDA XID**. | `readinessProbe /readyz` thất bại lúc khởi động; NVIDIA DCGM báo `DCGM_FI_DEV_XID_ERRORS > 0`. | Kubernetes không định tuyến traffic vào pod cho đến khi `/readyz` xác nhận đã chạy xong dummy batch-128 FP16; tự động `cordon`/`drain` node lỗi XID trong khi replica N+1 gánh tải. |

---

## 8. Chi phí và phương án rẻ hơn

### Chi phí phương án chính (AWS `g4dn.xlarge` on-demand: `$0.526 / GPU-giờ`)
- **Mức tối thiểu (2 GPU × 24h):** `48.0 GPU-giờ/ngày` = **`$25.25 / ngày`**.
- **Mức đỉnh (4 GPU × 24h):** `96.0 GPU-giờ/ngày` = **`$50.50 / ngày`**.
- **Thực tế theo chu kỳ ngày (18h chạy 2 GPU + 6h cao điểm chạy 4 GPU):**
  - GPU: `60 GPU-giờ/ngày × $0.526 = $31.56 / ngày`.
  - CPU pods (`api-gateway` + `routing-postproc`, ~24 vCPU trung bình trên `c7g`): `~$18.00 / ngày`.
  - **Tổng chi phí ngày:** `~$49.56 / ngày` cho `259.2 triệu request/ngày` (`259,200` nghìn request).
  - **Chi phí trên mỗi 1,000 request:** `$49.56 / 259,200 ≈ $0.00019 / 1,000 requests` (riêng GPU là `$0.00012 / 1,000 requests`).

### Phương án rẻ hơn & cái giá phải trả (Đánh đổi)
- **Phương án rẻ hơn (tiết kiệm ~55% chi phí GPU):**
  1. Dùng **Spot Instances (`g4dn.xlarge` Spot ~`$0.16 / GPU-giờ`)** cho 2 replica mở rộng giờ cao điểm (giữ 2 replica On-Demand/Savings Plan làm nền HA), **kết hợp biên dịch TensorRT INT8** (giảm `replicas_peak` từ 4 xuống 2 GPU T4 nhờ INT8 Tensor Cores nhanh hơn FP16 ~1.5–1.8×).
  2. Chi phí GPU giảm từ `$31.56/ngày` xuống khoảng **`~$14/ngày`** (`$0.00012 / 1,000 req` toàn hệ thống).
- **Cái giá phải trả:**
  - **Spot reclamation:** AWS có thể thu hồi node Spot với cảnh báo 2 phút — phải chấp nhận rủi ro gián đoạn ngắn nếu cả 2 node Spot bị thu hồi đúng đỉnh Mega-Sale.
  - **TensorRT INT8 calibration:** Tăng độ phức tạp CI/CD (cần tập calibration đại diện cho từng kho, biên dịch engine theo đúng kiến trúc `sm_75`), và nguy cơ giảm nhẹ độ chính xác (`agreement` cần kiểm tra chặt ≥ 98% sau mỗi lần retrain model).
  - **Điểm hòa vốn:** Nếu tổng lưu lượng tăng vượt 150 triệu kiện/ngày ổn định (không còn lệch 4×), mua **1-year Compute Savings Plan (~35% discount)** có lợi hơn Spot mà không phải gánh rủi ro bị thu hồi node.

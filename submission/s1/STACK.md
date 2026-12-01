# S1 — GPU Software & Hardware Stack

Thông tin trích từ [results/env.json](../../results/env.json) trên máy đo GPU (`node_hash: cd4cc9384736`):

## 1. Chuỗi ngăn xếp từ phần cứng đến framework

```mermaid
flowchart TB
  HW["Hardware: NVIDIA Tesla T4<br/>Architecture: Turing · Compute Capability sm_75 (7.5)<br/>VRAM: 15,360 MiB · Tensor Cores (FP16/INT8)"]
  OS["OS / Kernel: Linux 6.18.55+ (x86_64, 4 vCPU)"]
  DRV["NVIDIA Kernel Driver: 580.178.04<br/>(User/Kernel CUDA Driver API)"]
  CUDA["CUDA Runtime (bundled in PyTorch wheel): CUDA 13.0"]
  CUDNN["cuDNN: 92700 (v9.2.7) · cuBLAS / Tensor Core kernels"]
  TORCH["Framework: PyTorch 2.11.0+cu130 (Python 3.13.16)"]
  APP["Application: lab/s1/pipeline.py (ResNet-18, AMP FP16, channels_last)"]

  HW --> OS --> DRV --> CUDA --> CUDNN --> TORCH --> APP
```

| Tầng | Giá trị thực tế trên máy đo | Vai trò |
|---|---|---|
| **GPU Hardware** | NVIDIA Tesla T4 (`15,360 MiB`, `sm_75`, Turing) | Thực thi kernel CUDA và Tensor Cores (hỗ trợ FP16, chưa hỗ trợ native BF16 như Ampere `sm_80+`). |
| **OS / Host** | Linux `6.18.55+` (`x86_64`, `4 vCPU`) | Quản lý tiến trình, bộ nhớ host, PCIe DMA và cung cấp thiết bị `/dev/nvidia*`. |
| **NVIDIA Driver** | `580.178.04` | Giao tiếp trực tiếp với GPU qua driver API (`libcuda.so`), quyết định phiên bản CUDA tối đa mà hệ thống hỗ trợ. |
| **CUDA Runtime** | `13.0` (`+cu130`) | Cung cấp runtime API (`libcudart`), lập lịch stream/event và quản lý bộ nhớ GPU cho framework. |
| **Math Libraries** | cuDNN `92700` (+ cuBLAS) | Cài đặt các phép toán tối ưu cho Conv2D, BatchNorm, GEMM trên Tensor Cores (đặc biệt hiệu quả với FP16 + `channels_last`). |
| **Deep Learning Framework** | PyTorch `2.11.0+cu130` (Python `3.13.16`) | Xây dựng đồ thị tính toán, autograd, DataLoader đa tiến trình và điều phối kernel GPU. |

---

## 2. Trả lời hai câu hỏi về tương thích stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?

- **Lỗi gặp phải:** Khi khởi tạo CUDA context (`torch.cuda.is_available()` hoặc gọi bất kỳ phép toán `.to("cuda")` nào), PyTorch/CUDA Runtime sẽ báo lỗi:
  `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...` (hoặc mã lỗi CUDA `cudaErrorInsufficientDriver` — mã 35: *"CUDA driver version is insufficient for CUDA runtime version"*).
- **Tầng xảy ra lỗi:** Lỗi nằm ở **biên giới giữa tầng CUDA Runtime (`libcudart` đi kèm wheel PyTorch) và tầng NVIDIA Driver (`libcuda` trên host)**. CUDA tuân theo tính tương thích ngược (driver mới chạy được CUDA runtime cũ), nhưng không tương thích xuôi (driver cũ không thể thực thi CUDA runtime mới hơn trừ khi có CUDA Forward Compatibility package trên dòng Data Center).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (`sm_75`) sẽ ra sao?

- **Kết quả khi chạy trên Tesla T4 (`sm_75`):** Chương trình sẽ **thất bại ngay khi gọi kernel CUDA đầu tiên** với lỗi:
  `RuntimeError: CUDA error: no kernel image is available for execution on the device` (`cudaErrorNoKernelImageForDevice`), kèm cảnh báo từ PyTorch rằng GPU `Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation` (nếu image không nhúng PTX tương thích ngược cho `sm_75`).
- **Giải thích:** `sm_90` là kiến trúc Hopper (H100), dùng tập lệnh SASS/PTX và tính năng phần cứng (như TMA, FP8, Warpgroup MMA) không tồn tại trên kiến trúc Turing (`sm_75`). Binary SASS biên dịch riêng cho `sm_90` không thể chạy trên `sm_75`, và ngay cả khi có PTX ở bản `compute_90`, trình biên dịch JIT của driver cũng không thể hạ cấp (downgrade) PTX đời mới xuống phần cứng đời cũ hơn.

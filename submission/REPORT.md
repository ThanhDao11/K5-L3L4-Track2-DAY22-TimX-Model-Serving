# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: TimX · Máy đo Task 1: Intel Core i5-1135G7, RAM 16 GB (Windows nhận 15,73 GiB), Intel Iris Xe Graphics (chạy bản CPU) · Engine + phiên bản Task 1: llama.cpp b12977
Model Task 1: Qwen3-1.7B-Q4_K_M (tier 8 GB) · Ngày đo Task 1: 08/12/2026

Máy đo Task 2: Intel Core i5-1245U (10 nhân, 12 luồng), RAM 16 GB, Intel UHD Graphics (chạy bản CPU), Windows 11 x86_64 · Engine + phiên bản Task 2: llama.cpp b12977 (commit `1579b0254`)
Model Task 2: Qwen3-1.7B-Q4_K_M (tier 8 GB) · Ngày đo Task 2: 08/12/2026

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ [điền] s · ITL ≤ [điền] ms | |

## 1 · KV calculator

Với các config Qwen3 bên dưới, KV cache cần `2 × số lớp × số KV head × chiều head × byte/phần tử` cho mỗi token. Hệ số 2 tính cả K và V. Kiểu `f16` dùng 2 byte/phần tử. Kiểu `q8_0` dùng 34 byte cho mỗi khối 32 phần tử, tính cả hệ số scale.

| Config | KV f16 (byte/token) | KV f16 ở 4096 token (MiB) |
|---|---:|---:|
| Qwen3-0.6B | 114688 | 448.00 |
| Qwen3-1.7B | 114688 | 448.00 |
| Qwen3-4B | 147456 | 576.00 |
| Qwen3-8B | 147456 | 576.00 |
| Qwen3-14B | 163840 | 640.00 |

Đối chiếu bằng `Qwen3-1.7B-Q4_K_M.gguf` (tier 8 GB) trên Windows với llama.cpp build 12977, `-c 4096 -np 1 -v`. Lấy dòng `llama_kv_cache: size` sau khi server cấp phát. Phép đo `q8_0` dùng thêm `-fa on`.

| Kiểu cache K/V | Tính được (MiB) | Server báo (MiB) | Sai lệch |
|---|---:|---:|---:|
| f16 | 448.00 | 448.00 | 0.00% |
| q8_0 | 238.00 | 238.00 | 0.00% |

Server cấp đúng 4096 ô KV. Số lớp, số KV head, chiều head và kích thước khối trong phép tính cho kết quả khớp với cả hai kiểu cache. Số liệu lưu trong `results/kv.json`.

## 2 · Thứ tự prompt

[điền: TTFT trung vị của A, B (reuse 0), B (reuse 256) và cache_n. Trước khi đo bạn dự đoán gì? Kết quả có khác dự đoán không, vì sao?]

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): [điền ba ngưỡng và một câu lý do]

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]

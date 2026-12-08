# Mục 3, 4 + Khuyến nghị (Người 1 điền số → Người 3)

Máy đo (Task 3 + 4 cùng máy): Intel Core I5 14400, RAM 16 GB, NVIDIA GeForce RTX 5060 8 GB (CUDA) · llama.cpp b12977 (commit 1579b0254) · Model: tier 8gb, Qwen3-1.7B Q4_K_M + Q8_0
Base KLD: Qwen3-1.7B-BF16.gguf (unsloth/Qwen3-1.7B-GGUF, 3.447.349.568 byte), SHA-256 `3412cc86f04dd7b49cb5fe05249690a95d643ee0f1f980cd5e777a8f40eb37f9`
Mọi số copy **nguyên văn** từ `results/quant.json` và `results/sweep.json`.

## Khuyến nghị
 
Dùng llama.cpp b12977 (CUDA, RTX 5060) với **Qwen3-1.7B-Q4_K_M.gguf**, **-np 1**. Knee dưới SLO là **7.0 req/s** (TTFT p95 1.01 s, ITL p50 5 ms, goodput 5.671 req/s); năng lực bền vững thực tế khoảng 5.7 req/s vì ở 7.0 req/s server chỉ xong 5.67 req/s. Bản Q4_K_M **qua gate** (mean KLD 0.0194, same-top 90.5 %, tiếng Việt 21/30, tụt 3.33 điểm % so với Q8_0) và decode nhanh hơn Q8_0 khoảng 44 %; Q8_0 cũng qua gate nhưng chậm hơn nên không chọn. Thêm slot (-np 2, -np 4) không tăng số request xong mỗi giây mà làm ITL tăng 2–3 lần.
 
| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M.gguf | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 7.0 | `results/sweep.json` → `curves[].knee_rate` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |
 
## 3 · Quant ladder và gate
 
Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ [..]; trùng token đầu ≥ [..] %; tụt điểm tiếng Việt ≤ [..] điểm %. Lý do: [chép `why`].
 
Tốc độ đo bằng `llama-bench` pp512 / tg128, lặp 5 lần, trên RTX 5060 (trường `device` trong `results/quant.json`). KLD: 8 chunk × 512 token so với base logits tự tính từ BF16. Điểm tiếng Việt so với bản lớn nhất (Q8_0).
 
| Bản | GiB | tg t/s (mean ± sd) | pp t/s | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M.gguf | 1.03 | 269.1 ± 2.7 | 13753 | 0.0194 | 90.5 | 21/30 (70.0 %) | qua |
| Qwen3-1.7B-Q8_0.gguf | 1.71 | 186.6 ± 3.9 | 14415 | 0.0018 | 96.7 | 22/30 (73.3 %) | qua |
 
Quant tăng tốc decode: tg tăng từ 186.6 lên 269.1 t/s (+44 %), vì decode bị giới hạn bởi băng thông bộ nhớ và Q4_K_M đọc ít byte trọng số hơn. Prefill: không nhanh hơn, Q4_K_M còn chậm hơn Q8_0 khoảng 5 % (13753 so với 14415 t/s), vì prefill bị giới hạn bởi tính toán và Q4_K_M tốn thêm bước giải nén. Khớp nhận định "quant tăng tốc decode, không tăng tốc prefill".
Không bản nào trượt gate. Cái giá của Q4_K_M: KLD gấp ~10 lần Q8_0, top-1 thấp hơn 6.2 điểm, tiếng Việt tụt 1 câu.
 
![Quant ladder](../results/quant.svg)
 
## 4 · Knee
 
Tải open-loop Poisson, 40 request mỗi mức, rate cố định 1–8 req/s, cùng một chuỗi đến (seed 22) cho mọi mức, đã warm-up mọi slot. `-c = 4096 × -np`, `--n-predict 32`, `ignore_eos`. Bản quant: Qwen3-1.7B-Q4_K_M.gguf. Lệnh: `python steps/4_sweep.py --model models/Qwen3-1.7B-Q4_K_M.gguf --np 1 2 4 --rates 1 2 3 4 5 6 7 8 --n 40 --stop-factor 10`.
 
Dự đoán trước khi đo: -np4, SLO TTFT p95 ≤ 2 s · ITL ≤ 100 ms.
 
| -np | rate (req/s) → TTFT p95 (s) | Knee (req/s) | ITL p50 tại knee (ms) | Goodput tại knee (req/s) | Goodput max (req/s) |
|---|---|---|---|---|---|
| 1 | 1: 0.15 · 2: 0.18 · 3: 0.26 · 4: 0.29 · 5: 0.31 · 6: 0.47 · 7: 1.01 · 8: 1.60 ⚠ | 7.0 | 5 | 5.671 | 5.750 |
| 2 | 1: 0.11 · 2: 0.82 · 3: 11.60 · 4: 1.79 · 5: 1.35 · 6: 2.27 ⚠ · 7: 2.79 ⚠ | 2.0 | 7 | 1.900 | 4.148 |
| 4 | 1: 0.12 · 2: 0.46 · 3: 0.55 · 4: 0.81 · 5: 0.76 · 6: 1.32 · 7: 2.01 · 8: 3.02 ⚠ | 6.0 | 12 | 4.977 | 4.977 |
 
⚠ = hàng chờ đang dài ra (`stable == false`), không tính là knee. Knee = rate cao nhất còn dưới TTFT SLO, quét từ thấp lên và dừng ở điểm trượt đầu tiên.
 
Giá của việc thêm slot: ITL p50 tăng từ 5 ms (-np 1) lên 11–13 ms (-np 2) và 9–16 ms (-np 4) ở tải 4–7 req/s; số request xong mỗi giây không tăng (tối đa ~5.7 với -np 1, ~4.6 với -np 2, ~5.1 với -np 4). Model 1.7B trên GPU decode rất nhanh (một request trọn vẹn 0.16 s), nên một slot xử lý tuần tự đã gần tận dụng hết GPU; thêm slot chỉ làm mỗi bước decode phải gánh nhiều chuỗi hơn. ITL vẫn dưới SLO 100 ms ở mọi mức.
So với dự đoán: [đúng / sai, vì sao].
 
**Bất thường ở -np 2, tái lập được 2 lần:** lần chạy 1 (`results/sweep-run1.json`, 20 request/mức, rate tự chọn) sập ở 4.419 req/s (p95 13.39 s, xong 1.10 req/s); lần chạy 2 sập ở 3.0 req/s (p95 11.60 s, goodput 0.043 req/s) rồi lại bình thường ở 4.0 và 5.0 req/s. Không phải lỗi cache: mọi request vẫn có `cache_n` ≈ 2990; log server không có lỗi. TTFT tăng đều theo thứ tự đến (0.8 → 13.5 s), tức hàng chờ dồn lên trong một khoảng server gần như ngừng xử lý. Vì không đơn điệu theo tải, nhóm coi đây là hiện tượng chập chờn chưa giải thích được của -np 2 trên máy này (nghi do Windows/WDDM hoặc cách llama.cpp đổi slot), không dùng để kết luận -np 2 có knee thật ở 2.0. Kết luận chọn -np 1 không phụ thuộc vào bất thường này: -np 4 không có bất thường mà vẫn kém -np 1.
 
Lần chạy 1 (-np 1: knee 7.365, -np 4: knee 2.946) dùng rate tự chọn và 20 request/mức; nhóm chạy lại với rate cố định và 40 request/mức để p95 ổn định hơn và mỗi đường có đủ ≥ 4 mức. Số nộp lấy từ lần chạy 2 (`results/sweep.json`).
 
![Knee](../results/sweep.svg)
 
## Gợi ý cho mục Giới hạn (Người 3)
 
- Task 1, 2 đo trên máy CPU (Intel, Windows), Task 3, 4 đo trên máy có RTX 5060; số giữa các task không so trực tiếp với nhau.
- Model Qwen3-1.7B (tier 8gb), nhỏ hơn Qwen3-8B của đề; base KLD tự tính từ BF16 1.7B, chỉ 8 chunk × 512 token.
- 30 task tiếng Việt: chênh 1 câu = 3.33 điểm %, sai số lớn.
- Sweep 40 request/mức, một lần chạy mỗi cấu hình; knee của -np 1 (7.0) lạc quan vì năng lực bền vững chỉ ~5.7 req/s.
- -np 2 có hiện tượng chập chờn chưa giải thích (xem mục 4).
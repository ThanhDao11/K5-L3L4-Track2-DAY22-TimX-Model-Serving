# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: TimX · Máy đo Task 1: Intel Core i5-1135G7, RAM 16 GB (Windows nhận 15,73 GiB), Intel Iris Xe Graphics (chạy bản CPU) · Engine + phiên bản Task 1: llama.cpp b12977
Model Task 1: Qwen3-1.7B-Q4_K_M (tier 8 GB) · Ngày đo Task 1: 08/12/2026

Máy đo Task 2: Intel Core i5-1245U (10 nhân, 12 luồng), RAM 16 GB, Intel UHD Graphics (chạy bản CPU), Windows 11 x86_64 · Engine + phiên bản Task 2: llama.cpp b12977 (commit `1579b0254`)
Model Task 2: Qwen3-1.7B-Q4_K_M (tier 8 GB) · Ngày đo Task 2: 08/12/2026

Máy đo Task 3 + 4: Intel Core I5 14400F, RAM 16 GB, NVIDIA GeForce RTX 5060 8 GB (bản CUDA) · Engine + phiên bản Task 3 + 4: llama.cpp b12977 (commit `1579b0254`, bản win-cuda)
Model Task 3 + 4: Qwen3-1.7B-Q4_K_M và Qwen3-1.7B-Q8_0 (tier 8 GB); base KLD tự tính từ Qwen3-1.7B-BF16.gguf (unsloth/Qwen3-1.7B-GGUF, 3447349568 byte, SHA-256 `3412cc86f04dd7b49cb5fe05249690a95d643ee0f1f980cd5e777a8f40eb37f9`) · Ngày đo Task 3 + 4: 08/12/2026



## Khuyến nghị

Dùng llama.cpp b12977 (CUDA, RTX 5060) với **Qwen3-1.7B-Q4_K_M.gguf**, **-np 1**. Knee dưới SLO là **7.0 req/s** (TTFT p95 1.01 s, ITL p50 5 ms, goodput 5.671 req/s); năng lực bền vững thực tế khoảng 5.7 req/s vì ở 7.0 req/s server chỉ xong 5.67 req/s. Bản Q4_K_M **qua gate** (mean KLD 0.0194, same-top 90.5 %, tiếng Việt 21/30, tụt 3.33 điểm % so với Q8_0) và decode nhanh hơn Q8_0 khoảng 44 %; Q8_0 cũng qua gate nhưng chậm hơn nên không chọn. Thêm slot (-np 2, -np 4) không tăng số request xong mỗi giây mà làm ITL tăng 2–3 lần.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M.gguf (qua gate) | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 7.0 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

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

Đo trên máy Task 2 (CPU), `Qwen3-1.7B-Q4_K_M.gguf`, `-np 1`, `-c 8192`, `--n-predict 8`, temperature 0. Lệnh: `python steps/2_prompt_order.py --model models/Qwen3-1.7B-Q4_K_M.gguf --turns 20 --variants A:0 B:0 B:256`; mỗi biến thể 20 lượt, cộng một lượt warm-up không tính.

**Dự đoán trước khi đo** (commit `c6c8dba`, 17:25 08/12/2026): A có TTFT thấp hơn B vì khối system + tools cố định nằm đầu và dùng lại được prefix cache; B đặt giờ lên đầu nên phải tính lại gần hết prompt; `--cache-reuse 256` không cứu được B.

| Biến thể | TTFT trung vị (ms) | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|
| A · reuse 0 | 1396 | 42.5 | 2990 |
| B · reuse 0 | 32313 | 3018.5 | 14 |
| B · reuse 256 | 33231 | 3018.5 | 14 |

- A: lấy 2990 token từ cache, chỉ còn 42.5 token phải tính, TTFT 1396 ms.
- B · reuse 0: token giờ đổi nằm gần đầu nên chỉ khớp 14 token; phải tính lại 3018.5 token, TTFT 32313 ms (gấp 23.14 lần A).
- B · reuse 256: `cache_n` và `prompt_n` không đổi so với B · reuse 0, nên cờ này không cứu được B. Lý do (README, b12977): vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới khác ở đầu prompt. Chênh TTFT 2.84 % giữa hai biến thể B nằm trong mức nhiễu của một chuỗi đo.
- Kết quả khớp dự đoán, và kết luận dựa vào `cache_n` / `prompt_n` chứ không chỉ TTFT. Không chạy `--trim-demo`.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ 0.05; trùng token đầu ≥ 90 %; tụt điểm tiếng Việt ≤ 5 điểm %. Lý do: Áp dụng cho Qwen3-1.7B phục vụ Trợ lý Vận hành LogiX-VN (trích xuất số liệu, biển số và kiểm tra quy định COD/tải trọng/chuỗi lạnh dưới greedy decoding): mean KLD ≤ 0.05 và trùng top-1 ≥ 90% giữ phân phối bám sát bản BF16 (chặt hơn mức 0.10/85% của bản 0.6B do model 1.7B ít nhạy quant hơn); tụt tối đa 5 điểm % trên 30 task tiếng Việt tương đương sai lệch tối đa 1 câu (3.33 điểm %) so với bản tham chiếu.

Tốc độ đo bằng `llama-bench` pp512 / tg128, lặp 5 lần, trên RTX 5060. KLD: 8 chunk × 512 token so với base logits tự tính từ BF16. Điểm tiếng Việt so với bản lớn nhất (Q8_0). Lệnh: `python steps/3_quant.py --models models/Qwen3-1.7B-Q4_K_M.gguf models/Qwen3-1.7B-Q8_0.gguf --base-model models/Qwen3-1.7B-BF16.gguf`.

| Bản | GiB | tg t/s (mean ± sd) | pp t/s | mean KLD | top-1 % | VN /30 | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M.gguf | 1.03 | 269.1 ± 2.7 | 13753 | 0.0194 | 90.5 | 21/30 (70.0 %) | qua |
| Qwen3-1.7B-Q8_0.gguf | 1.71 | 186.6 ± 3.9 | 14415 | 0.0018 | 96.7 | 22/30 (73.3 %) | qua |

Quant tăng tốc decode: tg tăng từ 186.6 lên 269.1 t/s (+44 %), vì decode bị giới hạn bởi băng thông bộ nhớ và Q4_K_M đọc ít byte trọng số hơn. Prefill không nhanh hơn: Q4_K_M 13753 ± 590 t/s so với Q8_0 14415 ± 494 t/s, chênh khoảng 5 % nhưng nằm trong mức dao động giữa các lần lặp, nên coi như ngang nhau. Prefill bị giới hạn bởi tính toán, không bởi số byte trọng số phải đọc, nên quant nhỏ hơn không giúp.
Không bản nào trượt gate. Cái giá của Q4_K_M: KLD gấp ~10 lần Q8_0, top-1 thấp hơn 6.2 điểm, tiếng Việt tụt 1 câu.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Tải open-loop Poisson, 40 request mỗi mức, rate cố định 1–8 req/s, cùng một chuỗi đến (seed 22) cho mọi mức, đã warm-up mọi slot. `-c = 4096 × -np`, `--n-predict 32`, `ignore_eos`. Bản quant: Qwen3-1.7B-Q4_K_M.gguf. Lệnh: `python steps/4_sweep.py --model models/Qwen3-1.7B-Q4_K_M.gguf --np 1 2 4 --rates 1 2 3 4 5 6 7 8 --n 40 --stop-factor 10`.

Dự đoán trước khi đo: -np 4 cho knee cao nhất. SLO ghi trước khi đo: TTFT p95 ≤ 2 s · ITL ≤ 100 ms.

| -np | rate (req/s) → TTFT p95 (s) | Knee (req/s) | ITL p50 tại knee (ms) | Goodput tại knee (req/s) | Goodput max (req/s) |
|---|---|---|---|---|---|
| 1 | 1: 0.15 · 2: 0.18 · 3: 0.26 · 4: 0.29 · 5: 0.31 · 6: 0.47 · 7: 1.01 · 8: 1.60 ⚠ | 7.0 | 5 | 5.671 | 5.750 |
| 2 | 1: 0.11 · 2: 0.82 · 3: 11.60 · 4: 1.79 · 5: 1.35 · 6: 2.27 ⚠ · 7: 2.79 ⚠ | 2.0 | 7 | 1.900 | 4.148 |
| 4 | 1: 0.12 · 2: 0.46 · 3: 0.55 · 4: 0.81 · 5: 0.76 · 6: 1.32 · 7: 2.01 · 8: 3.02 ⚠ | 6.0 | 12 | 4.977 | 4.977 |

⚠ = hàng chờ đang dài ra (`stable == false`), không tính là knee. Knee = rate cao nhất còn dưới TTFT SLO, quét từ thấp lên và dừng ở điểm trượt đầu tiên.

Giá của việc thêm slot: ITL p50 tăng từ 5 ms (-np 1) lên 11–13 ms (-np 2) và 9–16 ms (-np 4) ở tải 4–7 req/s, trong khi số request xong mỗi giây không tăng (tối đa ~5.7 với -np 1, ~4.6 với -np 2, ~5.1 với -np 4). Model 1.7B trên GPU xử lý trọn một request trong 0.16 s, nên một slot chạy tuần tự đã gần tận dụng hết GPU; thêm slot chỉ làm mỗi bước decode gánh nhiều chuỗi hơn. ITL vẫn dưới SLO 100 ms ở mọi mức.
So với dự đoán: **sai**. Nhóm dự đoán -np 4 cho knee cao nhất, nhưng -np 1 thắng: knee 7.0 req/s, so với 6.0 req/s của -np 4 và 2.0 req/s của -np 2. Lý do nhóm đoán -np 4: nhiều slot thì xử lý song song được nhiều request hơn. Điều đó chỉ đúng khi một request chưa dùng hết GPU. Ở đây prefix 3k token đã nằm sẵn trong cache của từng slot (`cache_n` ≈ 2990), nên mỗi request chỉ còn khoảng 42 token prefill và 32 token decode, xong trong 0.16 s. Một slot chạy tuần tự đã gần dùng hết GPU. Thêm slot không làm số request xong mỗi giây tăng lên (tối đa ~5.1 req/s với -np 4, so với ~5.7 req/s với -np 1). Ngược lại, mỗi bước decode phải gánh nhiều chuỗi hơn nên ITL p50 tăng từ 5 ms lên 9–16 ms, và mỗi request mới phải chờ thêm. TTFT của một request chạy một mình cũng tăng theo số slot: 0.02 s với -np 1, 0.10 s với -np 2, 0.27 s với -np 4. Kết quả này giống quan sát của GV trong README: thêm slot chỉ làm mỗi bước decode chậm hơn mà không xong thêm request nào mỗi giây.

**Bất thường ở -np 2, gặp ở cả 2 lần chạy:** lần chạy 1 (`results/sweep-run1.json`, 20 request/mức, rate tự chọn) sập ở 4.419 req/s (p95 13.39 s, xong 1.10 req/s); lần chạy 2 sập ở 3.0 req/s (p95 11.60 s, goodput 0.043 req/s) rồi lại bình thường ở 4.0 và 5.0 req/s. Không phải lỗi cache: mọi request vẫn có `cache_n` ≈ 2990; log server không có lỗi. TTFT tăng đều theo thứ tự đến (0.8 → 13.5 s), tức hàng chờ dồn lên trong một khoảng server gần như ngừng xử lý. Vì không đơn điệu theo tải, nhóm coi đây là hiện tượng chập chờn chưa giải thích được của -np 2 trên máy này, không kết luận -np 2 có knee thật ở 2.0. Việc chọn -np 1 không phụ thuộc vào bất thường này: -np 4 không gặp sự cố mà vẫn kém -np 1.

Lần chạy 1 (-np 1: knee 7.365, -np 4: knee 2.946) dùng rate tự chọn và 20 request/mức, -np 2 chỉ có 2 mức; nhóm chạy lại với rate cố định và 40 request/mức để p95 ổn định hơn và mỗi đường có ≥ 4 mức. Số nộp lấy từ lần chạy 2 (`results/sweep.json`).

![Knee](../results/sweep.svg)

## Giới hạn

- Ba task đo trên ba máy khác nhau: Task 1 và Task 2 trên hai laptop chạy CPU, Task 3 và Task 4 trên máy có RTX 5060. Số giữa các task không so trực tiếp với nhau; khuyến nghị chỉ áp dụng cho máy Task 3 + 4.
- Model Qwen3-1.7B (tier 8 GB), nhỏ hơn Qwen3-8B của đề. Base KLD tự tính từ BF16 1.7B, chỉ 8 chunk × 512 token.
- 30 task tiếng Việt: chênh 1 câu là 3.33 điểm %, nên điểm tiếng Việt có sai số lớn.
- Task 2: mỗi biến thể một chuỗi 20 lượt theo thứ tự cố định A → B · reuse 0 → B · reuse 256, chưa đảo thứ tự.
- Task 4: một lần chạy cho mỗi cấu hình, 40 request/mức. Knee của -np 1 (7.0) lạc quan vì năng lực bền vững chỉ ~5.7 req/s. -np 2 có hiện tượng chập chờn chưa giải thích (mục 4).
- Q4_K_M qua cửa 1 với biên mỏng: same-top 90.49 % so với ngưỡng 90 %. Tập KLD lớn hơn hoặc model khác có thể làm Q4_K_M trượt; trước khi ship thật cần đo lại với nhiều chunk hơn và chạy cửa 2 (context dài).
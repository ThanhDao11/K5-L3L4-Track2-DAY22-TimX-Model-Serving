# Mục 3, 4 + Khuyến nghị (Người 1 điền số → Người 3)

Máy đo (Task 3 + 4 cùng máy): [chip, RAM, GPU] · llama.cpp [bXXXXX] · Model: [tier / tên]
Mọi số copy **nguyên văn** từ `results/quant.json` và `results/sweep.json`.

## Khuyến nghị

[2–3 câu: engine, bản quant (tên file), `-np`, knee req/s dưới SLO, goodput nếu có, bản đó qua gate hay không, bản nào trượt và vì sao không ship.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` → `curves[].knee_rate` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): mean KLD ≤ [điền]; trùng token đầu ≥ [điền] %; tụt điểm tiếng Việt ≤ [điền] điểm %. Lý do: [chép `why`].

Tốc độ đo bằng `llama-bench` pp512 / tg128, lặp [repeats] lần.

| Bản | GiB | tg t/s (mean ± sd) | pp t/s | mean KLD | top-1 % | VN /30 (%) | Gate |
|---|---|---|---|---|---|---|---|
| [...-Q4_K_M] | | ± | | | | | qua / trượt |
| [...-Q8_0] | | ± | | | | | qua / trượt |
| [bản base / lớn nhất, nếu có] | | ± | | | | | |

Quant tăng tốc decode: [tg tăng từ … lên … t/s, tức +…%]. Prefill: [pp có đổi không, có nằm trong mức nhiễu không].
Bản trượt gate trượt ở cửa nào: [cửa 1 KLD / top-1, cửa 3 VN].

![Quant ladder](../results/quant.svg)

## 4 · Knee

Tải open-loop Poisson, [n] request mỗi mức, cùng một chuỗi đến (cùng seed) cho mọi mức, đã warm-up mọi slot. `-c = 4096 × -np`, `--n-predict 32`, `ignore_eos`. Bản quant: [tên file].

SLO đã chốt trước khi đo (08/12/2026, 20:48 UTC+7): **TTFT p95 ≤ 2 s**, **ITL ≤ 100 ms** (mặc định của `steps/4_sweep.py`, khớp trải nghiệm chat tương tác của Trợ lý Vận hành: chữ đầu dưới 2 giây và tốc độ sinh chữ ≥ 10 token/s).

Dự đoán trước khi đo (ghi lúc 08/12/2026, 20:48 UTC+7): **`-np 4`** cho knee cao nhất trong dải `-np 1 / 2 / 4`. Lý do: với `Qwen3-1.7B` (~1.03–1.71 GiB weights) chạy trên GPU rời RTX 5060 8 GB VRAM (CUDA), KV cache f16 của `-np 4` (`-c 16384`, ~1.79 GiB) vẫn nằm gọn trong VRAM; ghép batch 4 slot giúp tận dụng chung một lần đọc weights ở pha decode mà vẫn giữ ITL thấp hơn nhiều so với ngưỡng 100 ms, nên giảm thời gian chờ hàng đợi và đẩy knee lên cao hơn `-np 1` và `-np 2`.

| -np | rate (req/s) → TTFT p95 (s) | Knee (req/s) | ITL p50 tại knee (ms) | Goodput max (req/s) |
|---|---|---|---|---|
| 1 | [r1: …, r2: …, r3: …, r4: …] | | | |
| 2 | | | | |
| 4 | | | | |

Knee = rate cao nhất còn dưới TTFT SLO trong dãy rate đạt liên tục từ thấp lên cao, không lỗi và hàng chờ không dài ra; kiểm tra `points[].stable` trong JSON. ITL cần đối chiếu riêng với SLO đã chốt.
Giá của việc thêm slot: ITL p50 tăng từ [điền] lên [điền] ms; goodput [có / không] tăng.
So với dự đoán: [đúng / sai, vì sao]. Điểm răng cưa nếu có: [ghi rõ, do 20 request ít].

![Knee](../results/sweep.svg)

### Ghi chú bàn giao cách đọc số (Người 2 chuẩn bị)

- Chọn từng `curves[]` theo `np`, lấy `knee_rate`; để điền ITL tại knee, chọn đúng `points[]` có `rate == knee_rate`, lấy `itl_p50_s × 1000`. Nếu `knee_rate` là `null`, ghi "không có knee đạt TTFT SLO", không tự điền một rate thay thế.
- `servekit/load.py:knee()` duyệt rate tăng dần và dừng ở điểm trượt đầu tiên: TTFT p95 thiếu/vượt SLO, có lỗi, hoặc `stable == false`. Điểm vượt qua ở rate cao hơn sau đó không được tính lại là knee. Với SVG do `steps/4_sweep.py` hiện tại tạo, vòng rỗng lớn đánh dấu **knee**, không biểu thị điểm không ổn định; dùng trường `stable` để kiểm tra hàng chờ.
- Hàm knee **chưa xét ITL**. Khi khuyến nghị, đối chiếu riêng ITL với `sweep.json.slo.itl_s` và nói rõ dùng p50 hay p95; không suy rằng có `knee_rate` là tự động đạt cả hai SLO.
- Bảng console cuối `steps/4_sweep.py` in ITL ở **tải nhẹ**; không chép số đó vào cột ITL tại knee. `Goodput max` là cực đại trên các rate, có thể khác goodput tại knee; nếu nêu goodput tại knee trong khuyến nghị thì lấy `goodput_rps` ở đúng điểm knee.
- `itl_p50_s` và `itl_p95_s` là percentile của **ITL trung bình từng request thành công**. `goodput_rps` đếm request đạt TTFT và ITL trung bình theo SLO, chia tổng thời gian đo. Khi so giá của việc thêm slot, ghi rõ so tại knee từng đường hay tại cùng một rate.

Hiện chưa có kết quả Task 3–4 trong `results/`; phần này chỉ chuẩn bị khung và cách đọc, các số do Người 1 điền từ phép đo trên máy Người 1.

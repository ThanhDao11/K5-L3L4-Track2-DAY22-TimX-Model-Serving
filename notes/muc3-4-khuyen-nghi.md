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
| SLO đã ghi trước khi đo | TTFT p95 ≤ [điền] s · ITL ≤ [điền] ms | |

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

Dự đoán trước khi đo (ghi lúc 11:00–11:10): `-np` [điền] cho knee cao nhất.

| -np | rate (req/s) → TTFT p95 (s) | Knee (req/s) | ITL p50 (ms) | Goodput max (req/s) |
|---|---|---|---|---|
| 1 | [r1: …, r2: …, r3: …, r4: …] | | | |
| 2 | | | | |
| 4 | | | | |

Knee = rate cao nhất còn dưới SLO mà hàng chờ không dài ra (vòng rỗng trên hình thì không tính).
Giá của việc thêm slot: ITL p50 tăng từ [điền] lên [điền] ms; goodput [có / không] tăng.
So với dự đoán: [đúng / sai, vì sao]. Điểm răng cưa nếu có: [ghi rõ, do 20 request ít].

![Knee](../results/sweep.svg)

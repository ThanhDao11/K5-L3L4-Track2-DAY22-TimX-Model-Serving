# Mục 2 · Thứ tự prompt (Người 2 → Người 3)

Máy đo: Intel Core i5-1245U (10 nhân, 12 luồng), RAM 16 GB, Intel UHD Graphics; dùng backend CPU. Engine: llama.cpp b12977, commit `1579b0254` (1.1.1-dev), Windows x86_64; Python 3.13.17. Model: `Qwen3-1.7B-Q4_K_M.gguf`, tier `8gb` đã được xác nhận.
Thiết lập: `-np 1`, `-c 8192`, `--n-predict 8`, temperature 0, `cache_prompt=true`, slot 0.
Lệnh: `python steps/2_prompt_order.py --model models/Qwen3-1.7B-Q4_K_M.gguf --turns 20 --variants A:0 B:0 B:256` (20 lượt mỗi biến thể, chưa tính một lượt warm-up riêng).

**Dự đoán trước lượt đo chính**, ghi ngày 08/12/2026, 17:24:33 (UTC+7):

A có TTFT trung vị thấp hơn B vì khối system + tools cố định nằm ở đầu và có thể dùng lại prefix cache. B đặt giờ thay đổi lên trước khối cố định nên phải tính lại phần lớn prompt. B với `--cache-reuse 256` dự kiến không khôi phục được lợi ích cache như A.

Dự đoán được ghi sau khi đọc hướng dẫn của repo, trước lượt đo chính; không phải dự đoán mù. Chưa có dự đoán của nhóm được điền trong REPORT tại thời điểm kiểm tra. Người 3 giữ quyền ráp `submission/REPORT.md`; note này lưu lại dự đoán và thời điểm ghi thực tế.

**Kết quả** (copy nguyên văn từ `results/prompt_order.json`: `runs[].ttft_median_s` × 1000, `prompt_n_median`, `cache_n_median`)

| Biến thể | TTFT trung vị (ms) | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|
| A · reuse 0 | [điền] | [điền] | [điền] |
| B · reuse 0 | [điền] | [điền] | [điền] |
| B · reuse 256 | [điền] | [điền] | [điền] |

B chậm hơn A khoảng [điền] lần.

**Tuỳ chọn `--trim-demo`** (bỏ ghi chú ở đầu prompt): TTFT reuse 0 = [điền] ms, reuse 256 = [điền] ms. Nếu không chạy thì ghi "không chạy".

**Giải thích** (dựa vào `cache_n` / `prompt_n`, không chỉ dựa vào TTFT):
- A: khối system + tool cố định nằm ở đầu nên lượt sau lấy lại được từ cache (cache_n ≈ [điền]). Chỉ phải tính phần giờ + câu hỏi ở cuối (prompt_n ≈ [điền]).
- B: token giờ thay đổi nằm ngay đầu nên prefix khớp bị cắt ngay đó, cả khối ~3k token phải tính lại (prompt_n ≈ [điền]).
- B · reuse 256: [kết quả có cứu B không]. Lý do trong `server-context.cpp`: vòng reuse chỉ bỏ qua token thừa trong cache, không bỏ qua token mới của prompt, nên một token giờ đã đổi chặn mọi khớp phía sau. Reuse chỉ có tác dụng khi prompt mới *bỏ bớt* một đoạn (xem trim-demo).
- So với dự đoán: [đúng / sai ở đâu].

![TTFT theo lượt](../results/prompt_order.svg)

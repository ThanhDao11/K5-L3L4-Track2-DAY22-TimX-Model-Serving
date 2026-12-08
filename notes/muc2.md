# Mục 2 · Thứ tự prompt (Người 2 → Người 3)

Máy đo: Intel Core i5-1245U (10 nhân, 12 luồng), RAM 16 GB, Intel UHD Graphics; dùng backend CPU. Engine: llama.cpp b12977, commit `1579b0254` (1.1.1-dev), Windows x86_64; Python 3.13.17. Model: `Qwen3-1.7B-Q4_K_M.gguf`, tier `8gb` đã được xác nhận.
Thiết lập: `-np 1`, `-c 8192`, `--n-predict 8`, temperature 0, `cache_prompt=true`, slot 0.
Lệnh: `python steps/2_prompt_order.py --model models/Qwen3-1.7B-Q4_K_M.gguf --turns 20 --variants A:0 B:0 B:256` (20 lượt mỗi biến thể, chưa tính một lượt warm-up riêng).

Ngày đo: 08/12/2026. Lượt đo chính bắt đầu 17:28:31, hoàn tất 17:53:31 (UTC+7). Ba biến thể chạy tuần tự, mỗi biến thể có 20 lượt thành công và một lượt warm-up không tính vào thống kê: tổng cộng 60 lượt đo + 3 warm-up. Server dùng CPU, `n_threads = 10` theo log.
SHA-256 model: `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897`, khớp giá trị trong `tools/get_models.py`.

**Dự đoán trước lượt đo chính**, ghi ngày 08/12/2026, 17:24:33 (UTC+7):

A có TTFT trung vị thấp hơn B vì khối system + tools cố định nằm ở đầu và có thể dùng lại prefix cache. B đặt giờ thay đổi lên trước khối cố định nên phải tính lại phần lớn prompt. B với `--cache-reuse 256` dự kiến không khôi phục được lợi ích cache như A.

Dự đoán được ghi sau khi đọc hướng dẫn của repo, trước lượt đo chính; không phải dự đoán mù. Chưa có dự đoán của nhóm được điền trong REPORT tại thời điểm kiểm tra. Người 3 giữ quyền ráp `submission/REPORT.md`; note này lưu lại dự đoán và thời điểm ghi thực tế.
Dự đoán đã được lưu trong commit `c6c8dba` lúc 17:25:02 (UTC+7), trước cả lượt chạy bị ngắt lẫn lượt đo chính hoàn chỉnh.

**Kết quả** từ `results/prompt_order.json`: TTFT lấy `runs[].ttft_median_s × 1000`, làm tròn tới ms giống bảng script in; median số token giữ nguyên giá trị JSON, kể cả phần `.5`.

| Biến thể | TTFT trung vị (ms) | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|
| A · reuse 0 | 1396 | 42.5 | 2990 |
| B · reuse 0 | 32313 | 3018.5 | 14 |
| B · reuse 256 | 33231 | 3018.5 | 14 |

TTFT trung vị gốc lần lượt là `1.3962486002128571`, `32.313067900016904`, `33.23093745019287` giây. Trong lần đo này, TTFT của B · reuse 0 cao gấp **23.14 lần** A; B · reuse 256 cao gấp **23.80 lần** A. B · reuse 256 có TTFT trung vị cao hơn B · reuse 0 khoảng **2.84%**; chênh lệch nhỏ này chưa đủ để kết luận cờ reuse làm chậm do chưa lặp lại thí nghiệm với thứ tự biến thể khác.

**Tuỳ chọn `--trim-demo`: không chạy.** Chưa có số đo riêng cho trường hợp bỏ ghi chú đầu prompt.

**Giải thích** (dựa vào `cache_n` / `prompt_n`, không chỉ dựa vào TTFT):
- A: khối system + tools cố định nằm ở đầu nên lượt sau dùng lại được prefix cache: median `cache_n = 2990`, chỉ còn `prompt_n = 42.5` token phải tính. TTFT trung vị là 1396 ms.
- B · reuse 0: token giờ thay đổi nằm gần đầu nên phần prefix khớp chỉ còn rất ngắn: median `cache_n = 14`, `prompt_n = 3018.5`. Phần lớn khối prompt khoảng 3k token phải được tính lại, kéo TTFT lên 32313 ms.
- B · reuse 256: median `cache_n = 14` và `prompt_n = 3018.5` không thay đổi so với B · reuse 0. Vì vậy cờ này **không cứu được B trong thí nghiệm đổi giờ ở đầu prompt**, dù prefix cache vẫn được bật ở cả ba biến thể (`reuse 0` không có nghĩa là tắt cache).
- Kết quả phù hợp với mô tả cho b12977 trong README: vòng reuse có thể bỏ qua token thừa trong cache, nhưng không bỏ qua token mới khác ở đầu prompt để tìm lại khối cố định phía sau. Trường hợp prompt mới bỏ bớt một đoạn có thể hưởng lợi từ KV shifting; đây là giải thích trong tài liệu lab, chưa được tự kiểm chứng bằng `--trim-demo` trong lần đo này.
- So với dự đoán: đúng về việc A tận dụng cache tốt hơn B và reuse 256 không khôi phục được lợi ích cache của A. Kết luận dựa trên cả TTFT lẫn số token thực sự được cache/tính lại.

![TTFT theo lượt](../results/prompt_order.svg)

**Giới hạn và kiểm tra bàn giao**

- Dùng Qwen3-1.7B tier `8gb`, nhỏ hơn model Qwen3-8B của đề; không dùng số mẫu trong `reference/` làm kết quả của máy này.
- Mỗi biến thể chỉ chạy một chuỗi 20 lượt, thứ tự A → B reuse 0 → B reuse 256. Chưa đảo thứ tự hoặc lặp nhiều chuỗi để tách ảnh hưởng nhiệt độ, tải nền, chế độ nguồn; không khẳng định ý nghĩa thống kê cho chênh lệch nhỏ giữa hai biến thể B.
- Lượt bắt đầu 17:26 bị dừng khi VS Code đóng, mới đang warm-up và chưa sinh kết quả. Lượt chính được chạy lại từ đầu với server mới lúc 17:28; không ghép số đo từ lượt bị ngắt hoặc lượt probe vào kết quả nộp.
- Đã tính lại ba median từ từng `turns[]`: khớp JSON; đủ 20 lượt thành công/biến thể, có `cache_n` và `prompt_n` thực tế. Ba kiểm tra Task 2 của `verify.py:check_prompt()` đều PASS; SVG hợp lệ XML.
- Bộ test project: **41 passed**, chạy với môi trường Python có sẵn pytest trên máy, `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`, tắt tự nạp plugin pytest ngoài project. Không cần sửa code để chạy test.
- Tại lần kiểm tra sau khi nhập main `d3bd01e`, `python verify.py` có **11 PASS, 4 FAIL**. Task 1 KV đã PASS; bốn FAIL còn lại là thiếu `quant.json`, thiếu `sweep.json`, REPORT còn ô trống và chưa chép TTFT. Đây là trạng thái tại lần kiểm tra này; các mục còn thiếu thuộc phần bàn giao của Người 1/3, không phải lỗi số đo Task 2. Người 3 cần chép note vào REPORT và chạy lại verify sau khi nhận đủ kết quả.
- File bàn giao: `results/prompt_order.json`, `results/prompt_order.svg`, note này. Khung mục 3–4 và hướng dẫn đọc knee/ITL ở `notes/muc3-4-khuyen-nghi.md`; Người 1 điền số Task 3–4, Người 3 ráp REPORT.

# precisionforget-lab

Phòng thí nghiệm mô hình nhỏ, chính xác (exact) về **độ chính xác lưu trữ
trọng số và hiện tượng quên khi fine-tuning** — ý tưởng từ bài *Less
Precision, Less Forgetting: How Weight Precision Shapes Skill Retention
During LLM Fine-Tuning* (Eran Nahum, Alaa Maalouf; arXiv:2612.39602, nộp
23/12/2026, https://arxiv.org/abs/2612.39602). Tác giả khẳng định lưu
weights/gradients/optimizer states ở bf16 thay vì fp32 (cùng độ chính xác
tính toán) giảm forgetting trong mọi cấu hình full SFT đã thử, tối đa trung
bình 16,3 điểm, không nhất thiết giảm accuracy task mới; lời giải thích đề
xuất là nhiều update quá nhỏ nên biến mất sau làm tròn; độ chính xác lưu trữ
có thể lớn hơn khác biệt giữa thuật toán fine-tuning và đảo ngược thuật toán
nào tốt hơn; hiệu ứng learning rate phụ thuộc độ chính xác lưu trữ.

Lab này **chỉ đọc abstract**, không tái lập hệ thống hay số liệu của tác giả.
Mô hình dưới đây do lab tự định nghĩa tường minh để kiểm chứng cơ chế làm
tròn bằng số hữu tỉ exact (`Fraction`, thư viện chuẩn thuần).

## Mô hình

- Trọng số lưu trữ nằm trên lưới khoảng cách `delta` (lưới thô ~ lưu trữ độ
  chính xác thấp kiểu bf16, lưới mịn ~ fp32). Mỗi bước tính update `u` ở độ
  chính xác đầy đủ rồi lưu `round_to_grid(w + u)` (làm tròn gần nhất, hoà về
  bội chẵn như IEEE). Phần dư làm tròn bị bỏ — không có bản master — trừ
  biến thể ghi rõ có master copy.
- Phiên bản floating-point: khoảng lưới tăng theo độ lớn,
  `delta(w) = 2^(floor(log2|w|) - p)` với `p` bit mantissa (bf16: p=7,
  fp32: p=23), nên ngưỡng triệt tiêu là tương đối theo `|w|`.
- "Quên" và "học" được proxy bằng độ trôi thực tế của hai quần thể trọng số
  nhận update nhỏ (kỹ năng cũ) và lớn (kỹ năng mới). Đây là proxy cơ chế,
  không phải thước đo kỹ năng.

## Phát hiện chính (số exact từ benchmark)

1. **Ngưỡng triệt tiêu là vách đá, và phía trên ngưỡng là khuếch đại.**
   `delta=1`, 100 bước update hằng `u`: `u <= 1/2` trọng số đứng yên tuyệt
   đối (intended +40 tại `u=2/5`, stored 0, 0 bước di chuyển — phần dư bị bỏ
   mỗi bước nên không bao giờ tích lũy). `u=3/5` thì mỗi bước nhảy đúng 1:
   stored 100 so intended 60, khuếch đại 5/3. Learning rate hiệu dụng trên
   lưới thô là hàm bậc thang `round(u/delta)*delta`, không phải `u`.
2. **Bẫy chẵn lẻ tại điểm hoà.** `u = delta/2` chính xác: trọng số ở bội chẵn
   đóng băng vĩnh viễn, ở bội lẻ nhảy một lần tới bội chẵn rồi đóng băng
   (intended +5 sau 10 bước, thực tế 0 hoặc +1 tuỳ điểm bắt đầu).
   Round-to-nearest-even tạo điểm hút chẵn.
3. **Ngưỡng tương đối theo độ lớn (floating-point).** Census 13 trọng số
   `2^k, k=-4..8`: bf16-like (p=7) đóng băng 10/13, 7/13, 4/13 trọng số ở
   update tuyệt đối `1/1000, 1/100, 1/10`; fp32-like (p=23) đóng băng 0/13 ở
   cả ba. Theo update tương đối `u = c|w|`: `c <= 1/256` đóng băng 13/13,
   `c = 1/128` đóng băng 0/13 — ngưỡng đúng `2^-(p+1)`. Trọng số lớn cần
   update tuyệt đối lớn hơn mới nhúc nhích: cùng một learning rate, các
   trọng số khác độ lớn sống ở các chế độ khác nhau.
4. **Lưới thô chặn trôi kỹ năng cũ mà gần như giữ nguyên học mới — trong một
   cửa sổ learning rate.** 64 trọng số tại 1,0, 200 bước, update cũ
   `lambda/1000`, update mới `lambda/50` (intended tại lambda=1: cũ 0,2,
   mới 4,0 mỗi trọng số). bf16: trôi cũ đúng 0 tại lambda = 1/4..2 trong khi
   trôi mới 1,0 / 2,125 / 3,9375 / 7,25 (xấp xỉ intended, đôi khi vượt);
   fp32: trôi cũ đúng intended 0,05..0,4. Nhưng lambda=4 thì bf16 trôi cũ
   bật lên 1,0 (vượt intended 0,8 — khuếch đại bậc thang) và lambda=8 là
   2,125 so intended 1,6: bảo vệ khỏi quên chỉ tồn tại dưới ngưỡng, và khi
   learning rate đủ lớn để update cũ vượt ngưỡng thì lưới thô còn quên
   *nhiều hơn* lưới mịn. Đây là dạng cơ chế của khẳng định "learning rate và
   độ chính xác lưu trữ phải chỉnh cùng nhau".
5. **Đảo ngược thuật toán.** Thuật toán A: 1000 bước × 11/1000 (intended 11);
   B: 10 bước × 1 (intended 10). Lưới mịn `delta=1/1024`: A đạt 1375/128 =
   10,7422 > B = 10. Lưới thô `delta=1/8`: A đạt đúng 0 < B = 10. Cùng hai
   thuật toán, chỉ đổi độ chính xác lưu trữ là đảo ngược xếp hạng — khớp
   khẳng định abstract, ở dạng cực đoan của mô hình đồ chơi.
6. **Lưu trữ optimizer state cũng đóng băng được.** Momentum `beta=9/10`,
   gradient hằng `1/100`, 50 bước: buffer exact cho update cuối -0,0995,
   tổng trôi -4,1046; buffer lưu lưới `1/100` cho -0,06 và -2,85; lưới
   `1/20` trở lên buffer đóng băng ở 0 vĩnh viễn (mỗi bước `0,9*0 + 0,01`
   làm tròn về 0), tổng trôi đúng 0. Gradient lưu thô tương tự: `g=3/100`
   trên lưới `1/10` thành 0, `g=6/100` thành `1/10` (khuếch đại).
7. **Master copy xoá toàn bộ hiệu ứng.** Cùng chuỗi update `u=2/5`, 100 bước:
   không master stored 0; có master copy độ chính xác đầy đủ (chỉ read-out
   làm tròn) stored đúng intended 40. Hiệu ứng "ít chính xác, ít quên" trong
   mô hình này là hệ quả của việc *không* giữ master weights — cấu hình
   mixed-precision có master fp32 sẽ không có nó.
8. **Stochastic rounding không thiên lệch nhưng có phương sai.** Kỳ vọng
   exact bằng `x` mọi `x`, phương sai `frac*(1-frac)*delta^2` (tối đa 1/4 tại
   điểm hoà). Làm tròn xác định đóng băng update nhỏ vĩnh viễn; stochastic
   rounding giữ đúng độ trôi kỳ vọng — tức là nó sẽ *xoá* lợi thế chống quên
   của lưới thô trong mô hình này, đổi lại bằng nhiễu.
9. **Update đổi dấu:** cặp `+u/-u` với `u=2/5` trên lưới 1: 0 bước di chuyển
   trong 200 bước (nhiễu dưới ngưỡng bị lọc hoàn toàn); `u=3/5`: di chuyển
   mọi bước nhưng quay về đúng 0. Lưới thô là bộ lọc thông thấp theo biên độ
   update, không theo tần số.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 19 test
python3 -m benchmarks.bench                # 9 bảng số exact
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## Giới hạn

Chỉ đọc abstract; không tái lập LLM, SFT/SDFT hay số 16,3 điểm của tác giả.
Mô hình bỏ qua: tương quan update giữa các trọng số, Adam (mô-men bậc hai,
hiệu chỉnh bias), weight decay, lịch learning rate, phân phối độ lớn trọng
số thật, và quan hệ phi tuyến giữa độ trôi trọng số với quên kỹ năng. Proxy
"trôi = quên/học" là giả định cơ chế để kiểm chứng làm tròn, không phải bằng
chứng về kỹ năng. Hướng v0.2: đọc toàn văn đối chiếu cấu hình lưu trữ thật
(master weights có/không), Adam state hai mô-men trên lưới thô, phân phối
update log-normal census tỷ lệ triệt tiêu, error feedback, và lịch LR decay
đi qua ngưỡng triệt tiêu giữa chừng.

## English summary

Exact toy model of storage-precision rounding during fine-tuning, motivated
by the abstract of arXiv:2612.39602 (not a reproduction). Stored weights live
on a coarse (bf16-like) or fine (fp32-like) grid; each full-precision update
is rounded to the grid and the residual discarded. Findings: updates below
half the grid spacing vanish forever (no accumulation), updates just above
are amplified (effective learning rate is a staircase); tie-to-even creates
even-multiple attractors; the vanishing threshold is relative to weight
magnitude (`2^-(p+1)`); coarse storage blocks old-skill drift while keeping
new-skill drift only inside a learning-rate window, beyond which it forgets
more than fine storage; many-small vs few-large update algorithms reverse
ranking between grids; coarse momentum/gradient storage can freeze entirely;
a full-precision master copy removes the whole effect; stochastic rounding
is unbiased and would erase the anti-forgetting benefit at the cost of noise.

## Giấy phép

MIT — xem `LICENSE`.

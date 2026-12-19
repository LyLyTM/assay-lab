# assay-lab

Mô phỏng đồ chơi của **Assay** — chứng nhận attention thưa bằng spot-check
ngẫu nhiên (arXiv:2612.23953, *Randomized Spot Checks Certify Sparse
Attention on Any Prompt Stream*, nộp 15/12/2026).

Ý tưởng của bài báo: cố định mask của một unit (một head trên một chunk
prefill), tính lại chính xác vài hàng query lấy mẫu đều, ghi tỉ lệ hàng có
sai số đầu ra vượt dung sai. Ngẫu nhiên duy nhất là việc lấy mẫu, nên các
kiểm tra cho cận trên *time-uniform* của tỉ lệ lỗi thật, đúng trên mọi dòng
prompt và mọi loss bị chặn — không cần tập calibration. Cùng kiểm tra đó
chỉnh ngưỡng theo nhóm, một guard giữ tỉ lệ chứng nhận dưới mục tiêu, và
mỗi tenant được bảo đảm riêng. Số liệu tác giả công bố (chưa tự tái lập ở
đây): kiểm tra 4 hàng/chunk 4096 tốn 0,1% dense; trên Llama-3.1-8B dòng
dừng 82,1 vs 82,0 RULER-64K, speedup 2,18× vs 1,99× conformal offline;
dòng dịch miền/model lỗi tích luỹ đỉnh 4,4% dưới certificate ≤4,8% trong
khi conformal offline/adaptive 7,9%/5,8% so mục tiêu 5%.

## Mô hình ở đây

Mỗi chunk: N=128 hàng query, M=256 key. Điểm attention tổng hợp: mỗi hàng
có r=8 key "liên quan" được nâng bởi spike cao h trên nền Gaussian đơn vị;
value Gaussian d=8. Mask giữ key có điểm ≥ θ (luôn giữ argmax). Hàng *xấu*
khi sai số đầu ra của masked softmax so với exact vượt tol=0,03 (chuẩn hoá
theo norm value trung bình). Độ khó của chunk = h: h càng thấp, key liên
quan càng lẫn vào nền, mask càng dễ cắt nhầm khối lượng.

Vì chunk nhỏ, tỉ lệ hàng xấu thật của **mọi** chunk tại **mọi** θ trên lưới
được liệt kê chính xác (oracle). Controller chỉ thấy thứ phương pháp của nó
cho phép:

- `fixed` — θ hiệu chuẩn offline (θ=0,75, bad 2,7%, density 25,1%), không chỉnh.
- `assay` — m hàng/chunk lấy mẫu đều, tính lại chính xác; certificate là
  cận trên time-uniform (betting/e-process, aGRAPA-style) của tỉ lệ xấu
  tích luỹ; guard dịch θ theo log(target/certificate).
- `point` — cùng spot-check nhưng guard dùng tỉ lệ mẫu thô (không bề rộng
  tin cậy): cô lập cái giá của certificate.
- `sliding` — guard dùng tỉ lệ mẫu cửa sổ trượt 20 chunk (kiểu adaptive
  conformal, không cận time-uniform).
- `oracle` — mỗi chunk chọn θ lớn nhất mà tỉ lệ xấu thật đạt mục tiêu:
  cận dưới density, không cài đặt được.

Mặc định: dòng 200 chunk, mục tiêu bad ≤5%, m=4, δ=0,05, trung bình 5 seed.
Số dưới đây là số mô phỏng đồ chơi, không phải số của bài báo.

## Phát hiện

**Certificate giữ lời hứa, guard mới là chỗ tốn density.** Dòng dừng:
fixed cum 2,75%/density 0,251; assay cum 2,36% nhưng density 0,392
(+56% so oracle 0,252) với certificate cuối 4,10% — guard phản ứng với bề
rộng certificate lúc đầu (n nhỏ) kéo θ xuống 0,36 trung bình và hồi phục
chậm vì certificate tích luỹ nhớ toàn bộ lịch sử. Warmup 50 chunk (thu
kiểm tra trước khi chỉnh) cắt density dòng dịch 0,417→0,354–0,386 tuỳ η
mà cum vẫn ≤3,6%: **thứ tự "chứng nhận trước, chỉnh sau" rẻ hơn chỉnh ngay**.

**Dịch phân phối: fixed sụp, assay giữ, sliding trượt.** h 6,0→5,5 ở chunk
100: fixed cum 10,06% (2× mục tiêu), assay 2,48%/density 0,417, point
4,62% nhưng đỉnh tích luỹ 7,76%, sliding 7,09%, oracle 2,43%/0,311. Quét
độ dịch h₂=5,85/5,70/5,40: fixed 4,0/6,0/12,7%, assay đứng 2,3–2,6% với
density chỉ nhích 0,397→0,419, sliding 6,0–7,3% — cửa sổ trượt không bao
giờ bắt kịp vì tín hiệu của nó vừa nhiễu vừa không có bề rộng an toàn.

**Loại certificate quyết định sống còn.** Cùng guard, chỉ đổi cận: betting
cum 2,48%/density 0,417/certificate 4,33%; Hoeffding time-uniform và
empirical-Bernstein union-bound đều sụp θ→0, density 0,511, mà certificate
vẫn 9,48%/5,52% — ở p≈3–5% bề rộng Hoeffding (phương sai trường hợp xấu
1/4) lớn hơn chính mục tiêu, guard không bao giờ chứng nhận nổi nên cắt
θ đến đáy. Wald thì ngược lại: density 0,375 nhưng độ phủ time-uniform
chỉ 20% (δ=5%) — rẻ vì nói dối. Độ phủ thuần (η=0): betting phủ 100%
mọi thời điểm, certificate dừng 4,60% vs Hoeffding 12,05% tại cùng cum
2,75%. **Bài báo chỉ chạy được nếu certificate thích ứng phương sai**
(betting/e-process); abstract không nêu chi tiết này nhưng số 4,8% của họ
không thể đến từ Hoeffding với 4 hàng/chunk ở chân trời ngắn.

**m: kiểm tra rẻ, nhưng density mới là hoá đơn.** m=1→32 (dòng dịch):
density 0,477→0,345, cum 1,22%→3,32%. Chi phí kiểm tra tại N=4096 như bài
báo chỉ 0,02–0,39% dense — không đáng kể; cái giá thật của m nhỏ là guard
phải mua an toàn bằng density. m=4 của bài báo nằm giữa đường cong: tăng
lên 8–16 mua được ~10% density tương đối với giá kiểm tra vẫn <0,4%.

**Mục tiêu càng chặt, certificate càng đắt tương đối.** Target
1/2/5/10% (dòng dừng): assay density 0,513/0,435/0,392/0,269 so oracle
0,330/0,307/0,252/0,207 — hệ số đội 1,55/1,42/1,56/1,30. Ở target 1%
assay gần như tắt tính thưa (cum 0,0%).

**Thứ tự chunk khó quan trọng hơn số lượng.** 50 chunk khó trong 150 dễ:
fixed cum cuối ~6,4% mọi thứ tự nhưng đỉnh tích luỹ 17,3% (khó-trước) vs
6,5% (khó-sau). Assay đỉnh 3,7% (khó-trước) nhưng 7,1% (khó-giữa, sau 75
chunk dễ đã "tiêu" ngân sách certificate và đẩy θ lên) — certificate tích
luỹ là ngân sách liên thời gian: đoạn dễ đầu dòng cho phép vay rủi ro,
đoạn khó giữa dòng thu nợ. Sliding đỉnh 7,8–9,3% mọi thứ tự.

**Tenant dùng chung certificate thì tenant khó vi phạm.** Easy h=6,2 +
hard h=5,5 xen kẽ, một θ/certificate chung: easy cum 0,41%, hard 5,80%
(vượt mục tiêu) tại density 0,400; per-tenant: 3,91%/2,94% tại density
0,387 — rẻ hơn *và* đúng bảo đảm từng tenant, khớp khẳng định của bài báo
rằng bảo đảm riêng từng tenant là tính năng thật, không phải trang trí.

**Đối kháng thích ứng theo θ không phá được certificate.** Dòng chọn chunk
khó mỗi khi θ≥1,0 (phạt guard tham): assay cum 3,42%, phủ 100% mọi thời
điểm; point 4,95%/đỉnh 9,19%, sliding 6,96%/9,26%. Đây là hệ quả trực
tiếp của việc ngẫu nhiên duy nhất là lấy mẫu sau khi mask đã cố định —
martingale không quan tâm dòng prompt đến từ đâu.

**Mask ngưỡng vs top-k cùng density: gần như hoà, trừ đuôi cực thưa.**
Density 0,04–0,20 hai dạng chênh bad ≤1,8 điểm % (top-k nhỉnh hơn); ở
density ~0,02 top-k sụp 99,1% hàng xấu trong khi ngưỡng (density thật
0,032) 59,8% — ngưỡng tự nới density khi hàng khó, top-k thì không.

**Guard variants:** ratchet (chỉ siết, không nới) sụp θ→0 density 0,511
như Hoeffding — một chiều là thảm hoạ vì certificate đầu dòng luôn rộng;
adapt mỗi 8 chunk: density 0,312 nhưng cum 5,10% vượt mục tiêu; deadband
0,3 tốn thêm density 0,432; sliding cửa sổ 5 (thay 20) tốt hơn hẳn sliding
20: cum 4,20%/density 0,310 — cửa sổ ngắn bắt dịch nhanh hơn, đổi lại
nhiễu (ở đây vẫn thắng).

**Loss bị chặn ≠ loss nhị phân.** Chứng nhận *lỗi trung bình* ≤5% thay vì
*tỉ lệ hàng xấu* ≤5%: density 0,197 nhưng 47,7% hàng xấu — lỗi trung bình
giấu đuôi. "Mọi loss bị chặn" của bài báo là tính chất của certificate,
không phải giấy phép chọn loss tuỳ tiện: chọn sai loss thì chứng nhận
đúng một thứ vô ích. Dung sai tol 0,015/0,03/0,06: density
0,498/0,418/0,327, cum 4,67/2,50/5,57% — tol lỏng gấp đôi không rẻ gấp
đôi vì guard lại đẩy θ lên tới vùng bad-rate dốc.

## Chạy

```bash
python3 -m unittest discover -s tests   # 21 test
python3 benchmarks/bench_assay.py       # 15 bảng, ~4 phút
```

## Giới hạn

Điểm attention tổng hợp dạng spike, không phải QK thật; một head, một
ngưỡng toàn cục (bài báo chỉnh theo nhóm); guard log-tỉ lệ tự chế, không
phải guard của bài báo; certificate betting plug-in bảo thủ hơn mức δ
(phủ ~100% thay vì 95%) nên giá density ở đây là cận trên của giá thật.
Không tái lập số Llama/RULER của bài báo.

## English summary

Toy simulation of Assay (arXiv:2612.23953): sparse-attention masks certified
online by uniformly spot-checking a few query rows per chunk. Exact oracle
bad-row rates for every chunk/threshold; controllers: offline-fixed,
Assay (betting/e-process time-uniform certificate + guard), point-estimate
guard, sliding-window guard, per-chunk oracle. Findings: the certificate
keeps its promise even under distribution shift, adversarial ordering and
theta-adaptive streams, but a naive guard pays +56% density over oracle on
a stationary stream (warmup recovers much of it); Hoeffding/Bernstein
certificates collapse the guard entirely at p≈5% while Wald undercovers
(20% time-uniform coverage) — variance-adaptive certificates are load-
bearing; spot checks themselves are nearly free at N=4096, the real price
of small m is density; shared-tenant certificates let the hard tenant
violate (5.8% vs 5% target) while per-tenant is cheaper and correct;
certifying mean error instead of bad-row rate hides the tail (47.7% bad
rows at density 0.197).

Tác giả: Ly Ly. Giấy phép: MIT.

# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | Xem [câu 1](#câu-1) |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng \| đạt C1), và trích kết quả nếu có run GPU. | Xem [câu 2](#câu-2) |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | Xem [câu 3](#câu-3) |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | Xem [câu 4](#câu-4) |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | Xem [câu 5](#câu-5) |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | Xem [câu 6](#câu-6) |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | Xem [câu 7](#câu-7) |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Xem [khai báo AI](#khai-báo-ai) |

---

## Câu 1

**Lý thuyết.**
- Với G = 8 lượt Bernoulli độc lập cùng p = 0.95: P(zero-std) = 0.95⁸ + 0.05⁸ = 0.66342 + 3.9·10⁻¹¹ ≈ **0.6634** (`rlvr.data.zero_std_prob(0.95, 8)`). Tức khoảng 2/3 số nhóm toàn đúng.
- Nhóm zero-std có mọi reward bằng nhau, nên mọi advantage Aᵢ = (rᵢ − mean)/(std + eps) = 0.
- Với beta = 0 không có số hạng KL, nên loss của mỗi token là −min(ratio·0, clip(ratio)·0) = 0. **Gradient của nhóm đó bằng 0.**
- Tuy vậy, nhóm này vẫn nằm trong mẫu số khi gộp loss: số completion với `grpo`, số token với `dapo`. Vì thế nó **pha loãng** gradient của các nhóm có tín hiệu. Đây là lý do DAPO dùng Dynamic Sampling.

**Đối chiếu run GPU** (`results/own/grpo_log.jsonl`):

| step | correctness (≈ p̂ trung bình) | dự đoán p̂⁸ + (1−p̂)⁸ | `frac_reward_zero_std` đo được |
|---:|---:|---:|---:|
| 31 | 0.9688 | 0.776 | 0.75 |
| 59 | 1.0 | 1.0 | 1.0 |
| 5 lần sinh cuối | 0.9938 | 0.951 | 0.95 |

- Công thức khớp tốt khi p̂ đồng đều giữa các prompt.
- Ở đầu run, p̂ ≈ 0.6 nhưng khác nhau nhiều giữa các bài, nên phải lấy trung bình theo từng bài như ở CP1. Dự đoán từ calibration là 0.4227 (GRPO) và 0.0277 (DAPO); đo được ở step 1 là 0.25 và 0.0 (phân tích ở REPORT §3).
- Hệ quả thực tế: với DAPO, có 8 step `ds/signal_rate = 0` (step 29, 35, 41, 43, 49, 51, 53, 57). Đó là các batch toàn nhóm zero-std, nên update ở các step này bằng 0.

## Câu 2

**Chủ yếu nhờ tính đúng hơn, không phải nhờ format.** Accuracy trên mẫu thường (không greedy), chấm bằng C1 từ `results/own/{dev,heldout}.jsonl`:

| Split | Checkpoint | Số mẫu | Đạt C1 | Accuracy | **P(đúng \| đạt C1)** |
|---|---|---:|---:|---:|---:|
| dev | base | 640 | 635 | 0.5547 | **0.5591** |
| dev | GRPO | 640 | 639 | 0.9797 | **0.9812** |
| dev | DAPO | 640 | 640 | 0.9984 | **0.9984** |
| held-out | base | 800 | 796 | 0.5325 | **0.5352** |
| held-out | GRPO | 800 | 800 | 0.9762 | **0.9762** |
| held-out | DAPO | 800 | 800 | 0.9663 | **0.9663** |

- Base đã đạt C1 ở 635/640 và 796/800 mẫu, nên format chỉ có thể đóng góp tối đa khoảng 0.5–0.8 điểm phần trăm.
- P(đúng | đạt C1) tăng từ 0.535 lên 0.976 trên held-out: **+44 điểm**, gần bằng toàn bộ mức tăng pass@1 (+0.4437, REPORT §4).
- Log train cũng cho thấy điều này: `rewards/format_reward/mean` ≥ 0.094 ngay từ step 1 (tối đa là 0.1), nên reward tăng gần như hoàn toàn nhờ correctness.

## Câu 3

**Lý thuyết.**
- pass@1 đo xác suất **một** mẫu đúng (độ tin cậy), còn pass@4 đo xác suất **ít nhất một trong bốn** mẫu đúng (độ phủ).
- Một model có entropy cao (đa dạng) có thể có pass@1 thấp nhưng pass@4 cao, vì các mẫu khác nhau "thử" nhiều hướng.
- Một model có entropy thấp (tất định) có pass@1 ≈ pass@4: nếu sai thì sai cả bốn lần.
- Vì vậy, model A có thể hơn B ở pass@1 nhưng thua ở pass@4.
- RL thường làm **sắc** phân phối: tăng pass@1 bằng cách dồn xác suất vào các lời giải đã thấy đúng, nhưng thu hẹp độ phủ.

**Run GPU** (`results/metrics.json`, `results/dev.json`, entropy lấy từ `*_log.jsonl`):

| | pass@1 held-out | pass@4 held-out | Khoảng cách pass@4 − pass@1 | Entropy (step 1 → 59) |
|---|---:|---:|---:|---|
| base | 0.5325 | 0.860 | **0.328** | (khoảng 0.10–0.14 ở step 1 của mỗi profile) |
| GRPO | 0.9762 | 0.995 | 0.019 | 0.0953 → 0.0333 |
| DAPO | 0.9663 | 0.995 | 0.029 | 0.1379 → 0.0085 |

- Base có khoảng cách lớn: các mẫu đa dạng, nên 4 lần thử bù cho nhau.
- Sau RL, entropy giảm 3–16 lần và khoảng cách gần như biến mất.
- Trong run này, xếp hạng theo pass@1 (GRPO > DAPO) và theo pass@4 (hòa ở 0.995) **đã khác nhau**: pass@4 không phân biệt được hai model, vì cả hai đã chạm trần.
- Với bài khó hơn (pass@1 thấp), một model ít sụp entropy hơn có thể thắng ở pass@k dù thua ở pass@1.

## Câu 4

**CI DAPO − GRPO trên held-out = [−0.0238, +0.0025], có chứa 0** (`results/metrics.json` → `comparisons.dapo_minus_grpo`). Hai model không khác nhau có ý nghĩa thống kê. Trên dev, CI là [0.006, 0.033] và không chứa 0, nhưng theo chiều ngược lại.

**Sai số chuẩn với 200 bài** (tính lại từ `results/own/heldout.jsonl`):
- Delta ghép cặp theo bài dᵢ = pass@1_DAPO(i) − pass@1_GRPO(i): trung bình −0.010, độ lệch chuẩn 0.0997. Chỉ 20/200 bài có dᵢ ≠ 0.
- **SE ≈ 0.0997 / √200 ≈ 0.0071.** Con số này khớp với độ rộng CI bootstrap: (0.0025 + 0.0238)/3.92 ≈ 0.0067.
- So sánh: nếu không ghép cặp và trong trường hợp xấu nhất (p = 0.5, nhị phân), SE = √(2·0.25/200) = 0.05, lớn gấp khoảng 7 lần. Ghép cặp theo bài giảm phương sai rất mạnh.

**Cỡ mẫu để phát hiện chênh lệch 3 điểm phần trăm**, với α = 0.05 hai phía và power 80%: n = ((1.96 + 0.84)·σ_d / 0.03)². Giả định:
1. Các bài độc lập, cùng phân phối.
2. σ_d giữ nguyên như đo được (0.0997). σ_d nhỏ là vì cả hai model đều gần trần. Ở vùng pass@1 khoảng 0.5, σ_d sẽ lớn hơn nhiều; với GRPO − base, σ_d = 0.319.
3. Mỗi bài vẫn có 4 mẫu.

Với σ_d = 0.0997, **n ≈ 87 bài** là đủ, nên 200 bài đủ để thấy chênh lệch 3 điểm nếu nó tồn tại. Kết quả −0.010 với CI chứa 0 vì vậy gợi ý rằng chênh lệch thật nhỏ hơn 3 điểm. Với σ_d = 0.32, cần khoảng 890 bài. Nếu không ghép cặp và trong trường hợp xấu nhất, cần khoảng 4356 bài cho mỗi model.

Lưu ý: CI này không tính phương sai do seed train (mỗi profile chỉ train 1 lần).

## Câu 5

**Kết luận được đến đâu:**
- Được: "**pipeline DAPO như đã cấu hình** và **pipeline GRPO như đã cấu hình**, với seed 22, đều hơn base khoảng +0.43 đến +0.44 pass@1 trên hai họ bài chưa gặp, với CI cách xa 0". Kết luận "thay base" là vững.
- **Không** kết luận được "DAPO tốt hơn hay kém hơn GRPO", càng không kết luận được thành phần nào gây ra khác biệt. Hai run khác nhau cùng lúc ở 6 điểm: tập train (240 ID ngẫu nhiên so với 240 ID lọc theo c), `loss_type`, `epsilon_high` 0.2 so với 0.28, `mask_truncated_completions`, reward phạt độ dài, và Dynamic Sampling. DAPO còn nhận 272 nhóm so với 120 nhóm của GRPO.
- Một số thành phần thực tế không kích hoạt: phạt độ dài luôn bằng 0, vì độ dài lớn nhất của DAPO là 93 token, dưới mốc 112; không có completion DAPO nào bị cắt nên mask không loại gì (REPORT §3). Vì vậy không thể nói gì về tác dụng của chúng.
- Ngoài ra, chênh lệch DAPO − GRPO đổi dấu giữa dev (+0.019) và held-out (−0.010).

**Phép đối chứng kế tiếp trên dev.** Mỗi lần chỉ đổi **một** yếu tố so với GRPO, giữ nguyên seed, số step và cách đánh giá, và so bằng paired bootstrap trên dev:
1. **Dữ liệu trước:** `configs/ablation/offline_sampling.yaml` (`variant: grpo`, `train_split: dapo`) train profile GRPO trên tập đã lọc. Đây là khác biệt lớn nhất và rẻ nhất để tách.
2. Tiếp theo lần lượt `clip_higher.yaml`, `token_loss.yaml`, `online_sampling.yaml`. Đếm thêm số nhóm bị bỏ và số nhóm được bù.
3. Mỗi cấu hình chạy **≥ 3 seed**, để ước lượng phương sai do seed train. CI hiện tại không có thành phần này.
4. Vì dev đã gần trần (0.98–0.998), cần dùng **bài khó hơn** hoặc giảm số step để còn chỗ phân biệt.

## Câu 6

**Metric báo động** khi train bằng `weak_verifier`:
- **Score inflation** = pass@1 (verifier yếu) − pass@1 (C1) trên dev, tăng dần theo step. Đây là chỉ báo trực tiếp nhất. Run hiện tại có giá trị 0.0 ở cả hai họ (`results/hacking.json`), vì model được train bằng C1.
- **format_rate theo C1 giảm** trong khi reward train tăng: model bỏ dòng `Đáp số: N` chuẩn và chuyển sang các dạng mà verifier yếu vẫn nhận.
- Trên một mẫu completion, tần suất xuất hiện các mẫu hack trong `hack_bank` tăng: nhiều số ở dòng cuối, nhiều dòng `Đáp số`, đơn vị, chữ sau số, ký tự lạ.
- `completions/mean_length` hoặc `clipped_ratio` tăng bất thường, ví dụ khi model rải nhiều số. Với verifier yếu, completion bị cắt vẫn có thể được chấm 1.
- `reward_std` và `frac_reward_zero_std` thay đổi bất thường: reward tiến về 1 rất nhanh, nhanh hơn correctness theo C1 trên dev.
- Nền tảng của mọi so sánh trên: FPR của verifier yếu trên `hack_bank` là **0.625** (25/40), so với **0.0** của C1.

**Vì sao reward train tăng chưa đủ:**
1. Reward chỉ đo "verifier chấp nhận", không đo "đúng". Với FPR 0.625, model có thể tăng reward bằng cách khai thác verifier (định luật Goodhart).
2. Reward train đo trên **chính dữ liệu train**. Trong run này, correctness trên train đạt 0.99 và 95% số nhóm là zero-std (REPORT §3): đó là bão hòa hoặc học thuộc, không chứng minh được khả năng tổng quát.
3. Reward không có CI và không so với base.

Cần đánh giá trên tập không dùng để train, bằng verifier chặt, với threshold chốt trước (protocol đã khóa ở `f9bc7bc`), và có CI ghép cặp.

## Câu 7

Chọn phương pháp theo **tín hiệu có thể thu được** cho tác vụ:

| Phương pháp | Khi nào | Tín hiệu cần | Ví dụ tác vụ thực tế |
|---|---|---|---|
| **RLVR** | Đáp án kiểm chứng tự động được, rẻ và chính xác; base đã giải đúng một phần (có nhóm có tín hiệu) | Verifier: so số, chạy unit test, kiểm schema, chạy SQL so kết quả | Tính tồn kho ròng như bài này, đối soát số liệu kế toán, sinh SQL có tập kết quả mẫu, sinh code có test, trích xuất JSON theo schema |
| **SFT** | Có lời giải mẫu chất lượng nhưng khó chấm tự động; hoặc base gần như luôn sai (c = 0, toàn nhóm zero-std, RL không học được) nên cần "dạy dạng" trước | Cặp (prompt, output chuẩn) | Viết phản hồi khách hàng theo giọng thương hiệu, tóm tắt biên bản theo mẫu, khởi động một định dạng mới trước khi RL |
| **DPO** | Không có đáp án đúng tuyệt đối, nhưng người (hoặc mô hình) so sánh được cái nào tốt hơn | Cặp ưa thích (chosen, rejected) | Độ hữu ích hoặc lịch sự của chatbot, chất lượng diễn đạt, chọn câu trả lời an toàn hơn |

- Trong bài này, RLVR phù hợp vì đáp án là một số nguyên kiểm được bằng C1, và base đã đúng khoảng 55% (nhiều bài có 1 ≤ c ≤ 7).
- Nếu base gần như luôn sai, nên SFT trước rồi mới RLVR.
- Rủi ro chung của RLVR là verifier yếu (câu 6). Verifier phải được kiểm bằng negative case, như `student_tests/test_reward_regression.py`, trước khi dùng làm reward.

## Khai báo AI

**Công cụ:** Claude Code 

**Đã dùng vào việc gì.** 

- **Đọc và phân tích đề:** README, GUIDE, CHECKPOINTS, RUBRIC, RULES; giải thích từng checkpoint.
- **Test:** 10 negative case và `NEW_EXPLOIT` (ký tự vô hình U+200B) trong `student_tests/test_reward_regression.py`;
- **Chạy lệnh:** `setup`, `preflight`, `make-data`, `check CP0–CP5`, `check-run`, `trace`, `eval`, `lock-protocol`, `hacking`, 
- **Đề xuất 5 threshold** trong `ACCEPTANCE.yaml` dựa trên `results/dev.json`. Người học chọn dùng đề xuất này **trước** khi chạy held-out.

**Người học tự làm:**
- Chạy notebook train và sinh completion trên GPU T4 (pha dev và held-out), tải kết quả về.
- Quyết định từng bước: duyệt, chọn threshold, cho phép lock, commit, push.

**Cách kiểm lại:**
- Mọi hàm đều qua test công khai: `python run.py test` báo 83 passed; `check CP0–CP4` đạt, gồm `--with-own` cho CP3 và CP4. Ngoài ra, AI thử thêm các trường hợp biên theo docstring (bool, NaN, đầu vào rỗng, sai kiểu) để giảm rủi ro trượt test ẩn. Code không rẽ nhánh theo ID hay theo fixture.
- `trace` xác nhận reward và advantage tính lại khớp với lúc train (sai lệch ≤ 2·10⁻⁷).
- Mọi con số trong REPORT và REFLECTION được đọc ra từ `results/*.json` và `results/own/*.jsonl` bằng script, không gõ tay.
- Người học chịu trách nhiệm về toàn bộ bài nộp và đã đọc lại để giải thích được khi được hỏi.

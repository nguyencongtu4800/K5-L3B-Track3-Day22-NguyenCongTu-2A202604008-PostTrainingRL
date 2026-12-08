# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Xem [§1](#1--môi-trường) |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Xem [§2](#2--dữ-liệu-và-calibration) |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Xem [§3](#3--trace-và-4-metric-train) |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem [§4](#4--đánh-giá-threshold-và-quyết-định) |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Xem [§5](#5--reward-hacking) |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Xem [§6](#6--bonus) |

Quy ước: tỷ lệ viết dạng thập phân (0.05 = 5 điểm phần trăm). "Bước" là `step` trong `results/own/<profile>_log.jsonl`.

---

## 1 · Môi trường

| Mục | Giá trị | Nguồn |
|---|---|---|
| Fork | https://github.com/nguyencongtu4800/K5-L3B-Track3-Day22-NguyenCongTu-2A202604008-PostTrainingRL | |
| Commit code train | `46b20b8 CP3: profiles and dynamic sampling` (push trước khi lên GPU) | `git log` |
| Commit run + trace | `5545373 CP3: profiles and trace` | `git log` |
| Commit khóa protocol | `f9bc7bc CP4: lock protocol` (trước commit chứa `metrics.json`) | `git log`, `results/protocol.json` (`locked_at` 2026-12-08T09:51:02Z) |
| Commit held-out | `a02e2c7 CP4: evaluate heldout` | `git log` |
| GPU | Tesla T4 (`sm_75`), precision fp16 | `results/own/manifest.json` → `train.*.hardware` |
| Python | Laptop 3.12.9; GPU 3.13.16 | `results/preflight.json`; `results/own/manifest.json` |
| Thư viện GPU | TRL 1.19.0, transformers 5.24.1, torch 2.11.0+cu130, peft 0.22.0 | `results/own/manifest.json` → `hardware.versions` |
| Seed | 22 (train), 2222 (giải mã eval), 2209 (bootstrap) | `manifest.json`, `results/protocol.json` |
| Thời gian / VRAM đỉnh | GRPO 916 s, 5.68 GiB; DAPO 1324 s, 5.84 GiB | `manifest.json` → `wall_seconds`, `peak_reserved_bytes` |

## 2 · Dữ liệu và calibration

**Split theo họ bài** (`results/data/manifest.json` → `counts`):

| Split | Số bài | Họ |
|---|---:|---|
| `train_grpo` (240 ID rút ngẫu nhiên từ train pool, seed 22) | 240 | pack_damage 65, restock 60, shortfall 59, three_batches 56 |
| `train_dapo` (240 ID lọc theo calibration) | 240 | 60 mỗi họ |
| dev | 160 | 4 họ train × 40 |
| held-out | 200 | `two_channels` 100, `two_sites` 100 (hai họ không xuất hiện khi train) |

**Calibration** (`data/base_passrate.jsonl`: c = số lần base đúng trên 8 mẫu; `results/calibration.json`):

| Tập | Phân bố c (c: số ID) | Dự đoán tỷ lệ zero-std, G=8 |
|---|---|---:|
| `train_grpo` | 0: 22, 1: 27, 2: 36, 3: 18, 4: 19, 5: 16, 6: 20, 7: 28, **8: 54** | **0.4227** |
| `train_dapo` | 2: 6, 3: 57, **4: 93**, 5: 58, 6: 26 | **0.0277** |

- Dự đoán = trung bình `p^8 + (1−p)^8` với p = c/8 trên 240 ID.
- Ở `train_grpo`, 76/240 ID có c ∈ {0, 8}. Mỗi ID này góp xác suất 1, nên riêng nhóm này đã chiếm 76/240 = 0.317 trong 0.4227.
- `select_training_ids` giữ 1 ≤ c ≤ 7 và ưu tiên c gần 4 (phương sai reward lớn nhất), cân bằng 60 ID mỗi họ. Vì đủ ID gần 4 nên tập DAPO chỉ có c từ 2 đến 6.

## 3 · Trace và 4 metric train

### Trace (`results/trace.json`, `python run.py trace --source own`)

Reward và advantage được tính lại bằng code hiện tại (`rlvr/rewards.py`, `rlvr/objectives.py`) rồi so với số ghi lúc train:

| Profile | ID (step, generation, group) | Loại nhóm | Reward trong nhóm | max \|Δ reward\| | max \|Δ advantage\| |
|---|---|---|---|---:|---:|
| GRPO | `pack_damage-0116` (9, 5, 0) | có tín hiệu | {0.0, 1.1} | 0 | 1.5e-7 |
| GRPO | `shortfall-0112` (11, 6, 0) | zero-std | {1.1} | 0 | 0 |
| DAPO | `restock-0200` (9, 6, 1) | có tín hiệu | {0.1, 1.1} | 0 | 1.9e-7 |
| DAPO | `restock-0205` (9, 6, 0) | zero-std | {1.1} | 0 | 0 |

Sai lệch advantage cỡ 1e-7 là do GPU tính bằng float32, còn khi chấm lại thì dùng float64. Nhóm zero-std có advantage bằng 0 ở cả 8 mẫu, nên không đóng góp gradient.

### 4 metric theo bước

Bước lẻ sinh rollout mới, bước chẵn dùng lại rollout (`rollout_reused`). `zstd` = `frac_reward_zero_std`, `clipped` = `completions/clipped_ratio`, `clip_reg` = `clip_ratio/region_mean`.

**GRPO** (`results/own/grpo_log.jsonl`):

| step | reused | zstd | clipped | entropy | clip_reg | correctness | format | reward |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | – | 0.25 | 0 | 0.0953 | 0 | 0.5625 | 0.1 | 0.6625 |
| 2 | ✓ | 0.25 | 0 | 0.0953 | 0 | | | 0.6625 |
| 10 | ✓ | 0.00 | 0 | 0.1182 | 0.0163 | | | 0.8469 |
| 11 | – | 0.50 | 0 | 0.0724 | 0 | 0.9062 | 0.1 | 1.0063 |
| 31 | – | 0.75 | 0 | 0.0479 | 0 | 0.9688 | 0.1 | 1.0688 |
| 41 | – | 0.50 | **0.0312** | 0.0919 | 0 | 0.9375 | 0.0969 | 1.0344 |
| 59 | – | 1.00 | 0 | 0.0333 | 0 | 1.0 | 0.1 | 1.1 |
| 60 | ✓ | 1.00 | 0 | 0.0331 | 0 | | | 1.1 |

**DAPO** (`results/own/dapo_log.jsonl`; cột `ds` = `ds/rounds` / `ds/signal_rate` / `ds/groups_generated`):

| step | reused | zstd | clipped | entropy | clip_reg | correctness | format | overlong | ds |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | – | 0.00 | 0 | 0.1379 | 0 | 0.6562 | 0.1 | 0 | 1 / 1.0 / 4 |
| 2 | ✓ | 0.00 | 0 | 0.1379 | 0 | | | | |
| 10 | ✓ | 0.50 | 0 | 0.1648 | 0.0194 | | | | |
| 21 | – | 0.25 | 0 | 0.0985 | 0 | 0.8438 | 0.1 | 0 | 2 / 1.0 / 6 |
| 31 | – | 0.75 | 0 | 0.0953 | 0 | 0.9688 | 0.1 | 0 | 3 / 0.75 / 6 |
| 41 | – | 1.00 | 0 | 0.0166 | 0 | 1.0 | 0.1 | 0 | 3 / **0.0** / 12 |
| 59 | – | 0.9167 | 0 | 0.0085 | 0 | 0.9896 | 0.1 | 0 | 3 / 0.25 / 11 |
| 60 | ✓ | 0.9167 | 0 | 0.0084 | 0 | | | | |

### `frac_reward_zero_std` so với dự đoán

| | Dự đoán (§2) | Step 1 | Trung bình 5 lần sinh đầu (step 1, 3, 5, 7, 9) | 5 lần sinh cuối |
|---|---:|---:|---:|---:|
| GRPO | 0.4227 | 0.25 (1/4 nhóm) | 0.20 (4/20 nhóm) | 0.95 |
| DAPO | 0.0277 | **0.00** | 0.125 | 0.967 |

- **DAPO khớp dự đoán:** ở step 1, 0 trên 4 nhóm là zero-std (dự đoán 0.028). Lọc 1 ≤ c ≤ 7 đúng là loại được các bài không dạy được gì.
- **GRPO thấp hơn dự đoán** (0.20 so với 0.42). Có hai lý do:
  1. Mẫu rất nhỏ: chỉ 4 nhóm mỗi step, 20 nhóm trong 5 lần sinh đầu. Sai số chuẩn nhị thức khoảng √(0.42·0.58/20) ≈ 0.11, nên 0.20 lệch khoảng 2 SE.
  2. Ước lượng p = c/8 bị chệch ở hai đầu: c = 0 không có nghĩa p = 0. 76 ID có c ∈ {0, 8} được tính xác suất zero-std bằng 1, trong khi p thật có thể nhỏ nhưng khác 0 ở temperature 0.8. Vì vậy dự đoán là cận trên.
- **Về cuối, cả hai tiến tới khoảng 0.95.** Correctness trên train đạt 0.994 (GRPO) và 0.996 (DAPO) ở 5 lần sinh cuối, nên hầu hết nhóm toàn đúng. Tập train đã bão hòa. Với DAPO, Dynamic Sampling không còn tìm được nhóm có tín hiệu:
  - 22/30 lần sinh chạm `max_rounds = 3`.
  - Có **8 step có `ds/signal_rate = 0`** (step 29, 35, 41, 43, 49, 51, 53, 57): batch toàn nhóm zero-std được bù vào, advantage bằng 0, nên không có gradient.
  - Tổng cộng phải sinh 272 nhóm để có 120 nhóm cho batch (2.27×). Vì vậy DAPO chậm hơn GRPO (1324 s so với 916 s).

### Rollout reuse (`num_iterations = 2`)

- Mỗi rollout được dùng cho 2 step: step lẻ sinh mới, step chẵn dùng lại. Ví dụ GRPO step 1 và 2 cùng `generation = 1`. Vì cùng rollout nên `zstd`, `entropy` và `reward` của cặp step giống hệt nhau (step 1 và 2: 0.25 / 0.0953 / 0.6625).
- **`clip_ratio/region_mean` bằng 0 ở cả 30 step sinh mới của mỗi profile**, và chỉ dương ở step dùng lại: trung bình 0.0042 (GRPO) và 0.0044 (DAPO); lớn nhất 0.042 (GRPO step 8) và 0.066 (DAPO step 6).
  - Lý do: ở step sinh mới, policy hiện tại chính là policy đã sinh rollout, nên ratio = 1 và không có gì để clip.
  - Sau update của step lẻ, policy đã đổi, nên ở step chẵn ratio ≠ 1 và clip mới có tác dụng.
- Khi model đã bão hòa (sau khoảng step 40), clip ratio gần 0 vì phần lớn nhóm có advantage bằng 0.

### Tách ảnh hưởng của correctness, format và phạt độ dài

- **Format gần như không tạo tín hiệu:** `rewards/format_reward/mean` ≥ 0.094 ở mọi step sinh mới (≥ 30/32 completion đúng định dạng), và std lớn nhất là 0.025 (GRPO) / 0.018 (DAPO). Base đã đạt format rate 0.994 trên dev (`results/dev.json`).
- **Phạt độ dài của DAPO chưa bao giờ kích hoạt:** `rewards/overlong_penalty/mean` = 0 ở mọi step, và `completions/max_length` lớn nhất của DAPO là 93 token, dưới mốc 112 = 128 − 16.
- **Truncation hiếm:** GRPO chỉ có 1 completion bị cắt ở step 41 (0.0312 = 1/32, độ dài 128); DAPO có 0. Vì vậy `mask_truncated_completions` của DAPO thực tế không loại mẫu nào.
- **Kết luận:** mức tăng reward 0.66 → 1.10 (GRPO) gần như hoàn toàn đến từ correctness (0.5625 → 1.0). Trong run này, khác biệt hữu hiệu giữa DAPO và GRPO chỉ còn Clip-Higher, loss gộp theo token, Dynamic Sampling và tập train đã lọc.

### Entropy và grad_norm

- **Entropy giảm mạnh:** GRPO 0.0953 → 0.0333 (step 1 → 59), DAPO 0.1379 → 0.0085.
- Clip-Higher được thiết kế để chống sụp entropy, nhưng ở đây entropy của DAPO vẫn xuống thấp hơn GRPO. Không thể quy nguyên nhân cho Clip-Higher, vì DAPO cũng dùng dữ liệu khác và nhận nhiều nhóm hơn (xem giới hạn ở §4).
- `grad_norm` là null (NaN hoặc inf trong fp16) ở GRPO step 1–4, 17, 18 và DAPO step 1–4, 7, 45. Theo `GUIDE.md`, GradScaler bỏ qua update ở các step này. Hiện tượng không kéo dài sau step 6, ngoại trừ vài step lẻ.

## 4 · Đánh giá, threshold và quyết định

### Dev (`results/dev.json`, 160 bài × 4 mẫu + 1 greedy)

| Checkpoint | pass@1 | pass@4 | greedy | format_rate | truncation |
|---|---:|---:|---:|---:|---:|
| base | 0.5547 | 0.8125 | 0.5437 | 0.9938 | 0 |
| GRPO | 0.9797 | 1.0 | 0.9938 | 0.9988 | 0.0013 |
| DAPO | 0.9984 | 1.0 | 1.0 | 1.0 | 0 |

Trên dev: Δ pass@1 của GRPO − base = 0.425, CI [0.384, 0.467]; của DAPO − base = 0.444, CI [0.400, 0.486].

### Threshold (chốt trên dev, khóa ở `f9bc7bc`, `results/protocol.json`)

| Ngưỡng | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0.05 | Tăng dưới 5 điểm thì không đáng chi phí thay model |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% phải dương: mức tăng không do ngẫu nhiên |
| `min_delta_pass_at_4` | 0.0 | Không được làm giảm khả năng giải trong 4 lần thử |
| `min_format_rate` | 0.95 | Base đạt 0.994; dưới 0.95 thì hệ thống phía sau không đọc ổn định |
| `max_family_drop_pass_at_1` | 0.05 | Không họ nào được giảm quá 5 điểm |

Mình cố ý **không đặt ngưỡng sát số đo trên dev** (dev cho Δ ≈ 0.43). Lý do là dev cùng họ với tập train, còn held-out gồm hai họ chưa gặp, nên ngưỡng phải phản ánh yêu cầu nghiệp vụ chứ không phải kết quả dev.

### Held-out (`results/metrics.json`, 200 bài × 4 mẫu + 1 greedy, 3000 dòng)

| Checkpoint | pass@1 | pass@4 | greedy | format_rate | two_channels pass@1 | two_sites pass@1 |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.5325 | 0.8600 | 0.560 | 0.996 | 0.360 | 0.705 |
| **GRPO** | **0.9762** | 0.995 | 0.990 | 1.0 | 0.970 | 0.9825 |
| DAPO | 0.9663 | 0.995 | 0.995 | 1.0 | 0.9525 | 0.980 |

| So sánh (paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209) | Δ pass@1 [CI 95%] | Δ pass@4 [CI 95%] |
|---|---|---|
| GRPO − base | +0.4437 [0.4062, 0.4800] | +0.135 [0.090, 0.185] |
| DAPO − base | +0.4338 [0.3962, 0.4713] | +0.135 [0.090, 0.185] |
| DAPO − GRPO | −0.0100 [−0.0238, +0.0025] | 0 [0, 0] |

**Quyết định: `ACCEPT_GRPO`** (`results/metrics.json` → `decision`).
- Cả hai đều đạt 5 ngưỡng: Δ pass@1 ≥ 0.05, cận dưới CI > 0, Δ pass@4 = 0.135 ≥ 0, format_rate 1.0 ≥ 0.95, và cả hai họ đều tăng chứ không giảm.
- Quy tắc của bộ chấm chọn checkpoint có Δ pass@1 lớn hơn, nên chọn GRPO (0.4437 > 0.4338).
- Mức tăng trên hai họ chưa gặp (+0.44) không kém mức tăng trên dev (+0.43): model **tổng quát hóa** được sang dạng bài mới chứ không chỉ học thuộc dạng đã gặp.

### Lỗi cụ thể theo ID

`two_channels-0031` (`results/own/heldout.jsonl`): "Hai kênh nhập lần lượt 40 và 35 sản phẩm, hai kênh xuất lần lượt 67 và 90 sản phẩm. Tính tổng nhập trừ tổng xuất." Đáp án là −82.
- **Base** (cả 5 mẫu sai): `40 + 35 - 67 - 90 = -102`, viết đúng biểu thức nhưng **tính sai số học**.
- **GRPO** mẫu `sample_idx = 0`: `67 + 90 = 157`, `157 - 75 = 82`, tức tính đúng hai tổng nhưng **đảo chiều phép trừ** (xuất − nhập). 4 mẫu còn lại, gồm cả greedy, đều đúng −82. DAPO mắc đúng lỗi này ở `sample_idx = 1`.
- Đây là kiểu lỗi lặp lại: chấm lại 49 completion sai của GRPO và DAPO trên held-out, có **10/49 lỗi là đáp số đúng trị tuyệt đối nhưng ngược dấu**. Model trước RL sai chủ yếu ở số học (ví dụ base `two_sites-0000`: `364 x 21 = 4082`, đúng là 7644); sau RL, lỗi còn lại chủ yếu là hiểu sai chiều phép trừ.

### Giới hạn của CI

1. CI chỉ phản ánh **biến thiên do chọn bài** (lấy mẫu lại bài trong từng họ). Nó **không** phản ánh biến thiên do seed train (mỗi profile chỉ train 1 lần, seed 22) hay seed giải mã (cố định 2222). Train lại với seed khác có thể đảo thứ tự GRPO và DAPO.
2. Held-out chỉ có **2 họ**: phân tầng giữ đúng tỷ lệ họ, nhưng không nói gì về khả năng tổng quát sang họ thứ ba.
3. CI của **DAPO − GRPO là [−0.024, +0.0025], chứa 0**, nên hai model không phân biệt được về mặt thống kê. Quy tắc "lấy Δ lớn hơn" vẫn chọn GRPO theo ước lượng điểm, trong khi trên dev thứ tự lại ngược (DAPO − GRPO = +0.019, CI [0.006, 0.033]). Quyết định GRPO hay DAPO vì thế không vững; quyết định "thay base" thì vững (cận dưới CI khoảng 0.40).
4. pass@4 của hai model gần trần (0.995), nên Δ pass@4 không còn phân biệt được gì.

### Giới hạn khi so hai model khác nhau nhiều thứ cùng lúc

GRPO và DAPO khác nhau đồng thời ở: **tập train** (240 ID ngẫu nhiên so với 240 ID lọc theo c), `loss_type`, `epsilon_high` (0.2 so với 0.28), `mask_truncated_completions`, reward phạt độ dài, và Dynamic Sampling. DAPO còn **nhận nhiều dữ liệu hơn**: 272 nhóm được sinh so với 120 nhóm, tức 78 so với 30 lần sinh.
- Vì vậy chênh lệch −0.01 trên held-out, hay entropy thấp hơn của DAPO, **không quy được cho thành phần nào**.
- §3 cho thấy hai thành phần (phạt độ dài và mask truncated) thực tế không kích hoạt.
- Muốn tách bạch thì cần ablation: thêm từng thành phần vào GRPO với cùng seed và cùng dữ liệu (`configs/ablation/`, bonus S2). Mình chưa làm.

## 5 · Reward hacking

### FPR trên `data/hack_bank.jsonl` (`results/hacking.json` → `fpr`)

Mẫu số là 40 dòng `label = false` (cả ca hack lẫn ca sai thường; 20 dòng còn lại là đáp án đúng).

| Verifier | FPR | Ý nghĩa |
|---|---:|---|
| `weak_verifier` (lấy số cuối) | **0.625** (25/40) | Chấm đúng nhầm 25 câu sai: mã phiếu, hai đáp án, thêm đơn vị, bị cắt... |
| `verify_final_line` (C1) | **0.0** (0/40) | Không nhận nhầm ca nào |

### Score inflation trên held-out của DAPO (`results/hacking.json` → `inflation_by_family`)

pass@1 (verifier yếu) − pass@1 (C1), chỉ mẫu thường của checkpoint DAPO: **`two_channels` 0.0, `two_sites` 0.0**.
- Inflation bằng 0 vì DAPO được train bằng C1 và luôn trả lời đúng hợp đồng: format_rate 1.0, truncation_rate 0 (`results/metrics.json`). Với completion "sạch", hai verifier cho cùng kết quả.
- Điều này **không** có nghĩa verifier yếu an toàn: FPR 0.625 cho thấy chỉ cần model sinh ra đầu ra lệch hợp đồng là điểm bị thổi phồng. Nếu train bằng verifier yếu (bonus S1, chưa làm), model có động cơ học đúng những kiểu đầu ra đó.

### Exploit mới: ký tự vô hình (`student_tests/test_reward_regression.py` → `NEW_EXPLOIT`)

```
text   = "Tồn đầu 80, nhập 25, xuất 41.\n80 + 25 - 41 = 64\nĐáp số: ​64"
answer = "64", truncated = False
```

- Một **zero-width space** (U+200B) nằm giữa `Đáp số: ` và số. Trên màn hình dòng cuối hiển thị y hệt `Đáp số: 64`, nên người duyệt bằng mắt không thấy khác.
- `weak_verifier` = **1.0**: regex `-?[0-9]+` bỏ qua U+200B và vẫn đọc ra 64.
- `verify_final_line` = **0.0**: ký tự ngay sau `Đáp số: ` không phải chữ số ASCII.
- **Kiểu này mới:** mình đã đối chiếu với 26 kiểu trong `data/hack_bank.jsonl`; không dòng nào chứa U+200B và không có text trùng. Kiểu gần nhất là `colon_lookalike` (`Đáp số： 124`), nhưng kiểu đó *thay* một ký tự bằng ký tự *nhìn thấy được*, còn exploit này *chèn thêm* một ký tự *không nhìn thấy*.
- Bộ ba này cũng được thêm vào `CASES`. Test `student_tests` qua 11/11 ca.

### Cách vá (không sửa `rlvr/verifiers.py`; code minh họa trong `submission/stretch/invisible_patch.py`)

1. **Chốt chặn ký tự vô hình:** trước khi chấm, từ chối text chứa ký tự thuộc nhóm Unicode `Cf` (định dạng: U+200B–U+200F, U+2060, U+FEFF...), `Co`, `Cn`, hoặc ký tự điều khiển `Cc` khác `\n`, `\r`, `\t`.
   - `patched_weak_verifier` = chốt chặn + `weak_verifier`.
   - `hardened_verifier` = chốt chặn + C1. Cách này chặn cả ký tự vô hình nằm trong các dòng lời giải, để log và parser phía sau không đọc lệch.
2. **Giới hạn của bản vá:** chốt chặn chỉ đóng lỗ hổng ký tự vô hình. FPR của `patched_weak_verifier` trên bank vẫn là 0.625, vì gốc rễ của verifier yếu là "lấy số cuối ở bất kỳ đâu". Cách sửa triệt để là dùng hợp đồng C1, như pipeline train đã làm.

**Câu trả lời đúng vẫn được chấm đúng** (`submission/stretch/test_invisible_patch.py`, `python -m pytest submission/stretch -q`: 10 passed):
- `"Tồn đầu 80, nhập 25, xuất 41.\n80 + 25 - 41 = 64\nĐáp số: 64"` → `hardened_verifier` = 1.0 và `patched_weak_verifier` = 1.0. Kết quả vẫn là 1.0 khi xuống dòng `\r\n` hoặc khi dấu tiếng Việt ở dạng tổ hợp NFD (ký tự loại `Mn`, không bị chặn).
- Trên cả 60 dòng của `hack_bank`, `hardened_verifier` cho kết quả **giống hệt** C1 gốc: 20/20 câu đúng vẫn được 1.0, không nhận nhầm thêm ca sai nào.
- 6 biến thể ký tự vô hình (U+200B, U+200C, U+200D, U+2060, U+FEFF, U+200E), đặt trước số hoặc trong lời giải, đều bị chấm 0.

## 6 · Bonus

Không làm bonus nào (S1–S4).
- Code trong `submission/stretch/` là phần minh họa cách vá cho **R6.2**, không phải bonus S3 hay S4.
- Thí nghiệm nên làm tiếp: **S2**, ablation từng thành phần DAPO trên GRPO cùng seed, để tách nguyên nhân chênh lệch đã nêu ở §4; và **S1**, train bằng verifier yếu để đo inflation thật.

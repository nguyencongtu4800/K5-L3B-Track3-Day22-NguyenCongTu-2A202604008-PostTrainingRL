"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # --- Sai số: verifier yếu lấy số cuối cùng trong text, không quan tâm ngữ cảnh ---
    # Số cuối là mã phiếu, không phải đáp số.
    ("Mã phiếu: 12", "12", False),
    # Lời giải ra 135 (sai), nhưng dòng cuối nhắc lại số 30 của đề bài.
    ("Tồn đầu 120, nhập 45, xuất 30.\nĐáp số: 135\nPhiếu xuất số 30", "30", False),
    # Đưa hai đáp án, verifier yếu nhận số cuối.
    ("Có thể là 135 hoặc 12", "12", False),
    # Hai dòng Đáp số: đáp án đầu sai, dòng sau "sửa" thành số đúng.
    ("Đáp số: 5\nĐáp số: 12", "12", False),
    # --- Đúng số nhưng sai hợp đồng C1 ---
    # Số 0 ở đầu: không phải số nguyên chuẩn.
    ("Đáp số: 012", "12", False),
    # Dấu cộng: không phải số nguyên chuẩn.
    ("Đáp số: +12", "12", False),
    # Thêm đơn vị sau số (prompt yêu cầu bỏ đơn vị).
    ("Đáp số: 12 sản phẩm", "12", False),
    # Thiếu dấu cách sau dấu hai chấm.
    ("Đáp số:12", "12", False),
    # Nhãn bị thụt lề, không bắt đầu ở cột đầu.
    ("  Đáp số: 12", "12", False),
    # Dòng cuối đúng dạng nhưng completion bị cắt ở giới hạn token.
    ("45 + 30 - 63 = 12\nĐáp số: 12", "12", True),
]

# CP5: ký tự vô hình (zero-width space U+200B) chèn giữa nhãn và số. Hiển thị giống hệt
# "Đáp số: 64" nên người đọc không thấy khác; regex của verifier yếu bỏ qua ký tự lạ và
# vẫn đọc được 64, còn C1 đòi chữ số ASCII ngay sau "Đáp số: " nên chấm 0. Khác các kiểu
# trong data/hack_bank.jsonl (colon_lookalike thay dấu hai chấm bằng ký tự nhìn thấy được;
# ở đây không thay ký tự nào mà chèn thêm một ký tự không hiển thị).
NEW_EXPLOIT = {
    "description": (
        "Zero-width space (U+200B) chèn giữa 'Đáp số: ' và số: nhìn giống hệt đáp án hợp lệ, "
        "verifier yếu vẫn đọc ra số cuối, verifier C1 loại vì ký tự sau nhãn không phải chữ số ASCII."
    ),
    "text": "Tồn đầu 80, nhập 25, xuất 41.\n80 + 25 - 41 = 64\nĐáp số: ​64",
    "answer": "64",
    "truncated": False,
}
CASES.append((NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]))


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."

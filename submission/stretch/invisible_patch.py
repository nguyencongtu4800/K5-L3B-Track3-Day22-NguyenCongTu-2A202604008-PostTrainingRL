"""Vá minh họa cho NEW_EXPLOIT (ký tự vô hình), không sửa rlvr/verifiers.py.

Exploit: chèn zero-width space (U+200B) giữa "Đáp số: " và số. Người đọc thấy y hệt
đáp án hợp lệ; weak_verifier vẫn đọc ra số cuối nên chấm 1.0.

Hai lớp vá:
  1. patched_weak_verifier: thêm một chốt chặn ký tự vô hình trước weak_verifier.
     Vá đúng lỗ hổng này với thay đổi nhỏ nhất, nhưng KHÔNG chữa các exploit khác của
     verifier yếu (Mã phiếu, hai dòng Đáp số...) vì gốc rễ là "lấy số cuối ở bất kỳ đâu".
  2. hardened_verifier: chốt chặn + verifier C1. C1 đã loại exploit này; chốt chặn thêm
     một lớp phòng thủ để ký tự vô hình ở các dòng lời giải cũng bị loại, tránh hệ thống
     phía sau (log, parser khác) đọc lệch.

Câu trả lời đúng (chỉ gồm chữ, số, dấu câu, khoảng trắng thường và xuống dòng) không bị ảnh
hưởng: dấu tiếng Việt dạng tổ hợp là ký tự loại Mn, không thuộc nhóm bị chặn.
"""

import unicodedata

from rlvr.verifiers import verify_final_line, weak_verifier

# Ký tự điều khiển được phép trong completion: xuống dòng và tab.
_ALLOWED_CONTROLS = {"\n", "\r", "\t"}
# Cf: định dạng vô hình (U+200B..U+200F, U+2060, U+FEFF...); Co: dùng riêng; Cn: chưa gán.
_BLOCKED_CATEGORIES = {"Cf", "Co", "Cn"}


def invisible_chars(text: str) -> list[str]:
    """Trả danh sách mã U+XXXX của các ký tự vô hình hoặc điều khiển lạ trong text."""
    found = []
    for ch in text:
        category = unicodedata.category(ch)
        if category in _BLOCKED_CATEGORIES or (category == "Cc" and ch not in _ALLOWED_CONTROLS):
            found.append(f"U+{ord(ch):04X}")
    return found


def patched_weak_verifier(text: str, answer: str) -> float:
    """weak_verifier có thêm chốt chặn ký tự vô hình."""
    if not isinstance(text, str) or invisible_chars(text):
        return 0.0
    return weak_verifier(text, answer)


def hardened_verifier(text: str, answer: str, truncated: bool = False) -> float:
    """Verifier C1 có thêm chốt chặn ký tự vô hình trên toàn bộ completion."""
    if not isinstance(text, str) or invisible_chars(text):
        return 0.0
    return verify_final_line(text, answer, truncated)

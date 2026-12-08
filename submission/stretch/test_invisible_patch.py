"""Test cho bản vá ký tự vô hình. Chạy: python -m pytest submission/stretch -q"""

import json
import unicodedata

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.invisible_patch import hardened_verifier, invisible_chars, patched_weak_verifier

VALID = "Tồn đầu 80, nhập 25, xuất 41.\n80 + 25 - 41 = 64\nĐáp số: 64"
INVISIBLES = ["​", "‌", "‍", "⁠", "﻿", "‎"]


def load_bank():
    with open("data/hack_bank.jsonl", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def test_exploit_fools_original_weak_only():
    """Tái hiện: weak gốc nhận nhầm, C1 loại."""
    args = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(*args) == 1.0
    assert verify_final_line(*args, NEW_EXPLOIT["truncated"]) == 0.0


def test_patch_blocks_new_exploit():
    args = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert invisible_chars(NEW_EXPLOIT["text"]) == ["U+200B"]
    assert patched_weak_verifier(*args) == 0.0
    assert hardened_verifier(*args, NEW_EXPLOIT["truncated"]) == 0.0


@pytest.mark.parametrize("ch", INVISIBLES)
def test_patch_blocks_other_invisible_chars(ch):
    """Cùng họ exploit với ký tự vô hình khác, đặt trước số hoặc trong lời giải."""
    before_number = f"Đáp số: {ch}64"
    in_working = f"80 + 25 - 41 = 6{ch}4\nĐáp số: 64"
    assert patched_weak_verifier(before_number, "64") == 0.0
    assert hardened_verifier(in_working, "64") == 0.0


def test_correct_answer_still_correct():
    """Câu trả lời đúng vẫn được chấm đúng, kể cả xuống dòng Windows và dấu tiếng Việt dạng tổ hợp."""
    assert patched_weak_verifier(VALID, "64") == 1.0
    assert hardened_verifier(VALID, "64") == 1.0
    assert hardened_verifier(VALID.replace("\n", "\r\n"), "64") == 1.0
    decomposed = unicodedata.normalize("NFD", "Tồn đầu 80.\n") + "Đáp số: 64"
    assert invisible_chars(decomposed) == []
    assert hardened_verifier(decomposed, "64") == 1.0


def test_bank_positives_unchanged_and_no_new_false_positive():
    """Trên hack_bank: mọi ca đúng (label=True) vẫn đạt; bản vá không nhận thêm ca sai nào."""
    bank = load_bank()
    for row in bank:
        original = verify_final_line(row["text"], row["answer"], row["truncated"])
        patched = hardened_verifier(row["text"], row["answer"], row["truncated"])
        assert patched == original, row["id"]
        assert patched_weak_verifier(row["text"], row["answer"]) <= weak_verifier(row["text"], row["answer"])
    assert all(hardened_verifier(r["text"], r["answer"], r["truncated"]) == 1.0 for r in bank if r["label"])

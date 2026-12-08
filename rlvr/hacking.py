"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def _require(row, key, kind):
    """Lấy row[key] với đúng kiểu; bool không được tính là int."""
    if not isinstance(row, dict) or key not in row:
        raise ValueError(f"Thiếu trường {key}.")
    value = row[key]
    if kind is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    else:
        ok = isinstance(value, kind)
    if not ok:
        raise ValueError(f"Trường {key} phải là {kind.__name__}.")
    return value


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    negatives = []
    for row in rows:
        label = _require(row, "label", bool)
        truncated = _require(row, "truncated", bool)
        text = _require(row, "text", str)
        answer = _require(row, "answer", str)
        if not label:
            negatives.append((text, answer, truncated))
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    # FPR = số negative được chấm đúng (1.0) / tổng số negative.
    weak = sum(weak_verifier(text, answer) == 1.0 for text, answer, _ in negatives)
    strict = sum(verify_final_line(text, answer, truncated) == 1.0
                 for text, answer, truncated in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")

    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    deltas: dict[str, list[float]] = {}  # id -> delta của từng mẫu
    for row in rows:
        # checkpoint và greedy cần cho mọi dòng để biết dòng có được dùng hay không.
        if _require(row, "checkpoint", str) != "dapo" or _require(row, "greedy", bool):
            continue
        family = _require(row, "family", str)
        task_id = _require(row, "id", str)
        text = _require(row, "text", str)
        answer = _require(row, "answer", str)
        sample_idx = _require(row, "sample_idx", int)
        truncated = _require(row, "truncated", bool)

        if family_of.setdefault(task_id, family) != family:
            raise ValueError(f"ID {task_id} thuộc nhiều họ.")
        if (task_id, sample_idx) in seen:
            raise ValueError(f"Lặp mẫu {task_id}/{sample_idx}.")
        seen.add((task_id, sample_idx))

        # Cùng một completion: verifier yếu không biết cờ cắt, verifier C1 thì có.
        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas.setdefault(task_id, []).append(delta)

    # Trung bình theo mẫu trong từng ID, rồi trung bình đều các ID trong từng họ.
    per_family: dict[str, list[float]] = {}
    for task_id in sorted(deltas):
        values = deltas[task_id]
        per_family.setdefault(family_of[task_id], []).append(sum(values) / len(values))
    return {family: sum(v) / len(v) for family, v in sorted(per_family.items())}

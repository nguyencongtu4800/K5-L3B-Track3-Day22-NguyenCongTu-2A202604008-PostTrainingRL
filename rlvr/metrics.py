"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0  # không thể rút k mẫu mà toàn sai
    # P(k mẫu rút không hoàn lại đều sai) = C(n-c, k) / C(n, k)
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _nearest_rank_index(numerator: int, iters: int) -> int:
    """Chỉ số zero-based ceil(p * iters) - 1 với p = numerator / 1000, tính bằng số nguyên.

    Tránh sai số dấu phẩy động: 0.975 * iters có thể ra 1950.0000000000002 và làm lệch ceil.
    """
    return max(0, -(-numerator * iters // 1000) - 1)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID và ít nhất một ID.")
    if not all(_nonempty_str(i) for i in ids):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_number(a[i]) and _is_number(b[i]) for i in ids):
        raise ValueError("a và b chỉ chứa số hữu hạn.")
    if not all(_nonempty_str(families[i]) for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    # Ghép cặp: cùng một ID cho a và b. Sắp họ rồi ID để kết quả không phụ thuộc thứ tự dict.
    strata: dict[str, list[float]] = {}
    for task_id in sorted(ids):
        strata.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    ordered = [strata[family] for family in sorted(strata)]
    total = sum(len(deltas) for deltas in ordered)

    point = sum(d for deltas in ordered for d in deltas) / total

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for deltas in ordered:  # lấy mẫu lại có hoàn lại TRONG từng họ (phân tầng)
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        means.append(acc / total)
    means.sort()
    lo = means[_nearest_rank_index(25, iters)]
    hi = means[_nearest_rank_index(975, iters)]
    return point, lo, hi


_ROW_STR = ("checkpoint", "family", "id")
_ROW_BOOL = ("greedy", "formatted", "truncated")


def _validate_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in _ROW_STR:
        if not _nonempty_str(row.get(key)):
            raise ValueError(f"{key} phải là str khác rỗng.")
    for key in _ROW_BOOL:
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{key} phải là bool.")
    if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
        raise ValueError("sample_idx phải là int không âm.")
    if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1.")
    if not _is_int(row.get("length")) or row["length"] < 0:
        raise ValueError("length phải là int không âm.")


def _block(rows: list[dict], k_list) -> dict:
    """Các chỉ số của một tập dòng (một checkpoint, hoặc một họ trong checkpoint)."""
    by_id: dict[str, list[dict]] = {}
    for row in rows:
        if not row["greedy"]:
            by_id.setdefault(row["id"], []).append(row)
    out = {}
    for k in k_list:
        out[f"pass_at_{k}"] = _mean(
            pass_at_k(len(samples), sum(r["correct"] for r in samples), k)
            for _, samples in sorted(by_id.items())
        )
    out["greedy_accuracy"] = _mean(float(r["correct"]) for r in rows if r["greedy"])
    out["format_rate"] = _mean(float(r["formatted"]) for r in rows)
    out["truncation_rate"] = _mean(float(r["truncated"]) for r in rows)
    out["mean_length"] = _mean(float(r["length"]) for r in rows)
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if isinstance(k_list, (str, bytes)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list phải là dãy int dương.")
    k_list = tuple(k_list)
    if not all(_is_int(k) and k > 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải là dãy int dương không trùng.")

    # Kiểm schema và ràng buộc theo cặp (checkpoint, id).
    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        _validate_row(row)
        pair = pairs.setdefault((row["checkpoint"], row["id"]),
                                {"family": row["family"], "idx": set(), "sampled": 0, "greedy": 0})
        if pair["family"] != row["family"]:
            raise ValueError(f"ID {row['id']} thuộc nhiều họ.")
        if row["sample_idx"] in pair["idx"]:
            raise ValueError(f"Trùng sample_idx trong cặp {row['checkpoint']}/{row['id']}.")
        pair["idx"].add(row["sample_idx"])
        pair["greedy" if row["greedy"] else "sampled"] += 1
    for (checkpoint, task_id), pair in pairs.items():
        if pair["sampled"] < 1 or pair["greedy"] != 1:
            raise ValueError(f"{checkpoint}/{task_id} cần ít nhất một mẫu thường và đúng một greedy.")
        if any(k > pair["sampled"] for k in k_list):
            raise ValueError(f"k vượt số mẫu thường của {checkpoint}/{task_id}.")
    if not rows:
        return {}

    by_checkpoint: dict[str, list[dict]] = {}
    for row in rows:
        by_checkpoint.setdefault(row["checkpoint"], []).append(row)

    result = {}
    for checkpoint in sorted(by_checkpoint):
        ck_rows = by_checkpoint[checkpoint]
        summary = _block(ck_rows, k_list)
        families: dict[str, list[dict]] = {}
        for row in ck_rows:
            families.setdefault(row["family"], []).append(row)
        summary["by_family"] = {family: _block(families[family], k_list) for family in sorted(families)}
        result[checkpoint] = summary
    return result

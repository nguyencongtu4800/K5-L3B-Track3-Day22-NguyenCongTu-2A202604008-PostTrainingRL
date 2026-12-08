"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

from rlvr.prompting import prompt_hash

_DIGITS = "0123456789"
_SPACES = " \t\n\r\f\v"
_SPLITS = ("train_pool", "dev", "heldout")


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------

def _tokenize(expr: str) -> list[tuple[str, int]]:
    """Tách expr thành token (chuỗi, vị trí bắt đầu), bỏ khoảng trắng.

    Token là một literal gồm chữ số ASCII ('12') hoặc một ký tự trong '+-*()'.
    Ghi vị trí để kiểm tra dấu âm một ngôi có đứng liền trước literal hay không.
    """
    tokens: list[tuple[str, int]] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in _SPACES:
            i += 1
        elif ch in _DIGITS:  # chỉ chữ số ASCII, không dùng str.isdigit (nhận cả '٣')
            j = i
            while j < n and expr[j] in _DIGITS:
                j += 1
            tokens.append((expr[i:j], i))
            i = j
        elif ch in "+-*()":
            tokens.append((ch, i))
            i += 1
        else:
            raise ValueError(f"Ký tự ngoài miền: {ch!r}")
    return tokens


class _Parser:
    """Recursive descent theo văn phạm:

        expr   := term   (('+' | '-') term)*      # kết hợp trái, ưu tiên thấp
        term   := factor ('*' factor)*            # ưu tiên cao hơn
        factor := '(' expr ')' | ['-'] NUMBER     # dấu âm phải liền trước literal

    Cây trả về: int cho lá, (op, trái, phải) cho nút nhị phân.
    """

    def __init__(self, expr: str):
        self.tokens = _tokenize(expr)
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos][0] if self.pos < len(self.tokens) else None

    def take(self) -> tuple[str, int]:
        if self.pos >= len(self.tokens):
            raise ValueError("Biểu thức kết thúc sớm.")
        self.pos += 1
        return self.tokens[self.pos - 1]

    def parse(self):
        if not self.tokens:
            raise ValueError("Biểu thức rỗng.")
        node = self.expr()
        if self.peek() is not None:
            raise ValueError(f"Thừa token: {self.peek()!r}")
        return node

    def expr(self):
        node = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()[0]
            node = (op, node, self.term())
        return node

    def term(self):
        node = self.factor()
        while self.peek() == "*":
            self.take()
            node = ("*", node, self.factor())
        return node

    def factor(self):
        tok, at = self.take()
        if tok[0] in _DIGITS:
            return int(tok)
        if tok == "(":
            node = self.expr()
            if self.take()[0] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc.")
            return node
        if tok == "-":
            num, num_at = self.take()
            if num[0] not in _DIGITS or num_at != at + 1:
                raise ValueError("Dấu âm một ngôi chỉ được đứng liền trước số nguyên.")
            return -int(num)
        raise ValueError(f"Token không mong đợi: {tok!r}")


def _canonical(node) -> str:
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    a, b = _canonical(left), _canonical(right)
    if op in "+*" and b < a:
        a, b = b, a
    return f"({a}{op}{b})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical(_Parser(expr).parse())


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _validate_task_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("id", "family"):
        if not _nonempty_str(row.get(key)):
            raise ValueError(f"Trường {key} phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError("Trường expr phải là str.")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
        raise ValueError("Trường prompt phải là danh sách message (dict).")
    if row.get("split") not in _SPLITS:
        raise ValueError(f"split sai: {row.get('split')!r}")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if isinstance(heldout_families, str) or not all(_nonempty_str(f) for f in heldout_families):
        raise ValueError("heldout_families phải là dãy tên họ.")
    heldout = set(heldout_families)

    # 1. Kiểm tra và xác định split đích của từng dòng.
    prepared = []
    for row in rows:
        _validate_task_row(row)
        if row["family"] in heldout:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError(f"Họ {row['family']} không thuộc held-out nhưng split là heldout.")
        fingerprint = expr_fingerprint(row["expr"])  # sai cú pháp -> ValueError
        line = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append((row["id"], _SPLITS[::-1].index(target), line, target, fingerprint, row))

    # 2. Duyệt theo id tăng dần; cùng id: heldout > dev > train_pool, rồi JSON chuẩn.
    prepared.sort(key=lambda item: (item[0], item[1], item[2]))

    # 3. Loại trùng theo id, prompt hash, fingerprint trên mọi split.
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    out: dict[str, list[dict]] = {name: [] for name in _SPLITS}
    for task_id, _, _, target, fingerprint, row in prepared:
        p_hash = prompt_hash(row["prompt"])
        if task_id in seen_ids or p_hash in seen_prompts or fingerprint in seen_prints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_prints.add(fingerprint)
        out[target].append(copy.deepcopy(row))
    return out


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p phải là số thực.")
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải nằm trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if G == 1 or p in (0, 1):
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _passrate_index(passrates) -> dict[str, dict]:
    """Kiểm tra các dòng pass rate và trả dict id -> dòng."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    index: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng pass rate phải là dict.")
        if not _nonempty_str(row.get("id")) or not _nonempty_str(row.get("family")):
            raise ValueError("id và family phải là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c sai ở {row['id']}.")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8 ở {row['id']}.")
        if row["id"] in index:
            raise ValueError(f"ID trùng: {row['id']}")
        index[row["id"]] = row
    return index


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8 (int).")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    index = _passrate_index(passrates)

    eligible = sorted((row for row in index.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    # Round-robin: mỗi họ đã sắp sẵn theo (abs(c-4), id) vì eligible đã sắp.
    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    order = sorted(queues)
    cursor = {family: 0 for family in order}
    picked: list[str] = []
    while len(picked) < n:
        for family in order:
            if cursor[family] < len(queues[family]):
                picked.append(queues[family][cursor[family]])
                cursor[family] += 1
                if len(picked) == n:
                    break
    return picked


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    index = _passrate_index(passrates)
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError("ids phải là list str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids bị lặp.")
    missing = [i for i in ids if i not in index]
    if missing:
        raise ValueError(f"Thiếu pass rate cho ID: {missing[:3]}")
    if not ids:
        return 0.0
    return sum(zero_std_prob(index[i]["c"] / 8, G) for i in ids) / len(ids)

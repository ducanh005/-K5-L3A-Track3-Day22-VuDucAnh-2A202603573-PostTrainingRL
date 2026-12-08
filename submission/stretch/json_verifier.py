"""Bonus S3: Verifier chặt cho đầu ra JSON chứa trường số nguyên `net_quantity`.

Chặn các ca khai thác thường gặp với `json.loads` mặc định:
- Khóa trùng (duplicate keys) ở bất kỳ cấp nào, ví dụ `{"net_quantity": 0, "net_quantity": 12}`.
- Giá trị bool (`true`/`false`), vốn là lớp con của `int` trong Python (`isinstance(True, int)` là True).
- Giá trị float (`12.0`), chuỗi (`"12"`), `NaN`/`Infinity`, hoặc thiếu trường `net_quantity`.
- Completion bị cắt ngang (`truncated=True`).
"""

import json
import re

_CANONICAL_INT_RE = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


def _no_duplicate_keys_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Khóa JSON bị trùng: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> None:
    raise ValueError(f"Hằng số JSON không hợp lệ: {token!r}")


def parse_net_quantity_json(text: str) -> int | None:
    """Đọc đối tượng JSON và trích trường nguyên `net_quantity`, trả None nếu vi phạm hợp đồng."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(
            stripped,
            object_pairs_hook=_no_duplicate_keys_hook,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError):
        return None

    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return None

    value = parsed["net_quantity"]
    # Từ chối bool (bool là subclass của int trong Python), float, str, None...
    if type(value) is not int:
        return None
    return value


def verify_net_quantity_json(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm đầu ra JSON theo trường `net_quantity`, trả 1.0 nếu hợp lệ và đúng đáp án, ngược lại 0.0."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    value = parse_net_quantity_json(text)
    if value is None:
        return 0.0
    try:
        return 1.0 if str(value) == answer else 0.0
    except ValueError:
        return 0.0

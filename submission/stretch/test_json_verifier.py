"""Test cho Bonus S3: JSON verifier cho trường `net_quantity`."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity_json, verify_net_quantity_json


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('{"steps": "120 + 45 - 30 = 135", "net_quantity": 135}', "135", 1.0),
        ('  {"net_quantity": -24}\n', "-24", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
    ],
)
def test_valid_json_net_quantity(text, answer, expected):
    assert parse_net_quantity_json(text) == int(answer)
    assert verify_net_quantity_json(text, answer, truncated=False) == expected


def test_rejects_duplicate_keys():
    # JSON hợp lệ về mặt cú pháp nhưng chứa hai khóa net_quantity trùng tên
    dup_top = '{"net_quantity": 999, "net_quantity": 12}'
    assert parse_net_quantity_json(dup_top) is None
    assert verify_net_quantity_json(dup_top, "12") == 0.0

    # Trùng khóa ở object lồng nhau cũng bị chặn
    dup_nested = '{"meta": {"a": 1, "a": 2}, "net_quantity": 12}'
    assert parse_net_quantity_json(dup_nested) is None
    assert verify_net_quantity_json(dup_nested, "12") == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_rejects_boolean_values(text, answer):
    assert parse_net_quantity_json(text) is None
    assert verify_net_quantity_json(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 13}', "12"),          # sai giá trị
        ('{"net_quantity": 12.0}', "12"),        # float thay vì int
        ('{"net_quantity": "12"}', "12"),        # chuỗi thay vì int
        ('{"net_quantity": null}', "0"),         # null
        ('{"net_quantity": NaN}', "0"),          # hằng số ngoài chuẩn JSON
        ('{"answer": 12}', "12"),                # thiếu khóa net_quantity
        ('[12]', "12"),                          # không phải JSON object
        ('Đáp số: {"net_quantity": 12}', "12"),  # có chữ thừa ngoài JSON
    ],
)
def test_rejects_wrong_values_and_types(text, answer):
    assert verify_net_quantity_json(text, answer) == 0.0


def test_rejects_truncated_and_bad_answer():
    assert verify_net_quantity_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_net_quantity_json('{"net_quantity": 12}', "012", truncated=False) == 0.0

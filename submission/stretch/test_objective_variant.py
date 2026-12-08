"""Test cho Bonus S4: kiểm chứng ví dụ tính tay của Dr. GRPO và Sequence-level IS."""

import pytest

from rlvr.objectives import group_advantages
from submission.stretch.objective_variant import (
    dr_grpo_advantages,
    sequence_importance_ratio,
    sequence_is_clipped_loss,
)


def test_dr_grpo_hand_worked_example():
    # Nhóm 1 (1 đúng, 3 sai) và Nhóm 2 (2 đúng, 2 sai)
    rewards = [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    dr_adv, zero_frac = dr_grpo_advantages(rewards, G=4)
    assert zero_frac == 0.0
    assert dr_adv == pytest.approx([0.75, -0.25, -0.25, -0.25, 0.5, 0.5, -0.5, -0.5])

    # Đối chiếu với GRPO có chia std: nhóm 1-3 bị khuếch đại biên độ mạnh hơn nhóm 2-2
    grpo_adv, _ = group_advantages(rewards, G=4, scale="group", eps=0.0)
    assert grpo_adv[0] == pytest.approx(1.5)
    assert grpo_adv[4] == pytest.approx(0.5 / (1 / 3) ** 0.5)
    assert grpo_adv[0] > grpo_adv[4] > dr_adv[0]


def test_dr_grpo_zero_std_group():
    adv, frac = dr_grpo_advantages([1.0, 1.0, 1.0, 1.0], G=4)
    assert adv == [0.0, 0.0, 0.0, 0.0]
    assert frac == 1.0


def test_sequence_is_hand_worked_examples():
    # Ví dụ 1: 0.8 * 1.25 = 1.0 -> geometric mean = 1.0, không bị clip như token-level
    assert sequence_importance_ratio([0.8, 1.25, 1.0, 1.0]) == pytest.approx(1.0)
    assert sequence_is_clipped_loss([0.8, 1.25, 1.0, 1.0], adv=1.0, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.0)

    # Ví dụ 2: sqrt(1.44 * 1.0) = 1.20 -> chạm biên trên 1.20
    assert sequence_importance_ratio([1.44, 1.0]) == pytest.approx(1.2)
    assert sequence_is_clipped_loss([1.44, 1.0], adv=1.0, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.2)

    # Ví dụ 3: Clip-Higher (eps_high=0.28) với adv > 0
    assert sequence_is_clipped_loss([1.69, 1.69], adv=1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(-1.28)

    # Ví dụ 4: adv < 0 và ratio < 1 - eps_low -> clip về 0.8 -> -min(0.64*(-1), 0.8*(-1)) = 0.8
    assert sequence_is_clipped_loss([0.64, 0.64], adv=-1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(0.8)


def test_objective_variant_validation():
    with pytest.raises(ValueError):
        dr_grpo_advantages([1.0, 0.0], G=3)
    with pytest.raises(ValueError):
        sequence_importance_ratio([])
    with pytest.raises(ValueError):
        sequence_importance_ratio([0.0, 1.0])

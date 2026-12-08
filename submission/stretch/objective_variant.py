"""Bonus S4: Biến thể objective — Dr. GRPO advantage và Sequence-level Importance Sampling (GSPO).

1. Dr. GRPO (Liu et al., 2025): bỏ bước chia cho độ lệch chuẩn của nhóm, chỉ lấy
   A_i = r_i - mean_g. Nhờ đó tránh khuếch đại gradient quá mức ở các câu hỏi rất dễ
   hoặc rất khó (nơi std nhóm nhỏ) so với câu hỏi độ khó trung bình (p = 0.5).

   Ví dụ tính tay với G = 4:
   - Nhóm dễ/khó (1 đúng, 3 sai): rewards = [1, 0, 0, 0] -> mean = 0.25, std_sample = 0.5.
     * GRPO chuẩn: A = [+1.5, -0.5, -0.5, -0.5] (nếu eps = 0), tỷ lệ |A_+| lớn gấp ~1.73x nhóm 2-2.
     * Dr. GRPO:   A = [+0.75, -0.25, -0.25, -0.25].
   - Nhóm cân bằng (2 đúng, 2 sai): rewards = [1, 1, 0, 0] -> mean = 0.5, std_sample = 0.57735.
     * Dr. GRPO:   A = [+0.5, +0.5, -0.5, -0.5].

2. Sequence-level Importance Sampling (GSPO-style): thay vì clip độc lập từng token ratio r_t,
   tính trung bình nhân theo độ dài chuỗi s = (prod_{t=1}^L r_t)^(1/L) = exp((1/L) * sum log r_t),
   rồi clip s vào [1 - eps_low, 1 + eps_high] và tính surrogate loss -min(s * A, clip(s) * A).

   Ví dụ tính tay:
   - token_ratios = [0.8, 1.25, 1.0, 1.0] (4 token), adv = +1.0, eps_low = 0.2, eps_high = 0.2:
     * s = (0.8 * 1.25 * 1.0 * 1.0)^(1/4) = 1.0 -> loss = -1.0.
     * Trong khi token-level clip sẽ kẹp r_2 = 1.25 xuống 1.20.
   - token_ratios = [1.44, 1.0] (2 token), adv = +1.0, eps_low = 0.2, eps_high = 0.2:
     * s = sqrt(1.44) = 1.20 -> vừa chạm biên trên 1.20 -> loss = -1.20.
   - token_ratios = [1.69, 1.69] (2 token), adv = +1.0, eps_low = 0.2, eps_high = 0.28:
     * s = 1.69 > 1.28 -> clip(s) = 1.28 -> loss = -1.28.
"""

import math


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Tính advantage theo Dr. GRPO (chỉ trừ trung bình nhóm, không chia std) và tỷ lệ nhóm zero-std."""
    if not isinstance(rewards, list) or any(not _is_finite_number(r) for r in rewards):
        raise ValueError("rewards phải là list số hữu hạn.")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int dương.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not rewards:
        return ([], 0.0)

    values = [float(r) for r in rewards]
    num_groups = len(values) // G
    zero_std = 0
    advantages: list[float] = []
    for start in range(0, len(values), G):
        group = values[start:start + G]
        mean_g = sum(group) / G
        if G <= 1:
            std_g = 0.0
        else:
            std_g = math.sqrt(sum((x - mean_g) ** 2 for x in group) / (G - 1))
        if std_g <= 1e-8:
            zero_std += 1
        advantages.extend(float(r - mean_g) for r in group)
    return (advantages, float(zero_std / num_groups))


def sequence_importance_ratio(token_ratios: list[float]) -> float:
    """Tính importance ratio mức chuỗi bằng trung bình nhân các token ratio dương."""
    if not isinstance(token_ratios, list) or not token_ratios:
        raise ValueError("token_ratios phải là list khác rỗng.")
    if any(not _is_finite_number(r) or r <= 0.0 for r in token_ratios):
        raise ValueError("Mỗi token ratio phải là số thực dương hữu hạn.")
    mean_log_ratio = sum(math.log(float(r)) for r in token_ratios) / len(token_ratios)
    return float(math.exp(mean_log_ratio))


def sequence_is_clipped_loss(
    token_ratios: list[float],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Tính surrogate loss mức chuỗi (GSPO-style) với Clip đối xứng hoặc Clip-Higher."""
    if not _is_finite_number(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_finite_number(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    upper = float(eps_low) if eps_high is None else float(eps_high)
    if eps_high is not None and (not _is_finite_number(eps_high) or eps_high < 0.0):
        raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")

    seq_ratio = sequence_importance_ratio(token_ratios)
    clipped = min(max(seq_ratio, 1.0 - float(eps_low)), 1.0 + upper)
    a = float(adv)
    return float(-min(seq_ratio * a, clipped * a))

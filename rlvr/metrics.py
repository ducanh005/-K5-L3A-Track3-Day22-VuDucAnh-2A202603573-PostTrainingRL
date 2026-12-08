"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError(f"Miền không hợp lệ: n={n}, c={c}, k={k}.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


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
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b, families phải khác rỗng và có cùng tập ID.")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters phải là int dương.")
    if type(seed) is not int:
        raise ValueError("seed phải là int.")

    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for task_id in a:
        if not _is_nonempty_str(task_id):
            raise ValueError(f"ID không hợp lệ: {task_id!r}")
        if not _is_finite_number(a[task_id]) or not _is_finite_number(b[task_id]):
            raise ValueError(f"Giá trị điểm không hợp lệ tại ID {task_id!r}.")
        family = families[task_id]
        if not _is_nonempty_str(family):
            raise ValueError(f"Tên họ không hợp lệ tại ID {task_id!r}.")
        by_family[family].append((task_id, float(a[task_id]) - float(b[task_id])))

    grouped_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for family in sorted(by_family):
        pairs = sorted(by_family[family], key=lambda item: item[0])
        deltas = [delta for _, delta in pairs]
        grouped_deltas.append(deltas)
        all_deltas.extend(deltas)

    total_n = len(all_deltas)
    point_estimate = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for deltas in grouped_deltas:
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        boot_means.append(acc / total_n)

    boot_means.sort()
    lo_idx = max(0, min(iters - 1, math.ceil(0.025 * iters) - 1))
    hi_idx = max(0, min(iters - 1, math.ceil(0.975 * iters) - 1))
    return (float(point_estimate), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _aggregate_subset(subset_rows: list[dict], k_vals: tuple[int, ...]) -> dict:
    by_id_sampled: dict[str, list[int]] = defaultdict(list)
    greedy_correct: list[int] = []
    total_rows = len(subset_rows)
    formatted_sum = 0
    truncated_sum = 0
    length_sum = 0

    for row in subset_rows:
        if row["greedy"]:
            greedy_correct.append(row["correct"])
        else:
            by_id_sampled[row["id"]].append(row["correct"])
        formatted_sum += int(row["formatted"])
        truncated_sum += int(row["truncated"])
        length_sum += row["length"]

    result: dict[str, float] = {}
    num_ids = len(by_id_sampled)
    for k in k_vals:
        pass_sum = sum(pass_at_k(len(vals), sum(vals), k) for vals in by_id_sampled.values())
        result[f"pass_at_{k}"] = float(pass_sum / num_ids)
    result["greedy_accuracy"] = float(sum(greedy_correct) / len(greedy_correct))
    result["format_rate"] = float(formatted_sum / total_rows)
    result["truncation_rate"] = float(truncated_sum / total_rows)
    result["mean_length"] = float(length_sum / total_rows)
    return result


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
    if isinstance(k_list, (str, bytes)):
        raise ValueError("k_list không được là str hoặc bytes.")
    try:
        k_vals = tuple(k_list)
    except TypeError as error:
        raise ValueError("k_list phải là dãy các int dương.") from error
    if any(type(k) is not int or k < 1 for k in k_vals) or len(set(k_vals)) != len(k_vals):
        raise ValueError("k_list phải chứa các int dương duy nhất.")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    pair_family: dict[tuple[str, str], str] = {}
    pair_indices: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_greedy: dict[tuple[str, str], int] = defaultdict(int)
    pair_sampled: dict[tuple[str, str], int] = defaultdict(int)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if (not _is_nonempty_str(checkpoint) or not _is_nonempty_str(family)
                or not _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm.")

        pair = (checkpoint, task_id)
        if pair in pair_family and pair_family[pair] != family:
            raise ValueError(f"Cặp {pair} thuộc nhiều họ khác nhau.")
        pair_family[pair] = family

        if sample_idx in pair_indices[pair]:
            raise ValueError(f"Trùng sample_idx={sample_idx} cho cặp {pair}.")
        pair_indices[pair].add(sample_idx)

        if greedy:
            pair_greedy[pair] += 1
        else:
            pair_sampled[pair] += 1

        by_ckpt[checkpoint].append(row)

    max_k = max(k_vals) if k_vals else 0
    for pair in pair_family:
        if pair_greedy[pair] != 1:
            raise ValueError(f"Cặp {pair} phải có đúng 1 dòng greedy.")
        if pair_sampled[pair] < 1:
            raise ValueError(f"Cặp {pair} phải có ít nhất 1 mẫu thường.")
        if max_k > pair_sampled[pair]:
            raise ValueError(f"k={max_k} vượt quá số mẫu thường ({pair_sampled[pair]}) của {pair}.")

    summaries: dict[str, dict] = {}
    for checkpoint in sorted(by_ckpt):
        ckpt_rows = by_ckpt[checkpoint]
        stats = _aggregate_subset(ckpt_rows, k_vals)
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for row in ckpt_rows:
            by_fam[row["family"]].append(row)
        stats["by_family"] = {
            fam: _aggregate_subset(by_fam[fam], k_vals)
            for fam in sorted(by_fam)
        }
        summaries[checkpoint] = stats
    return summaries

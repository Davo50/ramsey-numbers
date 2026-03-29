import math
import itertools
import time

import numpy as np
from scipy.optimize import minimize_scalar



# Утилиты: генерация графа и поиск клик / антиклик

def generate_graph(N: int, p: float) -> np.ndarray:
    """
    Случайный граф G(N, p) — верхний треугольник матрицы смежности,
    симметризованный
    """
    upper = np.random.random((N, N)) < p
    adj = np.triu(upper, 1)
    return adj | adj.T


def has_clique(adj: np.ndarray, k: int) -> bool:
    """Проверяет, есть ли в графе клика размера k (перебор подмножеств)"""
    N = len(adj)
    edge_count_needed = k * (k - 1) # сумма adj по паре = k*(k-1) при полном подграфе
    for subset in itertools.combinations(range(N), k):
        sub = adj[np.ix_(subset, subset)]
        if sub.sum() == edge_count_needed:
            return True
    return False


def has_anticlique(adj: np.ndarray, k: int) -> bool:
    """Проверяет, есть ли независимое множество (антиклика) размера k"""
    N = len(adj)
    for subset in itertools.combinations(range(N), k):
        sub = adj[np.ix_(subset, subset)]
        if sub.sum() == 0:
            return True
    return False


def has_clique_or_anticlique(adj: np.ndarray, n: int, m: int) -> bool:
    """True, если в графе есть клика размера n ИЛИ антиклика размера m"""
    return has_clique(adj, n) or has_anticlique(adj, m)


# Задание 1: диагональные числа Рамсея, p = 1/2

def task1(
    n_values: list[int] = (3, 4, 5, 6),
    num_trials: int = 200,
    max_N: int = 60,
    stop_at_one: bool = True,
) -> None:
    """
    Для каждого n ∈ n_values начинаем с N = floor(2^(n/2))
    На каждом N генерируем num_trials случайных графов G(N, 1/2)
    Если хотя бы один граф не имеет клики/антиклики размера n —
    это контрпример: увеличиваем N и идём дальше
    Останавливаемся, когда оценка вероятности = 1 (нет контрпримеров)
    """
    print("=" * 60)
    print("ЗАДАНИЕ 1: Диагональные числа Рамсея  R(n, n)")
    print("Граф: G(N, 1/2),  клика или антиклика размера n")
    print("=" * 60)

    for n in n_values:
        N_start = max(n, int(math.floor(2 ** (n / 2))))
        print(f"\n── n = {n}  (старт с N = {N_start}) ──")
        print(f"{'N':>5}  {'P(есть клика или антиклика)':>30}  {'время, с':>9}")
        print("-" * 50)

        N = N_start
        while N <= max_N:
            t0 = time.time()
            hits = sum(
                has_clique_or_anticlique(generate_graph(N, 0.5), n, n)
                for _ in range(num_trials)
            )
            prob = hits / num_trials
            elapsed = time.time() - t0
            print(f"{N:>5}  {prob:>30.4f}  {elapsed:>9.2f}")

            if stop_at_one and hits == num_trials:
                print(f"  → P ≈ 1.0 при N = {N}: контрпримеров не найдено. Стоп.")
                break

            N += 1
        else:
            print(f"  → Достигнут максимум N = {max_N}, P < 1 сохраняется.")


# Задание 2: внедиагональные числа Рамсея R(n, m), разные p

def estimate_lower_bound(
    n: int,
    m: int,
    p: float,
    num_trials: int,
    max_N: int,
) -> int:
    """
    Находит наибольший N ≤ max_N, при котором ещё есть контрпример —
    граф G(N, p) без клики размера n и без антиклики размера m
    Возвращает этот N (нижняя оценка: R(n,m) > N)
    Если при N_start уже нет контрпримеров — возвращает N_start - 1
    """
    N_start = max(n, int(math.floor(2 ** (n / 2))))

    last_counterexample_N = N_start - 1
    N = N_start
    while N <= max_N:
        found_counterexample = False
        for _ in range(num_trials):
            adj = generate_graph(N, p)
            if not has_clique_or_anticlique(adj, n, m):
                found_counterexample = True
                break # достаточно одного контрпримера
        if found_counterexample:
            last_counterexample_N = N
            N += 1
        else:
            break # контрпримеров нет — дальше нет смысла

    return last_counterexample_N


def task2(
    n_values: list[int] = (3, 4),
    offsets: list[int] = (1, 2, 3),
    p_values: list[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    num_trials: int = 100,
    max_N: int = 35,
) -> None:
    """
    Для каждой пары (n, m = n + offset) и каждого p ∈ p_values
    экспериментально находим нижнюю оценку R(n, m) > lower_bound
    Сравниваем, какое p даёт лучшую (наибольшую) оценку
    """
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 2: Внедиагональные числа Рамсея  R(n, m)")
    print("Клика размера n, антиклика размера m, разные p")
    print("=" * 60)

    for n in n_values:
        for offset in offsets:
            m = n + offset
            print(f"\n── R({n}, {m}) ──")
            print(f"{'p':>5}  {'нижняя оценка R(n,m) >':>24}")
            print("-" * 33)

            best_p = None
            best_lb = -1
            results = {}

            for p in p_values:
                lb = estimate_lower_bound(n, m, p, num_trials, max_N)
                results[p] = lb
                marker = ""
                if lb > best_lb:
                    best_lb = lb
                    best_p = p
                print(f"{p:>5.1f}  {lb:>24}{marker}")

            print(f"\n  Лучшее p = {best_p:.1f}  →  R({n},{m}) > {best_lb}")
            print(f"  (Теоретически из метода первого момента ожидается p ≈ "
                  f"{theoretical_best_p(n, m):.3f})")


# Задание 3*: теоретический оптимум p при m = k * n

def expected_count(N: int, n: int, m: int, p: float) -> float:
    """
    S(p) = E[# клик размера n] + E[# антиклик размера m]
         = C(N,n)*p^C(n,2) + C(N,m)*(1-p)^C(m,2)
    Для минимизации по p константа C(N,·) не важна — оставляем её
    """
    cn2 = n * (n - 1) // 2
    cm2 = m * (m - 1) // 2
    # делим на C(N,n) и C(N,m) раздельно, чтобы избежать переполнения;
    # для нахождения минимума по p достаточно смотреть на «нормированную» S:
    #   s(p) = p^cn2 + C(N,m)/C(N,n) * (1-p)^cm2
    # при фиксированном N/n/m отношение C(N,m)/C(N,n) ~ N^(m-n) → ∞,
    # поэтому минимум зависит от N. Покажем формулу для конкретного N
    from math import comb
    return comb(N, n) * p ** cn2 + comb(N, m) * (1 - p) ** cm2


def theoretical_best_p(n: int, m: int, N: int = 1000) -> float:
    """
    Численно находит p ∈ (0,1), минимизирующее S(p) при данном N
    При больших N результат стабилизируется
    """
    result = minimize_scalar(
        lambda p: expected_count(N, n, m, p),
        bounds=(1e-6, 1 - 1e-6),
        method="bounded",
    )
    return float(result.x)


def task3(
    n_values: list[int] = (3, 4, 5),
    k_values: list[float] = (1, 1.5, 2, 2.5, 3),
) -> None:
    """
    Задание 3*: m = k*n (k > 1).
    Аналитически (численно) находим p*, минимизирующее S(p)

    Условие первого порядка:
        C(n,2) * p^(C(n,2)-1)  =  C(N,m)/C(N,n) * C(m,2) * (1-p)^(C(m,2)-1)

    При фиксированном n и m и N → ∞:
        p* → 0 (антиклики доминируют из-за большого C(N,m)),
    но для практически значимых N численный минимум конечен

    При k = 1 (m = n) в ответе ожидается p* = 1/2 (по симметрии)
    """
    print("\n" + "=" * 60)
    print("ЗАДАНИЕ 3*: Теоретический оптимум p  при  m = k·n")
    print("=" * 60)

    for n in n_values:
        print(f"\n── n = {n} ──")
        print(f"{'k':>6}  {'m':>5}  {'p* (N=100)':>12}  {'p* (N=1000)':>13}  {'p* (N=10000)':>14}")
        print("-" * 56)
        for k in k_values:
            m = int(round(k * n))
            if m <= n:
                continue
            p_100   = theoretical_best_p(n, m, N=100)
            p_1000  = theoretical_best_p(n, m, N=1000)
            p_10000 = theoretical_best_p(n, m, N=10000)
            print(f"{k:>6.1f}  {m:>5}  {p_100:>12.4f}  {p_1000:>13.4f}  {p_10000:>14.4f}")

    # Отдельно: при k=1 (m=n) — симметричный случай
    print("\nПроверка k=1 (диагональный случай, ожидается p*=0.500):")
    for n in (3, 4, 5):
        p_sym = theoretical_best_p(n, n, N=10000)
        print(f"  n=m={n}: p* = {p_sym:.4f}")


# Точка входа

if __name__ == "__main__":
    np.random.seed(42)

    # ── Задание 1 ──────────────────────────────────────────────────────────
    # num_trials=200 — разумный баланс скорости и точности.
    # Для n=5,6 и больших N может работать долго; при необходимости
    # уменьшите num_trials или max_N
    task1(
        n_values=[3, 4, 5, 6],
        num_trials=200,
        max_N=50,
    )

    # ── Задание 2 ──────────────────────────────────────────────────────────
    task2(
        n_values=[3, 4],
        offsets=[1, 2, 3],
        p_values=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        num_trials=100,
        max_N=35,
    )

    # ── Задание 3* ─────────────────────────────────────────────────────────
    task3(
        n_values=[3, 4, 5],
        k_values=[1, 1.5, 2, 2.5, 3],
    )

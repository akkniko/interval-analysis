"""Лабораторная работа №4 по интервальному анализу.

Запуск:
    python lab4.py <файл_X.bin> <файл_Y.bin> [папка_результатов]

Принятые соглашения (в условии они не детализированы):
- Ji(A,B) = wid(A meet B) / wid(A join B) = (min(hi) - max(lo)) / (max(hi) - min(lo)),
  везде используется одна и та же общая формула (в том числе для вложенных
  интервалов и для неверных пересечений, когда Ji < 0);
- medK — медиана Крейновича (медианы нижних и верхних границ);
- medP — медиана Пролубникова: средний интервал после сортировки по
  серединам (при равенстве — по радиусам), при чётном n — полусумма двух
  центральных интервалов;
- диапазон поиска параметра определяется крайними значениями данных
  (множество s, при которых хоть какие-то интервалы могут пересечься),
  а не медианами, поэтому от выбора центра результат не зависит;
- максимум ищется плотным перебором по сетке с шагом не больше RADIUS/2
  (если позволяет бюджет вычислений), затем уточняется вокруг нескольких
  лучших локальных максимумов;
- интервальная оценка — компонента связности множества {s : F(s) >= L},
  содержащая s_max, где уровень L задан одинаково для всех случаев:
    * если F_max > 0:  L = 0, то есть Ji > 0 (преобразованные интервалы
      пересекаются — «множество согласия»);
    * если F_max <= 0 (так бывает для усреднённого Ji в B1):
      L = F_max - EPS_REL * |F_max| (относительное падение функционала).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


import sys, io
sys.stdout.reconfigure(encoding='utf-8')

# Параметры из задания
N = 14
CODE_SCALE = 16384.0            # V = Code / 16384 - 0.5
RADIUS = 2.0 ** (-N)
HEADER_SIZE = 256
FRAME_SIZE = 16400
FRAME_HEADER_SIZE = 16
POINTS_PER_FRAME = 1024
CHANNELS = 8

# Параметры численных методов
PARAM_TOL = 1e-7        # точность определения s_max и границ интервала
EPS_REL = 0.01          # относительный уровень для случая F_max <= 0
GRID_MIN = 2001         # минимальное число узлов плотной сетки
GRID_MAX = 200_001      # максимальное число узлов плотной сетки
OPS_BUDGET = 1.5e8      # бюджет «узлы сетки x число интервалов»
CHUNK_ELEMS = 1_000_000  # размер блока при векторных вычислениях
N_CANDIDATES = 10       # число локальных максимумов для уточнения


# ----------------------------------------------------------------------------
# Загрузка данных
# ----------------------------------------------------------------------------
def load_bin(path: str | Path) -> tuple[np.ndarray, dict]:
    """Загружает коды АЦП и переводит их в вольты по формуле из задания."""
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"{path.name}: файл короче заголовка BIN")

    side = raw[0]
    mode = raw[1]
    frame_count = int.from_bytes(raw[2:4], byteorder="little")
    expected_size = HEADER_SIZE + frame_count * FRAME_SIZE
    if len(raw) < expected_size:
        raise ValueError(
            f"{path.name}: ожидалось не менее {expected_size} байт, "
            f"получено {len(raw)}"
        )

    frames = np.frombuffer(
        raw[HEADER_SIZE:expected_size], dtype=np.uint8
    ).reshape(frame_count, FRAME_SIZE)
    codes = (
        frames[:, FRAME_HEADER_SIZE:]
        .copy()
        .view("<u2")
        .reshape(frame_count, POINTS_PER_FRAME, CHANNELS)
    )
    volts = codes.astype(np.float64) / CODE_SCALE - 0.5
    info = {
        "file": path.name,
        "side": int(side),
        "mode": int(mode),
        "frame_count": frame_count,
        "values_count": int(volts.size),
    }
    return volts.reshape(-1), info


def to_codes(volts: np.ndarray) -> np.ndarray:
    """Точное восстановление целочисленных кодов АЦП из вольт."""
    return np.rint((volts + 0.5) * CODE_SCALE).astype(np.int64)


def make_intervals(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    return values - RADIUS, values + RADIUS


# ----------------------------------------------------------------------------
# Интервальная арифметика и коэффициент Жаккара
# ----------------------------------------------------------------------------
def interval_meet(a_lo, a_hi, b_lo, b_hi):
    """Пересечение интервалов; при непересечении получается неправильный интервал."""
    return np.maximum(a_lo, b_lo), np.minimum(a_hi, b_hi)


def interval_join(a_lo, a_hi, b_lo, b_hi):
    """Наименьшая интервальная оболочка двух интервалов."""
    return np.minimum(a_lo, b_lo), np.maximum(a_hi, b_hi)


def jaccard(a_lo, a_hi, b_lo, b_hi) -> np.ndarray:
    """Ji = (min(hi) - max(lo)) / (max(hi) - min(lo)) для любых интервалов."""
    meet_lo, meet_hi = interval_meet(a_lo, a_hi, b_lo, b_hi)
    join_lo, join_hi = interval_join(a_lo, a_hi, b_lo, b_hi)
    numerator = meet_hi - meet_lo
    denominator = join_hi - join_lo
    return np.divide(
        numerator,
        denominator,
        out=np.zeros(np.broadcast(numerator, denominator).shape),
        where=denominator != 0,
    )


def transform_interval(parameter: str, lo, hi, s):
    """Образ интервалов при a + X (parameter='a') или t * X (parameter='t').

    Параметр s может быть массивом, который транслируется по первой оси.
    """
    if parameter == "a":
        return lo + s, hi + s
    p, q = s * lo, s * hi
    return np.minimum(p, q), np.maximum(p, q)


# ----------------------------------------------------------------------------
# Интервальные описательные статистики
# ----------------------------------------------------------------------------
def interval_mode(lo: np.ndarray, hi: np.ndarray) -> dict:
    """Находит все элементарные участки с максимальной частотой покрытия."""
    points = np.unique(np.concatenate((lo, hi)))
    if points.size < 2:
        raise ValueError("Недостаточно различных границ для вычисления моды")

    left_edges, right_edges = points[:-1], points[1:]
    sorted_lo, sorted_hi = np.sort(lo), np.sort(hi)
    coverage = (
        np.searchsorted(sorted_lo, left_edges, side="right")
        - np.searchsorted(sorted_hi, left_edges, side="right")
    )
    max_coverage = int(coverage.max())
    selected = np.flatnonzero(coverage == max_coverage)

    components = []
    start = previous = int(selected[0])
    for idx in selected[1:]:
        idx = int(idx)
        if idx != previous + 1:
            components.append([float(left_edges[start]), float(right_edges[previous])])
            start = idx
        previous = idx
    components.append([float(left_edges[start]), float(right_edges[previous])])

    # Для функционала с одним интервальным аргументом используется оболочка моды.
    return {
        "interval": [components[0][0], components[-1][1]],
        "components": components,
        "max_frequency": max_coverage,
        "breakpoints": left_edges,
        "coverage": coverage,
    }


def median_kreinovich(lo: np.ndarray, hi: np.ndarray) -> tuple[float, float]:
    return float(np.median(lo)), float(np.median(hi))


def median_prolubnikov(lo: np.ndarray, hi: np.ndarray) -> tuple[float, float]:
    """Медиана как средний интервал или полусумма двух центральных интервалов."""
    middle = (lo + hi) / 2.0
    radius = (hi - lo) / 2.0
    order = np.lexsort((radius, middle))
    n = order.size
    if n % 2:
        k = order[n // 2]
        return float(lo[k]), float(hi[k])
    k1, k2 = order[n // 2 - 1], order[n // 2]
    return (
        float((lo[k1] + lo[k2]) / 2.0),
        float((hi[k1] + hi[k2]) / 2.0),
    )


# ----------------------------------------------------------------------------
# Функционал F(s) и его максимизация
# ----------------------------------------------------------------------------
def build_dataset(parameter: str, x_codes: np.ndarray, y_codes: np.ndarray):
    """Сжимает выборку до взвешенного набора различных пар интервалов.

    Данные целочисленные, поэтому одинаковые пары (x_i, y_i) входят в среднее
    с одним и тем же вкладом, и их можно заменить одной парой с весом.

    Для сдвига Ji инвариантен относительно общего сдвига обоих интервалов:
    Ji(X + a, Y) = Ji(X - xc + a, Y - xc), поэтому пару (x, y) можно заменить
    парой ([-r, r], [d - r, d + r]) с d = yc - xc. Это точное преобразование,
    оно оставляет лишь несколько сотен различных разностей d.
    """
    if parameter == "a":
        diff, counts = np.unique(y_codes - x_codes, return_counts=True)
        d = diff / CODE_SCALE
        x_lo = np.full(d.size, -RADIUS)
        x_hi = np.full(d.size, RADIUS)
        y_lo, y_hi = d - RADIUS, d + RADIUS
    else:
        key = x_codes * (1 << 20) + y_codes
        unique_keys, counts = np.unique(key, return_counts=True)
        xk = unique_keys // (1 << 20)
        yk = unique_keys % (1 << 20)
        xc = xk / CODE_SCALE - 0.5
        yc = yk / CODE_SCALE - 0.5
        x_lo, x_hi = xc - RADIUS, xc + RADIUS
        y_lo, y_hi = yc - RADIUS, yc + RADIUS
    weights = counts / counts.sum()
    return x_lo, x_hi, y_lo, y_hi, weights


def single_pair(x_interval, y_interval):
    """Набор из одной пары интервалов (для B2-B4)."""
    return (
        np.array([x_interval[0]]), np.array([x_interval[1]]),
        np.array([y_interval[0]]), np.array([y_interval[1]]),
        np.array([1.0]),
    )


def make_functional(parameter: str, x_lo, x_hi, y_lo, y_hi, weights):
    """Векторный F(s): взвешенное среднее Ji(s ∘ X_i, Y_i)."""
    count = x_lo.size
    chunk = max(1, CHUNK_ELEMS // count)

    def functional(s) -> np.ndarray:
        s = np.atleast_1d(np.asarray(s, dtype=np.float64))
        out = np.empty(s.size)
        for start in range(0, s.size, chunk):
            part = s[start:start + chunk, None]
            t_lo, t_hi = transform_interval(parameter, x_lo, x_hi, part)
            out[start:start + chunk] = jaccard(t_lo, t_hi, y_lo, y_hi) @ weights
        return out

    return functional


def value_at(functional, s: float) -> float:
    return float(functional(np.array([s]))[0])


def feasible_range(parameter: str, x_lo, x_hi, y_lo, y_hi) -> tuple[float, float]:
    """Диапазон s, где образ хотя бы части данных может пересечься с Y.

    Определяется только крайними значениями данных, без медиан.
    """
    if parameter == "a":
        return float(y_lo.min() - x_hi.max()), float(y_hi.max() - x_lo.min())

    xl, xh = float(x_lo.min()), float(x_hi.max())
    yl, yh = float(y_lo.min()), float(y_hi.max())
    if xl <= 0.0 <= xh:
        print("Предупреждение: оболочка X содержит 0, диапазон t строится "
              "по квантилям 0.1% и 99.9%.")
        xl, xh = float(np.quantile(x_lo, 0.001)), float(np.quantile(x_hi, 0.999))
        yl, yh = float(np.quantile(y_lo, 0.001)), float(np.quantile(y_hi, 0.999))
        if xl <= 0.0 <= xh:
            raise ValueError("Диапазон параметра t не ограничен: X содержит 0")
    ratios = [yl / xl, yl / xh, yh / xl, yh / xh]
    return min(ratios), max(ratios)


def maximize_functional(functional, lower: float, upper: float, n_pairs: int):
    """Плотный перебор + уточнение нескольких лучших локальных максимумов."""
    span = upper - lower
    k_resolution = int(np.ceil(span / (RADIUS / 2.0))) + 1
    k_budget = int(OPS_BUDGET // max(n_pairs, 1))
    count = int(np.clip(min(k_resolution, k_budget), GRID_MIN, GRID_MAX))
    grid = np.linspace(lower, upper, count)
    values = functional(grid)

    padded = np.concatenate(([-np.inf], values, [-np.inf]))
    is_peak = (padded[1:-1] > padded[:-2]) & (padded[1:-1] >= padded[2:])
    peaks = np.flatnonzero(is_peak)
    if peaks.size == 0:
        peaks = np.array([int(np.argmax(values))])
    best_peaks = peaks[np.argsort(values[peaks])[::-1][:N_CANDIDATES]]

    grid_step = float(grid[1] - grid[0])
    best_s, best_value = float(grid[best_peaks[0]]), float(values[best_peaks[0]])
    for idx in best_peaks:
        s, v, step = float(grid[idx]), float(values[idx]), grid_step
        while step > PARAM_TOL:
            left, right = max(lower, s - step), min(upper, s + step)
            if right <= left:
                break
            local = np.linspace(left, right, 41)
            local_values = functional(local)
            j = int(np.argmax(local_values))
            if local_values[j] >= v:
                s, v = float(local[j]), float(local_values[j])
            step = float(local[1] - local[0])
        if v > best_value:
            best_s, best_value = s, v
    return best_s, best_value, grid, values


# ----------------------------------------------------------------------------
# Интервальная оценка
# ----------------------------------------------------------------------------
def epsilon_level(maximum: float) -> tuple[float, str]:
    """Уровень L, одинаковый по смыслу для всех случаев B1-B4."""
    if maximum > 0.0:
        return 0.0, "F >= 0 (Ji > 0: преобразованные интервалы пересекаются)"
    return (maximum - EPS_REL * abs(maximum),
            f"F >= F_max - {EPS_REL} * |F_max|")


def _bisect(functional, inside: float, outside: float, threshold: float) -> float:
    while abs(outside - inside) > PARAM_TOL:
        middle = (inside + outside) / 2.0
        if value_at(functional, middle) >= threshold:
            inside = middle
        else:
            outside = middle
    return inside


def _find_edge(functional, start: float, sign: int, step: float,
               limit: float, threshold: float) -> float:
    """Идёт от максимума с мелким шагом до первого значения ниже порога."""
    inside = start
    count = 256
    while True:
        points = inside + sign * step * np.arange(1, count + 1)
        hit_limit = (points[-1] - limit) * sign >= 0
        if hit_limit:
            points = points[(points - limit) * sign < 0]
            points = np.append(points, limit)
        values = functional(points)
        below = np.flatnonzero(values < threshold)
        if below.size:
            j = int(below[0])
            last_inside = float(points[j - 1]) if j > 0 else inside
            return _bisect(functional, last_inside, float(points[j]), threshold)
        if hit_limit:
            return float(limit)
        inside = float(points[-1])


def epsilon_interval(functional, optimum: float, maximum: float,
                     lower: float, upper: float):
    """Компонента множества {F >= L}, содержащая точку максимума."""
    threshold, rule = epsilon_level(maximum)
    step = max(RADIUS / 4.0, (upper - lower) / 50_000.0)
    left = _find_edge(functional, optimum, -1, step, lower, threshold)
    right = _find_edge(functional, optimum, +1, step, upper, threshold)
    return float(left), float(right), float(threshold), rule


# ----------------------------------------------------------------------------
# Графики
# ----------------------------------------------------------------------------
def plot_histograms(x: np.ndarray, y: np.ndarray, mode_x: dict,
                    mode_y: dict, medians: dict, output: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, values, mode, label, key in (
        (axes[0], x, mode_x, "X", "X"),
        (axes[1], y, mode_y, "Y", "Y"),
    ):
        center = float(np.median(values))
        bins = np.linspace(center - 0.04, center + 0.04, 121)
        ax.hist(values, bins=bins, color="steelblue", alpha=0.75)
        for component in mode["components"]:
            ax.axvspan(*component, color="tomato", alpha=0.35)
        med_k = medians["medK"][key]
        ax.axvline((med_k[0] + med_k[1]) / 2, color="black", linestyle="--",
                   label="середина medK")
        ax.set_title(f"Выборка {label}")
        ax.set_xlabel("Напряжение, В")
        ax.set_ylabel("Частота")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "histograms.png", dpi=160)
    plt.close(fig)


def plot_functional(functional, case: str, parameter: str,
                    estimate: dict, grid: np.ndarray, values: np.ndarray,
                    bounds: tuple[float, float], output: Path):
    """Слева — F(s) на всём диапазоне, справа — увеличенный фрагмент у s_max."""
    point = estimate["point"]
    left, right = estimate["interval"]
    half = max(1.5 * (right - left), 6.0 * RADIUS)
    zoom_lo, zoom_hi = max(bounds[0], point - half), min(bounds[1], point + half)
    zoom = np.unique(np.concatenate((
        np.linspace(zoom_lo, zoom_hi, 2001), [point, left, right]
    )))
    zoom_values = functional(zoom)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, s_axis, f_axis, title in (
        (axes[0], grid, values, "весь диапазон"),
        (axes[1], zoom, zoom_values, "фрагмент вокруг s_max"),
    ):
        ax.plot(s_axis, f_axis, linewidth=1.2, label="F(s)")
        ax.axvline(point, color="red", linestyle="--",
                   label=f"s_max = {point:.7f}")
        ax.axhline(estimate["threshold"], color="green", linestyle=":",
                   label=f"уровень L = {estimate['threshold']:.5f}")
        ax.axvspan(left, right, color="green", alpha=0.18,
                   label=f"[{left:.7f}; {right:.7f}]")
        ax.set_xlabel(parameter)
        ax.set_ylabel("F(s)")
        ax.set_title(f"{case}, параметр {parameter}: {title}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / f"F_{case}_{parameter}.png", dpi=160)
    plt.close(fig)


def main(file_x: str, file_y: str, output_dir: str = "images"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    x_values, info_x = load_bin(file_x)
    y_values, info_y = load_bin(file_y)
    if x_values.size != y_values.size:
        raise ValueError("Выборки X и Y должны содержать одинаковое число значений")

    x_codes, y_codes = to_codes(x_values), to_codes(y_values)
    x_lo, x_hi = make_intervals(x_values)
    y_lo, y_hi = make_intervals(y_values)

    mode_x = interval_mode(x_lo, x_hi)
    mode_y = interval_mode(y_lo, y_hi)
    medians = {
        "medK": {
            "X": list(median_kreinovich(x_lo, x_hi)),
            "Y": list(median_kreinovich(y_lo, y_hi)),
        },
        "medP": {
            "X": list(median_prolubnikov(x_lo, x_hi)),
            "Y": list(median_prolubnikov(y_lo, y_hi)),
        },
    }

    # Диапазоны поиска задаются крайними значениями данных, не медианами.
    ranges = {p: feasible_range(p, x_lo, x_hi, y_lo, y_hi) for p in ("a", "t")}

    cases = {
        "B1": ("X, Y", None),
        "B2": ("mode X, mode Y",
               single_pair(mode_x["interval"], mode_y["interval"])),
        "B3": ("medK X, medK Y",
               single_pair(medians["medK"]["X"], medians["medK"]["Y"])),
        "B4": ("medP X, medP Y",
               single_pair(medians["medP"]["X"], medians["medP"]["Y"])),
    }

    result = {
        "parameters": {
            "N": N,
            "radius": RADIUS,
            "parameter_tolerance": PARAM_TOL,
            "level_rule": ("L = 0 (Ji > 0), если F_max > 0; "
                           f"иначе L = F_max - {EPS_REL} * |F_max|"),
            "eps_rel": EPS_REL,
            "search_ranges": {k: list(v) for k, v in ranges.items()},
        },
        "input": {"X": info_x, "Y": info_y},
        "descriptive_statistics": {
            "mode_X": {k: v for k, v in mode_x.items() if k not in ("breakpoints", "coverage")},
            "mode_Y": {k: v for k, v in mode_y.items() if k not in ("breakpoints", "coverage")},
            "medians": medians,
        },
        "estimates": {},
    }

    print(f"Число интервалов в каждой выборке: {x_values.size}")
    print(f"Радиус интервалов: {RADIUS:.10f} В")
    print(f"Диапазоны поиска: a in [{ranges['a'][0]:.6f}, {ranges['a'][1]:.6f}], "
          f"t in [{ranges['t'][0]:.6f}, {ranges['t'][1]:.6f}]")
    print(f"Мода X: {mode_x['interval']}, частота = {mode_x['max_frequency']}")
    print(f"Мода Y: {mode_y['interval']}, частота = {mode_y['max_frequency']}")
    for median_name, pair in medians.items():
        print(f"{median_name}: X={pair['X']}, Y={pair['Y']}")

    plot_histograms(x_values, y_values, mode_x, mode_y, medians, output)

    for case, (description, single) in cases.items():
        for parameter in ("a", "t"):
            data = (build_dataset(parameter, x_codes, y_codes)
                    if single is None else single)
            functional = make_functional(parameter, *data)
            lower, upper = ranges[parameter]
            point, maximum, grid, values = maximize_functional(
                functional, lower, upper, data[0].size
            )
            left, right, threshold, rule = epsilon_interval(
                functional, point, maximum, lower, upper
            )
            estimate = {
                "functional": description,
                "point": point,
                "maximum": maximum,
                "interval": [left, right],
                "interval_width": right - left,
                "threshold": threshold,
                "level_rule": rule,
            }
            result["estimates"][f"{case}_{parameter}"] = estimate
            plot_functional(functional, case, parameter, estimate,
                            grid, values, (lower, upper), output)
            print(
                f"{case}, {parameter}: s_max={point:.8f}; F_max={maximum:.8f}; "
                f"интервальная оценка=[{left:.8f}, {right:.8f}] "
                f"(ширина {right - left:.3e}); уровень: {rule}"
            )

    (output / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nРезультаты сохранены в: {output.resolve()}")
    return result


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        raise SystemExit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "lab4_results")


# python lab4.py -0.205_lvl_side_a_fast_data.bin 0.225_lvl_side_a_fast_data.bin

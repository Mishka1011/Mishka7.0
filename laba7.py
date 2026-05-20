import numpy as np
from scipy.optimize import linprog
import time

cost_matrix = np.array([
    [450, 480, 520],  # BS1
    [500, 460, 490],  # BS2
    [560, 520, 470]  # BS3
])
supply = np.array([200, 180, 150])

demand = np.array([120, 140, 160])
c = cost_matrix.flatten()
print("--- Коэффициенты целевой функции Z (c): ---")
print(c)
print()

A_ub = np.array([
    [1, 1, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 1, 1]
])
b_ub = supply

print("--- Матрица A_ub (ограничения по мощностям): ---")
print(A_ub)
print("--- Вектор b_ub ---")
print(b_ub)
print()

A_eq = np.array([
    [1, 0, 0, 1, 0, 0, 1, 0, 0],
    [0, 1, 0, 0, 1, 0, 0, 1, 0],
    [0, 0, 1, 0, 0, 1, 0, 0, 1]
])
b_eq = demand
print("--- Матрица A_eq (ограничения по спросу): ---")
print(A_eq)
print("--- Вектор b_eq ---")
print(b_eq)
print()

bounds = [(0, None) for _ in range(9)]

print("=" * 60)
print("РЕШЕНИЕ ТРАНСПОРТНОЙ ЗАДАЧИ")
print("=" * 60)

methods = ['highs', 'highs-ds', 'highs-ipm']

results = {}
optimal_solution = None
optimal_cost = float('inf')
optimal_method = None

for method in methods:
    print(f"\n--- Решение методом '{method}' ---")
    start_time = time.time()

    result = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method=method,
        options={'disp': False}
    )

    end_time = time.time()
    elapsed_time = end_time - start_time

    results[method] = {
        'success': result.success,
        'message': result.message,
        'fun': result.fun,
        'x': result.x,
        'time': elapsed_time
    }

    if result.success:
        print(f"  Статус: Успешно (Сообщение: {result.message})")
        print(f"  Общие расходы: {result.fun:.2f} тыс. руб.")
        print(f"  Время выполнения: {elapsed_time:.6f} секунд")

        if result.fun < optimal_cost:
            optimal_cost = result.fun
            optimal_solution = result.x
            optimal_method = method
    else:
        print(f"  Статус: Ошибка (Сообщение: {result.message})")
        print(f"  Время выполнения: {elapsed_time:.6f} секунд")

print("\n" + "=" * 60)
print("ОПТИМАЛЬНОЕ РЕШЕНИЕ")
print("=" * 60)

if optimal_solution is not None:
    print(f"Лучшее решение найдено методом '{optimal_method}'")
    print(f"Минимальные общие расходы: {optimal_cost:.0f} тыс. руб.\n")

    x_optimal_matrix = optimal_solution.reshape(3, 3)

    lines = ['BS1', 'BS2', 'BS3']
    operators = ['O1', 'O2', 'O3']

    print("Оптимальный план поставок (ед./год):")
    print("          " + " ".join(f"{op:>6}" for op in operators))
    for i, line in enumerate(lines):
        row_display = f"{line}:"
        for j in range(3):
            row_display += f" {x_optimal_matrix[i, j]:>6.0f}"
        print(row_display)

    print("\n--- Проверка выполнения ограничений ---")

    print("1. Использование производственных мощностей:")
    for i, line in enumerate(lines):
        used = np.sum(x_optimal_matrix[i, :])
        capacity = supply[i]
        print(f"   {line}: {used:.0f} / {capacity:.0f} ед. (Загрузка: {used / capacity * 100:.1f}%)")
        if used > capacity + 1e-6:
            print(f"     ВНИМАНИЕ: Превышение мощности на {used - capacity:.2f} ед.!")

    print("\n2. Удовлетворение спроса операторов:")
    for j, operator in enumerate(operators):
        received = np.sum(x_optimal_matrix[:, j])
        required = demand[j]
        print(f"   {operator}: {received:.0f} / {required:.0f} ед.")
        if abs(received - required) > 1e-6:
            print(f"     ВНИМАНИЕ: Спрос удовлетворен не полностью!")

    calculated_cost = np.sum(x_optimal_matrix * cost_matrix)
    print(f"\n--- Контрольная проверка ---")
    print(f"Общие расходы (рассчитанные вручную): {calculated_cost:.0f} тыс. руб.")
    print(f"Общие расходы (из результата solver): {optimal_cost:.0f} тыс. руб.")

else:
    print("Не удалось найти допустимое решение ни одним из методов.")

print("\n" + "=" * 60)
print("СРАВНЕНИЕ ПРОИЗВОДИТЕЛЬНОСТИ МЕТОДОВ")
print("=" * 60)
print(f"{'Метод':<12} {'Статус':<10} {'Время (сек)':<15} {'Расходы (тыс. руб.)'}")
print("-" * 60)

for method, res in results.items():
    status = "Успех" if res['success'] else "Ошибка"
    time_str = f"{res['time']:.6f}"
    cost_str = f"{res['fun']:.2f}" if res['success'] else "N/A"
    print(f"{method:<12} {status:<10} {time_str:<15} {cost_str}")

print("\nВывод: Все три метода (highs, highs-ds, highs-ipm) нашли одно и то же")
print("оптимальное решение, но их производительность может незначительно отличаться.")
print("Метод 'highs' является рекомендуемым выбором, так как он автоматически")
print("выбирает наиболее подходящий алгоритм (симплекс или внутреннюю точку).")
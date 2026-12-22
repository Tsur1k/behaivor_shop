import random

input_path = "data/raw/2019-Oct.csv"
output_path = "data/raw/2019-Oct-half.csv"

random.seed(42)  # для воспроизводимости (если нужна случайная выборка)
kept = 0
total = 0

with open(input_path, "r", encoding="utf-8") as fin, \
     open(output_path, "w", encoding="utf-8", newline="") as fout:
    
    # Переносим заголовок
    header = fin.readline()
    fout.write(header)
    
    for line in fin:
        total += 1
        # Вариант А: случайная половина строк (сохраняет распределение)
        if random.random() < 0.5:
            fout.write(line)
            kept += 1

        # Вариант Б: детерминированно каждый 2-й ряд (быстрее, без random)
        # if total % 2 == 0:
        #     fout.write(line)
        #     kept += 1

print(f"Готово: из {total} строк оставлено {kept} (~{kept/total*100:.1f}%)")
print(f"Файл сохранён: {output_path}")
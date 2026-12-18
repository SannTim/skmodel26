Дополнительные файлы для сохранения матриц и построения мультиков делал по требованию принимающего. По просьбе Алексея Николаевича основные запуски выполнял на 300 шагах вместо 30, чтобы было видно, как волна исчезает и снова появляется. В сравнении на больших сетках для CUDA+MPI использовал 10 шагов.

В корне лежат семь исходников, отдельные отчёты с TeX и общий `Итоговый_отчет_Санников_Тимофей_Владимирович_621.pdf`. Готовые мультики — в `mov`, замеры и логи — в `results_original`, данные для графиков и мультиков — в `data`. Полные пошаговые матрицы и ZIP для сдачи загружаются отдельно в релиз `results-20261218`.

## Запуск

Все команды выполняются из корня репозитория. Сборка идёт с `-O2`.

Скворец, Slurm:

```bash
bash submit_skvorets.sh
squeue -u "$USER"
```

Полюс, LSF:

```bash
bash submit_polus.sh
bjobs -a
```

Скрипты сами собирают программы. Новые замеры сохраняются в `results`, журналы очереди — в `logs`.

Для отдельной сборки CPU нужен MPI-компилятор, для GPU — ещё CUDA:

```bash
make cpu
make gpu ARCH=sm_60 HOST_COMP=mpicc
```

Графики и отчёты локально; для PDF нужен `pdflatex` с поддержкой русского языка:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python plot.py
bash build_reports.sh
```

Мультики из приложенных маленьких массивов, 10 кадров/с:

```bash
for name in seq omp ompcollapse mpi mpi+omp cuda cuda+mpi; do
    python movies.py "$name"
done
python movies.py cuda error
```

Для MPI+OpenMP использован мультик MPI, для CUDA+MPI — CUDA. У OpenMP 500 шагов, у остальных 300.

Проверка корректности на выделенном узле:

```bash
make check_cpu
python3 check.py cpu
```

На узле с GPU: `make check_gpu`, затем `python3 check.py gpu1` или `python3 check.py gpu2` по числу выделенных GPU.

Очистка сборки: `make clean`.

Полные матрицы можно скачать отдельно через GitHub CLI. Команды из корня репозитория:

```bash
mkdir -p matrices
gh release download results-20261218 --repo SannTim/skmodel26 --dir matrices --pattern "matrices.tar.part*" --pattern SHA256SUMS
(cd matrices && sha256sum -c SHA256SUMS)
cat matrices/matrices.tar.part* | tar -xf -
```

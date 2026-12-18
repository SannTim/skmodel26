Команды из папки `report_babka`.

Скворец:

```bash
bash submit_skvorets.sh
squeue -u "$USER"
```

Полюс:

```bash
bash submit_polus.sh
bjobs -a
```

Скачанные результаты лежат в `results_original`, новые сохраняются в `results`, логи — в `logs`.

Проверки на выделенном узле:

`make check_cpu && python3 check.py cpu`

На Полюсе с одной GPU: `make check_gpu && python3 check.py gpu1`, с двумя: `python3 check.py gpu2`.

Графики и PDF локально:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python plot.py
bash build_reports.sh
```

Мультики из сохранённых массивов:

```bash
for name in seq omp ompcollapse mpi mpi+omp cuda cuda+mpi; do
    python movies.py "$name"
done
```

Для ошибки: `python movies.py cuda error`. Результат в `mov`, 10 кадров/с.
Для MPI+OpenMP взят мультик MPI, для CUDA+MPI — CUDA. У OpenMP 500 шагов, у остальных 300.

```bash
make clean
```

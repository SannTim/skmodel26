import csv
import os
from collections import defaultdict
from decimal import Decimal, getcontext
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/wave-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


os.chdir(Path(__file__).resolve().parent)
getcontext().prec = 50
D = Decimal
ns = D(10**9)
workers = [1, 2, 4, 8, 12, 16, 20, 32, 40, 60, 80, 100, 120, 140]
points = {'seq': [1], 'omp': workers, 'collapse': workers, 'mpi': workers, 'hybrid': workers[2:]}
names = {'seq': 'Seq', 'omp': 'OpenMP', 'collapse': 'OMP collapse', 'mpi': 'MPI', 'hybrid': 'MPI+OMP',
         'baseline': 'CUDA старая', 'cuda_old': 'CUDA повтор', 'mpi_cuda_g1': 'MPI+CUDA 1',
         'mpi_cuda_g2': 'MPI+CUDA 2', 'mpi_cuda_g2_serial': 'MPI+CUDA 2 б/п',
         'mpi_p20': 'MPI 20', 'omp_t20': 'OMP 20', 'omp_t160': 'OMP 160',
         'collapse_t20': 'collapse 20', 'collapse_t160': 'collapse 160', 'hybrid_p20_t8': 'MPI+OMP 20x8'}
timers = ['time_ns', 'total_ns', 'init_ns', 'mpi_init_ns', 'zero_ns', 'init_loop_ns',
          'inner_ns', 'boundary_ns', 'pack_ns', 'unpack_ns', 'error_loop_ns', 'h2d_init_ns',
          'd2h_steps_ns', 'h2d_steps_ns', 'd2h_final_ns', 'mpi_post_ns', 'mpi_wait_ns',
          'mpi_collective_ns', 'cleanup_ns', 'finalize_ns']


def key(row):
    return (row['cluster'], int(row['N']), int(row['steps']), row['length'], row['variant'],
            int(row.get('processes') or 1), int(row.get('threads') or 1))


groups = defaultdict(list)
for filename in ['data/cpu_runs.csv', 'data/polus_runs.csv']:
    with open(filename) as f:
        for row in csv.DictReader(f):
            groups[key(row)].append(row)
new = defaultdict(list)
for path in Path('results').glob('*/*/*.txt'):
    row = dict(word.split('=', 1) for word in path.read_text().split())
    if 'final_max_error' not in row:
        continue
    row['cluster'] = path.parent.parent.name
    new[key(row)].append(row)
for k, rows in new.items():
    if sorted(int(r['repeat']) for r in rows) == [1, 2, 3, 4, 5]:
        groups[k] = rows
    else:
        print('Нет пяти повторов:', k)


cpu, gpu = {}, {}
for (cluster, n, steps, length, variant, p, t), rows in groups.items():
    assert len(rows) == 5
    assert len({r['dt'] for r in rows}) == 1
    result = dict(N=n, steps=steps, length=length, variant=variant, processes=p, threads=t,
                  workers=p*t, gpus=int(rows[0].get('gpus') or 0), dt=rows[0]['dt'])
    for field in timers:
        values = [D(r[field]) for r in rows if r.get(field)]
        result[field] = sorted(values)[2] if len(values) == 5 else None
    result['time_seconds'] = result['time_ns'] / ns
    result['final_max_error'] = max(D(r['final_max_error']) for r in rows)
    result['gpu_bytes_per_rank'] = int(rows[0].get('gpu_bytes_per_rank') or 0)
    result['gpu_total_bytes'] = int(rows[0].get('gpu_total_bytes') or 0)
    if cluster == 'skvorets':
        cpu[n, length, variant, p*t] = result
    else:
        gpu[n, steps, length, variant] = result
for (n, length, variant, w), row in cpu.items():
    row['speedup'] = cpu[n, length, 'seq', 1]['time_ns'] / row['time_ns']
    row['efficiency'] = row['speedup'] / w
for (n, steps, length, variant), row in gpu.items():
    base = gpu.get((n, steps, length, 'seq'))
    row['speedup'] = base['time_ns'] / row['time_ns'] if base else None
    row['efficiency'] = row['speedup'] / (row['gpus'] or row['workers']) if base else None
for filename, data in [('cpu', cpu), ('polus', gpu)]:
    rows = list(data.values())
    with open(f'data/{filename}_summary.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


Path('figures').mkdir(exist_ok=True)
Path('tables').mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})


def save(name):
    plt.savefig(f'figures/{name}.pdf', bbox_inches='tight')
    plt.savefig(f'figures/{name}.png', dpi=160, bbox_inches='tight')
    plt.close()


stages = {'omp': ['seq', 'omp', 'collapse'], 'mpi': ['seq', 'mpi'], 'omp_mpi': ['seq', 'mpi', 'hybrid']}
for stage, variants in stages.items():
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 8.2))
    for i, n in enumerate([128, 256, 512]):
        for j, length in enumerate(['1', 'pi']):
            ax = axes[i, j]
            for variant in variants:
                xs = points[variant]
                ys = [float(cpu[n, length, variant, w]['time_seconds']) for w in xs]
                if variant == 'seq':
                    ax.axhline(ys[0], color='gray', linestyle='--', label='Seq')
                else:
                    ax.plot(xs, ys, '.-', label=names[variant])
            ax.set(title=f"N={n}, L={'π' if length == 'pi' else '1'}",
                   xlabel='Процессы × потоки', ylabel='Время, с', yscale='log')
            ax.set_xticks([1, 32, 80, 140])
            ax.grid(alpha=.25)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=3)
    fig.tight_layout(rect=(0, .04, 1, 1))
    save(stage)


fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
for ax, length in zip(axes, ['1', 'pi']):
    for variant, style in [('baseline', 'o-'), ('cuda_old', 's--')]:
        ax.plot([128, 256, 512], [float(gpu[n, 300, length, variant]['time_seconds']) for n in [128, 256, 512]],
                style, label=names[variant])
    ax.set(title='L=' + ('π' if length == 'pi' else '1'), xlabel='N', ylabel='Время, с', yscale='log')
    ax.set_xticks([128, 256, 512])
    ax.grid(alpha=.25)
    ax.legend()
fig.tight_layout()
save('cuda')


variants = ['mpi_p20', 'omp_t20', 'omp_t160', 'collapse_t20', 'collapse_t160', 'hybrid_p20_t8', 'mpi_cuda_g1', 'mpi_cuda_g2']
labels = ['MPI 20', 'OMP 20', 'OMP 160', 'coll. 20', 'coll. 160', 'MPI+OMP\n20x8', 'GPU 1', 'GPU 2']
for field, ylabel in [('speedup', 'S = Tseq / T'), ('efficiency', 'E = S / R')]:
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, n in zip(axes, [864, 1088]):
        selected = [(v, label) for v, label in zip(variants, labels) if (n, 10, '1', v) in gpu]
        for length, dx, label in [('1', -.18, 'L=1'), ('pi', .18, 'L=π')]:
            ax.bar([i+dx for i in range(len(selected))], [float(gpu[n, 10, length, v][field]) for v, _ in selected],
                   .36, label=label)
        ax.set(title=f'N={n}', ylabel=ylabel, yscale='log')
        ax.set_xticks(range(len(selected)), [label for _, label in selected], rotation=50, ha='right', fontsize=8)
        ax.axhline(1, color='gray', linestyle=':')
        ax.grid(axis='y', alpha=.25)
        ax.legend()
    fig.tight_layout()
    save(field)


def table(name, headers, rows):
    def text(value):
        return str(value).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')
    style = r'{\fontsize{7}{9}\selectfont\setlength{\tabcolsep}{2pt}' if len(headers) > 10 else r'{\fontsize{8}{10}\selectfont\setlength{\tabcolsep}{3pt}'
    lines = [style,
             r'\begin{longtable}{' + 'l'*len(headers) + '}',
             r'\toprule', ' & '.join(headers) + r'\\\midrule\endhead']
    lines += [' & '.join(text(v) for v in row) + r'\\' for row in rows]
    lines += [r'\bottomrule\end{longtable}}']
    Path(f'tables/{name}.tex').write_text('\n'.join(lines) + '\n')


for stage, selected in stages.items():
    errors = []
    for n in [128, 256, 512]:
        rows = []
        for variant in selected:
            for w in points[variant]:
                a, b = [cpu[n, length, variant, w] for length in ['1', 'pi']]
                rows.append([names[variant], a['processes'], a['threads'],
                             f"{a['time_seconds']:.9f}", f"{a['speedup']:.3f}", f"{a['efficiency']:.3f}", f"{a['final_max_error']:.3E}",
                             f"{b['time_seconds']:.9f}", f"{b['speedup']:.3f}", f"{b['efficiency']:.3f}", f"{b['final_max_error']:.3E}"])
        table(f'{stage}_{n}', ['Версия', '$p$', '$q$', '$T_1$, с', '$S_1$', '$E_1$', r'$\delta_1$', r'$T_\pi$, с', r'$S_\pi$', r'$E_\pi$', r'$\delta_\pi$'], rows)
        for length in ['1', 'pi']:
            es = [r['final_max_error'] for k, r in cpu.items() if k[:2] == (n, length) and k[2] in selected]
            errors.append([n, length, f'{max(es):.3E}', f'{max(es)-min(es):.3E}'])
    table(stage+'_errors', ['N', 'L', r'$\delta$', r'$\max\delta-\min\delta$'], errors)


rows, small = [], []
for n in [128, 256, 512]:
    for length in ['1', 'pi']:
        a, b, c, d = [gpu[n, 300, length, v] for v in ['baseline', 'cuda_old', 'mpi_cuda_g1', 'mpi_cuda_g2']]
        rows.append([n, length, f"{a['time_seconds']:.9f}", f"{b['time_seconds']:.9f}", f"{a['final_max_error']:.3E}"])
        small.append([n, length, f"{a['time_seconds']:.9f}", f"{c['time_seconds']:.9f}", f"{d['time_seconds']:.9f}", f"{d['final_max_error']:.3E}"])
table('cuda_times', ['N', 'L', 'CUDA прежняя, с', 'CUDA повтор, с', r'$\delta$'], rows)
table('gpu_small', ['N', 'L', 'CUDA прежняя, с', 'MPI+CUDA 1, с', 'MPI+CUDA 2, с', r'$\delta$'], small)
for n in [864, 1088]:
    rows = []
    for (nn, steps, length, variant), r in gpu.items():
        if (nn, steps) != (n, 10):
            continue
        full = f"{r['total_ns']/ns:.6f}" if r['total_ns'] is not None else '---'
        rows.append([length, names[variant], f"{r['time_seconds']:.9f}", full,
                     f"{r['speedup']:.3f}", f"{r['efficiency']:.3f}", f"{r['final_max_error']:.3E}"])
    table(f'gpu_big_{n}', ['L', 'Версия', '$T$, с', r'$T_{\rm full}$, с', '$S$', '$E$', r'$\delta$'], rows)
rows = []
for n, variant in [(864, 'mpi_cuda_g1'), (1088, 'mpi_cuda_g2')]:
    r = gpu[n, 10, '1', variant]
    rows.append([n, r['gpus'], f"{D(r['gpu_bytes_per_rank'])/D(2**30):.3f}",
                 f"{100*D(r['gpu_bytes_per_rank'])/D(r['gpu_total_bytes']):.1f}%"])
table('gpu_memory', ['N', 'GPU', 'Поля на GPU, GiB', 'Доля памяти GPU'], rows)
rows = []
for n in [864, 1088]:
    for length in ['1', 'pi']:
        yes, no = [gpu[n, 10, length, v] for v in ['mpi_cuda_g2', 'mpi_cuda_g2_serial']]
        rows.append([n, length, f"{no['time_seconds']:.9f}", f"{yes['time_seconds']:.9f}",
                     f"{no['time_ns']/yes['time_ns']:.3f}", f"{yes['mpi_wait_ns']/ns:.9f}"])
table('gpu_overlap', ['N', 'L', 'Без перекрытия, с', 'С перекрытием, с', 'Отношение', 'MPI Wait, с'], rows)
phases = [
    (['init_ns', 'mpi_init_ns', 'mpi_post_ns', 'mpi_wait_ns', 'mpi_collective_ns', 'cleanup_ns', 'finalize_ns'],
     ['Init', 'MPI init', 'Post', 'Wait', 'Collect.', 'Free', 'Finalize']),
    (['zero_ns', 'init_loop_ns', 'inner_ns', 'boundary_ns', 'pack_ns', 'unpack_ns', 'error_loop_ns'],
     ['Zero', 'Init loop', 'Inner', 'Boundary', 'Pack', 'Unpack', 'Error']),
    (['h2d_init_ns', 'd2h_steps_ns', 'h2d_steps_ns', 'd2h_final_ns'],
     ['H2D init', 'D2H steps', 'H2D steps', 'D2H final'])
]
for number, (fields, headers) in enumerate(phases):
    rows = []
    for (n, steps, length, variant), r in gpu.items():
        if r['init_ns'] is None or (number == 2 and not variant.startswith('mpi_cuda')):
            continue
        name = names[variant].replace('MPI+CUDA ', 'G').replace('MPI+OMP ', 'H').replace('collapse ', 'C').replace('OMP ', 'O').replace('MPI ', 'M')
        rows.append([n, length, name, *(f"{r[f]/D(10**6):.3f}" for f in fields)])
    table(f'gpu_phase_{number}', ['N', 'L', 'Версия', *headers], rows)
print('Графики и таблицы сохранены')

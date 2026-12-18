import os
import sys
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/wave-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.colors import Normalize
import numpy as np


os.chdir(Path(__file__).resolve().parent)
variant = sys.argv[1] if len(sys.argv) > 1 else 'seq'
kind = sys.argv[2] if len(sys.argv) > 2 else 'solution'
sources = {'seq': 'seq', 'omp': 'omp', 'ompcollapse': 'collapse', 'mpi': 'mpi',
           'mpi+omp': 'mpi', 'cuda': 'cuda', 'cuda+mpi': 'cuda'}
with np.load('data/movies/' + sources[variant] + '.npz') as f:
    data = f[kind]
    lengths = f['lengths']
    n = int(f['n'])
if variant in ['mpi+omp', 'cuda+mpi']:
    print('Используется сохранённый расчёт ' + sources[variant])
steps = data.shape[1]
maximum = float(data.max()) if kind == 'error' else 1
norm = Normalize(0, max(maximum, 1e-30)) if kind == 'error' else Normalize(-1, 1)
cmap = plt.get_cmap('hot' if kind == 'error' else 'RdBu_r')
coords = np.empty(16)
coords[::2] = (np.arange(8)+.07)/8
coords[1::2] = (np.arange(8)+.93)/8
x, y, z = np.meshgrid(coords, coords, coords, indexing='ij')
filled = np.zeros((15, 15, 15), dtype=bool)
filled[::2, ::2, ::2] = True
fig = plt.figure(figsize=(10.5 if len(lengths) == 2 else 5.5, 5))
faces = []
for i, length in enumerate(lengths):
    ax = fig.add_subplot(1, len(lengths), i+1, projection='3d')
    ax.set_box_aspect((1, 1, 1))
    ax.set(xlim=(0, 1), ylim=(0, 1), zlim=(0, 1), title='L=' + ('π' if length == 'pi' else '1'),
           xlabel='x/L', ylabel='y/L', zlabel='z/L')
    ax.view_init(elev=23, azim=-55)
    ax.grid(False)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_ticks([0, .5, 1])
        axis.pane.fill = False
    colors = np.zeros(filled.shape + (4,))
    colors[::2, ::2, ::2] = cmap(norm(data[i, 0]))
    boxes = ax.voxels(x, y, z, filled, facecolors=colors, edgecolor=None, shade=False)
    faces.append([(face, (a//2, b//2, c//2)) for (a, b, c), face in boxes.items()])
label = '|e|' if kind == 'error' else 'u'
title = fig.suptitle('')
fig.subplots_adjust(left=0, right=.86, top=.88, bottom=.08, wspace=.02)
bar = fig.add_axes((.91, .2, .02, .55))
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar, label=label)
Path('mov').mkdir(exist_ok=True)
filename = 'mov/' + variant + ('_error' if kind == 'error' else '') + '.gif'
writer = PillowWriter(fps=10)
with writer.saving(fig, filename, dpi=90):
    for step in range(steps):
        for i, boxes in enumerate(faces):
            values = data[i, step]
            colors = cmap(norm(values))
            colors[..., 3] = np.clip(.8*(np.abs(values)/max(maximum, 1e-30))**1.4, 0, .8)
            for face, index in boxes:
                face.set_facecolor(colors[index])
        title.set_text(f'{sources[variant]} · N={n} · {label} · {step+1}/{steps}')
        writer.grab_frame()
plt.close(fig)
print(filename)

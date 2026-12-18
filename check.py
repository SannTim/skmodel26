#!/usr/bin/env python3
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent


def run(variant, processes, threads, n, steps, lengths, extra=()):
    with tempfile.TemporaryDirectory(prefix='wave-check-') as directory:
        env = os.environ.copy()
        env['WAVE_CHECK_DIR'] = directory
        env['OMP_NUM_THREADS'] = str(threads)
        env['OMP_DYNAMIC'] = 'FALSE'
        command = ['./bin/wave_' + variant + '_check', str(n), str(steps)] + lengths + list(extra)
        if variant in ('mpi', 'hybrid', 'mpi_cuda'):
            command = ['mpirun', '-np', str(processes)] + command
        process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, universal_newlines=True)
        try:
            output, errors = process.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise
        if process.returncode:
            raise RuntimeError(errors or output)
        row = dict(word.split('=', 1) for word in output.split())
        values = {}
        for path in Path(directory).glob('rank_*.txt'):
            with path.open() as stream:
                for line in stream:
                    i, j, k, value = line.split()
                    key = (int(i), int(j), int(k))
                    if key in values:
                        raise ValueError('Duplicate point')
                    values[key] = float(value)
        expected_count = n * (n - 1)**2 if variant in ('mpi', 'hybrid') else n * (n + 1)**2
        if len(values) != expected_count:
            raise ValueError('Missing grid points')
        if int(row['time_ns']) <= 0 or int(row['total_ns']) < int(row['time_ns']):
            raise ValueError('Invalid timing')
        return row, values


def main():
    mode = sys.argv[1]
    cases = [(4, 1, ['1'] * 3), (4, 2, ['1'] * 3), (4, 300, ['1'] * 3),
             (17, 20, ['pi'] * 3), (35, 20, ['1', '2', '3'])]
    variants = [('omp', 1, 2, ()), ('omp_collapse', 1, 2, ()),
                ('mpi', 4, 1, ()), ('hybrid', 4, 2, ())] if mode == 'cpu' else [
                    ('mpi_cuda', int(mode[-1]), 1, ()),
                    ('mpi_cuda', int(mode[-1]), 1, ('--no-overlap',))]
    for n, steps, lengths in cases:
        reference, expected = run('seq', 1, 1, n, steps, lengths)
        lengths_float = [math.pi if v == 'pi' else float(v) for v in lengths]
        dt = float(reference['dt'])
        cx, cy, cz = [(dt * n / v)**2 for v in lengths_float]
        eigenvalue = 4 * (cx * math.sin(math.pi / n)**2 +
                         (cy + cz) * math.sin(math.pi / (2 * n))**2)
        previous, current = 1.0, 1.0 - eigenvalue / 2
        for step in range(2, steps + 1):
            previous, current = current, (2 - eigenvalue) * current - previous
        for (i, j, k), value in expected.items():
            exact_discrete = math.sin(2 * math.pi * i / n) * math.sin(math.pi * j / n) * math.sin(math.pi * k / n) * current
            if not math.isfinite(value) or abs(value - exact_discrete) > 2e-12:
                raise ValueError('Sequential stencil differs from the discrete eigenmode')
        for variant, processes, threads, extra in variants:
            row, actual = run(variant, processes, threads, n, steps, lengths, extra)
            difference = max(abs(value - expected[key]) for key, value in actual.items())
            if any(not math.isfinite(v) for v in actual.values()) or difference > 2e-12:
                raise ValueError('Field mismatch: ' + variant)
            if abs(float(row['final_max_error']) - float(reference['final_max_error'])) > 2e-12:
                raise ValueError('Error norm mismatch: ' + variant)
            print('OK {} p={} t={} N={} steps={} overlap={} max_diff={:.3e}'.format(
                variant, processes, threads, n, steps, not extra, difference), flush=True)


if __name__ == '__main__':
    main()

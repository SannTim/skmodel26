#define _POSIX_C_SOURCE 200809L


#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef PROFILE_H
#define PROFILE_H


#include <inttypes.h>
#include <stdio.h>
#include <time.h>


enum {
    INIT, MPI_INIT, ZERO, INIT_LOOP, INNER, BOUNDARY, PACK, UNPACK, ERROR_LOOP,
    H2D_INIT, D2H_STEPS, H2D_STEPS, D2H_FINAL, MPI_POST, MPI_WAIT,
    MPI_COLLECTIVE, CLEANUP, PROFILE_COUNT
};
static int64_t profile[PROFILE_COUNT];
static const char *profile_names[PROFILE_COUNT] = {
    "init_ns", "mpi_init_ns", "zero_ns", "init_loop_ns", "inner_ns",
    "boundary_ns", "pack_ns", "unpack_ns", "error_loop_ns",
    "h2d_init_ns", "d2h_steps_ns", "h2d_steps_ns", "d2h_final_ns",
    "mpi_post_ns", "mpi_wait_ns", "mpi_collective_ns", "cleanup_ns"
};


static int64_t stamp(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (int64_t)now.tv_sec * INT64_C(1000000000) + now.tv_nsec;
}


#define TIME_MPI(field, call) do { \
    int64_t mpi_started = stamp(); \
    call; \
    profile[field] += stamp() - mpi_started; \
} while (0)


static void print_profile(int64_t total, int64_t finalize)
{
    printf("total_ns=%" PRId64 "\nfinalize_ns=%" PRId64 "\n", total, finalize);
    for (int i = 0; i < PROFILE_COUNT; ++i)
        printf("%s=%" PRId64 "\n", profile_names[i], profile[i]);
}


#endif


#define BLOCK 16
#define BILLION INT64_C(1000000000)


enum {
    ERROR_ARGUMENTS = 1,
    ERROR_NUMERIC_RANGE = 2,
    ERROR_TIME_STEP = 3,
    ERROR_GRID_SIZE = 4,
    ERROR_MEMORY = 5,
    ERROR_FILE_OPEN = 7,
    ERROR_FILE_WRITE = 8,
    ERROR_TIMER = 10
};


static void fail(int code, const char *message)
{
    fprintf(stderr, "Error %d: %s\n", code, message);
    exit(code);
}


static struct timespec wall_time(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
        fail(ERROR_TIMER, "Cannot read monotonic clock.");
    return now;
}


static int64_t nanoseconds(struct timespec start, struct timespec end)
{
    return (int64_t)(end.tv_sec - start.tv_sec) * BILLION + end.tv_nsec - start.tv_nsec;
}


static int integer(const char *text, int minimum)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno || end == text || *end || value < minimum || value > INT_MAX / 2)
        fail(ERROR_ARGUMENTS, "Invalid integer argument.");
    return (int)value;
}


static double number(const char *text, int allow_zero)
{
    if (strcmp(text, "pi") == 0)
        return acos(-1.0);


    char *end;
    errno = 0;
    double value = strtod(text, &end);
    if (errno || end == text || *end || !isfinite(value) || value < 0.0 ||
        (!allow_zero && value == 0.0))
        fail(ERROR_ARGUMENTS, "Invalid real argument.");
    return value;
}


static void *allocate(size_t count, size_t size)
{
    if (count > SIZE_MAX / size)
        fail(ERROR_GRID_SIZE, "Array is too large.");


    void *memory = malloc(count * size);
    if (!memory)
        fail(ERROR_MEMORY, "Not enough memory.");
    return memory;
}


int main(int argc, char **argv)
{
    int64_t total_started = stamp();


    if (argc > 7) {
        fprintf(stderr, "Usage: %s [N [steps [Lx [Ly [Lz [dt]]]]]]\n", argv[0]);
        return ERROR_ARGUMENTS;
    }


    int n = argc > 1 ? integer(argv[1], 4) : 128;
    int steps = argc > 2 ? integer(argv[2], 1) : 300;
    double lx = argc > 3 ? number(argv[3], 0) : 1.0;
    double ly = argc > 4 ? number(argv[4], 0) : lx;
    double lz = argc > 5 ? number(argv[5], 0) : lx;
    double dt = argc > 6 ? number(argv[6], 1) : 0.0;


    const double pi = acos(-1.0);
    double ix = n / lx, iy = n / ly, iz = n / lz;
    double dt_limit = 1.0 / sqrt(ix * ix + iy * iy + iz * iz);
    if (!isfinite(dt_limit) || dt_limit <= 0.0)
        fail(ERROR_NUMERIC_RANGE, "Lengths are outside the supported numeric range.");
    if (dt == 0.0)
        dt = 0.5 * dt_limit;
    if (dt > dt_limit)
        fail(ERROR_TIME_STEP, "Time step exceeds the stability limit.");


    double cx = (dt * ix) * (dt * ix);
    double cy = (dt * iy) * (dt * iy);
    double cz = (dt * iz) * (dt * iz);
    double omega = pi * sqrt(4.0 / lx / lx + 1.0 / ly / ly + 1.0 / lz / lz);
    if (!isfinite(omega * (steps * dt)))
        fail(ERROR_NUMERIC_RANGE, "Simulation time is outside the supported numeric range.");


    size_t side = (size_t)n + 1;
    if (side > SIZE_MAX / side || (size_t)n > SIZE_MAX / (side * side))
        fail(ERROR_GRID_SIZE, "Grid is too large.");
    size_t plane = side * side, count = (size_t)n * plane;


    double *previous = allocate(count, sizeof(double));
    double *current = allocate(count, sizeof(double));
    double *next = allocate(count, sizeof(double));
    double *sx = allocate(side, sizeof(double));
    double *s = allocate(side, sizeof(double));
    for (int i = 0; i <= n; ++i) {
        sx[i] = i == n ? 0.0 : sin(2.0 * pi * i / n);
        s[i] = i == 0 || i == n ? 0.0 : sin(pi * i / n);
    }


    int threads = 1;
    int64_t elapsed = 0;
    struct timespec started = {0, 0}, finished = {0, 0}, resolution;
    if (clock_getres(CLOCK_MONOTONIC, &resolution) != 0)
        fail(ERROR_TIMER, "Cannot read clock resolution.");


    int64_t init_loop_started = stamp(), loop_started = 0;


    #pragma omp parallel
    {
        #pragma omp single
        {
            threads = omp_get_num_threads();

        }


        #pragma omp for
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= n; ++j) {
                for (int k = 0; k <= n; ++k) {
                    size_t p = (size_t)i * plane + (size_t)j * side + k;
                    current[p] = sx[i] * s[j] * s[k];
                    previous[p] = next[p] = 0.0;
                }
            }
        }


        #pragma omp master
        {
            profile[INIT_LOOP] = stamp() - init_loop_started;
            profile[INIT] = stamp() - total_started;
            started = wall_time();
        }
        #pragma omp barrier


        for (int step = 1; step <= steps; ++step) {
            #pragma omp master
            loop_started = stamp();
            #pragma omp barrier


            double weight = step == 1 ? 0.5 : 1.0;


            #pragma omp for collapse(3)
            for (int bi = 0; bi < n; bi += BLOCK) {
                for (int bj = 1; bj < n; bj += BLOCK) {
                    for (int bk = 1; bk < n; bk += BLOCK) {
                        int imax = bi + BLOCK < n ? bi + BLOCK : n;
                        int jmax = bj + BLOCK < n ? bj + BLOCK : n;
                        int kmax = bk + BLOCK < n ? bk + BLOCK : n;


                        for (int i = bi; i < imax; ++i) {
                            int left = i == 0 ? n - 1 : i - 1;
                            int right = i == n - 1 ? 0 : i + 1;


                            for (int j = bj; j < jmax; ++j) {
                                for (int k = bk; k < kmax; ++k) {
                                    size_t offset = (size_t)j * side + k;
                                    size_t p = (size_t)i * plane + offset;
                                    double value = current[p];
                                    double lap =
                                        cx * (current[(size_t)left * plane + offset] -
                                              2.0 * value + current[(size_t)right * plane + offset]) +
                                        cy * (current[p - side] - 2.0 * value + current[p + side]) +
                                        cz * (current[p - 1] - 2.0 * value + current[p + 1]);
                                    next[p] = (step == 1 ? value : 2.0 * value - previous[p]) + weight * lap;
                                }
                            }
                        }
                    }
                }
            }


            #pragma omp single
            {
                profile[INNER] += stamp() - loop_started;
                double *temporary = previous;
                previous = current;
                current = next;
                next = temporary;


            }
        }


        #pragma omp master
        {
            finished = wall_time();
        }
    }


    elapsed += nanoseconds(started, finished);
    if (elapsed < 0)
        fail(ERROR_TIMER, "Clock moved backwards.");
    int64_t error_started = stamp();
    double final_error = 0.0;
    double factor = cos(omega * (steps * dt));
    #pragma omp parallel for reduction(max:final_error)
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= n; ++j) {
            for (int k = 0; k <= n; ++k) {
                size_t p = (size_t)i * plane + (size_t)j * side + k;
                double error = fabs(current[p] - sx[i] * s[j] * s[k] * factor);
                if (error > final_error)
                    final_error = error;
            }
        }
    }


    profile[ERROR_LOOP] = stamp() - error_started;


#ifdef CHECK
    const char *directory = getenv("WAVE_CHECK_DIR");
    if (directory) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/rank_0.txt", directory);
        FILE *file = fopen(path, "w");
        if (!file)
            fail(ERROR_FILE_OPEN, "Cannot open check file.");
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= n; ++j)
                for (int k = 0; k <= n; ++k)
                    fprintf(file, "%d %d %d %.17g\n", i, j, k,
                            current[(size_t)i * plane + (size_t)j * side + k]);
        fclose(file);
    }
#endif


    int64_t cleanup_started = stamp();
    free(previous);
    free(current);
    free(next);
    free(sx);
    free(s);
    profile[CLEANUP] = stamp() - cleanup_started;
    int64_t total = stamp() - total_started;


    printf("format=5 backend=omp_collapse cluster=polus clock=CLOCK_MONOTONIC\n");
    printf("N=%d steps=%d threads=%d processes=1\n", n, steps, threads);
    printf("Lx=%.17g Ly=%.17g Lz=%.17g dt=%.17g\n", lx, ly, lz, dt);
    printf("clock_resolution_ns=%" PRId64 "\n", (int64_t)resolution.tv_sec * BILLION + resolution.tv_nsec);
    printf("time_ns=%" PRId64 "\n", elapsed);
    printf("time_seconds=%" PRId64 ".%09" PRId64 "\n", elapsed / BILLION, elapsed % BILLION);
    printf("final_max_error=%.17g\n", final_error);


    printf("timer_scope=steps_with_launch_and_sync includes_transfers=0\n");
    print_profile(total, 0);
    return 0;
}

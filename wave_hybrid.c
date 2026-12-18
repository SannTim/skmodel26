#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <mpi.h>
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
    ERROR_TIMER = 10,
    ERROR_THREADS = 11
};


static void fail(int code, const char *message)
{
    fprintf(stderr, "Error %d: %s\n", code, message);
    MPI_Abort(MPI_COMM_WORLD, code);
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
    int provided;
    TIME_MPI(MPI_INIT, MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided));
    if (provided < MPI_THREAD_FUNNELED)
        fail(ERROR_THREADS, "MPI thread support is insufficient.");
    omp_set_dynamic(0);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);


    if (argc > 7) {
        fprintf(stderr, "Usage: %s [N [steps [Lx [Ly [Lz [dt]]]]]]\n", argv[0]);
        MPI_Finalize();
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


    int dims[3] = {0, 0, 0}, periods[3] = {1, 0, 0}, coords[3];
    int whole[3] = {n, n - 1, n - 1}, begin[3], length[3], lower[3], upper[3];
    MPI_Comm comm;
    MPI_Dims_create(processes, 3, dims);
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &comm);
    MPI_Cart_coords(comm, rank, 3, coords);
    for (int axis = 0; axis < 3; ++axis) {
        if (dims[axis] > whole[axis])
            fail(ERROR_GRID_SIZE, "Too many processes for this grid.");
        int first = (int)((int64_t)whole[axis] * coords[axis] / dims[axis]);
        int last = (int)((int64_t)whole[axis] * (coords[axis] + 1) / dims[axis]);
        begin[axis] = first + (axis != 0);
        length[axis] = last - first;
        MPI_Cart_shift(comm, axis, 1, &lower[axis], &upper[axis]);
    }
    int nx = length[0], ny = length[1], nz = length[2];


    size_t global_side = (size_t)n + 1;
    if (global_side > SIZE_MAX / global_side ||
        (size_t)n > SIZE_MAX / (global_side * global_side))
        fail(ERROR_GRID_SIZE, "Grid is too large.");
    size_t side = (size_t)nz + 2;
    if ((size_t)(ny + 2) > SIZE_MAX / side ||
        (size_t)(nx + 2) > SIZE_MAX / ((size_t)(ny + 2) * side))
        fail(ERROR_GRID_SIZE, "Local grid is too large.");
    size_t plane = (size_t)(ny + 2) * side, count = (size_t)(nx + 2) * plane;


    size_t block_count = (size_t)nx * ny * nz;
    if (block_count > INT_MAX)
        fail(ERROR_GRID_SIZE, "MPI block is too large.");
    double *send_x0 = allocate((size_t)ny * nz, sizeof(double));
    double *send_x1 = allocate((size_t)ny * nz, sizeof(double));
    double *send_y0 = allocate((size_t)nx * nz, sizeof(double));
    double *send_y1 = allocate((size_t)nx * nz, sizeof(double));
    double *send_z0 = allocate((size_t)nx * ny, sizeof(double));
    double *send_z1 = allocate((size_t)nx * ny, sizeof(double));
    double *recv_x0 = allocate((size_t)ny * nz, sizeof(double));
    double *recv_x1 = allocate((size_t)ny * nz, sizeof(double));
    double *recv_y0 = allocate((size_t)nx * nz, sizeof(double));
    double *recv_y1 = allocate((size_t)nx * nz, sizeof(double));
    double *recv_z0 = allocate((size_t)nx * ny, sizeof(double));
    double *recv_z1 = allocate((size_t)nx * ny, sizeof(double));
    memset(recv_y0, 0, (size_t)nx * nz * sizeof(double));
    memset(recv_y1, 0, (size_t)nx * nz * sizeof(double));
    memset(recv_z0, 0, (size_t)nx * ny * sizeof(double));
    memset(recv_z1, 0, (size_t)nx * ny * sizeof(double));


    MPI_Request send_x0_request = MPI_REQUEST_NULL, send_x1_request = MPI_REQUEST_NULL;
    MPI_Request send_y0_request = MPI_REQUEST_NULL, send_y1_request = MPI_REQUEST_NULL;
    MPI_Request send_z0_request = MPI_REQUEST_NULL, send_z1_request = MPI_REQUEST_NULL;


    double *previous = allocate(count, sizeof(double));
    double *current = allocate(count, sizeof(double));
    double *next = allocate(count, sizeof(double));
    double *sx = allocate(global_side, sizeof(double));
    double *s = allocate(global_side, sizeof(double));


    for (int i = 0; i <= n; ++i) {
        sx[i] = i == n ? 0.0 : sin(2.0 * pi * i / n);
        s[i] = i == 0 || i == n ? 0.0 : sin(pi * i / n);
    }


    int64_t zero_started = stamp();
    #pragma omp parallel for
    for (size_t p = 0; p < count; ++p)
        previous[p] = current[p] = next[p] = 0.0;


    profile[ZERO] = stamp() - zero_started;


    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp master
        threads = omp_get_num_threads();
    }
    int min_threads, max_threads;
    TIME_MPI(MPI_COLLECTIVE, MPI_Allreduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, comm));
    TIME_MPI(MPI_COLLECTIVE, MPI_Allreduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, comm));
    if (min_threads != max_threads)
        fail(ERROR_THREADS, "Ranks have different OpenMP thread counts.");
    int64_t elapsed = 0;
    struct timespec started = {0, 0}, finished = {0, 0}, resolution;
    if (clock_getres(CLOCK_MONOTONIC, &resolution) != 0)
        fail(ERROR_TIMER, "Cannot read clock resolution.");


    int64_t init_loop_started = stamp();
    {
        #pragma omp parallel for collapse(3)
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                for (int k = 1; k <= nz; ++k) {
                    size_t p = (size_t)i * plane + (size_t)j * side + k;
                    current[p] = sx[begin[0] + i - 1] * s[begin[1] + j - 1] * s[begin[2] + k - 1];
                }
            }
        }


        {
            profile[INIT_LOOP] = stamp() - init_loop_started;
            TIME_MPI(MPI_COLLECTIVE, MPI_Barrier(comm));
            profile[INIT] = stamp() - total_started;
            started = wall_time();
        }


        for (int step = 1; step <= steps; ++step) {
            int64_t loop_started;
            MPI_Request recv_x0_request, recv_x1_request;
            MPI_Request recv_y0_request, recv_y1_request;
            MPI_Request recv_z0_request, recv_z1_request;


            TIME_MPI(MPI_POST, MPI_Irecv(recv_x0, ny * nz, MPI_DOUBLE, lower[0], 1, comm, &recv_x0_request));
            TIME_MPI(MPI_POST, MPI_Irecv(recv_x1, ny * nz, MPI_DOUBLE, upper[0], 0, comm, &recv_x1_request));
            TIME_MPI(MPI_POST, MPI_Irecv(recv_y0, nx * nz, MPI_DOUBLE, lower[1], 3, comm, &recv_y0_request));
            TIME_MPI(MPI_POST, MPI_Irecv(recv_y1, nx * nz, MPI_DOUBLE, upper[1], 2, comm, &recv_y1_request));
            TIME_MPI(MPI_POST, MPI_Irecv(recv_z0, nx * ny, MPI_DOUBLE, lower[2], 5, comm, &recv_z0_request));
            TIME_MPI(MPI_POST, MPI_Irecv(recv_z1, nx * ny, MPI_DOUBLE, upper[2], 4, comm, &recv_z1_request));


            TIME_MPI(MPI_WAIT, MPI_Wait(&send_x0_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int j = 1; j <= ny; ++j) {
                for (int k = 1; k <= nz; ++k) {
                    int q = (j - 1) * nz + k - 1;
                    send_x0[q] = current[plane + (size_t)j * side + k];
                }
            }
            profile[PACK] += stamp() - loop_started;
            TIME_MPI(MPI_POST, MPI_Isend(send_x0, ny * nz, MPI_DOUBLE, lower[0], 0, comm, &send_x0_request));


            TIME_MPI(MPI_WAIT, MPI_Wait(&send_x1_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int j = 1; j <= ny; ++j) {
                for (int k = 1; k <= nz; ++k) {
                    int q = (j - 1) * nz + k - 1;
                    send_x1[q] = current[(size_t)nx * plane + (size_t)j * side + k];
                }
            }
            profile[PACK] += stamp() - loop_started;
            TIME_MPI(MPI_POST, MPI_Isend(send_x1, ny * nz, MPI_DOUBLE, upper[0], 1, comm, &send_x1_request));


            TIME_MPI(MPI_WAIT, MPI_Wait(&send_y0_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int i = 1; i <= nx; ++i) {
                for (int k = 1; k <= nz; ++k) {
                    int q = (i - 1) * nz + k - 1;
                    send_y0[q] = current[(size_t)i * plane + side + k];
                }
            }
            profile[PACK] += stamp() - loop_started;
            TIME_MPI(MPI_POST, MPI_Isend(send_y0, nx * nz, MPI_DOUBLE, lower[1], 2, comm, &send_y0_request));


            TIME_MPI(MPI_WAIT, MPI_Wait(&send_y1_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int i = 1; i <= nx; ++i) {
                for (int k = 1; k <= nz; ++k) {
                    int q = (i - 1) * nz + k - 1;
                    send_y1[q] = current[(size_t)i * plane + (size_t)ny * side + k];
                }
            }
            profile[PACK] += stamp() - loop_started;
            TIME_MPI(MPI_POST, MPI_Isend(send_y1, nx * nz, MPI_DOUBLE, upper[1], 3, comm, &send_y1_request));


            TIME_MPI(MPI_WAIT, MPI_Wait(&send_z0_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int i = 1; i <= nx; ++i) {
                for (int j = 1; j <= ny; ++j) {
                    int q = (i - 1) * ny + j - 1;
                    send_z0[q] = current[(size_t)i * plane + (size_t)j * side + 1];
                }
            }
            profile[PACK] += stamp() - loop_started;
            TIME_MPI(MPI_POST, MPI_Isend(send_z0, nx * ny, MPI_DOUBLE, lower[2], 4, comm, &send_z0_request));


            TIME_MPI(MPI_WAIT, MPI_Wait(&send_z1_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int i = 1; i <= nx; ++i) {
                for (int j = 1; j <= ny; ++j) {
                    int q = (i - 1) * ny + j - 1;
                    send_z1[q] = current[(size_t)i * plane + (size_t)j * side + nz];
                }
            }
            profile[PACK] += stamp() - loop_started;
            TIME_MPI(MPI_POST, MPI_Isend(send_z1, nx * ny, MPI_DOUBLE, upper[2], 5, comm, &send_z1_request));


            double weight = step == 1 ? 0.5 : 1.0;
            loop_started = stamp();
            #pragma omp parallel for collapse(3)
            for (int bi = 2; bi < nx; bi += BLOCK) {
                for (int bj = 2; bj < ny; bj += BLOCK) {
                    for (int bk = 2; bk < nz; bk += BLOCK) {
                        int imax = bi + BLOCK < nx ? bi + BLOCK : nx;
                        int jmax = bj + BLOCK < ny ? bj + BLOCK : ny;
                        int kmax = bk + BLOCK < nz ? bk + BLOCK : nz;


                        for (int i = bi; i < imax; ++i) {
                            int left = i - 1;
                            int right = i + 1;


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


            profile[INNER] += stamp() - loop_started;


            TIME_MPI(MPI_WAIT, MPI_Wait(&recv_x0_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int j = 1; j <= ny; ++j) {
                for (int k = 1; k <= nz; ++k) {
                    int q = (j - 1) * nz + k - 1;
                    current[(size_t)j * side + k] = recv_x0[q];
                }
            }
            profile[UNPACK] += stamp() - loop_started;


            TIME_MPI(MPI_WAIT, MPI_Wait(&recv_x1_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int j = 1; j <= ny; ++j) {
                for (int k = 1; k <= nz; ++k) {
                    int q = (j - 1) * nz + k - 1;
                    current[(size_t)(nx + 1) * plane + (size_t)j * side + k] = recv_x1[q];
                }
            }
            profile[UNPACK] += stamp() - loop_started;


            TIME_MPI(MPI_WAIT, MPI_Wait(&recv_y0_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int i = 1; i <= nx; ++i) {
                for (int k = 1; k <= nz; ++k) {
                    int q = (i - 1) * nz + k - 1;
                    current[(size_t)i * plane + k] = recv_y0[q];
                }
            }
            profile[UNPACK] += stamp() - loop_started;


            TIME_MPI(MPI_WAIT, MPI_Wait(&recv_y1_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int i = 1; i <= nx; ++i) {
                for (int k = 1; k <= nz; ++k) {
                    int q = (i - 1) * nz + k - 1;
                    current[(size_t)i * plane + (size_t)(ny + 1) * side + k] = recv_y1[q];
                }
            }
            profile[UNPACK] += stamp() - loop_started;


            TIME_MPI(MPI_WAIT, MPI_Wait(&recv_z0_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int i = 1; i <= nx; ++i) {
                for (int j = 1; j <= ny; ++j) {
                    int q = (i - 1) * ny + j - 1;
                    current[(size_t)i * plane + (size_t)j * side] = recv_z0[q];
                }
            }
            profile[UNPACK] += stamp() - loop_started;


            TIME_MPI(MPI_WAIT, MPI_Wait(&recv_z1_request, MPI_STATUS_IGNORE));
            loop_started = stamp();
            for (int i = 1; i <= nx; ++i) {
                for (int j = 1; j <= ny; ++j) {
                    int q = (i - 1) * ny + j - 1;
                    current[(size_t)i * plane + (size_t)j * side + nz + 1] = recv_z1[q];
                }
            }
            profile[UNPACK] += stamp() - loop_started;


            loop_started = stamp();
            #pragma omp parallel for collapse(3)
            for (int bi = 1; bi <= nx; bi += BLOCK) {
                for (int bj = 1; bj <= ny; bj += BLOCK) {
                    for (int bk = 1; bk <= nz; bk += BLOCK) {
                        int imax = bi + BLOCK < nx + 1 ? bi + BLOCK : nx + 1;
                        int jmax = bj + BLOCK < ny + 1 ? bj + BLOCK : ny + 1;
                        int kmax = bk + BLOCK < nz + 1 ? bk + BLOCK : nz + 1;


                        for (int i = bi; i < imax; ++i) {
                            int left = i - 1;
                            int right = i + 1;


                            for (int j = bj; j < jmax; ++j) {
                                for (int k = bk; k < kmax; ++k) {
                                    if (i > 1 && i < nx && j > 1 && j < ny && k > 1 && k < nz)
                                        continue;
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


            profile[BOUNDARY] += stamp() - loop_started;


            {
                double *temporary = previous;
                previous = current;
                current = next;
                next = temporary;
            }
        }


        {
            TIME_MPI(MPI_WAIT, MPI_Wait(&send_x0_request, MPI_STATUS_IGNORE));
            TIME_MPI(MPI_WAIT, MPI_Wait(&send_x1_request, MPI_STATUS_IGNORE));
            TIME_MPI(MPI_WAIT, MPI_Wait(&send_y0_request, MPI_STATUS_IGNORE));
            TIME_MPI(MPI_WAIT, MPI_Wait(&send_y1_request, MPI_STATUS_IGNORE));
            TIME_MPI(MPI_WAIT, MPI_Wait(&send_z0_request, MPI_STATUS_IGNORE));
            TIME_MPI(MPI_WAIT, MPI_Wait(&send_z1_request, MPI_STATUS_IGNORE));
            finished = wall_time();
        }
    }


    elapsed += nanoseconds(started, finished);
    if (elapsed < 0)
        fail(ERROR_TIMER, "Clock moved backwards.");


    int64_t error_started = stamp();
    double final_error = 0.0;
    double factor = cos(omega * (steps * dt));
    #pragma omp parallel for collapse(3) reduction(max:final_error)
    for (int i = 1; i <= nx; ++i) {
        for (int j = 1; j <= ny; ++j) {
            for (int k = 1; k <= nz; ++k) {
                size_t p = (size_t)i * plane + (size_t)j * side + k;
                double error = fabs(current[p] - sx[begin[0] + i - 1] * s[begin[1] + j - 1] *
                                    s[begin[2] + k - 1] * factor);
                if (error > final_error)
                    final_error = error;
            }
        }
    }


    profile[ERROR_LOOP] = stamp() - error_started;


    int64_t maximum_time = 0, clock_resolution = 0;
    int64_t local_resolution = (int64_t)resolution.tv_sec * BILLION + resolution.tv_nsec;
    double maximum_error = 0.0;
    TIME_MPI(MPI_COLLECTIVE, MPI_Reduce(&elapsed, &maximum_time, 1, MPI_INT64_T, MPI_MAX, 0, comm));
    TIME_MPI(MPI_COLLECTIVE, MPI_Reduce(&local_resolution, &clock_resolution, 1, MPI_INT64_T, MPI_MAX, 0, comm));
    TIME_MPI(MPI_COLLECTIVE, MPI_Reduce(&final_error, &maximum_error, 1, MPI_DOUBLE, MPI_MAX, 0, comm));
    elapsed = maximum_time;
    final_error = maximum_error;


#ifdef CHECK
    const char *directory = getenv("WAVE_CHECK_DIR");
    if (directory) {
        size_t size = strlen(directory) + 64;
        char *path = allocate(size, 1);
        snprintf(path, size, "%s/rank_%d.txt", directory, rank);
        FILE *file = fopen(path, "w");
        free(path);
        if (!file)
            fail(ERROR_FILE_OPEN, "Cannot open check file.");
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                for (int k = 1; k <= nz; ++k) {
                    size_t p = (size_t)i * plane + (size_t)j * side + k;
                    if (fprintf(file, "%d %d %d %.17g\n", begin[0] + i - 1,
                                begin[1] + j - 1, begin[2] + k - 1, current[p]) < 0)
                        fail(ERROR_FILE_WRITE, "Cannot write check value.");
                }
            }
        }
        if (fclose(file) != 0)
            fail(ERROR_FILE_WRITE, "Cannot close check file.");
    }
#endif


    int64_t cleanup_started = stamp();
    free(previous);
    free(current);
    free(next);
    free(sx);
    free(s);
    free(send_x0);
    free(send_x1);
    free(send_y0);
    free(send_y1);
    free(send_z0);
    free(send_z1);
    free(recv_x0);
    free(recv_x1);
    free(recv_y0);
    free(recv_y1);
    free(recv_z0);
    free(recv_z1);
    MPI_Comm_free(&comm);
    profile[CLEANUP] = stamp() - cleanup_started;
    int64_t maxima[PROFILE_COUNT];
    MPI_Reduce(profile, maxima, PROFILE_COUNT, MPI_INT64_T, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0)
        memcpy(profile, maxima, sizeof(profile));
    int64_t finalize_started = stamp();
    MPI_Finalize();
    int64_t finalize = stamp() - finalize_started;
    int64_t total = stamp() - total_started;


    if (rank == 0) {
        printf("format=5 backend=hybrid cluster=polus clock=CLOCK_MONOTONIC\n");
        printf("N=%d steps=%d threads=%d processes=%d\n", n, steps, threads, processes);
        printf("px=%d py=%d pz=%d\n", dims[0], dims[1], dims[2]);
        printf("workers=%d\n", processes * threads);
        printf("Lx=%.17g Ly=%.17g Lz=%.17g dt=%.17g\n", lx, ly, lz, dt);
        printf("clock_resolution_ns=%" PRId64 "\n", clock_resolution);
        printf("time_ns=%" PRId64 "\n", elapsed);
        printf("time_seconds=%" PRId64 ".%09" PRId64 "\n", elapsed / BILLION, elapsed % BILLION);
        printf("final_max_error=%.17g\n", final_error);
    }


    if (rank == 0) {
        printf("timer_scope=steps_with_launch_and_sync includes_transfers=1\n");
        print_profile(total, finalize);
    }
    return 0;
}

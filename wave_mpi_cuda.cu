#include <cuda_runtime.h>
#include <mpi.h>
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
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>


#define BILLION INT64_C(1000000000)


enum {
    ERROR_ARGUMENTS = 1,
    ERROR_NUMERIC_RANGE = 2,
    ERROR_TIME_STEP = 3,
    ERROR_GRID_SIZE = 4,
    ERROR_MEMORY = 5,
    ERROR_CUDA = 6,
    ERROR_FILE_OPEN = 7,
    ERROR_FILE_WRITE = 8,
    ERROR_TIMER = 10,
    ERROR_GPU_NOT_FOUND = 11
};


static void fail(int code, const char *message)
{
    fprintf(stderr, "Error %d: %s\n", code, message);
    MPI_Abort(MPI_COMM_WORLD, code);
    exit(code);
}


static void gpu_check(cudaError_t error)
{
    if (error != cudaSuccess)
        fail(ERROR_CUDA, cudaGetErrorString(error));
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


static double *allocate(size_t count)
{
    if (count > SIZE_MAX / sizeof(double))
        fail(ERROR_GRID_SIZE, "Array is too large.");
    double *memory = (double *)malloc(count * sizeof(double));
    if (!memory)
        fail(ERROR_MEMORY, "Not enough host memory.");
    return memory;
}


struct DeviceTimer {
    cudaEvent_t begin, end;
};


static void make_timer(DeviceTimer *timer)
{
    gpu_check(cudaEventCreate(&timer->begin));
    gpu_check(cudaEventCreate(&timer->end));
}


static int64_t read_timer(DeviceTimer timer)
{
    float milliseconds;
    gpu_check(cudaEventElapsedTime(&milliseconds, timer.begin, timer.end));
    return (int64_t)llround((double)milliseconds * 1000000.0);
}


static void free_timer(DeviceTimer timer)
{
    gpu_check(cudaEventDestroy(timer.begin));
    gpu_check(cudaEventDestroy(timer.end));
}


__global__ void initialize(double *current, const double *sx, const double *s,
                           int n, int nx, int first)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i > nx || j >= n || k >= n)
        return;
    size_t side = (size_t)n + 1;
    size_t p = (size_t)i * side * side + (size_t)j * side + k;
    current[p] = sx[first + i - 1] * s[j] * s[k];
}


__global__ void advance(const double *previous, const double *current, double *next,
                        int n, int nx, int first, int last, int periodic,
                        int step, double cx, double cy, double cz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + first;
    if (i > last || j >= n || k >= n)
        return;
    size_t side = (size_t)n + 1, plane = side * side;
    size_t offset = (size_t)j * side + k;
    size_t p = (size_t)i * plane + offset;
    int left = periodic && i == 1 ? nx : i - 1;
    int right = periodic && i == nx ? 1 : i + 1;
    double value = current[p];
    double lap =
        cx * (current[(size_t)left * plane + offset] -
              2.0 * value + current[(size_t)right * plane + offset]) +
        cy * (current[p - side] - 2.0 * value + current[p + side]) +
        cz * (current[p - 1] - 2.0 * value + current[p + 1]);
    double weight = step == 1 ? 0.5 : 1.0;
    next[p] = (step == 1 ? value : 2.0 * value - previous[p]) + weight * lap;
}


__global__ void errors(const double *current, const double *sx, const double *s,
                       double factor, double *partial, int n, int nx, int first)
{
    int thread = blockIdx.x * blockDim.x + threadIdx.x;
    size_t side = (size_t)n + 1, plane = side * side;
    double maximum = 0.0;
    for (size_t q = thread; q < (size_t)nx * plane; q += blockDim.x * gridDim.x) {
        int i = q / plane, j = q % plane / side, k = q % side;
        double difference = fabs(current[plane + q] - sx[first + i] * s[j] * s[k] * factor);
        maximum = isfinite(difference) ? fmax(maximum, difference) : INFINITY;
    }
    partial[thread] = maximum;
}


int main(int argc, char **argv)
{
    int64_t total_started = stamp();
    TIME_MPI(MPI_INIT, MPI_Init(&argc, &argv));
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    int overlap = 1;
    if (argc > 1 && strcmp(argv[argc - 1], "--no-overlap") == 0) {
        overlap = 0;
        --argc;
    }
    if (argc > 7)
        fail(ERROR_ARGUMENTS, "Usage: wave_mpi_cuda N steps Lx Ly Lz [dt] [--no-overlap]");
    int n = argc > 1 ? integer(argv[1], 4) : 128;
    int steps = argc > 2 ? integer(argv[2], 1) : 300;
    double lx = argc > 3 ? number(argv[3], 0) : 1.0;
    double ly = argc > 4 ? number(argv[4], 0) : lx;
    double lz = argc > 5 ? number(argv[5], 0) : lx;
    double dt = argc > 6 ? number(argv[6], 1) : 0.0;
    double pi = acos(-1.0);
    double ix = n / lx, iy = n / ly, iz = n / lz;
    double dt_limit = 1.0 / sqrt(ix * ix + iy * iy + iz * iz);
    if (dt == 0.0)
        dt = 0.5 * dt_limit;
    if (!(dt > 0.0 && dt <= dt_limit))
        fail(ERROR_TIME_STEP, "Invalid time step.");
    double cx = (dt * ix) * (dt * ix);
    double cy = (dt * iy) * (dt * iy);
    double cz = (dt * iz) * (dt * iz);
    double omega = pi * sqrt(4.0 / lx / lx + 1.0 / ly / ly + 1.0 / lz / lz);


    int first = (int)((int64_t)n * rank / processes);
    int nx = (int)((int64_t)n * (rank + 1) / processes) - first;
    if (nx < 2)
        fail(ERROR_GRID_SIZE, "At least two x planes per rank are required.");
    int left = (rank + processes - 1) % processes;
    int right = (rank + 1) % processes;
    MPI_Comm local;
    int local_rank, local_size, devices;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);
    gpu_check(cudaGetDeviceCount(&devices));
    if (devices < local_size)
        fail(ERROR_GPU_NOT_FOUND, "Allocate one visible GPU per local MPI rank.");
    gpu_check(cudaSetDevice(local_rank));
    cudaDeviceProp device;
    gpu_check(cudaGetDeviceProperties(&device, local_rank));
    size_t side = (size_t)n + 1, plane = side * side;
    size_t count = (size_t)(nx + 2) * plane, bytes = count * sizeof(double);
    if (plane > INT_MAX)
        fail(ERROR_GRID_SIZE, "MPI face is too large.");
    const int parts = 128 * 128;
    double *previous, *current, *next, *gpu_sx, *gpu_s, *partial;
    gpu_check(cudaMalloc((void **)&previous, bytes));
    gpu_check(cudaMalloc((void **)&current, bytes));
    gpu_check(cudaMalloc((void **)&next, bytes));
    gpu_check(cudaMalloc((void **)&gpu_sx, side * sizeof(double)));
    gpu_check(cudaMalloc((void **)&gpu_s, side * sizeof(double)));
    gpu_check(cudaMalloc((void **)&partial, parts * sizeof(double)));
    size_t gpu_bytes = 3 * bytes + (2 * side + parts) * sizeof(double);
    double *sx = allocate(side), *s = allocate(side), *partial_host = allocate(parts);
    for (int i = 0; i <= n; ++i) {
        sx[i] = i == n ? 0.0 : sin(2.0 * pi * i / n);
        s[i] = i == 0 || i == n ? 0.0 : sin(pi * i / n);
    }
    double *send[2] = {NULL, NULL}, *recv[2] = {NULL, NULL};
    if (processes > 1)
        for (int i = 0; i < 2; ++i) {
            gpu_check(cudaMallocHost((void **)&send[i], plane * sizeof(double)));
            gpu_check(cudaMallocHost((void **)&recv[i], plane * sizeof(double)));
        }
    cudaStream_t compute, copy;
    gpu_check(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    gpu_check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
    DeviceTimer init_copy, zero, init_loop, error_loop, final_copy;
    make_timer(&init_copy);
    make_timer(&zero);
    make_timer(&init_loop);
    make_timer(&error_loop);
    make_timer(&final_copy);
    int timers_per_step = processes == 1 ? 1 : 6;
    DeviceTimer *timers = (DeviceTimer *)malloc((size_t)steps * timers_per_step * sizeof(DeviceTimer));
    if (!timers)
        fail(ERROR_MEMORY, "Cannot allocate timers.");
    for (int i = 0; i < steps * timers_per_step; ++i)
        make_timer(&timers[i]);
    dim3 block(32, 4, 2);
    dim3 grid((n - 1 + 31) / 32, (n - 1 + 3) / 4, (nx + 1) / 2);
    dim3 inside(grid.x, grid.y, (nx - 2 + 1) / 2);
    dim3 face(grid.x, grid.y, 1);


    gpu_check(cudaEventRecord(init_copy.begin, compute));
    gpu_check(cudaMemcpyAsync(gpu_sx, sx, side * sizeof(double), cudaMemcpyHostToDevice, compute));
    gpu_check(cudaMemcpyAsync(gpu_s, s, side * sizeof(double), cudaMemcpyHostToDevice, compute));
    gpu_check(cudaEventRecord(init_copy.end, compute));
    gpu_check(cudaEventRecord(zero.begin, compute));
    gpu_check(cudaMemsetAsync(previous, 0, bytes, compute));
    gpu_check(cudaMemsetAsync(current, 0, bytes, compute));
    gpu_check(cudaMemsetAsync(next, 0, bytes, compute));
    gpu_check(cudaEventRecord(zero.end, compute));
    gpu_check(cudaEventRecord(init_loop.begin, compute));
    initialize<<<grid, block, 0, compute>>>(current, gpu_sx, gpu_s, n, nx, first);
    gpu_check(cudaGetLastError());
    gpu_check(cudaEventRecord(init_loop.end, compute));
    gpu_check(cudaStreamSynchronize(compute));
    TIME_MPI(MPI_COLLECTIVE, MPI_Barrier(MPI_COMM_WORLD));
    profile[INIT] = stamp() - total_started;
    int64_t started = stamp();


    for (int step = 1; step <= steps; ++step) {
        DeviceTimer *t = timers + (step - 1) * timers_per_step;
        if (processes == 1) {
            gpu_check(cudaEventRecord(t[0].begin, compute));
            advance<<<grid, block, 0, compute>>>(previous, current, next, n, nx, 1, nx, 1,
                                               step, cx, cy, cz);
            gpu_check(cudaGetLastError());
            gpu_check(cudaEventRecord(t[0].end, compute));
        } else {
            gpu_check(cudaEventRecord(t[3].begin, copy));
            gpu_check(cudaMemcpyAsync(send[0], current + plane, plane * sizeof(double),
                                      cudaMemcpyDeviceToHost, copy));
            gpu_check(cudaMemcpyAsync(send[1], current + (size_t)nx * plane, plane * sizeof(double),
                                      cudaMemcpyDeviceToHost, copy));
            gpu_check(cudaEventRecord(t[3].end, copy));
            gpu_check(cudaStreamSynchronize(copy));


            gpu_check(cudaEventRecord(t[0].begin, compute));
            if (nx > 2) {
                advance<<<inside, block, 0, compute>>>(previous, current, next, n, nx, 2, nx - 1, 0,
                                                     step, cx, cy, cz);
                gpu_check(cudaGetLastError());
            }
            gpu_check(cudaEventRecord(t[0].end, compute));
            if (!overlap)
                gpu_check(cudaStreamSynchronize(compute));
            MPI_Request receives[2], sends[2];
            TIME_MPI(MPI_POST, MPI_Irecv(recv[0], (int)plane, MPI_DOUBLE, left, 1, MPI_COMM_WORLD, &receives[0]));
            TIME_MPI(MPI_POST, MPI_Irecv(recv[1], (int)plane, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &receives[1]));
            TIME_MPI(MPI_POST, MPI_Isend(send[0], (int)plane, MPI_DOUBLE, left, 0, MPI_COMM_WORLD, &sends[0]));
            TIME_MPI(MPI_POST, MPI_Isend(send[1], (int)plane, MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &sends[1]));


            for (int received = 0; received < 2; ++received) {
                int side_ready;
                TIME_MPI(MPI_WAIT, MPI_Waitany(2, receives, &side_ready, MPI_STATUS_IGNORE));
                size_t ghost = side_ready == 0 ? 0 : (size_t)(nx + 1) * plane;
                int i = side_ready == 0 ? 1 : nx;
                DeviceTimer h2d = t[4 + side_ready], boundary = t[1 + side_ready];
                gpu_check(cudaEventRecord(h2d.begin, copy));
                gpu_check(cudaMemcpyAsync(current + ghost, recv[side_ready], plane * sizeof(double),
                                          cudaMemcpyHostToDevice, copy));
                gpu_check(cudaEventRecord(h2d.end, copy));
                gpu_check(cudaStreamWaitEvent(compute, h2d.end, 0));
                gpu_check(cudaEventRecord(boundary.begin, compute));
                advance<<<face, block, 0, compute>>>(previous, current, next, n, nx, i, i, 0,
                                                   step, cx, cy, cz);
                gpu_check(cudaGetLastError());
                gpu_check(cudaEventRecord(boundary.end, compute));
            }
            gpu_check(cudaStreamSynchronize(compute));
            TIME_MPI(MPI_WAIT, MPI_Wait(&sends[0], MPI_STATUS_IGNORE));
            TIME_MPI(MPI_WAIT, MPI_Wait(&sends[1], MPI_STATUS_IGNORE));
        }
        double *temporary = previous;
        previous = current;
        current = next;
        next = temporary;
    }
    gpu_check(cudaStreamSynchronize(compute));
    int64_t elapsed = stamp() - started;


    gpu_check(cudaEventRecord(error_loop.begin, compute));
    errors<<<128, 128, 0, compute>>>(current, gpu_sx, gpu_s, cos(omega * (steps * dt)),
                                   partial, n, nx, first);
    gpu_check(cudaGetLastError());
    gpu_check(cudaEventRecord(error_loop.end, compute));
    gpu_check(cudaEventRecord(final_copy.begin, compute));
    gpu_check(cudaMemcpyAsync(partial_host, partial, parts * sizeof(double), cudaMemcpyDeviceToHost, compute));
    gpu_check(cudaEventRecord(final_copy.end, compute));
    gpu_check(cudaStreamSynchronize(compute));
    int64_t error_started = stamp();
    double error = 0.0;
    for (int i = 0; i < parts; ++i)
        error = fmax(error, partial_host[i]);
    profile[ERROR_LOOP] = stamp() - error_started + read_timer(error_loop);
    profile[H2D_INIT] = read_timer(init_copy);
    profile[ZERO] = read_timer(zero);
    profile[INIT_LOOP] = read_timer(init_loop);
    profile[D2H_FINAL] = read_timer(final_copy);
    for (int step = 0; step < steps; ++step) {
        DeviceTimer *t = timers + step * timers_per_step;
        profile[INNER] += read_timer(t[0]);
        if (processes > 1) {
            profile[BOUNDARY] += read_timer(t[1]) + read_timer(t[2]);
            profile[D2H_STEPS] += read_timer(t[3]);
            profile[H2D_STEPS] += read_timer(t[4]) + read_timer(t[5]);
        }
    }
    int64_t maximum_time;
    double maximum_error;
    TIME_MPI(MPI_COLLECTIVE, MPI_Reduce(&elapsed, &maximum_time, 1, MPI_INT64_T, MPI_MAX, 0, MPI_COMM_WORLD));
    TIME_MPI(MPI_COLLECTIVE, MPI_Reduce(&error, &maximum_error, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));


#ifdef CHECK
    const char *directory = getenv("WAVE_CHECK_DIR");
    if (directory) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/rank_%d.txt", directory, rank);
        FILE *file = fopen(path, "w");
        if (!file)
            fail(ERROR_FILE_OPEN, "Cannot open check file.");
        double *values = allocate(plane);
        for (int i = 1; i <= nx; ++i) {
            gpu_check(cudaMemcpy(values, current + (size_t)i * plane,
                                 plane * sizeof(double), cudaMemcpyDeviceToHost));
            for (int j = 0; j <= n; ++j)
                for (int k = 0; k <= n; ++k)
                    fprintf(file, "%d %d %d %.17g\n", first + i - 1, j, k, values[(size_t)j * side + k]);
        }
        free(values);
        fclose(file);
    }
#endif


    int64_t cleanup_started = stamp();
    gpu_check(cudaFree(previous));
    gpu_check(cudaFree(current));
    gpu_check(cudaFree(next));
    gpu_check(cudaFree(gpu_sx));
    gpu_check(cudaFree(gpu_s));
    gpu_check(cudaFree(partial));
    if (processes > 1)
        for (int i = 0; i < 2; ++i) {
            gpu_check(cudaFreeHost(send[i]));
            gpu_check(cudaFreeHost(recv[i]));
        }
    for (int i = 0; i < steps * timers_per_step; ++i)
        free_timer(timers[i]);
    free_timer(init_copy);
    free_timer(zero);
    free_timer(init_loop);
    free_timer(error_loop);
    free_timer(final_copy);
    gpu_check(cudaStreamDestroy(compute));
    gpu_check(cudaStreamDestroy(copy));
    free(timers);
    free(partial_host);
    free(sx);
    free(s);
    MPI_Comm_free(&local);
    profile[CLEANUP] = stamp() - cleanup_started;
    int64_t maxima[PROFILE_COUNT];
    MPI_Reduce(profile, maxima, PROFILE_COUNT, MPI_INT64_T, MPI_MAX, 0, MPI_COMM_WORLD);
    int64_t finalize_started = stamp();
    MPI_Finalize();
    int64_t finalize = stamp() - finalize_started;
    int64_t total = stamp() - total_started;
    if (rank == 0) {
        memcpy(profile, maxima, sizeof(profile));
        for (char *p = device.name; *p; ++p)
            if (*p == ' ' || *p == '\t')
                *p = '_';
        printf("format=5 backend=mpi_cuda cluster=polus clock=CLOCK_MONOTONIC\n");
        printf("N=%d steps=%d processes=%d threads=1 gpus=%d overlap=%d\n", n, steps, processes, processes, overlap);
        printf("Lx=%.17g Ly=%.17g Lz=%.17g dt=%.17g\n", lx, ly, lz, dt);
        printf("gpu_name=%s compute_capability=%d.%d\n", device.name, device.major, device.minor);
        printf("gpu_bytes_per_rank=%zu gpu_total_bytes=%zu\n", gpu_bytes, device.totalGlobalMem);
        printf("timer_scope=steps_with_launch_and_sync includes_transfers=%d\n", processes > 1);
        printf("time_ns=%" PRId64 "\ntime_seconds=%" PRId64 ".%09" PRId64 "\n",
               maximum_time, maximum_time / BILLION, maximum_time % BILLION);
        printf("final_max_error=%.17g\n", maximum_error);
        print_profile(total, finalize);
    }
    return 0;
}

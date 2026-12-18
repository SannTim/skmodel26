#include <cuda_runtime.h>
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
    exit(code);
}


static void gpu_check(cudaError_t error)
{
    if (error != cudaSuccess)
        fail(ERROR_CUDA, cudaGetErrorString(error));
}


static struct timespec wall_time(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
        fail(ERROR_TIMER, "Cannot read monotonic clock.");
    return now;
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


__global__ void initialize(double *current, const double *sx, const double *s, int n)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= n || j >= n || k >= n)
        return;


    size_t side = (size_t)n + 1;
    size_t p = (size_t)i * side * side + (size_t)j * side + k;
    current[p] = sx[i] * s[j] * s[k];
}


__global__ void advance(const double *previous, const double *current, double *next,
                        int n, int step, double cx, double cy, double cz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= n || j >= n || k >= n)
        return;


    size_t side = (size_t)n + 1, plane = side * side;
    size_t offset = (size_t)j * side + k;
    size_t p = (size_t)i * plane + offset;
    int left = i == 0 ? n - 1 : i - 1;
    int right = i == n - 1 ? 0 : i + 1;
    double value = current[p];
    double lap =
        cx * (current[(size_t)left * plane + offset] -
              2.0 * value + current[(size_t)right * plane + offset]) +
        cy * (current[p - side] - 2.0 * value + current[p + side]) +
        cz * (current[p - 1] - 2.0 * value + current[p + 1]);
    double weight = step == 1 ? 0.5 : 1.0;
    next[p] = (step == 1 ? value : 2.0 * value - previous[p]) + weight * lap;
}


int main(int argc, char **argv)
{
    if (argc > 7) {
        fprintf(stderr, "Usage: %s [N [steps [Lx [Ly [Lz [dt]]]]]]\n", argv[0]);
        return ERROR_ARGUMENTS;
    }
	
	int deviceCount;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);
    
    if (err != cudaSuccess) {
		fail(ERROR_GPU_NOT_FOUND, "Device count list is empty");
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
    if (count > SIZE_MAX / sizeof(double) / 3)
        fail(ERROR_GRID_SIZE, "Grid is too large.");
    size_t bytes = count * sizeof(double);


    gpu_check(cudaSetDevice(0));
    cudaDeviceProp device;
    gpu_check(cudaGetDeviceProperties(&device, 0));
    dim3 block(32, 4, 2);
    dim3 grid((n - 1 + 31) / 32, (n - 1 + 3) / 4, (n + 1) / 2);
    if (grid.x > (unsigned int)device.maxGridSize[0] ||
        grid.y > (unsigned int)device.maxGridSize[1] ||
        grid.z > (unsigned int)device.maxGridSize[2])
        fail(ERROR_GRID_SIZE, "CUDA grid is too large.");
    size_t free_memory, total_memory;
    gpu_check(cudaMemGetInfo(&free_memory, &total_memory));
    if (free_memory < 2 * side * sizeof(double) ||
        3 * bytes > free_memory - 2 * side * sizeof(double))
        fail(ERROR_MEMORY, "Not enough GPU memory.");


    double *sx = allocate(side), *s = allocate(side);
    for (int i = 0; i <= n; ++i) {
        sx[i] = i == n ? 0.0 : sin(2.0 * pi * i / n);
        s[i] = i == 0 || i == n ? 0.0 : sin(pi * i / n);
    }
    double *previous, *current, *next, *gpu_sx, *gpu_s;
    gpu_check(cudaMalloc((void **)&previous, bytes));
    gpu_check(cudaMalloc((void **)&current, bytes));
    gpu_check(cudaMalloc((void **)&next, bytes));
    gpu_check(cudaMalloc((void **)&gpu_sx, side * sizeof(double)));
    gpu_check(cudaMalloc((void **)&gpu_s, side * sizeof(double)));
    gpu_check(cudaMemcpy(gpu_sx, sx, side * sizeof(double), cudaMemcpyHostToDevice));
    gpu_check(cudaMemcpy(gpu_s, s, side * sizeof(double), cudaMemcpyHostToDevice));
    gpu_check(cudaMemset(previous, 0, bytes));
    gpu_check(cudaMemset(current, 0, bytes));
    gpu_check(cudaMemset(next, 0, bytes));
    initialize<<<grid, block>>>(current, gpu_sx, gpu_s, n);
    gpu_check(cudaGetLastError());
    gpu_check(cudaDeviceSynchronize());


    struct timespec resolution;
    if (clock_getres(CLOCK_MONOTONIC, &resolution) != 0)
        fail(ERROR_TIMER, "Cannot read clock resolution.");
    struct timespec started = wall_time();
    for (int step = 1; step <= steps; ++step) {
        advance<<<grid, block>>>(previous, current, next, n, step, cx, cy, cz);
        gpu_check(cudaGetLastError());
        double *temporary = previous;
        previous = current;
        current = next;
        next = temporary;
    }
    gpu_check(cudaDeviceSynchronize());
    struct timespec finished = wall_time();
    int64_t elapsed = (int64_t)(finished.tv_sec - started.tv_sec) * BILLION +
                      finished.tv_nsec - started.tv_nsec;


    double *values = allocate(count);
    gpu_check(cudaMemcpy(values, current, bytes, cudaMemcpyDeviceToHost));
    double factor = cos(omega * (steps * dt)), error = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= n; ++j) {
            for (int k = 0; k <= n; ++k) {
                size_t p = (size_t)i * plane + (size_t)j * side + k;
                if (!isfinite(values[p]))
                    fail(ERROR_NUMERIC_RANGE, "Non-finite result.");
                double difference = fabs(values[p] - sx[i] * s[j] * s[k] * factor);
                if (difference > error)
                    error = difference;
            }
        }
    }


#ifdef CHECK
    const char *path = getenv("WAVE_CHECK_FILE");
    if (path) {
        FILE *file = fopen(path, "wb");
        if (!file)
            fail(ERROR_FILE_OPEN, "Cannot open check file.");
        if (fwrite(values, sizeof(double), count, file) != count || fclose(file) != 0)
            fail(ERROR_FILE_WRITE, "Cannot write check file.");
    }
#endif


    for (char *p = device.name; *p; ++p)
        if (*p == ' ' || *p == '\t')
            *p = '_';
    const char *cluster = getenv("WAVE_CLUSTER");
    printf("format=4 backend=cuda cluster=%s clock=CLOCK_MONOTONIC\n",
           cluster ? cluster : "local");
    printf("N=%d steps=%d gpus=1 host_threads=1\n", n, steps);
    printf("Lx=%.17g Ly=%.17g Lz=%.17g dt=%.17g\n", lx, ly, lz, dt);
    printf("block_x=%u block_y=%u block_z=%u threads_per_block=256\n",
           block.x, block.y, block.z);
    printf("gpu_name=%s compute_capability=%d.%d\n", device.name, device.major, device.minor);
    printf("clock_resolution_ns=%" PRId64 "\n",
           (int64_t)resolution.tv_sec * BILLION + resolution.tv_nsec);
    printf("timer_scope=steps_with_launch_and_sync includes_transfers=0\n");
    printf("time_ns=%" PRId64 "\ntime_seconds=%" PRId64 ".%09" PRId64 "\n",
           elapsed, elapsed / BILLION, elapsed % BILLION);
    printf("final_max_error=%.17g\n", error);


    gpu_check(cudaFree(previous));
    gpu_check(cudaFree(current));
    gpu_check(cudaFree(next));
    gpu_check(cudaFree(gpu_sx));
    gpu_check(cudaFree(gpu_s));
    free(values);
    free(sx);
    free(s);
    return 0;
}

CC = gcc
HOST_COMP = mpicc
NVCC = nvcc
ARCH = sm_60
CPPFLAGS = -D_POSIX_C_SOURCE=200809L -D__STDC_FORMAT_MACROS -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1
CFLAGS = -O2 -std=c11 -Wall -Wextra -Wpedantic
NVCCFLAGS = -O2 -Xptxas=-O2 -std=c++11 -arch=$(ARCH) --fmad=false


.PHONY: all cpu gpu check_cpu check_gpu clean
.DELETE_ON_ERROR:

all: cpu gpu
cpu: bin/wave_seq bin/wave_omp bin/wave_omp_collapse bin/wave_mpi bin/wave_hybrid
gpu: bin/wave_cuda bin/wave_mpi_cuda
check_cpu: bin/wave_seq_check bin/wave_omp_check bin/wave_omp_collapse_check bin/wave_mpi_check bin/wave_hybrid_check
check_gpu: bin/wave_seq_check bin/wave_mpi_cuda_check

bin:
	mkdir -p bin

bin/wave_seq: wave_seq.c | bin
	$(CC) $(CPPFLAGS) $(CFLAGS) $< -lm -o $@

bin/wave_omp bin/wave_omp_collapse: bin/%: %.c | bin
	$(CC) $(CPPFLAGS) $(CFLAGS) -fopenmp $< -lm -o $@

bin/wave_mpi: wave_mpi.c | bin
	$(HOST_COMP) $(CPPFLAGS) $(CFLAGS) $< -lm -o $@

bin/wave_hybrid: wave_hybrid.c | bin
	$(HOST_COMP) $(CPPFLAGS) $(CFLAGS) -fopenmp $< -lm -o $@

bin/wave_cuda bin/wave_mpi_cuda: bin/%: %.cu | bin
	$(NVCC) -ccbin $(HOST_COMP) $(CPPFLAGS) $(NVCCFLAGS) -Xcompiler -Wall,-Wextra $< -lm -o $@

bin/wave_seq_check: wave_seq.c | bin
	$(CC) $(CPPFLAGS) $(CFLAGS) -DCHECK=1 $< -lm -o $@

bin/wave_omp_check bin/wave_omp_collapse_check: bin/%_check: %.c | bin
	$(CC) $(CPPFLAGS) $(CFLAGS) -fopenmp -DCHECK=1 $< -lm -o $@

bin/wave_mpi_check: wave_mpi.c | bin
	$(HOST_COMP) $(CPPFLAGS) $(CFLAGS) -DCHECK=1 $< -lm -o $@

bin/wave_hybrid_check: wave_hybrid.c | bin
	$(HOST_COMP) $(CPPFLAGS) $(CFLAGS) -fopenmp -DCHECK=1 $< -lm -o $@

bin/wave_mpi_cuda_check: wave_mpi_cuda.cu | bin
	$(NVCC) -ccbin $(HOST_COMP) $(CPPFLAGS) $(NVCCFLAGS) -Xcompiler -Wall,-Wextra -DCHECK=1 $< -lm -o $@

clean:
	rm -rf bin .build __pycache__

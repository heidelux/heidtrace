# Device probe (eGPU). The kernels come from kernels.def. See ../common.mk.
APP := gpu_kernels
# The atomic add that returns the new value needs BPF v3.
BPF_CFLAGS := -mcpu=v3
EXTRA_DEPS := kernels.def
include ../common.mk

/* Shared definitions for the launch-count probe. */
#ifndef LAUNCH_COUNT_H
#define LAUNCH_COUNT_H

/* One id per probed function. Keep in sync with api_names in launch_count.c. */
enum launch_api {
	API_CU_LAUNCH_KERNEL = 0,
	API_CU_LAUNCH_KERNEL_PTSZ,
	API_CU_LAUNCH_KERNEL_EX,
	API_CU_LAUNCH_KERNEL_EX_PTSZ,
	API_CU_GRAPH_LAUNCH,
	API_CU_GRAPH_LAUNCH_PTSZ,
	API_CUDA_LAUNCH_KERNEL,
	API_CUDA_LAUNCH_KERNEL_EXC,
	API_CUDA_GRAPH_LAUNCH,
	API_COUNT,
};

struct launch_key {
	__u32 pid;
	__u32 api;
};

#endif

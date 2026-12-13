/**
 * CUDA C++ Kernel: Parallel Pixel-Wise Brain MRI Image Normalization
 * 
 * Project: GPU-Accelerated Brain MRI Tumor Segmentation Using U-Net
 * Course: Parallel Programming (PP)
 * 
 * Architecture:
 * - 2D Thread Block & Grid mapping for spatial locality and memory coalescing.
 * - Each thread computes the normalized intensity for one pixel (x, y).
 * - Host code manages explicit memory allocation and PCIe data transfers (H2D & D2H).
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <stdlib.h>

/**
 * 2D CUDA Kernel for pixel-wise Min-Max Normalization.
 * 
 * Formula:
 *   output[y * width + x] = (input[y * width + x] - min_val) / (max_val - min_val)
 */
__global__ void normalizePixelKernel(
    const float* __restrict__ d_input,
    float* __restrict__ d_output,
    int width,
    int height,
    float min_val,
    float max_val
) {
    // Calculate global 2D thread coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Boundary check to prevent out-of-bounds memory access
    if (x < width && y < height) {
        int idx = y * width + x;
        float diff = max_val - min_val;
        
        if (diff > 1e-7f) {
            d_output[idx] = (d_input[idx] - min_val) / diff;
        } else {
            d_output[idx] = 0.0f;
        }
    }
}

/**
 * Host function wrapping memory management, kernel launch, and event timing.
 * 
 * @param h_input     Pointer to host input image array (size: width * height)
 * @param h_output    Pointer to host output array to store normalized pixels
 * @param width       Image width (pixels)
 * @param height      Image height (pixels)
 * @param min_val     Precomputed minimum pixel intensity
 * @param max_val     Precomputed maximum pixel intensity
 * @param h2d_ms      Output pointer for Host-to-Device transfer latency (ms)
 * @param kernel_ms   Output pointer for pure GPU kernel execution latency (ms)
 * @param d2h_ms      Output pointer for Device-to-Host transfer latency (ms)
 */
extern "C" cudaError_t launchCudaNormalization(
    const float* h_input,
    float* h_output,
    int width,
    int height,
    float min_val,
    float max_val,
    float* h2d_ms,
    float* kernel_ms,
    float* d2h_ms
) {
    size_t size_bytes = width * height * sizeof(float);
    float *d_input = NULL;
    float *d_output = NULL;
    cudaError_t err = cudaSuccess;

    // CUDA Timing Events
    cudaEvent_t start_h2d, stop_h2d;
    cudaEvent_t start_kernel, stop_kernel;
    cudaEvent_t start_d2h, stop_d2h;

    cudaEventCreate(&start_h2d);
    cudaEventCreate(&stop_h2d);
    cudaEventCreate(&start_kernel);
    cudaEventCreate(&stop_kernel);
    cudaEventCreate(&start_d2h);
    cudaEventCreate(&stop_d2h);

    // 1. Allocate device memory
    err = cudaMalloc((void**)&d_input, size_bytes);
    if (err != cudaSuccess) return err;

    err = cudaMalloc((void**)&d_output, size_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_input);
        return err;
    }

    // 2. Measure Host-to-Device Transfer (PCIe)
    cudaEventRecord(start_h2d);
    err = cudaMemcpy(d_input, h_input, size_bytes, cudaMemcpyHostToDevice);
    cudaEventRecord(stop_h2d);
    cudaEventSynchronize(stop_h2d);
    cudaEventElapsedTime(h2d_ms, start_h2d, stop_h2d);

    // 3. Configure 2D Execution Grid (16x16 threads per block)
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid(
        (width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y
    );

    // 4. Launch CUDA Kernel and Measure Pure GPU Computation Time
    cudaEventRecord(start_kernel);
    normalizePixelKernel<<<blocksPerGrid, threadsPerBlock>>>(
        d_input, d_output, width, height, min_val, max_val
    );
    cudaEventRecord(stop_kernel);
    cudaEventSynchronize(stop_kernel);
    cudaEventElapsedTime(kernel_ms, start_kernel, stop_kernel);

    // 5. Measure Device-to-Host Transfer (PCIe)
    cudaEventRecord(start_d2h);
    err = cudaMemcpy(h_output, d_output, size_bytes, cudaMemcpyDeviceToHost);
    cudaEventRecord(stop_d2h);
    cudaEventSynchronize(stop_d2h);
    cudaEventElapsedTime(d2h_ms, start_d2h, stop_d2h);

    // 6. Cleanup GPU resources
    cudaFree(d_input);
    cudaFree(d_output);
    cudaEventDestroy(start_h2d);
    cudaEventDestroy(stop_h2d);
    cudaEventDestroy(start_kernel);
    cudaEventDestroy(stop_kernel);
    cudaEventDestroy(start_d2h);
    cudaEventDestroy(stop_d2h);

    return cudaSuccess;
}

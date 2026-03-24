#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

#define BLOCK_SIZE 256

// --- 1. 高斯核計算 (Host 端) ---
void
get_gaussian_kernel_1d(float* kernel, int kernel_size, float sigma)
{
        float sum  = 0.0;
        int   half = kernel_size / 2;
        for (int i = 0; i < kernel_size; ++i) {
                int x     = i - half;
                kernel[i] = expf(-(x * x) / (2.0f * sigma * sigma));
                sum += kernel[i];
        }
        for (int i = 0; i < kernel_size; ++i)
                kernel[i] /= sum;
}

// --- 2. 水平卷積 (Shared Memory) ---
__global__ void
gaussian_blur_h_shared(const uint8_t* input, uint8_t* output, int width, int height, const float* kernel, int k_size)
{
        int radius     = k_size / 2;
        int row        = blockIdx.y;
        int col_in_row = blockIdx.x * BLOCK_SIZE + threadIdx.x; // 指向 R or G or B
        int img_w_rgb  = width * 3;

        // 動態 Shared Memory 分配
        extern __shared__ float s_mem[];
        float*                  s_kernel = s_mem;
        float*                  s_data   = &s_mem[k_size];

        // 1. 載入 Kernel
        if (threadIdx.x < k_size)
                s_kernel[threadIdx.x] = kernel[threadIdx.x];

        // 2. 載入數據 (包含 Halo)
        int load_radius = radius * 3;
        int base_idx    = row * img_w_rgb;

        // 每個 Thread 負責搬運中心點，前幾個 Thread 額外搬運 Halo
        auto fetch = [&](int target_x) { return (float)input[base_idx + max(0, min(target_x, img_w_rgb - 1))]; };

        s_data[threadIdx.x + load_radius] = (col_in_row < img_w_rgb) ? fetch(col_in_row) : 0.0f;
        if (threadIdx.x < load_radius) {
                s_data[threadIdx.x] = fetch(blockIdx.x * BLOCK_SIZE - load_radius + threadIdx.x);
                s_data[threadIdx.x + load_radius + BLOCK_SIZE] = fetch((blockIdx.x + 1) * BLOCK_SIZE + threadIdx.x);
        }
        __syncthreads();

        // 3. 計算
        if (col_in_row < img_w_rgb) {
                float res = 0;
                for (int i = 0; i < k_size; ++i) {
                        res += s_data[threadIdx.x + i * 3] * s_kernel[i];
                }
                output[base_idx + col_in_row] = (uint8_t)fminf(fmaxf(res, 0.0f), 255.0f);
        }
}

// --- 3. 垂直卷積 (Shared Memory) ---
__global__ void
gaussian_blur_v_shared(const uint8_t* input, uint8_t* output, int width, int height, const float* kernel, int k_size)
{
        int radius    = k_size / 2;
        int col_rgb   = blockIdx.x * blockDim.x + threadIdx.x; // 這是固定的 R/G/B 通道
        int row_start = blockIdx.y * BLOCK_SIZE;
        int img_w_rgb = width * 3;

        extern __shared__ float s_mem[];
        float*                  s_kernel = s_mem;
        float*                  s_data   = &s_mem[k_size];

        if (threadIdx.x < k_size)
                s_kernel[threadIdx.x] = kernel[threadIdx.x];

        // 垂直載入：Thread x 負責加載同一列的不同 Row
        // 為了 Coalesced Access，我們這裡其實是每個 Thread 讀取自己那一列
        auto fetch_v = [&](int target_row) {
                int r = max(0, min(target_row, height - 1));
                return (float)input[r * img_w_rgb + col_rgb];
        };

        if (col_rgb < img_w_rgb) {
                // 每個 Thread 在 Shared Memory 中填入垂直方向的資料
                s_data[threadIdx.x + radius] = fetch_v(row_start + threadIdx.x);
                if (threadIdx.x < radius) {
                        s_data[threadIdx.x]                       = fetch_v(row_start - radius + threadIdx.x);
                        s_data[threadIdx.x + radius + BLOCK_SIZE] = fetch_v(row_start + BLOCK_SIZE + threadIdx.x);
                }
        }
        __syncthreads();

        // 計算垂直卷積
        int current_row = row_start + threadIdx.x;
        if (col_rgb < img_w_rgb && current_row < height) {
                float res = 0;
                for (int i = 0; i < k_size; ++i) {
                        res += s_data[threadIdx.x + i] * s_kernel[i];
                }
                output[current_row * img_w_rgb + col_rgb] = (uint8_t)fminf(fmaxf(res, 0.0f), 255.0f);
        }
}

// --- 4. 銳化 (同原邏輯，但改為處理 uint8_t RGB) ---
__global__ void
sharpen_final_pass_shared(const uint8_t* original,
                          const uint8_t* blurred,
                          uint8_t*       output,
                          int            width,
                          int            height,
                          float          amount)
{
        int idx = (blockIdx.y * blockDim.y + threadIdx.y) * (width * 3) + (blockIdx.x * blockDim.x + threadIdx.x);
        if (idx < width * height * 3) {
                float res   = (float)original[idx] + amount * ((float)original[idx] - (float)blurred[idx]);
                output[idx] = (uint8_t)fminf(fmaxf(res, 0.0f), 255.0f);
        }
}

// --- 5. Host 端進入點 ---
extern "C" void
launch_image_sharpening(uint8_t* h_pixels, int width, int height, int kernel_size, float sigma, float amount)
{
        size_t size_rgb = width * height * 3;

        uint8_t *d_orig, *d_mid, *d_blur, *d_out;
        float *  d_kernel, *h_kernel = (float*)malloc(kernel_size * sizeof(float));
        get_gaussian_kernel_1d(h_kernel, kernel_size, sigma);

        cudaMalloc(&d_orig, size_rgb);
        cudaMalloc(&d_mid, size_rgb);
        cudaMalloc(&d_blur, size_rgb);
        cudaMalloc(&d_out, size_rgb);
        cudaMalloc(&d_kernel, kernel_size * sizeof(float));

        cudaMemcpy(d_orig, h_pixels, size_rgb, cudaMemcpyHostToDevice);
        cudaMemcpy(d_kernel, h_kernel, kernel_size * sizeof(float), cudaMemcpyHostToDevice);

        int radius = kernel_size / 2;
        // 水平 Pass 配置
        dim3   block_h(BLOCK_SIZE);
        dim3   grid_h((width * 3 + BLOCK_SIZE - 1) / BLOCK_SIZE, height);
        size_t smem_h = (kernel_size + BLOCK_SIZE + 2 * radius * 3) * sizeof(float);
        gaussian_blur_h_shared<<<grid_h, block_h, smem_h>>>(d_orig, d_mid, width, height, d_kernel, kernel_size);
        cudaDeviceSynchronize();

        // 垂直 Pass 配置
        dim3   block_v(BLOCK_SIZE);
        dim3   grid_v((width * 3 + BLOCK_SIZE - 1) / BLOCK_SIZE, (height + BLOCK_SIZE - 1) / BLOCK_SIZE);
        size_t smem_v = (kernel_size + BLOCK_SIZE + 2 * radius) * sizeof(float);
        gaussian_blur_v_shared<<<grid_v, block_v, smem_v>>>(d_mid, d_blur, width, height, d_kernel, kernel_size);
        cudaDeviceSynchronize();

        // 銳化 Pass
        dim3 block_f(16, 16);
        dim3 grid_f((width * 3 + 15) / 16, (height + 15) / 16);
        sharpen_final_pass_shared<<<grid_f, block_f>>>(d_orig, d_blur, d_out, width, height, amount);
        cudaDeviceSynchronize();

        cudaMemcpy(h_pixels, d_out, size_rgb, cudaMemcpyDeviceToHost);

        cudaFree(d_orig);
        cudaFree(d_mid);
        cudaFree(d_blur);
        cudaFree(d_out);
        cudaFree(d_kernel);
        free(h_kernel);
}

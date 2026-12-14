#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ void transposeV0(float *out, const float *in, int nx, int ny) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < nx && y < ny)
        out[x * ny + y] = in[y * nx + x];
}

// V1: <32, 16, 0, 1>; V2: <32, 16, 1, 1>; V2b: <32, 16, 2, 1>.
// Square: <32, 32, 1, 1>; V3: <32, 16, 1, 2>.
template <int BX, int BY, int Pad, int Items>
__global__ void transposeTiled(float *out, const float *in, int nx, int ny) {
    __shared__ float tile[BY][BX * Items + Pad];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x = blockIdx.x * BX * Items + tx;
    int y = blockIdx.y * BY + ty;

    #pragma unroll
    for (int item = 0; item < Items; ++item) {
        int offset = item * BX;
        if (x + offset < nx && y < ny)
            tile[ty][tx + offset] = in[y * nx + x + offset];
    }
    __syncthreads();

    int id = ty * BX + tx;
    int row = id / BY;
    int col = id % BY;
    int out_x = blockIdx.y * BY + col;
    int out_y = blockIdx.x * BX * Items + row;

    #pragma unroll
    for (int item = 0; item < Items; ++item) {
        int offset = item * BX;
        if (out_x < ny && out_y + offset < nx)
            out[(out_y + offset) * ny + out_x] = tile[col][row + offset];
    }
}

template <int BX, int BY, int Pad, int Items>
void launch(float *out, const float *in, int nx, int ny) {
    dim3 block(BX, BY);
    dim3 grid((nx + BX * Items - 1) / (BX * Items), (ny + BY - 1) / BY);
    transposeTiled<BX, BY, Pad, Items><<<grid, block>>>(out, in, nx, ny);
}

int main() {
    // The rectangular input exercises both block boundaries and both V3 elements.
    constexpr int nx = 67;
    constexpr int ny = 35;
    constexpr size_t count = size_t(nx) * ny;
    constexpr size_t bytes = count * sizeof(float);

    std::vector<float> input(count), output(count);
    for (size_t i = 0; i < count; ++i)
        input[i] = static_cast<float>(i + 1);

    float *d_in = nullptr;
    float *d_out = nullptr;
    check(cudaMalloc(&d_in, bytes));
    check(cudaMalloc(&d_out, bytes));
    check(cudaMemcpy(d_in, input.data(), bytes, cudaMemcpyHostToDevice));

    auto verify = [&](const char *label) {
        check(cudaGetLastError());
        check(cudaMemcpy(output.data(), d_out, bytes, cudaMemcpyDeviceToHost));
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                if (output[x * ny + y] != input[y * nx + x]) {
                    std::fprintf(stderr, "%s failed at row %d, col %d\n", label, y, x);
                    std::exit(EXIT_FAILURE);
                }
            }
        }
        std::printf("%s passed\n", label);
        check(cudaMemset(d_out, 0, bytes));
    };

    dim3 block(16, 16);
    dim3 grid((nx + 15) / 16, (ny + 15) / 16);
    transposeV0<<<grid, block>>>(d_out, d_in, nx, ny);
    verify("V0");
    launch<32, 16, 0, 1>(d_out, d_in, nx, ny);
    verify("V1");
    launch<32, 16, 1, 1>(d_out, d_in, nx, ny);
    verify("V2");
    launch<32, 16, 2, 1>(d_out, d_in, nx, ny);
    verify("V2b");
    launch<32, 32, 1, 1>(d_out, d_in, nx, ny);
    verify("32x32 square");
    launch<32, 16, 1, 2>(d_out, d_in, nx, ny);
    verify("V3");

    check(cudaFree(d_out));
    check(cudaFree(d_in));
}

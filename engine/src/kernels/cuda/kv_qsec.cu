// kv_qsec.cu - the per-layer query second moment (research, opt-in, CUDA/HIP only).
//
// The accumulator is one device buffer of n_layers * dim * dim floats.  The kernel adds q^T q for a
// block of rows: block i owns the output row i, thread j the output column j, and the loop over the
// rows reads q[r][i] (broadcast) and q[r][j] (coalesced).  It is a calibration path, not a hot path:
// the traffic is rows * dim * dim * 4 B per layer.
#include "strata/kernels/kv_qsec.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

float* g_qsec = nullptr;
int g_layers = 0;
int g_dim = 0;
int64_t g_rows = 0;      // the rows seen: the dump warns when nothing was accumulated
char g_path[1024] = {0};

__global__ void kv_qsec_kernel(const float* __restrict__ q, int rows, int dim, float* __restrict__ M) {
    const int i = blockIdx.x;                       // the output row
    if (i >= dim) return;
    float acc = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float s = 0.0f;
        for (int r = 0; r < rows; ++r) {
            const float a = q[(size_t) r * dim + i];
            s += a * q[(size_t) r * dim + j];
        }
        acc = s;
        atomicAdd(&M[(size_t) i * dim + j], acc);
    }
}

}  // namespace

void kv_qsec_init(int n_layers, int dim, const char* path) {
    if (path != nullptr) {
        std::snprintf(g_path, sizeof(g_path), "%s", path);
    }
    if (g_qsec != nullptr) return;
    std::fprintf(stderr, "strata: the query second moment is collected from the BATCHED PROMPT PATH only "
                         "(STRATA_KV_QSEC=%s); a prompt the verify path reads accumulates nothing\n", path);
    g_layers = n_layers > 0 ? n_layers : 1;
    g_dim = dim > 0 ? dim : 1;
    const size_t bytes = (size_t) g_layers * g_dim * g_dim * sizeof(float);
    if (cudaMalloc(&g_qsec, bytes) != cudaSuccess) {
        std::fprintf(stderr, "strata: the query second moment does not fit into VRAM\n");
        g_qsec = nullptr;
        return;
    }
    cudaMemset(g_qsec, 0, bytes);
}

void kv_qsec_accum(const float* q, int rows, int dim, int layer, void* stream) {
    if (g_qsec == nullptr || q == nullptr || rows <= 0 || dim <= 0) return;
    if (layer < 0 || layer >= g_layers) return;
    g_rows += rows;
    float* M = g_qsec + (size_t) layer * g_dim * g_dim;
    kv_qsec_kernel<<<dim, 256, 0, (cudaStream_t) stream>>>(q, rows, dim, M);
}

bool kv_qsec_dump() {
    if (g_qsec == nullptr || g_path[0] == 0) return false;
    const char* path = g_path;
    if (g_rows == 0) {
        std::fprintf(stderr, "strata: the query second moment has NO rows - this run never used the batched "
                             "prompt path (or the KV was not rotated), so the file is all zeros\n");
    }
    const size_t n = (size_t) g_layers * g_dim * g_dim;
    std::vector<float> host(n, 0.0f);
    if (cudaMemcpy(host.data(), g_qsec, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "strata: the query second moment could not be read back\n");
        return false;
    }
    std::FILE* f = std::fopen(path, "wb");
    if (f == nullptr) {
        std::fprintf(stderr, "strata: cannot write the query second moment to %s\n", path);
        return false;
    }
    char magic[4] = {'S', 'T', 'Q', 'S'};
    int32_t version = 1, layers = g_layers, dim = g_dim;
    std::fwrite(magic, 1, 4, f);
    std::fwrite(&version, 4, 1, f);
    std::fwrite(&layers, 4, 1, f);
    std::fwrite(&dim, 4, 1, f);
    std::fwrite(host.data(), 4, n, f);
    std::fclose(f);
    std::fprintf(stderr, "strata: the query second moment (%d layers, %d channels) is in %s\n", layers, dim, path);
    return true;
}

}  // namespace strata::kernels

// kv_qsec.hpp - the per-layer query second moment (research, opt-in).
//
// STRATA_KV_QSEC=<file> makes the prompt path accumulate M = (1/N) * sum_r q_r q_r^T over the
// **rotated** queries (the frame the KV cache lives in) and writes it per layer at the end.  It is the
// measurement behind the "Hessian subspace" question: how much of the attention's sensitivity to the
// KV quantization error sits in which channel, and how much a per-layer rotation could ever win.
//
// CUDA/HIP only (the SYCL and Metal builds compile the shared sources without this feature).
#pragma once

#include <cstdint>

namespace strata::kernels {

/// The number of layers the accumulator holds (the QSA layers of the session) and where to write it.
void kv_qsec_init(int n_layers, int dim, const char* path);
/// M[layer] += sum_r q_r q_r^T for the rows q[0..rows) of dim channels (row-major).
void kv_qsec_accum(const float* q, int rows, int dim, int layer, void* stream);
/// Writes the accumulators to the path given to kv_qsec_init (binary: "STQS", version, layers, dim,
/// then layer by layer dim*dim floats).  Returns false if the file cannot be written.
bool kv_qsec_dump();

}  // namespace strata::kernels

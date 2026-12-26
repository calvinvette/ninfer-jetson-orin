#include "ops/gated_residual/mix/fp8/operands.h"
#include "ops/gated_residual/mix/fp8/kernel/geometry.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear/kernels/fp8/fp8_operands.h"

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {
using BF = __nv_bfloat16;
constexpr int H = Hc2048::kWidth, R = Hc2048::kRank, S = Hc2048::kStreams;
constexpr int W = H * S;

template<int K>
__device__ float dot(const BF* input, Fp8A16Operands w, int row) {
    float sum = 0;
    for (int i = (threadIdx.x % 32) * 2; i < K; i += 64) {
        const auto pair = common::fp8_code2_to_float2(
            *reinterpret_cast<const unsigned short*>(w.codes + row * K + i));
        sum = fmaf(pair.x, __bfloat162float(input[i]), sum);
        sum = fmaf(pair.y, __bfloat162float(input[i+1]), sum);
    }
    return common::warp_reduce_sum(sum) * __bfloat162float(w.scales[row]);
}

__global__ void down(Fp8A16Operands p, const BF* injection, BF* u, float* j) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const auto token = blockIdx.y + gridDim.y * blockIdx.z;
    if (token >= p.tokens) return;
    const BF* x = p.x + std::size_t(token) * W;
    if (row < R) {
        const float a = dot<W>(x, p, row);
        if (threadIdx.x % 32 == 0) u[token * R + row] = __float2bfloat16_rn(common::silu(a * 0.25F));
    } else {
        float b = 0;
        for (int i = threadIdx.x % 32; i < W; i += 32)
            b = fmaf(__bfloat162float(x[i]), __bfloat162float(injection[(row-R)*W+i]), b);
        b = common::warp_reduce_sum(b);
        if (threadIdx.x % 32 == 0) j[token*S+row-R] = 2.F / (1.F + expf(-0.25F*b));
    }
}

__global__ void up(Fp8A16Operands p, const BF* u, BF* result) {
    const int feature = blockIdx.x * 4 + threadIdx.x / 32;
    const auto token = blockIdx.y + gridDim.y * blockIdx.z;
    if (token >= p.tokens) return;
    float value = 0;
    for (int s = 0; s < S; ++s) {
        const int row = s * H + feature;
        const float g = dot<R>(u + token * R, p, row);
        if (threadIdx.x % 32 == 0)
            value += __bfloat162float(p.x[std::size_t(token)*W+row]) / (1.F + expf(-g));
    }
    if (threadIdx.x % 32 == 0) result[std::size_t(token)*H+feature] = __float2bfloat16_rn(value * 0.25F);
}

std::size_t capacity(LinearPolicy, LinearPolicy, bool, int, int last) {
    return std::size_t(last) * R * sizeof(BF);
}

void launch(Weights w, const Tensor& z, Tensor& x, Tensor* j, Workspace work, CudaExecutionView e) {
    const int tokens = z.ne[2];
    auto* u = static_cast<BF*>(work.reserve(std::size_t(tokens)*R*sizeof(BF)).data);
    auto a = fp8_a16_operands(z, w.down.weight);
    auto b = fp8_a16_operands(z, w.up.weight);
    a.tokens = b.tokens = tokens;
    const int y = std::min(tokens, 65535), pages = 1 + (tokens-1)/y;
    down<<<dim3(R/4 + (j != nullptr), y, pages),128,0,e.stream()>>>(
        a, j ? static_cast<const BF*>(w.injection->qdata) : nullptr, u,
        j ? static_cast<float*>(j->data) : nullptr);
    CUDA_CHECK(cudaGetLastError());
    up<<<dim3(H/4, y, pages),128,0,e.stream()>>>(b, u, static_cast<BF*>(x.data));
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

const Implementation& implementation(LinearProfile d, LinearProfile u) {
    if (d.n != R || d.k != W || u.n != W || u.k != R)
        throw std::invalid_argument("hc_mix FP8: unsupported SM87 geometry");
    static const Implementation impl{H, R, capacity, launch};
    return impl;
}
} // namespace ninfer::ops::detail::hc::mix::fp8

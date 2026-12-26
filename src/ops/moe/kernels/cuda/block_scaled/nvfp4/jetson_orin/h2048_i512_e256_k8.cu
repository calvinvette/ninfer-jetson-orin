#include "ops/moe/kernels/cuda/block_scaled/nvfp4/jetson_orin/h2048_i512_e256_k8.h"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/h2048_vector.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/moe/kernels/cuda/output.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/linear/kernels/fp8/fp8_operands.h"

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
namespace {
constexpr int H = Shape::hidden, I = Shape::intermediate, K = Shape::top_k;
using BF = __nv_bfloat16;

struct Selection {
    const int* ids;
    ExpertSubsetKind subset;
    const int* mask;
    __device__ decode::nvfp4::Matrix get(ExpertMatrixDeviceView bank, int i) const {
        if (subset == ExpertSubsetKind::None) return {};
        const int id = ids[i];
        if (!expert_in_subset(subset, mask, id)) return {};
        return decode::nvfp4::resolve<true>(bank, id);
    }
};

template<int Width>
__device__ float shared_dot(const BF* x, Fp8A16Operands w, int row) {
    float sum = 0;
    for (int i = (threadIdx.x % 32) * 2; i < Width; i += 64) {
        const float2 pair = common::fp8_code2_to_float2(
            common::load_vec<unsigned short>(w.codes + row * Width + i));
        sum = fmaf(pair.x, __bfloat162float(x[i]), sum);
        sum = fmaf(pair.y, __bfloat162float(x[i+1]), sum);
    }
    return common::warp_reduce_sum(sum) * __bfloat162float(w.scales[row]);
}

template<int Width>
__device__ float routed_dot(const BF* x, decode::nvfp4::Matrix w, int row) {
    float even = 0, odd = 0;
    for (int group = (threadIdx.x % 32) * 2; group < Width / 16; group += 64) {
        const auto pair = decode::load_pairs<Width>(w, row, group);
        const auto* p = x + group * 16;
        decode::dot_group<0>(pair, common::load_vec<uint4>(p), common::load_vec<uint4>(p+8), even, odd);
        decode::dot_group<1>(pair, common::load_vec<uint4>(p+16), common::load_vec<uint4>(p+24), even, odd);
    }
    return common::warp_reduce_sum(even + odd) / w.divisor;
}

// One warp per intermediate feature. The last slot holds the FP8 shared expert.
__global__ void gate(const BF* x, ExpertMatrixDeviceView bank, Selection selection,
                     Fp8A16Operands shared, BF* product, TokenValidity validity) {
    const int token = blockIdx.z, route = blockIdx.y;
    if (!validity.contains(token)) return;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    x += token * H;
    float g, u;
    if (route == K) {
        g = shared_dot<H>(x, shared, row);
        u = shared_dot<H>(x, shared, row + I);
    } else {
        auto w = selection.get(bank, token * K + route);
        if (!w.codes) return;
        g = routed_dot<H>(x, w, row);
        u = routed_dot<H>(x, w, row + I);
    }
    if (threadIdx.x % 32 == 0)
        product[(token * (K+1) + route) * I + row] = __float2bfloat16_rn(common::silu(g) * u);
}

template<class Output>
__global__ void down(const BF* product, ExpertMatrixDeviceView bank, Selection selection,
                     const float* alpha, Fp8A16Operands shared, const float* beta, Output out) {
    const int token = blockIdx.y, row = blockIdx.x * 4 + threadIdx.x / 32;
    const int index = token * H + row;
    const bool live = out.is_live(token);
    float sum = 0;
    if (live) {
        product += token * (K+1) * I;
        for (int r = 0; r < K; ++r) {
            const int i = token * K + r;
            const auto w = selection.get(bank, i);
            if (w.codes) sum = fmaf(alpha[i], routed_dot<I>(product + r * I, w, row), sum);
        }
        if (beta) sum = fmaf(beta[token], shared_dot<I>(product + K * I, shared, row), sum);
    }
    if (threadIdx.x % 32 == 0) out.store(index, out.initial(index, live) + sum, live);
}
}

void launch(const Tensor& x, const SwiGLUProfile&, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& storage, TokenValidity validity,
            CudaExecutionView execution) {
    auto* product = static_cast<BF*>(storage.product.data);
    Selection selection{static_cast<const int*>(routes.ids.data), subset.kind,
                        static_cast<const int*>(subset.mask.data)};
    const auto stream = execution.stream();
    Fp8A16Operands gu{}, d{};
    if (shared) {
        gu = fp8_a16_operands(x, shared->weights.gate_up.weight);
        d = fp8_a16_operands(storage.product, shared->weights.down.weight);
    }
    gate<<<dim3(I/4, K + (shared != nullptr), x.ne[1]),128,0,stream>>>(
        static_cast<const BF*>(x.data), experts.bank.gate_up, selection, gu, product, validity);
    CUDA_CHECK(cudaGetLastError());
    with_output(destination, mode, [&](auto out) {
        down<<<dim3(H/4, x.ne[1]),128,0,stream>>>(
            product, experts.bank.down, selection, static_cast<const float*>(routes.coefficients.data),
            d, shared ? static_cast<const float*>(shared->coefficients.data) : nullptr, out);
        CUDA_CHECK(cudaGetLastError());
    }, validity);
}
}

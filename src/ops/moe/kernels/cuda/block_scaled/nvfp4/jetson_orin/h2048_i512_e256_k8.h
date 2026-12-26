#pragma once
#include "ops/moe/kernels/cuda/launch.h"

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
using Shape = SwiGLUH2048I512E256K8;
struct Storage {
    Tensor product;
};

template<class Arena>
Storage allocate(Arena& arena, const SwiGLUProfile&, const SwiGLUProfile*, int tokens,
                 ExpertSubsetKind) {
    return {arena.alloc(DType::BF16, {Shape::intermediate, Shape::top_k + 1, tokens})};
}

void launch(const Tensor&, const SwiGLUProfile&, const CudaSwiGLUExperts&, const ExpertRoutes&,
            ExpertSubset, const ScaledSwiGLUTerm*, MoeEpilogue, Tensor&, const Storage&,
            TokenValidity, CudaExecutionView);
}

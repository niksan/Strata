#pragma once
#include "glimmer/draft/dflash_engine.hpp"

namespace glimmer::sampling {
// A page is refilled only after the previous graph replay has completed.
// Index by absolute output position so a rejected suffix consumes no draws.
constexpr int page=4096;
struct Params {
    int prompt, top_k;
    double temperature, top_p, min_p;
    // Alternative branches at the same output position share one draw.
    const int* depth=nullptr;
};
struct Workspace {
    int *offsets, *ids, *order;
    float *scores;
    double *draws;
    void *temp;
    size_t bytes;
};
// Query the workspace outside of stream capture. The sort and the CDF use
// the same temporary storage in successive phases of one stream.
cudaError_t initialize(Workspace&,int vocab,cudaStream_t stream);
cudaError_t sample(const Workspace&,int vocab,Params,const draft::State*,
                   const float* logits,int* target,cudaStream_t stream);
}

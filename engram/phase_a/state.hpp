#pragma once
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <vector>

// Single foreground diagnostic. All storage outlives the injected context.
struct v3_state {
    ggml_tensor *wk, *wv, *ne, *nh, *nk;
    float gamma, bias, tau, eps, alpha;
    std::vector<llama_token> ids;
    std::vector<float> rows;
    size_t row_base = 0;
    bool trace = false;
    ggml_tensor *gate = nullptr;
};
extern "C" LLAMA_API void muse_v3_bind(v3_state *state);

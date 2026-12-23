#pragma once
#include "state.hpp"
#include "llama-graph.h"
#include <cmath>

static thread_local v3_state *v3_current = nullptr;
extern "C" LLAMA_API void muse_v3_bind(v3_state *state) {
    v3_current = state && state->alpha != 0 ? state : nullptr;
}

struct v3_input final : llm_graph_input_i {
    ggml_tensor *e, *gate = nullptr;
    v3_state *owner = v3_current;
    bool can_reuse(const llm_graph_params &p) override {
        return owner == v3_current && p.ubatch.n_seqs_unq == 1 &&
               p.ubatch.token && e->ne[1] == p.ubatch.n_tokens;
    }
    void set_input(const llama_ubatch *b) override {
        auto &s = *v3_current;
        s.gate = gate;
        GGML_ASSERT(b->token && b->pos && b->n_seqs_unq == 1 && e->ne[1] == b->n_tokens);
        for (uint32_t j=0; j<b->n_tokens; ++j) {
            const size_t p = b->pos[j];
            GGML_ASSERT(p < s.ids.size() && s.ids[p] == b->token[j]);
            GGML_ASSERT(p >= s.row_base && p-s.row_base < s.rows.size()/6144);
            ggml_backend_tensor_set(e, s.rows.data()+6144*(p-s.row_base), j*e->nb[1], 6144*sizeof(float));
        }
    }
};

static ggml_tensor *v3_apply(ggml_context *c, llm_graph_result *r, ggml_tensor *h) {
    auto &s = *v3_current;
    GGML_ASSERT(h->ne[0] == 6656 && ggml_is_matrix(h) && h->type == GGML_TYPE_F32);
    auto input = std::make_unique<v3_input>();
    auto e = input->e = ggml_new_tensor_2d(c, GGML_TYPE_F32, 6144, h->ne[1]);
    ggml_set_input(e);
    ggml_set_name(e, "engram_l1_rows");

    auto norm = [&](ggml_tensor *x, ggml_tensor *w) {
        return ggml_mul(c, ggml_rms_norm(c, x, s.eps), w);
    };
    auto x = norm(e, s.ne);
    auto k = ggml_mul_mat(c, s.wk, x);
    auto v = ggml_mul_mat(c, s.wv, x);
    ggml_prec_set_acc(k, GGML_PREC_F32);
    ggml_prec_set_acc(v, GGML_PREC_F32);
    auto dot = ggml_sum_rows(c, ggml_mul(c, norm(h,s.nh), norm(k,s.nk)));
    auto z = ggml_scale_bias(c, dot, 1.f/std::sqrt(6656.f), s.bias);
    auto gate = ggml_relu(c, ggml_scale_bias(c, ggml_sigmoid(c,z), 1.f, -s.tau));
    if (s.trace) {
        ggml_set_output(gate);
        input->gate = gate;
    }
    r->add_input(std::move(input));
    // Invalid tokens have e=0 and therefore v=0, including BOS.
    auto delta = ggml_mul(c, ggml_scale(c,v,s.gamma), ggml_scale(c,gate,s.alpha));
    return ggml_set_name(ggml_add(c,h,delta), "engram_l1_updated");
}

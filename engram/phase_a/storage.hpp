#pragma once
#include "state.hpp"
#include <memory>
#include <iostream>
#include <stdexcept>

// Keep the FP32 projections and their backend storage alive across contexts.
struct v3_storage {
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx{nullptr,ggml_free};
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer{
        nullptr,ggml_backend_buffer_free};
    template<class Reader>
    void upload(v3_state &s, bool gpu, Reader read) {
        constexpr int dim = 6656;
        ctx.reset(ggml_init({8*ggml_tensor_overhead(),nullptr,true}));
        if (!ctx) throw std::runtime_error("ggml_init failed");
        s.wk = ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,6144,dim);
        s.wv = ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,6144,dim);
        s.ne = ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,6144);
        s.nh = ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,dim);
        s.nk = ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,dim);
        auto dev = ggml_backend_dev_by_type(gpu ? GGML_BACKEND_DEVICE_TYPE_GPU :
                                                             GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev) throw std::runtime_error("requested backend unavailable");
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(),ggml_backend_dev_buffer_type(dev)));
        if (!buffer) throw std::runtime_error("V3 allocation failed");
        ggml_backend_buffer_set_usage(buffer.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::cerr << "V3 weights on " << ggml_backend_dev_name(dev) << " alpha=" << s.alpha << '\n';
        for (auto *t : {s.wk,s.wv,s.ne,s.nh,s.nk}) {
            std::vector<float> data(ggml_nelements(t));
            read(data.data(),ggml_nbytes(t));
            ggml_backend_tensor_set(t,data.data(),0,ggml_nbytes(t));
        }
    }
};

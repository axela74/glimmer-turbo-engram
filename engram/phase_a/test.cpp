#include "prefill.hpp"
#include "state.hpp"

namespace {
void run(char **argv) {
    std::ifstream in(argv[2],std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    auto read = [&](void *dst, size_t n) { in.read(static_cast<char *>(dst), n); };
    v3_state s{};
    uint32_t n;
    read(&n,4);
    read(&s.alpha,4);
    ensure(n && n<=4096 && s.alpha>=0 && s.alpha<=1, "invalid input");
    s.ids.resize(n);
    read(s.ids.data(),n*4);
    const int chunk = std::stoi(argv[4]);
    ensure(chunk>=1 && chunk<=512,"invalid chunk");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = std::stoi(argv[5]);
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1],mp),llama_model_free);
    ensure(bool(model),"model loading failed");
    char arch[64]{};
    ensure(llama_model_meta_val_str(model.get(),"general.architecture",arch,sizeof arch)>0 &&
           std::string(arch)=="muse-glimmer" && llama_model_n_embd(model.get())==dim &&
           llama_model_n_layer(model.get())>=2, "wrong target");
    const auto *vocab = llama_model_get_vocab(model.get());
    for (auto id : s.ids) ensure(id>=0 && id<llama_vocab_n_tokens(vocab),"bad token ID");

    auto base = prefill(model.get(),s.ids,chunk,true);
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(nullptr,ggml_free);
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer(
        nullptr,ggml_backend_buffer_free);
    if (s.alpha>0) {
        read(&s.gamma,4); read(&s.bias,4); read(&s.tau,4); read(&s.eps,4);
        ensure(std::isfinite(s.gamma) && std::isfinite(s.bias) && s.tau>=0 &&
               s.tau<=1 && s.eps>0 && std::isfinite(s.eps),"bad adapter metadata");
        s.rows.resize(n*6144);
        read(s.rows.data(),s.rows.size()*4);
        ctx.reset(ggml_init({8*ggml_tensor_overhead(),nullptr,true}));
        ensure(bool(ctx),"ggml_init failed");
        s.wk = ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,6144,dim);
        s.wv = ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,6144,dim);
        s.ne = ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,6144);
        s.nh = ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,dim);
        s.nk = ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,dim);
        auto dev = ggml_backend_dev_by_type(mp.n_gpu_layers ? GGML_BACKEND_DEVICE_TYPE_GPU :
                                                             GGML_BACKEND_DEVICE_TYPE_CPU);
        ensure(dev,"requested backend unavailable");
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(),ggml_backend_dev_buffer_type(dev)));
        ensure(bool(buffer),"V3 allocation failed");
        ggml_backend_buffer_set_usage(buffer.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::cerr << "V3 weights on " << ggml_backend_dev_name(dev) << " alpha=" << s.alpha << '\n';
        for (auto *t : {s.wk,s.wv,s.ne,s.nh,s.nk}) {
            std::vector<float> data(ggml_nelements(t));
            read(data.data(),ggml_nbytes(t));
            ggml_backend_tensor_set(t,data.data(),0,ggml_nbytes(t));
        }
    }
    muse_v3_bind(&s);
    auto test = prefill(model.get(),s.ids,chunk,true);
    muse_v3_bind(nullptr);
    std::ofstream out(argv[3],std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    for (auto *v : {&base.hidden,&test.hidden,&base.logits,&test.logits})
        out.write(reinterpret_cast<const char *>(v->data()),v->size()*4);
    out.close();
}
}
int main(int argc, char **argv) {
    if (argc!=6) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    int status=0;
    try { run(argv); }
    catch (const std::exception &e) {
        std::cerr << "V3 probe failed: " << e.what() << '\n';
        status=1;
    }
    llama_backend_free();
    return status;
}

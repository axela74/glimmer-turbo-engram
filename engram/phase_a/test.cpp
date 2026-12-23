#include "prefill.hpp"
#include "storage.hpp"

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
    v3_storage storage;
    if (s.alpha>0) {
        read(&s.gamma,4); read(&s.bias,4); read(&s.tau,4); read(&s.eps,4);
        ensure(std::isfinite(s.gamma) && std::isfinite(s.bias) && s.tau>=0 &&
               s.tau<=1 && s.eps>0 && std::isfinite(s.eps),"bad adapter metadata");
        s.rows.resize(n*6144);
        read(s.rows.data(),s.rows.size()*4);
        storage.upload(s,mp.n_gpu_layers != 0,read);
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

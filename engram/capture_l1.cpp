// Diagnostic prefill only. Link to the same libllama as glimmer-turbo.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int dim = 6656;
void ensure(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

struct Result {
    std::vector<float> logits, hidden;
};

Result prefill(llama_model *model, const std::vector<llama_token> &ids,
               int chunk, bool capture) {
    auto params = llama_context_default_params();
    params.n_ctx = std::max(512, int(ids.size()) + 32);
    params.n_batch = params.n_ubatch = chunk;
    params.n_seq_max = 1;
    params.n_outputs_max = params.n_outputs_max_per_seq = 1;
    params.type_k = params.type_v = GGML_TYPE_Q8_0;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model, params), llama_free);
    ensure(bool(ctx), "context creation failed");
    if (capture) llama_set_embeddings_layer_inp(ctx.get(), 1, true);
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    ensure(bool(batch), "batch allocation failed");
    Result result;
    for (int base = 0; base < int(ids.size()); base += chunk) {
        const int n = std::min(chunk, int(ids.size())-base);
        llama_batch_ext_clear(batch.get());
        for (int j=0; j<n; ++j) {
            const llama_pos pos = base+j;
            const int idx = llama_batch_ext_add_token(batch.get(), 0, ids[pos]);
            ensure(idx == j && llama_batch_ext_set_pos(batch.get(),idx,&pos) &&
                   llama_batch_ext_set_output_logits(batch.get(),idx,j==n-1),
                   "invalid token batch");
        }
        ensure(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
               "prefill failed");
        if (capture) {
            const float *x = llama_get_embeddings_layer_inp(ctx.get(), 1);
            ensure(x, "no layer input");
            result.hidden.insert(result.hidden.end(), x, x + dim*n);
        }
    }
    const float *z = llama_get_logits_ith(ctx.get(), -1);
    ensure(z, "missing final logits");
    result.logits.assign(z, z + llama_vocab_n_tokens(llama_model_get_vocab(model)));
    for (float v : result.logits) ensure(std::isfinite(v), "invalid logits");
    return result;
}

void run(char **argv) {
    int chunk = std::stoi(argv[3]);
    ensure(chunk >= 1 && chunk <= 512, "bad chunk");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = std::stoi(argv[4]);
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    ensure(bool(model), "model loading failed");
    char arch[64]{};
    ensure(llama_model_meta_val_str(model.get(),"general.architecture",arch,sizeof arch)>0 &&
           std::string(arch)=="muse-glimmer" && llama_model_n_embd(model.get())==dim &&
           llama_model_n_layer(model.get())>=2, "expected Muse Glimmer target");
    const auto *vocab = llama_model_get_vocab(model.get());
    ensure(llama_vocab_n_tokens(vocab)==202048, "unexpected vocabulary");
    const std::string text(std::istreambuf_iterator<char>(std::cin), {});
    ensure(!text.empty() && text.size()<=65536, "bad text length");
    std::vector<llama_token> ids(text.size()+8);
    const int n = llama_tokenize(vocab,text.data(),text.size(),ids.data(),ids.size(),true,false);
    ensure(n > 0 && n <= 4096, "expected 1..4096 prompt tokens");
    ids.resize(n);
    auto result = prefill(model.get(),ids,chunk,true);
    ensure(result.hidden.size()==ids.size()*dim, "wrong layer size");
    if (std::stoi(argv[5])) {
        auto base = prefill(model.get(),ids,chunk,false);
        float max_diff = 0;
        for (size_t j=0;j<base.logits.size();++j)
            max_diff = std::max(max_diff,std::abs(base.logits[j]-result.logits[j]));
        const auto top = [](const auto &v) {return std::max_element(v.begin(),v.end())-v.begin();};
        std::cerr << "Final logits max_abs=" << max_diff << " top1 baseline="
                  << top(base.logits) << " capture=" << top(result.logits) << '\n';
        ensure(top(base.logits)==top(result.logits), "capture changed top-1");
    }
    std::ofstream out(argv[2],std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write("MUSEL101",8);
    for (int i=0;i<n;++i) {
        char piece[512];
        int len = llama_token_to_piece(vocab,ids[i],piece,sizeof piece,0,false);
        ensure(len>=0 && len<=int(sizeof piece),"bad token piece");
        const int32_t header[] = {i,ids[i],len};
        out.write(reinterpret_cast<const char*>(header),sizeof header);
        out.write(piece,len);
        out.write(reinterpret_cast<const char*>(result.hidden.data()+i*dim),dim*sizeof(float));
    }
    out.close();
}
}
int main(int argc, char **argv) {
    if (argc != 6) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    int status=0;
    try { run(argv); }
    catch (const std::exception &e) {
        std::cerr << "Capture failed: " << e.what() << '\n';
        status=1;
    }
    llama_backend_free();
    return status;
}

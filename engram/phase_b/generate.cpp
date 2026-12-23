// One fresh context per arm, no speculative decoding or prefix sharing.
#include "storage.hpp"
#include "../muse_bridge.hpp"
#include "../l1_rows.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <atomic>
#include <future>
#include <cstring>

namespace {
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}
void check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }

struct Donor {
    std::unique_ptr<engram::MuseBridge> bridge;
    int fd = -1;
    ~Donor() { if (fd >= 0) close(fd); }
};

struct Stats {
    double bridge = 0, lookup = 0, graph = 0;
    int processed = 0, valid = 0;
    std::vector<std::pair<int,float>> gates;
    json report(double wall) const {
        return {{"processed",processed},{"seconds",wall},{"tok_s",wall>0 ? processed/wall : 0},
                {"bridge_s",bridge},{"lookup_s",lookup},{"graph_s",graph},{"valid",valid},
                {"active",gates.size()},{"gates",gates}};
    }
};

struct Binding {
    explicit Binding(v3_state &s) { muse_v3_bind(&s); }
    ~Binding() { muse_v3_bind(nullptr); }
};

json generate(llama_model *model, const std::vector<llama_token> &prompt, const json &cfg,
              v3_state &s, Donor &donor, float alpha) {
    const int chunk=cfg.at("chunk"), limit=cfg.at("max_tokens"), workers=cfg.at("workers");
    const int total=int(prompt.size())+limit;
    check(chunk>=1 && chunk<=512 && limit>0 && limit<=32768 && total<=65536 &&
          workers>=1 && workers<=32 && alpha>=0 && alpha<=1,"bad generation limits");
    const auto *vocab = llama_model_get_vocab(model);
    s.alpha=alpha;
    s.ids=prompt;
    s.row_base=0;
    s.trace=alpha>0 && cfg.at("trace").get<bool>();
    s.gate=nullptr;
    engram::Window window{};
    Binding binding(s);
    auto params=llama_context_default_params();
    params.n_ctx=std::max(512,total);
    params.n_batch=params.n_ubatch=chunk;
    params.n_seq_max=1;
    params.n_outputs_max=params.n_outputs_max_per_seq=1;
    params.type_k=params.type_v=GGML_TYPE_Q8_0;
    params.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(
        llama_init_from_model(model,params),llama_free);
    check(bool(ctx),"context creation failed");
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()),llama_batch_ext_free);
    check(bool(batch),"batch creation failed");
    std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(
        llama_sampler_chain_init(llama_sampler_chain_default_params()),llama_sampler_free);
    const float temp=cfg.at("temperature");
    auto add=[&](llama_sampler *p){ check(p,"sampler creation failed"); llama_sampler_chain_add(sampler.get(),p); };
    if (temp==0) add(llama_sampler_init_greedy());
    else {
        add(llama_sampler_init_top_k(cfg.at("top_k")));
        add(llama_sampler_init_top_p(cfg.at("top_p"),1));
        add(llama_sampler_init_temp(temp));
        add(llama_sampler_init_dist(cfg.at("seed")));
    }

    auto process=[&](int base,int n,Stats &stats) {
        std::vector<engram::BridgeResult> records;
        if (alpha>0) {
            auto t=Clock::now();
            records.reserve(n);
            for (int j=0;j<n;++j) {
                records.push_back(donor.bridge->step(window,s.ids.at(base+j)));
                stats.valid+=records.back().valid;
            }
            stats.bridge+=elapsed(t);
            t=Clock::now();
            s.row_base=base;
            s.rows.assign(size_t(n)*6144,0.f);
            std::atomic<int> next{0};
            auto read_rows=[&] {
                engram::Vector row;
                for (int i=next++;i<n;i=next++) {
                    if (!records[i].valid) continue;
                    engram::lookup(donor.fd,records[i].rows,row);
                    std::copy(row.begin(),row.end(),s.rows.begin()+6144*i);
                }
            };
            std::vector<std::future<void>> tasks;
            for (int i=1;i<std::min(n,workers);++i)
                tasks.push_back(std::async(std::launch::async,read_rows));
            read_rows();
            for (auto &f:tasks) f.get();
            stats.lookup+=elapsed(t);
        }
        auto t=Clock::now();
        llama_batch_ext_clear(batch.get());
        for (int j=0;j<n;++j) {
            const llama_pos pos=base+j;
            const int idx=llama_batch_ext_add_token(batch.get(),0,s.ids.at(pos));
            check(idx==j && llama_batch_ext_set_pos(batch.get(),idx,&pos) &&
                  llama_batch_ext_set_output_logits(batch.get(),idx,j==n-1),"invalid batch");
        }
        s.gate=nullptr;
        check(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get())==0,"process failed");
        check(llama_get_logits_ith(ctx.get(),-1),"missing logits");
        if (s.trace) {
            check(s.gate && s.gate->type==GGML_TYPE_F32 && ggml_nelements(s.gate)==n,"gate trace mismatch");
            std::vector<float> gates(n);
            ggml_backend_tensor_get(s.gate,gates.data(),0,n*sizeof(float));
            for (int i=0;i<n;++i) {
                check(gates[i]>=0 && gates[i]<=1,"bad gate");
                if (records[i].valid && gates[i]>0) stats.gates.emplace_back(base+i,gates[i]);
            }
        }
        stats.graph+=elapsed(t);
        stats.processed+=n;
    };
    Stats pp,tg;
    const auto begin=Clock::now();
    for (int pos=0;pos<int(prompt.size());pos+=chunk)
        process(pos,std::min(chunk,int(prompt.size())-pos),pp);
    double pp_s=elapsed(begin);
    std::vector<llama_token> generated;
    std::string finish="length";
    llama_token stop=-1;
    auto first=Clock::now();
    for (int i=0;i<limit;++i) {
        const auto id=llama_sampler_sample(sampler.get(),ctx.get(),-1);
        if (!i) first=Clock::now();
        check(id>=0 && id<llama_vocab_n_tokens(vocab),"invalid sampled ID");
        if (llama_vocab_is_eog(vocab,id)) { finish="stop"; stop=id; break; }
        generated.push_back(id);
        if (i+1==limit) break;
        s.ids.push_back(id);
        process(int(s.ids.size())-1,1,tg);
    }
    const auto end=Clock::now();
    auto seconds=[](auto d){return std::chrono::duration<double>(d).count();};
    std::string text;
    for (auto id:generated) {
        char piece[1024];
        int n=llama_token_to_piece(vocab,id,piece,sizeof piece,0,true);
        check(n>=0 && size_t(n)<=sizeof piece,"bad output piece");
        text.append(piece,n);
    }
    return {{"alpha",alpha},{"prompt_tokens",prompt.size()},{"generated",generated.size()},
            {"finish",finish},{"eog_id",stop},{"ids",generated},{"raw",text},
            {"ttft_s",seconds(first-begin)},{"wall_s",seconds(end-begin)},
            {"prefill",pp.report(pp_s)},{"decode",tg.report(seconds(end-first))}};
}

void run(const std::string &dir) {
    const auto cfg=json::parse(std::ifstream(dir+"/config.json"));
    const bool cpu=cfg.at("cpu");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=cpu ? 0 : 999;
    check(cpu || ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU),"no GPU, use --cpu");
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        llama_model_load_from_file(cfg.at("model").get<std::string>().c_str(),mp),llama_model_free);
    check(bool(model),"model load failed");
    char arch[64]{};
    const auto *vocab=llama_model_get_vocab(model.get());
    check(llama_model_meta_val_str(model.get(),"general.architecture",arch,sizeof arch)>0 &&
          std::string(arch)=="muse-glimmer" && llama_model_n_embd(model.get())==6656 &&
          llama_vocab_n_tokens(vocab)==202048,"wrong model");
    v3_state s{};
    v3_storage storage;
    Donor donor;
    std::ofstream out(dir+"/runs.jsonl");
    out.exceptions(std::ios::failbit | std::ios::badbit);
    // B1.5 streams one record per completed arm. Never send answer keys to the engine.
    const bool batch_mode=cfg.contains("jobs");
    auto execute=[&](const json &job) {
        const std::string text=job.at("prompt");
        check(!text.empty() && text.size()<=1048576,"bad prompt length");
        std::vector<llama_token> prompt(text.size()+32);
        int n=llama_tokenize(vocab,text.data(),text.size(),prompt.data(),prompt.size(),true,cfg.at("chat"));
        check(n>0 && n<=65536,"tokenization failed");
        prompt.resize(n);
        if (cfg.at("chat").get<bool>())
            check(prompt[0]==llama_vocab_bos(vocab) && n>1 && prompt[1]>=200000,"unexpected chat tokenizer");
        for (float a:job.at("alphas")) {
            if (a>0 && !donor.bridge) {
                donor.bridge=std::make_unique<engram::MuseBridge>((dir+"/bundle").c_str());
                donor.fd=open(cfg.at("shard").get<std::string>().c_str(),O_RDONLY|O_CLOEXEC);
                struct stat st{};
                check(donor.fd>=0 && !fstat(donor.fd,&st) && st.st_size==engram::file_bytes,"invalid donor");
                std::ifstream in(dir+"/weights",std::ios::binary);
                in.exceptions(std::ios::badbit|std::ios::failbit);
                auto read=[&](void *p,size_t size){in.read(static_cast<char *>(p),size);};
                read(&s.gamma,4);read(&s.bias,4);read(&s.tau,4);read(&s.eps,4);
                check(std::isfinite(s.gamma) && std::isfinite(s.bias) && s.tau>=0 &&
                      s.tau<=1 && s.eps>0 && std::isfinite(s.eps),"bad weights");
                s.alpha=a;
                storage.upload(s,!cpu,read);
            }
            auto data=generate(model.get(),prompt,cfg,s,donor,a);
            if (batch_mode) data["case"]=job.at("case");
            auto &stream = batch_mode ? std::cout : static_cast<std::ostream &>(out);
            if (batch_mode) stream << "B15 ";
            stream << data.dump(-1,' ',false,json::error_handler_t::replace) << std::endl;
            std::cerr << "B1 alpha=" << a << " generated=" << data.at("generated")
                      << " finish=" << data.at("finish") << '\n';
        }
    };
    if (batch_mode) {
        for (const auto &job:cfg.at("jobs")) execute(job);
    } else {
        execute(cfg);
    }
}
}
int main(int argc,char **argv) {
    if (argc!=2) return 2;
    ggml_backend_load_all();
    llama_backend_init();
    int status=0;
    try { run(argv[1]); }
    catch (const std::exception &e) {
        std::cerr << "B1 failed: " << e.what() << '\n';
        status=1;
    }
    llama_backend_free();
    return status;
}

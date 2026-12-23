"""Generate an isolated recall binary from the same B1 graph and stepping code."""
from pathlib import Path
import sys

def source():
    code=(Path(__file__).resolve().parents[1]/"phase_b/generate.cpp").read_text()
    def change(anchor,replacement):
        nonlocal code
        if code.count(anchor)!=1:
            raise ValueError(f"B1 source changed around {anchor}")
        code=code.replace(anchor,replacement)
    change("Donor &donor, float alpha) {", """Donor &donor, float alpha,
        const std::vector<int>* forced=nullptr) {
    recall::Score score;""")
    change("Never send answer keys to the engine.","Targets are used only for forced scoring.")
    change('limit=cfg.at("max_tokens")','limit=forced ? int(forced->size()) : cfg.at("max_tokens").get<int>()')
    change('const auto id=llama_sampler_sample(sampler.get(),ctx.get(),-1);','''// Position zero sees only the prompt. The chosen gold ID is fed below.
        const auto id=forced ? score.observe(llama_get_logits_ith(ctx.get(),-1),202048,*forced,i)
                             : llama_sampler_sample(sampler.get(),ctx.get(),-1);''')
    change('std::string text;', 'std::string text; int line_tokens=0; bool ended=false;')
    change('text.append(piece,n);', r"""text.append(piece,n);
        if (!ended) {
            ++line_tokens;
            auto at=text.find_first_not_of(" \t\n\r");
            if(at!=std::string::npos && text.find_first_of("\n\r",at)!=std::string::npos) ended=true;
        }""")
    change('{"raw",text}', '{"raw",text},{"line_tokens",line_tokens}')
    change('return {{"alpha",alpha}', '''if (forced) {
        check(generated==*forced && score.nll.size()==forced->size(),"incorrect teacher alignment");
        return {{"ids",generated},{"nll",score.nll},{"ranks",score.ranks},{"best",score.best},
                {"prefill",pp.report(pp_s)},{"decode",tg.report(seconds(end-first))}};
    }
    return {{"alpha",alpha}''')
    change('true,cfg.at("chat"))','true,job.at("chat"))')
    change('if (cfg.at("chat").get<bool>())','if (job.at("chat").get<bool>())')
    change('for (float a:job.at("alphas")) {','''const std::string answer=job.at("target");
        std::vector<int> gold(answer.size()+32);
        const int count=llama_tokenize(vocab,answer.data(),answer.size(),gold.data(),gold.size(),false,false);
        check(count>0 && count<=64,"bad gold token count");
        gold.resize(count);
        // Reject boundary merges, extra BOS/EOS or unexpected special markers.
        auto full=text+answer;
        std::vector<int> joint(full.size()+32);
        int sz=llama_tokenize(vocab,full.data(),full.size(),joint.data(),joint.size(),true,job.at("chat"));
        check(sz==n+count && sz<=int(joint.size()) && std::equal(prompt.begin(),prompt.end(),joint.begin())
              && std::equal(gold.begin(),gold.end(),joint.begin()+n),"unstable answer boundary");
        for (float a:job.at("alphas")) {''')
    change('if (batch_mode) data["case"]', '''// Separate fresh context and token window. Generation never receives the target.
            data["teacher"]=generate(model.get(),prompt,cfg,s,donor,a,&gold);
            if (batch_mode) data["case"]''')
    return '#include "score.hpp"\n'+code

if __name__=="__main__":
    with Path(sys.argv[1]).open("w") as f:
        f.write(source())

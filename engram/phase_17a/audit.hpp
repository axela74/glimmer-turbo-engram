#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <nlohmann/json.hpp>

// One pair per prompt, in order. Discard comparisons beyond the first
// different prediction: subsequent logit vectors have different inputs.
struct Audit {
    using result = nlohmann::json;
    size_t width = 202048;
    std::vector<float> base;
    std::vector<int> ids;
    std::vector<double> errors;
    std::vector<bool> changed;
    bool reference = false;
    size_t steps = 0;
    void begin(float alpha, int limit) {
        if (limit < 1 || limit > 128 || (alpha != 0 && alpha != 1))
            throw std::runtime_error("audit requires alpha 0/1 and max_tokens <= 128");
        reference = alpha == 0;
        if (reference) {
            base.clear();
            ids.clear();
            base.reserve(width*limit);
        } else if (ids.empty()) throw std::runtime_error("baseline missing");
        steps=0;
        errors.clear();
        changed.clear();
    }
    void observe(const float *p) {
        if (!p) throw std::runtime_error("missing logits");
        if (reference) {
            for (size_t j=0;j<width;++j)
                if (!std::isfinite(p[j])) throw std::runtime_error("nonfinite baseline logits");
            base.insert(base.end(),p,p+width);
        } else {
            double e=0;
            const auto *q=steps<ids.size() ? base.data()+steps*width : nullptr;
            for (size_t j=0;j<width;++j) {
                if (!std::isfinite(p[j])) throw std::runtime_error("nonfinite test logits");
                if (q) e=std::max(e,std::abs(double(p[j])-q[j]));
            }
            errors.push_back(e);
            changed.push_back(q && std::memcmp(q,p,width*sizeof(float))!=0);
        }
        ++steps;
    }
    result finish(std::vector<int> tokens, int stop) {
        if (stop>=0) tokens.push_back(stop);
        if (!steps || steps!=tokens.size()) throw std::runtime_error("sample count mismatch");
        if (reference) { ids=tokens; return {{"steps",steps}}; }
        size_t n=0;
        int first_token=-1,first_logit=-1;
        double worst=0;
        for (;n<std::min(ids.size(),steps);++n) {
            if (changed[n] && first_logit<0) first_logit=int(n);
            worst=std::max(worst,errors[n]);
            if (ids[n]!=tokens[n]) { first_token=int(n++); break; }
        }
        if (first_token<0 && ids.size()!=steps) throw std::runtime_error("unexplained length mismatch");
        ids.clear();
        return {{"steps",steps},{"compared",n},{"first_token",first_token},
                {"first_logit",first_logit},{"max_abs",worst},{"prefill_max_abs",errors.front()}};
    }
};
static Audit audit;

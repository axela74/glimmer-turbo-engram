#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <nlohmann/json.hpp>

namespace recall {
struct Score {
    std::vector<double> nll;
    std::vector<int> ranks;
    std::vector<int> best;
    int observe(const float *logits, int width, const std::vector<int>& targets, int step) {
        if (!logits || int(nll.size())!=step) throw std::runtime_error("invalid teacher step");
        int token=targets.at(step);
        if (token<0 || token>=width || !std::isfinite(logits[token]))
            throw std::runtime_error("invalid gold logit");
        int top=0,rank=1;
        for(int j=0;j<width;++j) {
            if (std::isnan(logits[j]) || (std::isinf(logits[j]) && logits[j]>0))
                throw std::runtime_error("bad logit");
            if(logits[j]>logits[top]) top=j;
            if(logits[j]>logits[token] || (logits[j]==logits[token] && j<token)) ++rank;
        }
        const double mx=logits[top];
        double sum=0;
        for(int j=0;j<width;++j) sum+=std::exp(double(logits[j])-mx);
        nll.push_back((mx-double(logits[token]))+std::log(sum));
        ranks.push_back(rank);
        best.push_back(top);
        return token;
    }
};
}

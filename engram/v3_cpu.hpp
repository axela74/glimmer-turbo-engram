#pragma once
// Single-stream Muse V3 CPU reference, following B-Line v1.5.0-rc1
// src/engram_graft/graft_adapter.cpp (apply_layer1_host). No SYCL dependencies.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace engram {
struct V3Weights {
    int dm, de;
    const std::uint16_t *key, *value; // BF16 [dm, de], row major
    const float *norm_e, *norm_h, *norm_k;
    float gamma, bias, tau, eps;
};

struct V3Trace {
    double logit = 0, probability = 0, gate = 0;
    std::vector<float> key, value; // value already includes gamma
};

inline float expand_bf16(std::uint16_t bits) {
    std::uint32_t raw = std::uint32_t(bits) << 16;
    float value;
    static_assert(sizeof(value) == sizeof(raw));
    std::memcpy(&value, &raw, sizeof(value));
    return value;
}

// h is the residual after layer 0. e contains 24 ordered, decoded rows.
// Caller owns the buffers. Float64 accumulation is intentional for validation.
inline V3Trace apply_v3(const V3Weights &w, const float *e, float *h,
                        float alpha = 1.f, bool valid = true) {
    if (!std::isfinite(alpha) || !(w.tau >= 0 && w.tau <= 1) ||
        !(w.eps > 0) || !std::isfinite(w.eps) || w.dm <= 0 || w.de <= 0)
        throw std::invalid_argument("invalid V3 parameters");
    V3Trace t;
    if (!valid || alpha == 0) return t;
    if (!e || !h || !w.key || !w.value || !w.norm_e || !w.norm_h || !w.norm_k)
        throw std::invalid_argument("missing V3 buffers");

    double ee = 0;
    for (int j = 0; j < w.de; ++j) ee += double(e[j]) * e[j];
    const double re = 1.0 / std::sqrt(ee / w.de + w.eps);
    std::vector<float> x(w.de);
    for (int j = 0; j < w.de; ++j) x[j] = float(e[j] * re * w.norm_e[j]);

    t.key.resize(w.dm);
    t.value.resize(w.dm);
    double hh = 0, kk = 0;
    for (int i = 0; i < w.dm; ++i) {
        const auto base = std::size_t(i) * w.de;
        double k = 0, v = 0;
        for (int j = 0; j < w.de; ++j) {
            k += double(expand_bf16(w.key[base+j])) * x[j];
            v += double(expand_bf16(w.value[base+j])) * x[j];
        }
        t.key[i] = float(k);
        t.value[i] = float(w.gamma * v);
        if (!std::isfinite(t.key[i]) || !std::isfinite(t.value[i]))
            throw std::runtime_error("nonfinite projection");
        kk += k*k; // B-Line accumulates before the float32 cast
        hh += double(h[i])*h[i];
    }
    const double rh = 1.0 / std::sqrt(hh / w.dm + w.eps);
    const double rk = 1.0 / std::sqrt(kk / w.dm + w.eps);
    double dot = 0;
    for (int i = 0; i < w.dm; ++i)
        dot += (h[i]*rh*w.norm_h[i]) * (t.key[i]*rk*w.norm_k[i]);
    t.logit = dot / std::sqrt(double(w.dm)) + w.bias;
    if (!std::isfinite(t.logit)) throw std::runtime_error("nonfinite logit");
    t.probability = 1.0 / (1.0 + std::exp(-t.logit));
    t.gate = std::max(0.0, t.probability - w.tau);
    const double scale = alpha * t.gate;
    if (scale != 0)
        for (int i = 0; i < w.dm; ++i) h[i] = float(h[i] + scale*t.value[i]);
    return t;
}
} // namespace engram

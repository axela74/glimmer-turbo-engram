#pragma once
#include "l1_indices.hpp"
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#ifndef PCRE2_CODE_UNIT_WIDTH
#define PCRE2_CODE_UNIT_WIDTH 8
#endif
#include <pcre2.h>

namespace engram {
// Copy this state for a speculative branch, including unfinished code points.
struct Window {
    std::string text, pending;
    static int width(unsigned char c) {
        if (c < 128) return 1;
        if (c < 194 || c > 244) return 0;
        return c < 224 ? 2 : c < 240 ? 3 : 4;
    }
    bool continuation(unsigned char c) const {
        if (c < 128 || c > 191) return false;
        if (pending.size() != 1) return true;
        switch (static_cast<unsigned char>(pending.front())) {
            case 224: return c >= 160;
            case 237: return c < 160;
            case 240: return c >= 144;
            case 244: return c < 144;
            default: return true;
        }
    }
    bool push(const std::string &piece) {
        if (piece.empty() || piece.size() > 256) {
            text.clear();
            pending.clear();
            return false;
        }
        bool ok = true;
        for (unsigned char c : piece) {
            if (!pending.empty()) {
                if (continuation(c)) {
                    pending += char(c);
                    if (int(pending.size()) == width(pending.front())) {
                        text += pending;
                        pending.clear();
                    }
                    continue;
                }
                ok = false;
                pending.clear(); // try c again as a lead byte
            }
            if (!width(c)) ok = false;
            else if (c < 128) text += char(c);
            else pending += char(c);
        }
        if (text.size() > 256) {
            auto pos = text.size()-256;
            while ((text[pos] & 192) == 128) ++pos;
            text.erase(0, pos);
        }
        return ok && pending.empty() && !text.empty();
    }
};

struct BridgeResult {
    bool valid = false;
    std::vector<int> donor; // last four IDs, chronological
    L1History::Rows rows{};
};

class MuseBridge {
    using Pattern = std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)>;
    using Match = std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)>;
    struct Rule { unsigned rank, id; };
    std::vector<std::string> pieces;
    std::vector<Pattern> patterns;
    std::array<unsigned,256> alphabet{};
    std::unordered_map<uint64_t, Rule> rules;
    std::vector<unsigned> compressed;
    L1History::Rows primes{};
    L1History::Factors factors{};

    static uint64_t pair(unsigned a, unsigned b) { return (uint64_t(a)<<32) | b; }

    void bpe(std::string_view s, std::vector<int> &ids) const {
        std::vector<unsigned> part;
        part.reserve(s.size());
        for (unsigned char c : s) part.push_back(alphabet[c]);
        for (;;) {
            Rule best{127741, 0};
            size_t pos = 0;
            for (size_t j=1; j<part.size(); ++j) {
                auto it = rules.find(pair(part[j-1], part[j]));
                if (it != rules.end() && it->second.rank < best.rank) {
                    pos = j;
                    best = it->second;
                }
            }
            if (!pos) break;
            part[pos-1] = best.id;
            part.erase(part.begin()+pos);
        }
        ids.insert(ids.end(), part.begin(), part.end());
    }

    void split(std::string_view s, size_t depth, pcre2_match_data *m,
               std::vector<int> &ids) const {
        if (s.empty()) return;
        if (depth == patterns.size()) { bpe(s, ids); return; }
        size_t pos = 0;
        while (pos < s.size()) {
            int rc = pcre2_match(patterns[depth].get(), (PCRE2_SPTR)s.data(), s.size(),
                                 pos, 0, m, nullptr);
            if (rc == PCRE2_ERROR_NOMATCH) break;
            if (rc < 0) throw std::runtime_error("donor split failed");
            const auto v = pcre2_get_ovector_pointer(m);
            const size_t a = v[0], b = v[1];
            if (a >= b) throw std::runtime_error("empty regex match");
            split(s.substr(pos,a-pos), depth+1, m, ids);
            split(s.substr(a,b-a), depth+1, m, ids);
            pos = b;
        }
        split(s.substr(pos), depth+1, m, ids);
    }

public:
    explicit MuseBridge(const char *file) {
        static_assert(sizeof(unsigned)==4);
        std::ifstream in(file, std::ios::binary);
        in.exceptions(std::ios::failbit | std::ios::badbit);
        char magic[8];
        in.read(magic,8);
        if (std::string(magic,8)!="MGL1B001") throw std::runtime_error("bad bridge file");
        auto number = [&]() {
            unsigned n;
            in.read(reinterpret_cast<char*>(&n),4);
            return n;
        };
        auto blob = [&]() {
            const unsigned n = number();
            if (n>1024) throw std::runtime_error("bad bridge field");
            std::string s(n,0);
            in.read(s.data(),n);
            return s;
        };
        pieces.reserve(202048);
        for (int i=0;i<202048;++i) pieces.push_back(blob());
        for (int i=0;i<3;++i) {
            auto s = blob();
            int error;
            PCRE2_SIZE off;
            Pattern p(pcre2_compile((PCRE2_SPTR)s.data(),s.size(),PCRE2_UTF|PCRE2_UCP,
                                    &error,&off,nullptr),pcre2_code_free);
            if (!p) throw std::runtime_error("invalid donor pattern");
            patterns.push_back(std::move(p));
        }
        for (auto &id : alphabet) id = number();
        rules.reserve(127741);
        for (unsigned rank=0;rank<127741;++rank) {
            const unsigned left=number(), right=number(), id=number();
            rules.emplace(pair(left,right),Rule{rank,id});
        }
        compressed.resize(129280);
        for (auto &v : compressed) v = number();
        for (auto &v : primes) v = number();
        for (auto &v : factors) in.read(reinterpret_cast<char*>(&v),8);
    }

    BridgeResult step(Window &state, int id) const {
        BridgeResult out;
        if (id < 0 || size_t(id)>=pieces.size()) throw std::out_of_range("Muse token ID");
        if (!state.push(pieces[id])) return out;
        Match m(pcre2_match_data_create(1,nullptr),pcre2_match_data_free);
        if (!m) throw std::bad_alloc();
        split(state.text,0,m.get(),out.donor);
        if (out.donor.empty()) return out;
        if (out.donor.size()>4) out.donor.erase(out.donor.begin(),out.donor.end()-4);
        L1History hist;
        for (int t : out.donor) out.rows = hist.step(compressed.at(t),primes,factors);
        out.valid = true;
        return out;
    }
};

struct BridgeTree {
    std::vector<Window> nodes;
    BridgeResult append(const MuseBridge &bridge, const Window &base, int parent, int token) {
        if (parent < -1 || parent >= int(nodes.size())) throw std::out_of_range("tree parent");
        Window child = parent < 0 ? base : nodes[parent];
        auto out = bridge.step(child,token);
        nodes.push_back(std::move(child));
        return out;
    }
    void commit(Window &state, int accepted) const {
        if (accepted != -1) state = nodes.at(accepted);
    }
};
} // namespace engram

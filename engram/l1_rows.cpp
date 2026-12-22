// CPU reference for DeepSeek Flash 1214 L1. Called by check_rows.py after
// safetensors validation. Output: 256 native float32 values per requested row.
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
#include <unistd.h>

namespace {
static_assert(sizeof(off_t) >= 8 && sizeof(float) == 4);
constexpr off_t rows = 384006168;
constexpr off_t weights = 664;
constexpr off_t scales = weights + rows * 256;
constexpr off_t file_bytes = 101535150936;

void read_exact(int fd, off_t pos, unsigned char *dst, size_t count) {
    while (count) {
        const auto n = pread(fd, dst, count, pos);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) throw std::system_error(errno, std::generic_category(), "pread");
        if (n == 0) throw std::runtime_error("short row");
        pos += n;
        dst += n;
        count -= n;
    }
}

float e4m3(unsigned char b) {
    const int exp = (b >> 3) & 15, frac = b & 7;
    if (exp == 15 && frac == 7) throw std::runtime_error("invalid E4M3");
    const float x = std::ldexp(float(exp ? 8 + frac : frac), exp ? exp - 10 : -9);
    return b & 128 ? -x : x;
}

std::array<float, 256> decode(int fd, off_t id) {
    if (id < 0 || id >= rows) throw std::out_of_range("L1 row id");
    unsigned char w[256], s[8];
    read_exact(fd, weights + id * 256, w, sizeof w);
    read_exact(fd, scales + id * 8, s, sizeof s);
    std::array<float, 256> result{};
    for (int i = 0; i < 256; ++i) {
        if (s[i/32] == 255) throw std::runtime_error("invalid E8M0");
        result[i] = std::ldexp(e4m3(w[i]), int(s[i/32]) - 127);
        if (!std::isfinite(result[i])) throw std::runtime_error("overflow");
    }
    return result;
}
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { std::perror("open"); return 1; }
    try {
        struct stat st{};
        if (fstat(fd, &st) || st.st_size != file_bytes)
            throw std::runtime_error("unexpected 1214 shard size");
        for (int i = 2; i < argc; ++i) {
            char *end = nullptr;
            const auto id = std::strtoll(argv[i], &end, 10);
            if (end == argv[i] || *end) throw std::runtime_error("bad row id");
            const auto row = decode(fd, id);
            if (std::fwrite(row.data(), sizeof(float), row.size(), stdout) != row.size())
                throw std::runtime_error("write error");
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        close(fd);
        return 1;
    }
    close(fd);
    return std::fflush(stdout) != 0;
}

#include "l1_rows.hpp"

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { std::perror("open"); return 1; }
    try {
        struct stat st{};
        if (fstat(fd, &st) || st.st_size != engram::file_bytes)
            throw std::runtime_error("unexpected 1214 shard size");
        for (int i = 2; i < argc; ++i) {
            char *end = nullptr;
            const auto id = std::strtoll(argv[i], &end, 10);
            if (end == argv[i] || *end) throw std::runtime_error("bad row id");
            const auto row = engram::decode(fd, id);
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

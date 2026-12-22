#include "muse_bridge.hpp"
#include <iostream>
#include "l1_rows.hpp"

// Diagnostic protocol: linear token, tree node, commit, save, restore or reset.
int main(int argc, char **argv) try {
    if (argc != 2 && argc != 4) return 2;
    engram::MuseBridge bridge(argv[1]);
    engram::Window state, saved;
    engram::BridgeTree tree;
    char op;
    int parent, id;
    engram::BridgeResult r;
    while (std::cin >> op >> parent >> id) {
        switch (op) {
            case 'L': r = bridge.step(state,id); break;
            case 'T': r = tree.append(bridge,state,parent,id); break;
            case 'C': tree.commit(state,parent); tree.nodes.clear(); continue;
            case 'S': saved = state; continue;
            case 'R': state = saved; tree.nodes.clear(); continue;
            case 'X': state = {}; tree.nodes.clear(); continue;
            default: throw std::invalid_argument("bad operation");
        }
        std::cout << r.valid;
        if (r.valid) {
            for (auto v : r.donor) std::cout << ' ' << v;
            for (auto v : r.rows) std::cout << ' ' << v;
        }
        std::cout << '\n';
    }
    if (argc == 4) {
        if (!r.valid) throw std::runtime_error("last token skipped");
        int fd = open(argv[2], O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) || st.st_size != engram::file_bytes)
            throw std::runtime_error("invalid shard");
        engram::Vector out;
        engram::lookup(fd, r.rows, out);
        close(fd);
        std::ofstream file(argv[3], std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write(reinterpret_cast<const char*>(out.data()), sizeof(float)*out.size());
        file.close();
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

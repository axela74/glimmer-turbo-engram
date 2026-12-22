// Linux benchmark driver for lookup.py. Input: primes, factors, compressed donor ids.
#include "l1_rows.hpp"
#include <chrono>
#include <fstream>
#include <future>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;
using Batch = std::vector<engram::L1History::Rows>;

static long long storage_bytes() {
    std::ifstream in("/proc/self/io");
    std::string key;
    long long value;
    while (in >> key >> value) if (key == "read_bytes:") return value;
    return -1;
}

static Batch read_batch() {
    engram::L1History history;
    engram::L1History::Rows primes{};
    engram::L1History::Factors mult{};
    for (auto &p : primes) if (!(std::cin >> p)) throw std::runtime_error("missing primes");
    for (auto &m : mult) if (!(std::cin >> m)) throw std::runtime_error("missing factors");
    Batch batch;
    int id;
    while (std::cin >> id) batch.push_back(history.step(id, primes, mult));
    if (batch.empty() || !std::cin.eof()) throw std::runtime_error("bad input");
    return batch;
}

static void bench(int fd, const Batch &batch, int workers, int pass) {
    std::vector<double> us(batch.size());
    std::vector<double> sums(batch.size());
    auto task = [&](int worker) {
        engram::Vector out;
        for (size_t i = worker; i < batch.size(); i += workers) {
            const auto start = Clock::now();
            engram::lookup(fd, batch[i], out);
            us[i] = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
            // Consume every element outside the single-vector timer.
            double sum = 0;
            for (float v : out) sum += std::abs(v);
            sums[i] = sum;
        }
    };
    const auto before = storage_bytes();
    const auto t0 = Clock::now();
    std::vector<std::future<void>> jobs;
    for (int i = 1; i < workers; ++i) jobs.push_back(std::async(std::launch::async, task, i));
    task(0);
    for (auto &job : jobs) job.get();
    const double seconds = std::chrono::duration<double>(Clock::now()-t0).count();
    const auto after = storage_bytes();
    std::sort(us.begin(), us.end());
    auto pct = [&](int n) { return us[(n*us.size()+99)/100-1]; };
    double checksum = 0;
    for (double s : sums) checksum += s;
    std::cout.precision(17);
    std::cout << "{\"pass\":" << pass << ",\"seconds\":" << seconds
              << ",\"p50_us\":" << pct(50) << ",\"p95_us\":" << pct(95)
              << ",\"p99_us\":" << pct(99) << ",\"max_us\":" << us.back()
              << ",\"read_bytes\":" << (before < 0 || after < 0 ? -1 : after-before)
              << ",\"sum_abs\":" << checksum << "}" << std::endl;
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const int fd = open(argv[1], O_RDONLY | O_CLOEXEC);
    if (fd < 0) { std::perror("open"); return 1; }
    try {
        struct stat st{};
        if (fstat(fd, &st) || st.st_size != engram::file_bytes)
            throw std::runtime_error("expected full Flash 1214 shard 47");
        const int workers = std::stoi(argv[2]), passes = std::stoi(argv[3]);
        const Batch batch = read_batch();
        if (workers < 1 || workers > 32 || passes < 0 || passes > 20)
            throw std::invalid_argument("invalid benchmark parameters");
        if (passes == 0) {
            engram::Vector out;
            engram::lookup(fd, batch.back(), out);
            std::cout.write(reinterpret_cast<const char *>(out.data()), sizeof(float)*out.size());
        } else {
            const int error = posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
            if (error) std::cerr << "Random advice unavailable: " << error << '\n';
            for (int pass = 1; pass <= passes; ++pass) bench(fd, batch, workers, pass);
        }
        if (!std::cout) throw std::runtime_error("write error");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        close(fd);
        return 1;
    }
    close(fd);
}

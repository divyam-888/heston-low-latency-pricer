#include <benchmark/benchmark.h>
#include <cstdint>

static void BM_SimpleAccumulate(benchmark::State& state) {
    constexpr std::uint64_t kIterations = 1000;
    for (auto _ : state) {
        std::uint64_t sum = 0;
        for (std::uint64_t i = 0; i < kIterations; ++i) {
            sum += i * 3 + 1;
            benchmark::DoNotOptimize(sum);
        }
        benchmark::ClobberMemory();
    }
}

BENCHMARK(BM_SimpleAccumulate);
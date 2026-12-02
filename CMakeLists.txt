cmake_minimum_required(VERSION 3.20)

project(heston_low_latency_pricer
    VERSION 0.1.0
    LANGUAGES CXX
)

# 1. Enforce Modern C++20 strictly (no silent fallback to C++17 or GNU extensions)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 2. Export compile_commands.json for VS Code clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 3. Default to Release if user forgets -DCMAKE_BUILD_TYPE
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# 4. Helper to test whether the current compiler supports a specific flag
include(CheckCXXCompilerFlag)

# 5. Interface target holding our strict compiler flags (applied ONLY to our code, not third-party deps)
add_library(pricer_warnings_and_flags INTERFACE)

target_compile_options(pricer_warnings_and_flags INTERFACE
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wconversion
    -Wsign-conversion
)

# Debug profile: no optimization, full debug symbols, ASan + UBSan
target_compile_options(pricer_warnings_and_flags INTERFACE
    $<$<CONFIG:Debug>:-O0 -g -fno-omit-frame-pointer -fsanitize=address,undefined>
)
target_link_options(pricer_warnings_and_flags INTERFACE
    $<$<CONFIG:Debug>:-fsanitize=address,undefined>
)

# Release profile: maximum optimization + architecture-specific tuning
target_compile_options(pricer_warnings_and_flags INTERFACE
    $<$<CONFIG:Release>:-O3>
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    check_cxx_compiler_flag("-mcpu=native" COMPILER_SUPPORTS_MCPU_NATIVE)
    if(COMPILER_SUPPORTS_MCPU_NATIVE)
        target_compile_options(pricer_warnings_and_flags INTERFACE $<$<CONFIG:Release>:-mcpu=native>)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    check_cxx_compiler_flag("-march=native" COMPILER_SUPPORTS_MARCH_NATIVE)
    if(COMPILER_SUPPORTS_MARCH_NATIVE)
        target_compile_options(pricer_warnings_and_flags INTERFACE $<$<CONFIG:Release>:-march=native>)
    endif()
endif()

# 6. Fetch third-party dependencies cleanly (GoogleTest + Google Benchmark)
include(FetchContent)

set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.18.0
    GIT_SHALLOW    TRUE
)

set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG        v1.9.1
    GIT_SHALLOW    TRUE
)

FetchContent_MakeAvailable(googletest googlebenchmark)

# 7. Core Engine Static Library (we will add .cpp files here as we build each week)
add_library(pricer_core STATIC
    src/version.cpp
)

target_include_directories(pricer_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(pricer_core PRIVATE
    pricer_warnings_and_flags
)

# 8. Unit Tests Executable (GoogleTest)
enable_testing()

add_executable(pricer_tests
    tests/test_smoke.cpp
)

target_link_libraries(pricer_tests PRIVATE
    pricer_core
    pricer_warnings_and_flags
    GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(pricer_tests)

# 9. Microbenchmarks Executable (Google Benchmark)
add_executable(pricer_bench
    benchmarks/bench_smoke.cpp
)

target_link_libraries(pricer_bench PRIVATE
    pricer_core
    pricer_warnings_and_flags
    benchmark::benchmark_main
)
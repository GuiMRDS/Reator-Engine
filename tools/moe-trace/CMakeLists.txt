# Builds moe-trace against a llama.cpp checkout at the commit in LLAMA_CPP_COMMIT.
#   cmake -S tools/moe-trace -B build/moe-trace -DLLAMA_CPP_DIR=<llama.cpp checkout>
#   cmake --build build/moe-trace -j
cmake_minimum_required(VERSION 3.20)
project(moe_trace C CXX)

set(LLAMA_CPP_DIR "" CACHE PATH "llama.cpp checkout at the commit in LLAMA_CPP_COMMIT")
if(NOT EXISTS "${LLAMA_CPP_DIR}/include/llama.h")
    message(FATAL_ERROR "Set -DLLAMA_CPP_DIR to a llama.cpp checkout (see LLAMA_CPP_COMMIT)")
endif()

# CPU only (decision 1); no tools, tests, server or network code from llama.cpp.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
add_subdirectory("${LLAMA_CPP_DIR}" llama.cpp EXCLUDE_FROM_ALL)

add_executable(moe-trace moe_trace.cpp)
target_compile_features(moe-trace PRIVATE cxx_std_17)
target_link_libraries(moe-trace PRIVATE llama ggml)

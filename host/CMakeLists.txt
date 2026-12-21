cmake_minimum_required(VERSION 3.16)
project(chibi_asr_corep4x_host LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)

set(ASR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../components/chibi_asr")
set(ASR_SRCS
    "${ASR_DIR}/src/model_loader.cpp"
    "${ASR_DIR}/src/runtime.cpp"
    "${ASR_DIR}/src/kernels_ref.cpp"
    "${ASR_DIR}/src/matmul_q8.cpp"
    "${ASR_DIR}/src/matmul_q4.cpp"
    "${ASR_DIR}/src/nn_ops.cpp"
    "${ASR_DIR}/src/fbank.cpp"
    "${ASR_DIR}/src/subsample.cpp"
    "${ASR_DIR}/src/encoder.cpp"
    "${ASR_DIR}/src/encoder_stream.cpp"
    "${ASR_DIR}/src/ctc.cpp"
    "${ASR_DIR}/src/decoder.cpp"
    "${ASR_DIR}/src/decoder_cache.cpp"
    "${ASR_DIR}/src/recognizer.cpp"
    "${ASR_DIR}/src/recognizer_stream.cpp"
)

add_library(chibi_asr_core STATIC ${ASR_SRCS})
target_include_directories(chibi_asr_core PUBLIC "${ASR_DIR}/include")
target_compile_options(chibi_asr_core PRIVATE -O3 -ffp-contract=off -fPIC -Wall -Wextra)
target_link_libraries(chibi_asr_core PUBLIC ZLIB::ZLIB Threads::Threads)

add_executable(chibi_asr_host main.cpp)
target_compile_options(chibi_asr_host PRIVATE -O3 -Wall -Wextra)
target_link_libraries(chibi_asr_host PRIVATE chibi_asr_core)

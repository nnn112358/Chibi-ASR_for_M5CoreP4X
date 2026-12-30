set(CHIBI_ASR_SRCS
    "src/model_loader.cpp"
    "src/runtime.cpp"
    "src/kernels_ref.cpp"
    "src/matmul_q8.cpp"
    "src/matmul_q4.cpp"
    "src/nn_ops.cpp"
    "src/fbank.cpp"
    "src/subsample.cpp"
    "src/encoder.cpp"
    "src/encoder_stream.cpp"
    "src/ctc.cpp"
    "src/decoder.cpp"
    "src/decoder_cache.cpp"
    "src/recognizer.cpp"
    "src/recognizer_stream.cpp"
)

if(CONFIG_IDF_TARGET_ESP32P4)
    list(APPEND CHIBI_ASR_SRCS "src/kernels_pie.S")
endif()

idf_component_register(
    SRCS ${CHIBI_ASR_SRCS}
    INCLUDE_DIRS "include"
    REQUIRES esp_partition esp_timer esp_rom
)

target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -ffp-contract=off -fno-math-errno -fno-trapping-math -fno-signed-zeros)

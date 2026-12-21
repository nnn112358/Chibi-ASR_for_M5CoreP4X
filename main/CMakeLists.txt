idf_component_register(
    SRCS
        "main.cpp"
        "live.cpp"
        "audio_in.cpp"
        "ui.cpp"
        "serial_proto.cpp"
        "bench.cpp"
        "net.cpp"
    INCLUDE_DIRS "."
    REQUIRES chibi_asr m5unified esp_timer esp_psram driver esp_eth esp_netif esp_event esp_http_server
)

target_compile_options(${COMPONENT_LIB} PRIVATE -O3)

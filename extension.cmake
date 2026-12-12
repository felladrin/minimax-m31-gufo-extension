# MiniMax-M3.1-Flash external model extension.

# Host side: artifact probe, tokenizer, chat template, tool syntax and
# registration. No GPU code, so probes and diagnostics work without one.
gufo_extension_target(
  NAME gufo_minimax_m31
  SOURCES
    src/chat_template.cpp
    src/config.cpp
    src/extension.cpp
    src/probe.cpp
    src/text_contract.cpp
    src/tokenizer.cpp
    src/tokenizer_gguf.cpp
    third_party/llama.cpp/unicode.cpp
    third_party/llama.cpp/unicode-data.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
)
if(TARGET gufo_minimax_m31)
  target_include_directories(gufo_minimax_m31 PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/src>")
  # llama.cpp's unicode tables (MIT, third_party/llama.cpp/LICENSE).
  target_include_directories(gufo_minimax_m31 PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp")
  if(ENGINE_ENABLE_HIP)
    set_property(SOURCE "${GUFO_EXTENSION_BUILD_ROOT}/src/extension.cpp"
      APPEND PROPERTY COMPILE_DEFINITIONS ENGINE_ENABLE_HIP=1)
  endif()
endif()

if(ENGINE_ENABLE_HIP)
  # Vendored ggml (llama.cpp 1f48d0c2df, MIT, third_party/ggml/LICENSE): CPU and
  # HIP backends, static, position-independent and with hidden symbols, so the
  # module carries its own copy and cannot clash with another module's ggml.
  # It keeps upstream's release flags (-O3), which the engine was measured with.
  set(BUILD_SHARED_LIBS OFF)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(CMAKE_C_VISIBILITY_PRESET hidden)
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_HIP_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
  foreach(lang C CXX HIP)
    set(CMAKE_${lang}_FLAGS_RELWITHDEBINFO "-O3 -DNDEBUG")
  endforeach()
  set(GGML_HIP ON CACHE BOOL "" FORCE)
  set(GGML_CPU ON CACHE BOOL "" FORCE)
  # `gufo extension install` builds with NIX_ENFORCE_NO_NATIVE, whose compiler wrapper drops -march=native
  # ("Skipping impure flag"), which left the CPU experts on baseline x86-64 code (~3x slower decode). Name the
  # instruction sets of the CPU that builds the module instead; extensions build on the machine that runs them.
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND EXISTS /proc/cpuinfo)
    file(STRINGS /proc/cpuinfo cpu_flags REGEX "^flags" LIMIT_COUNT 1)
    string(REPLACE " " ";" cpu_flags "${cpu_flags}")
    foreach(pair sse4_2:SSE42 avx:AVX avx2:AVX2 bmi2:BMI2 fma:FMA f16c:F16C avx_vnni:AVX_VNNI avx512f:AVX512
                 avx512vbmi:AVX512_VBMI avx512_vnni:AVX512_VNNI avx512_bf16:AVX512_BF16)
      string(REPLACE ":" ";" pair "${pair}")
      list(GET pair 0 cpu_flag)
      list(GET pair 1 ggml_option)
      if(cpu_flag IN_LIST cpu_flags)
        set(GGML_${ggml_option} ON CACHE BOOL "" FORCE)
      else()
        set(GGML_${ggml_option} OFF CACHE BOOL "" FORCE)
      endif()
    endforeach()
  endif()
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
  # Gufo validates every target here and rejects list-valued generator
  # expressions, which ggml's warning flags use.
  set(GGML_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
  set(GGML_STANDALONE OFF)
  add_subdirectory("${GUFO_EXTENSION_BUILD_ROOT}/third_party/ggml"
    "${CMAKE_CURRENT_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)
endif()

# Device side: the engine (ggml graphs, expert cache, sparse attention), the
# vision encoder (ggml, on the engine's backend), the serving runner, the
# drivers and the provider registration.
gufo_extension_target(
  NAME gufo_minimax_m31_text
  SOURCES
    src/engine.cpp
    src/provider.cpp
    src/runner.cpp
    src/vision.cpp
    src/vision_encoder.cpp
    src/vision_prompt.cpp
  LINK_LIBRARIES
    gufo_minimax_m31
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
    ggml
)

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/minimax_m31)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/ggml/LICENSE"
  DESTINATION share/licenses/gufo/extensions/minimax_m31/ggml)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/llama.cpp/LICENSE"
  DESTINATION share/licenses/gufo/extensions/minimax_m31/llama.cpp)
if(TARGET gufo_minimax_m31_text)
  # The engine keeps the prototype's measured flags (-O3, as upstream ggml).
  target_compile_options(gufo_minimax_m31_text PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)
endif()

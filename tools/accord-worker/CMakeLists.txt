# tools/accord-worker/CMakeLists.txt
#
# MIT License. Optional Accord ACRD 0.6.0 stage worker plugin target
# (`accord-engine-llamacpp` executable or `accord_llamacpp_worker` static library)
# and GPU-free CLI wrapper unit test.

option(LLAMA_ACCORD_IOS_STATIC "Build accord_llamacpp_worker static library without main() for iOS/embedded hosts" OFF)

set(ACCORD_WIRE_C_INCLUDE_DIR "" CACHE PATH "Path to Accord accord-wire-c include directory (containing accord_wire.h)")
set(ACCORD_WIRE_C_LIB "" CACHE FILEPATH "Path to Accord accord-wire-c link library (accord_wire_c.dll.lib / libaccord_wire_c.so / libaccord_wire_c.a)")

if (NOT ACCORD_WIRE_C_INCLUDE_DIR OR NOT EXISTS "${ACCORD_WIRE_C_INCLUDE_DIR}/accord_wire.h")
    message(FATAL_ERROR
        "LLAMA_BUILD_ACCORD_WORKER=ON requires -DACCORD_WIRE_C_INCLUDE_DIR=<path/to/accord-wire-c/include> "
        "(accord_wire.h not found at '${ACCORD_WIRE_C_INCLUDE_DIR}')")
endif()

if (NOT LLAMA_ACCORD_IOS_STATIC)
    if (NOT ACCORD_WIRE_C_LIB OR NOT EXISTS "${ACCORD_WIRE_C_LIB}")
        message(FATAL_ERROR
            "LLAMA_BUILD_ACCORD_WORKER=ON requires -DACCORD_WIRE_C_LIB=<path/to/accord_wire_c library> "
            "(library not found at '${ACCORD_WIRE_C_LIB}')")
    endif()
endif()

set(_ACCORD_WORKER_SOURCES
    acrd_worker.cpp
    acrd_expert_worker.cpp
    acrd_expert_worker.hpp
    acrd_expert_cache.hpp
    acrd_expert_mmap.hpp
    acrd_worker_ios.h
    acrd_wrapper.hpp
    acrd_drafter.hpp
)
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/acrd_dflash2.hpp")
    list(APPEND _ACCORD_WORKER_SOURCES acrd_dflash2.hpp)
endif()
if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/acrd_ext_mtp.hpp")
    list(APPEND _ACCORD_WORKER_SOURCES acrd_ext_mtp.hpp)
endif()

if (LLAMA_ACCORD_IOS_STATIC)
    set(TARGET accord_llamacpp_worker)
    add_library(${TARGET} STATIC ${_ACCORD_WORKER_SOURCES})
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_STATIC_LIB=1)
    target_include_directories(${TARGET} PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    target_include_directories(${TARGET} PRIVATE "${ACCORD_WIRE_C_INCLUDE_DIR}")
    target_link_libraries(${TARGET} PRIVATE
        llama
        ggml
        ${CMAKE_THREAD_LIBS_INIT}
    )
    if (ACCORD_WIRE_C_LIB AND EXISTS "${ACCORD_WIRE_C_LIB}")
        target_link_libraries(${TARGET} PRIVATE "${ACCORD_WIRE_C_LIB}")
    endif()
else()
    set(TARGET accord-engine-llamacpp)
    add_executable(${TARGET} ${_ACCORD_WORKER_SOURCES})

    if (LLAMA_TOOLS_INSTALL)
        install(TARGETS ${TARGET} RUNTIME)
    endif()

    target_include_directories(${TARGET} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${ACCORD_WIRE_C_INCLUDE_DIR}"
    )

    target_link_libraries(${TARGET} PRIVATE
        llama
        ggml
        "${ACCORD_WIRE_C_LIB}"
        ${CMAKE_THREAD_LIBS_INIT}
    )
endif()

target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (GGML_CUDA)
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_HAS_CUDA=1)
    find_package(CUDAToolkit REQUIRED)
    if (TARGET CUDA::cudart)
        target_link_libraries(${TARGET} PRIVATE CUDA::cudart)
    elseif (TARGET CUDA::cudart_static)
        target_link_libraries(${TARGET} PRIVATE CUDA::cudart_static)
    endif()
endif()
if (GGML_VULKAN)
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_HAS_VULKAN=1)
endif()
if (GGML_METAL)
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_HAS_METAL=1)
endif()
if (GGML_HIP)
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_HAS_HIP=1)
endif()
if (GGML_OPENCL)
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_HAS_OPENCL=1)
endif()
if (GGML_HEXAGON)
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_HAS_HEXAGON=1)
endif()
if (GGML_BACKEND_DL)
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_BACKEND_DL=1)
endif()

# Auto-detect Accord stage & metadata C-API extensions present in include/llama.h.
file(READ "${CMAKE_SOURCE_DIR}/include/llama.h" _LLAMA_ACCORD_HEADER_CONTENT)
if (_LLAMA_ACCORD_HEADER_CONTENT MATCHES "llama_model_stage_hc_mult")
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_HAS_STAGE_API=1)
endif()
if (_LLAMA_ACCORD_HEADER_CONTENT MATCHES "llama_model_stage_size_breakdown")
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_HAS_SIZE_BREAKDOWN_API=1)
endif()
if (_LLAMA_ACCORD_HEADER_CONTENT MATCHES "llama_model_stage_estimate_kv_bytes")
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_HAS_STAGE_KV_EST_API=1)
endif()
if (_LLAMA_ACCORD_HEADER_CONTENT MATCHES "llama_model_n_mtp_layers")
    target_compile_definitions(${TARGET} PRIVATE LLAMA_ACCORD_HAS_MTP_QUERY_API=1)
endif()

# GPU-free header-only wrapper unit test
if (NOT LLAMA_ACCORD_IOS_STATIC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/acrd_wrapper_test.cpp")
    set(TEST_TARGET accord_llamacpp_wrapper_test)
    add_executable(${TEST_TARGET}
        acrd_wrapper_test.cpp
        acrd_wrapper.hpp
    )
    target_include_directories(${TEST_TARGET} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(${TEST_TARGET} PRIVATE /W4)
    else()
        target_compile_options(${TEST_TARGET} PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME ${TEST_TARGET} COMMAND ${TEST_TARGET})
endif()

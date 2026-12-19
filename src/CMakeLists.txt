llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

set(ACCORD_WIRE_C_INCLUDE_DIR "" CACHE PATH "Path to Accord accord-wire-c include directory (containing accord_wire.h)")
set(ACCORD_WIRE_C_LIB "" CACHE FILEPATH "Path to Accord accord-wire-c link library (accord_wire_c.lib / accord_wire_c.dll.lib / libaccord_wire_c.so / libaccord_wire_c.a)")

set(LLAMA_ACCORD_REMOTE_EXPERTS OFF)
if (ACCORD_WIRE_C_INCLUDE_DIR AND EXISTS "${ACCORD_WIRE_C_INCLUDE_DIR}/accord_wire.h"
    AND ACCORD_WIRE_C_LIB AND EXISTS "${ACCORD_WIRE_C_LIB}"
    AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/accord-remote-experts.cpp")
    list(APPEND LLAMA_CORE_SOURCES accord-remote-experts.cpp)
    set(LLAMA_ACCORD_REMOTE_EXPERTS ON)
    message(STATUS "llama: Accord remote experts enabled (${ACCORD_WIRE_C_INCLUDE_DIR})")
endif()

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

if (LLAMA_ACCORD_REMOTE_EXPERTS)
    target_compile_definitions(llama PRIVATE LLAMA_HAVE_ACCORD_REMOTE_EXPERTS=1)
    target_include_directories(llama PRIVATE "${ACCORD_WIRE_C_INCLUDE_DIR}")
    target_link_libraries(llama PRIVATE "${ACCORD_WIRE_C_LIB}")
    if (WIN32)
        target_link_libraries(llama PUBLIC ws2_32 bcrypt userenv ntdll advapi32 synchronization)
    endif()
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()

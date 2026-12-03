# == DO NOT EDIT THE FOLLOWING LINES for the Raspberry Pi Pico VS Code Extension to work ==
if(WIN32)
    set(USERHOME $ENV{USERPROFILE})
else()
    set(USERHOME $ENV{HOME})
endif()
set(sdkVersion 2.3.1)
set(toolchainVersion 15_2_Rel1)
set(picotoolVersion 2.3.1)
set(picoVscode ${USERHOME}/.pico-sdk/cmake/pico-vscode.cmake)
if (EXISTS ${picoVscode})
    include(${picoVscode})
endif()
# ====================================================================================
cmake_minimum_required(VERSION 3.17)

set(PICO_BOARD pico2 CACHE STRING "Target board")
set(PICO_PLATFORM rp2350-arm-s CACHE STRING "Target platform")
include(pico_sdk_import.cmake)

project(PicoGPT C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

pico_sdk_init()

if(NOT PICO_PLATFORM STREQUAL "rp2350-arm-s")
    message(FATAL_ERROR "This bring-up target requires the RP2350 Arm cores.")
endif()

option(GPT_MATMUL_UNROLL4 "Use four-output matmul in model inference" OFF)
option(GPT_MODEL_V2 "Use the nanoGPT 768/128/64/4 model and profiling entrypoint" ON)
option(GPT_MODEL_V2_SMALL "Use the smaller nanoGPT 512/96/48/4 model" OFF)
if(GPT_MODEL_V2_SMALL AND NOT GPT_MODEL_V2)
    message(FATAL_ERROR "GPT_MODEL_V2_SMALL requires GPT_MODEL_V2.")
endif()
option(GPT_FFN_FUSE_GELU "Fuse GELU into the residual FFN up-projection" OFF)
option(GPT_ATTENTION_UNROLL4 "Unroll attention scores, mask and weighted values by four" OFF)
option(GPT_PROFILE_ENABLED "Enable inference stage timing and SRAM bus diagnostics" ON)
option(GPT_MULTICORE "Use a persistent core-1 worker for matmul, residual matmul and GELU" OFF)
option(GPT_FFN_LAYOUT_EXPERIMENT "Compare row/packed FFN weights in flash/SRAM in one binary" OFF)
option(GPT_FFN_STAGE_WEIGHTS "Stage each v2 FFN projection in a shared SRAM buffer" OFF)
option(GPT_ATTENTION_STAGE_WEIGHTS "Stage v2 QKV and attention output weights in shared SRAM" OFF)
option(GPT_ATTENTION_ROW_OPTIMIZED "Skip future scores and parallelize causal score/softmax rows" OFF)
option(GPT_SOFTMAX_UNROLL4 "Unroll causal softmax without changing reduction order" OFF)
option(GPT_ATTENTION_ROW_EXPERIMENT "Compare baseline, causal, parallel and unrolled attention in one binary" OFF)
option(GPT_WEIGHT_DMA "Use DMA and two SRAM weight buffers with overlapping prefetch" OFF)
option(GPT_WEIGHT_DMA_EXPERIMENT "Compare CPU copy, blocking DMA and overlapped DMA in one binary" OFF)
option(GPT_WEIGHT_RESIDENT_EXPERIMENT "Compare streamed, resident FFN and resident all-projection small-model weights" OFF)
if(GPT_WEIGHT_RESIDENT_EXPERIMENT AND (NOT GPT_MODEL_V2_SMALL OR NOT GPT_WEIGHT_DMA OR NOT GPT_PROFILE_ENABLED OR GPT_WEIGHT_DMA_EXPERIMENT OR GPT_MATH_LUT OR GPT_ATTENTION_ROW_EXPERIMENT OR GPT_FFN_LAYOUT_EXPERIMENT))
    message(FATAL_ERROR "Resident-weight experiment requires small model, DMA, profiling, exact math and no other experiment.")
endif()
option(GPT_MATH_LUT "Approximate GELU with a 2052-byte SRAM table; keep softmax exact" OFF)
option(GPT_MATH_LUT_EXPERIMENT "Compare exact, GELU-only, exp-only and combined LUT math" OFF)
if(GPT_MATH_LUT AND NOT GPT_MODEL_V2)
    message(FATAL_ERROR "Math LUT bring-up requires the v2 model.")
endif()
if(GPT_MATH_LUT_EXPERIMENT AND (NOT GPT_MATH_LUT OR NOT GPT_PROFILE_ENABLED OR GPT_WEIGHT_DMA_EXPERIMENT OR GPT_ATTENTION_ROW_EXPERIMENT OR GPT_FFN_LAYOUT_EXPERIMENT))
    message(FATAL_ERROR "Math LUT experiment requires LUT, profiling and no other experiment.")
endif()
if(GPT_WEIGHT_DMA AND (NOT GPT_MODEL_V2 OR NOT GPT_FFN_STAGE_WEIGHTS OR NOT GPT_ATTENTION_STAGE_WEIGHTS OR GPT_FFN_FUSE_GELU OR GPT_FFN_LAYOUT_EXPERIMENT))
    message(FATAL_ERROR "DMA requires v2, both staging options, separate GELU and no layout experiment.")
endif()
if(GPT_WEIGHT_DMA_EXPERIMENT AND (NOT GPT_WEIGHT_DMA OR NOT GPT_PROFILE_ENABLED OR GPT_ATTENTION_ROW_EXPERIMENT))
    message(FATAL_ERROR "DMA experiment requires DMA, profiling and no attention row experiment.")
endif()
if((GPT_ATTENTION_ROW_OPTIMIZED OR GPT_ATTENTION_ROW_EXPERIMENT) AND NOT GPT_ATTENTION_UNROLL4)
    message(FATAL_ERROR "Optimized attention rows require GPT_ATTENTION_UNROLL4.")
endif()
if(GPT_ATTENTION_ROW_EXPERIMENT AND (NOT GPT_MODEL_V2 OR NOT GPT_PROFILE_ENABLED OR NOT GPT_MULTICORE))
    message(FATAL_ERROR "Attention row experiment requires v2, profiling and multicore.")
endif()
if(GPT_SOFTMAX_UNROLL4 AND NOT (GPT_ATTENTION_ROW_OPTIMIZED OR GPT_ATTENTION_ROW_EXPERIMENT))
    message(FATAL_ERROR "Softmax unrolling requires optimized attention rows.")
endif()
if((GPT_FFN_STAGE_WEIGHTS OR GPT_ATTENTION_STAGE_WEIGHTS) AND NOT GPT_MODEL_V2)
    message(FATAL_ERROR "Weight staging requires the v2 model.")
endif()
if(GPT_FFN_LAYOUT_EXPERIMENT AND (NOT GPT_MODEL_V2 OR GPT_FFN_FUSE_GELU OR NOT GPT_PROFILE_ENABLED))
    message(FATAL_ERROR "FFN layout experiment requires v2, profiling and separate GELU.")
endif()

if(GPT_MULTICORE AND (GPT_FFN_FUSE_GELU OR NOT GPT_MATMUL_UNROLL4 OR NOT GPT_ATTENTION_UNROLL4))
    message(FATAL_ERROR "Multicore comparison requires separate GELU and both four-output unroll options.")
endif()

if(GPT_MODEL_V2)
    if(PICO_DEFAULT_BINARY_TYPE STREQUAL "copy_to_ram")
        message(FATAL_ERROR "The v2 model cannot fit in SRAM; use the default flash/XIP layout.")
    endif()
    add_executable(PicoGPT v2_main.c pico_memory.c)
else()
    add_executable(PicoGPT pico_main.c pico_memory.c gpt_vocab.c)
endif()
target_include_directories(PicoGPT PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_link_libraries(PicoGPT pico_stdlib pico_rand hardware_clocks m)
if(GPT_MATH_LUT)
    target_sources(PicoGPT PRIVATE gpt_math_lut.c)
endif()
if(GPT_WEIGHT_DMA)
    target_sources(PicoGPT PRIVATE gpt_weight_dma.c)
    target_link_libraries(PicoGPT hardware_dma)
endif()
if(GPT_MULTICORE)
    target_sources(PicoGPT PRIVATE gpt_multicore.c)
    target_link_libraries(PicoGPT pico_multicore)
    target_compile_definitions(PicoGPT PRIVATE PICO_CORE1_STACK_SIZE=0x1000)
endif()
target_compile_options(PicoGPT PRIVATE
    -Wall -Wextra -O2 -fstack-usage -ffp-contract=off
)
target_compile_definitions(PicoGPT PRIVATE
    PICO_STACK_SIZE=0x1000
    PICO_USE_STACK_GUARDS=1
    GPT_MATMUL_UNROLL4=$<BOOL:${GPT_MATMUL_UNROLL4}>
    GPT_FFN_FUSE_GELU=$<BOOL:${GPT_FFN_FUSE_GELU}>
    GPT_ATTENTION_UNROLL4=$<BOOL:${GPT_ATTENTION_UNROLL4}>
    GPT_PROFILE_ENABLED=$<BOOL:${GPT_PROFILE_ENABLED}>
    GPT_MULTICORE=$<BOOL:${GPT_MULTICORE}>
    GPT_MODEL_V2=$<BOOL:${GPT_MODEL_V2}>
    GPT_MODEL_V2_SMALL=$<BOOL:${GPT_MODEL_V2_SMALL}>
    GPT_FFN_LAYOUT_EXPERIMENT=$<BOOL:${GPT_FFN_LAYOUT_EXPERIMENT}>
    GPT_FFN_STAGE_WEIGHTS=$<BOOL:${GPT_FFN_STAGE_WEIGHTS}>
    GPT_ATTENTION_STAGE_WEIGHTS=$<BOOL:${GPT_ATTENTION_STAGE_WEIGHTS}>
    GPT_ATTENTION_ROW_OPTIMIZED=$<BOOL:${GPT_ATTENTION_ROW_OPTIMIZED}>
    GPT_SOFTMAX_UNROLL4=$<BOOL:${GPT_SOFTMAX_UNROLL4}>
    GPT_ATTENTION_ROW_EXPERIMENT=$<BOOL:${GPT_ATTENTION_ROW_EXPERIMENT}>
    GPT_WEIGHT_DMA=$<BOOL:${GPT_WEIGHT_DMA}>
    GPT_WEIGHT_DMA_EXPERIMENT=$<BOOL:${GPT_WEIGHT_DMA_EXPERIMENT}>
    GPT_WEIGHT_RESIDENT_EXPERIMENT=$<BOOL:${GPT_WEIGHT_RESIDENT_EXPERIMENT}>
    GPT_MATH_LUT=$<BOOL:${GPT_MATH_LUT}>
    GPT_MATH_LUT_EXPERIMENT=$<BOOL:${GPT_MATH_LUT_EXPERIMENT}>
)
target_link_options(PicoGPT PRIVATE -Wl,--print-memory-usage)

# Use -DPICO_DEFAULT_BINARY_TYPE=copy_to_ram for SRAM-resident code and weights.
# Without it, the SDK keeps the default flash/XIP layout.
pico_set_program_name(PicoGPT "PicoGPT")
pico_set_program_version(PicoGPT "0.1")
pico_enable_stdio_uart(PicoGPT 0)
pico_enable_stdio_usb(PicoGPT 1)
pico_add_extra_outputs(PicoGPT)

get_filename_component(TOOLCHAIN_BIN "${CMAKE_C_COMPILER}" DIRECTORY)
find_program(PICOGPT_SIZE arm-none-eabi-size HINTS "${TOOLCHAIN_BIN}" REQUIRED)
add_custom_target(memory-report
    COMMAND "${PICOGPT_SIZE}" -A "$<TARGET_FILE:PicoGPT>"
    DEPENDS PicoGPT
    VERBATIM
)

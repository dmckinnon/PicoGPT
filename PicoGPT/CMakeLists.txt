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
option(GPT_FFN_FUSE_GELU "Fuse GELU into the residual FFN up-projection" OFF)
option(GPT_ATTENTION_UNROLL4 "Unroll attention scores, mask and weighted values by four" OFF)
option(GPT_PROFILE_ENABLED "Enable inference stage timing and SRAM bus diagnostics" ON)
option(GPT_MULTICORE "Use a persistent core-1 worker for matmul, residual matmul and GELU" OFF)
option(GPT_FFN_LAYOUT_EXPERIMENT "Compare row/packed FFN weights in flash/SRAM in one binary" OFF)
option(GPT_FFN_STAGE_WEIGHTS "Stage each v2 FFN projection in a shared SRAM buffer" OFF)
option(GPT_ATTENTION_STAGE_WEIGHTS "Stage v2 QKV and attention output weights in shared SRAM" OFF)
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
    GPT_FFN_LAYOUT_EXPERIMENT=$<BOOL:${GPT_FFN_LAYOUT_EXPERIMENT}>
    GPT_FFN_STAGE_WEIGHTS=$<BOOL:${GPT_FFN_STAGE_WEIGHTS}>
    GPT_ATTENTION_STAGE_WEIGHTS=$<BOOL:${GPT_ATTENTION_STAGE_WEIGHTS}>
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

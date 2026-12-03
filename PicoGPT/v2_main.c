#ifndef PICO_ON_DEVICE
#define _POSIX_C_SOURCE 200809L
#endif
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "gpt_model.h"
#if GPT_MODEL_V2_SMALL
#include "model_v2_small/reference.h"
#else
#include "model_v2/reference.h"
#endif

#if !GPT_MODEL_V2
#error "v2_main requires GPT_MODEL_V2=1"
#endif
#if defined(PICO_COPY_TO_RAM) && PICO_COPY_TO_RAM
#error "The v2 weights must remain in flash, not copied into SRAM"
#endif
#ifdef PICO_ON_DEVICE
#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "pico_memory.h"
#include "hardware/clocks.h"
#endif

#if GPT_MODEL_V2_SMALL
#if GPT_ATTENTION_UNROLL4
#define ARENA_SIZE (198 * 1024)
#else
#define ARENA_SIZE (180 * 1024)
#endif
#elif GPT_ATTENTION_UNROLL4
#define ARENA_SIZE (352 * 1024)
#else
#define ARENA_SIZE (320 * 1024)
#endif
#define PROFILE_RUNS 20
static _Alignas(8) uint8_t arena_memory[ARENA_SIZE];
#if GPT_WEIGHT_RESIDENT_EXPERIMENT
static const char* const resident_modes[GPT_RESIDENT_MODE_COUNT] = {
    "resident_dma", "resident_ffn", "resident_all"
};
static uint64_t resident_startup_us;
static size_t resident_startup_bytes;

static void resident_init(void) {
    uint64_t start = gpt_profile_now();
    resident_startup_bytes = gpt_weight_resident_init(
        gpt_projection_weights, sizeof(gpt_projection_weights) / sizeof(*gpt_projection_weights));
    resident_startup_us = gpt_profile_now() - start;
}

static void resident_select(unsigned mode) {
    gpt_weight_resident_set_mode(mode);
    size_t bytes = gpt_weight_resident_bytes(mode);
    printf("\nResident mode: %s resident_bytes=%zu copy_bytes_per_inference=%zu\n",
           resident_modes[mode], bytes, gpt_weight_resident_bytes(GPT_RESIDENT_ALL) - bytes);
}
#endif
#if GPT_MATH_LUT_EXPERIMENT
static const char* const lut_modes[GPT_LUT_MODE_COUNT] = {
    "lut_exact", "lut_gelu", "lut_exp", "lut_both"
};
#endif
#if GPT_WEIGHT_DMA_EXPERIMENT
static const char* const copy_modes[GPT_COPY_MODE_COUNT] = {
    "copy_sync", "copy_dma_blocking", "copy_dma_pingpong", "copy_dma_pingpong_uncached",
    "copy_dma_pingpong_paced"
};
#endif
#if GPT_ATTENTION_ROW_EXPERIMENT
unsigned gpt_attention_row_mode;
static const char* const attention_modes[] = {
    "attention_baseline", "attention_causal_single", "attention_causal_dual",
    "attention_causal_dual_unroll4"
};
#endif
#if GPT_FFN_STAGE_WEIGHTS || GPT_ATTENTION_STAGE_WEIGHTS || GPT_FFN_LAYOUT_EXPERIMENT
_Alignas(16) float gpt_weight_staging[EMBED_DIM * FFN_DIM];
#endif
#if GPT_FFN_LAYOUT_EXPERIMENT
unsigned gpt_ffn_weight_mode;
bool gpt_stage_attention_weights;
static const char* const weight_modes[GPT_FFN_MODE_COUNT] = {
    "row_flash", "packed_flash", "row_sram", "packed_sram"
};
#endif

#if GPT_PROFILE_ENABLED
static bool capture;
static size_t profile_layer = NUM_LAYERS;
static struct {
    uint64_t time_us;
    size_t calls;
} stages[NUM_LAYERS + 1][GPT_STAGE_COUNT];

uint64_t gpt_profile_now(void) {
#ifdef PICO_ON_DEVICE
    return time_us_64();
#else
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)now.tv_sec * UINT64_C(1000000) + (uint64_t)now.tv_nsec / 1000;
#endif
}

void gpt_profile_set_layer(size_t layer) {
    profile_layer = layer;
}

void gpt_profile_record(GPTProfileStage stage, uint64_t elapsed_us) {
    if (capture) {
        stages[profile_layer][stage].time_us += elapsed_us;
        stages[profile_layer][stage].calls++;
    }
}
#endif

static float* infer(Arena* arena, const int32_t* tokens, size_t length) {
    arena_reset(arena);
    GPTConfig config = gpt_config_init();
    float* logits = gpt_inference(arena, tokens, length, &config);
    if (!logits) {
        printf("ERROR: inference failed; arena peak %zu/%zu bytes\n", arena->peak, arena->size);
        return NULL;
    }
    for (size_t i = 0; i < VOCAB_SIZE; i++) {
        if (!isfinite(logits[i])) {
            printf("ERROR: non-finite logit %zu\n", i);
            return NULL;
        }
    }
    return logits;
}

static bool check_reference(Arena* arena) {
    float* logits = infer(arena, reference_tokens, MAX_SEQ_LEN);
    if (!logits) return false;
    float maximum = 0.0f;
    size_t top = 0;
    bool passed = true;
#if GPT_MATH_LUT
    double squared_error = 0.0;
    size_t violations = 0;
#endif
    for (size_t i = 0; i < VOCAB_SIZE; i++) {
        float error = fabsf(logits[i] - reference_logits[i]);
        if (error > maximum) maximum = error;
        if (error > 1e-4f + 1e-4f * fabsf(reference_logits[i])) passed = false;
#if GPT_MATH_LUT
        squared_error += (double)error * error;
        if (error > 1e-4f + 1e-4f * fabsf(reference_logits[i])) violations++;
#endif
        if (logits[i] > logits[top]) top = i;
    }
#if GPT_MATH_LUT
#if GPT_MATH_LUT_EXPERIMENT
    if (gpt_math_lut_mode != GPT_LUT_EXACT)
#endif
    {
        printf("LUT accuracy: original_tolerance=%s max_error=%.9g rms_error=%.9g violations=%zu/%d top_token=%zu\n",
               passed ? "PASS" : "FAIL", (double)maximum, sqrt(squared_error / VOCAB_SIZE),
               violations, VOCAB_SIZE, top);
        /* Approximation experiments measure error; they do not claim exact-reference parity. */
        return true;
    }
#endif
    printf("Reference %s: %d logits, max error %.9g, top token %zu, arena peak %zu/%zu bytes\n",
           passed ? "PASS" : "FAIL", VOCAB_SIZE, (double)maximum, top, arena->peak, arena->size);
    return passed;
}

static bool profile(Arena* arena) {
#if GPT_PROFILE_ENABLED
    static const char* const names[GPT_STAGE_COUNT] = {
        "embeddings", "layer_norm", "qkv", "attention_scores", "mask_softmax",
        "weighted_values", "attention_projection", "attention_residual",
#if GPT_FFN_FUSE_GELU
        "ffn_up_gelu",
#else
        "ffn_up",
#endif
        "gelu", "ffn_down_residual", "final_norm", "logits",
#if GPT_FFN_STAGE_WEIGHTS || GPT_ATTENTION_STAGE_WEIGHTS || GPT_FFN_LAYOUT_EXPERIMENT
        "weight_copy",
#endif
    };
    const size_t lengths[] = {1, 32, 64, MAX_SEQ_LEN};
    if (!check_reference(arena)) return false;
    for (size_t index = 0; index < sizeof(lengths) / sizeof(lengths[0]); index++) {
        size_t length = lengths[index];
        if (!infer(arena, reference_tokens, length)) return false;
        memset(stages, 0, sizeof(stages));
        capture = true;
        uint64_t start = gpt_profile_now();
        for (size_t run = 0; run < PROFILE_RUNS; run++) {
            if (!infer(arena, reference_tokens, length)) {
                capture = false;
                return false;
            }
        }
        uint64_t elapsed = gpt_profile_now() - start;
        capture = false;
        uint64_t accounted = 0;
        printf("\nProfile context=%zu runs=%d average_us=%.3f arena_peak=%zu\n",
               length, PROFILE_RUNS, (double)elapsed / PROFILE_RUNS, arena->peak);
        printf("scope,op,us_per_inference,calls_per_inference\n");
        for (size_t layer = 0; layer <= NUM_LAYERS; layer++) {
            for (size_t stage = 0; stage < GPT_STAGE_COUNT; stage++) {
                if (!stages[layer][stage].calls) continue;
                accounted += stages[layer][stage].time_us;
                printf("%zu,%s,%.3f,%.1f\n", layer, names[stage],
                       (double)stages[layer][stage].time_us / PROFILE_RUNS,
                       (double)stages[layer][stage].calls / PROFILE_RUNS);
            }
        }
        if (accounted > elapsed) {
            printf("ERROR: operation timings exceed total time\n");
            return false;
        }
        printf("other,allocation_validation_instrumentation,%.3f\n",
               (double)(elapsed - accounted) / PROFILE_RUNS);
    }
    printf("\nProfile complete (scope 0/1: blocks; scope 2: embeddings/head).\n");
    return true;
#else
    (void)arena;
    printf("ERROR: profiling requires GPT_PROFILE_ENABLED=1\n");
    return false;
#endif
}

#if GPT_WEIGHT_RESIDENT_EXPERIMENT
static bool resident_experiment(Arena* arena) {
    for (unsigned mode = 0; mode < GPT_RESIDENT_MODE_COUNT; mode++) {
        resident_select(mode);
        if (!profile(arena)) return false;
    }
    printf("Resident experiment complete.\n");
    return true;
}
#endif

#if GPT_FFN_LAYOUT_EXPERIMENT
static bool weight_experiment(Arena* arena) {
    gpt_stage_attention_weights = false;
    for (unsigned mode = 0; mode < GPT_FFN_MODE_COUNT; mode++) {
        gpt_ffn_weight_mode = mode;
        printf("\nWeight mode: %s copy_bytes_per_inference=%u\n", weight_modes[mode],
               mode >= GPT_FFN_ROW_SRAM ? 4u * (unsigned)sizeof(gpt_weight_staging) : 0u);
        if (!profile(arena)) return false;
    }
    printf("Weight experiment complete.\n");
    return true;
}

static bool staging_experiment(Arena* arena) {
    static const char* const names[] = {"flash", "ffn_sram", "ffn_attention_sram"};
    for (unsigned mode = 0; mode < 3; mode++) {
        gpt_ffn_weight_mode = mode ? GPT_FFN_ROW_SRAM : GPT_FFN_ROW_FLASH;
        gpt_stage_attention_weights = mode == 2;
        unsigned bytes = mode ? 4u * (unsigned)sizeof(gpt_weight_staging) : 0u;
        if (mode == 2) bytes += 8u * EMBED_DIM * EMBED_DIM * sizeof(float);
        printf("\nStaging mode: %s copy_bytes_per_inference=%u\n", names[mode], bytes);
        if (!profile(arena)) return false;
    }
    printf("Staging experiment complete.\n");
    return true;
}
#endif

#if GPT_ATTENTION_ROW_EXPERIMENT
static bool attention_experiment(Arena* arena) {
    for (unsigned mode = 0; mode < sizeof(attention_modes) / sizeof(*attention_modes); mode++) {
        gpt_attention_row_mode = mode;
        printf("\nAttention mode: %s\n", attention_modes[mode]);
        if (!profile(arena)) return false;
    }
    printf("Attention experiment complete.\n");
    return true;
}
#endif

#if GPT_WEIGHT_DMA_EXPERIMENT
static bool dma_experiment(Arena* arena) {
    printf("DMA timing: weight_copy measures exposed waits and launch/control overhead, not overlapped transfer duration.\n");
    for (unsigned mode = 0; mode < GPT_COPY_MODE_COUNT; mode++) {
        gpt_weight_dma_set_mode(mode);
        printf("\nCopy mode: %s copy_bytes_per_inference=%u buffers=2\n", copy_modes[mode],
               2u * (3u + 1u) * EMBED_DIM * EMBED_DIM * (unsigned)sizeof(float) +
               4u * EMBED_DIM * FFN_DIM * (unsigned)sizeof(float));
        if (!profile(arena)) return false;
    }
    printf("DMA experiment complete.\n");
    return true;
}
#endif

#if GPT_MATH_LUT_EXPERIMENT
static bool lut_experiment(Arena* arena) {
    for (unsigned mode = 0; mode < GPT_LUT_MODE_COUNT; mode++) {
        gpt_math_lut_mode = mode;
        printf("\nLUT mode: %s table_bytes=6152\n", lut_modes[mode]);
        if (!profile(arena)) return false;
    }
    printf("LUT experiment complete.\n");
    return true;
}
#endif

static bool generate_benchmark(Arena* arena) {
#if GPT_PROFILE_ENABLED
    const size_t count = 100;
    int32_t context[MAX_SEQ_LEN];
    int32_t generated[100];
    memcpy(context, reference_tokens, sizeof(context));
    if (!check_reference(arena)) return false;
    capture = false;
    printf("Generation start: new_tokens=%zu initial_context=%d rolling_window=%d greedy=1 kv_cache=0\n",
           count, MAX_SEQ_LEN, MAX_SEQ_LEN);
    uint64_t inference_us = 0, selection_us = 0;
    size_t peak = 0;
    uint64_t start = gpt_profile_now();
    for (size_t step = 0; step < count; step++) {
        uint64_t before = gpt_profile_now();
        float* logits = infer(arena, context, MAX_SEQ_LEN);
        inference_us += gpt_profile_now() - before;
        if (!logits) return false;
        if (arena->peak > peak) peak = arena->peak;
        before = gpt_profile_now();
        size_t next = 0;
        for (size_t i = 1; i < VOCAB_SIZE; i++) {
            if (logits[i] > logits[next]) next = i;
        }
        selection_us += gpt_profile_now() - before;
        generated[step] = (int32_t)next;
        memmove(context, context + 1, (MAX_SEQ_LEN - 1) * sizeof(*context));
        context[MAX_SEQ_LEN - 1] = (int32_t)next;
    }
    uint64_t total_us = gpt_profile_now() - start;
    printf("Generated IDs:");
    for (size_t i = 0; i < count; i++) printf(" %" PRId32, generated[i]);
    printf("\nGeneration complete: tokens=%zu inference_validation_us=%" PRIu64
           " greedy_selection_us=%" PRIu64 " total_us=%" PRIu64
           " average_ms=%.3f tokens_per_second=%.6f arena_peak=%zu\n",
           count, inference_us, selection_us, total_us, (double)total_us / count / 1000,
           total_us ? (double)count * 1000000 / total_us : 0.0, peak);
    printf("Timing excludes reference check, tokenization, decoding and printing; profiling build, stage capture disabled.\n");
    return true;
#else
    (void)arena;
    printf("ERROR: timed generation requires GPT_PROFILE_ENABLED=1\n");
    return false;
#endif
}

#ifndef PICO_ON_DEVICE
static bool probe(Arena* arena, const char* input_path, const char* output_path) {
    int32_t tokens[MAX_SEQ_LEN];
    FILE* input = fopen(input_path, "rb");
    if (!input) {
        perror(input_path);
        return false;
    }
    size_t bytes = fread(tokens, 1, sizeof(tokens), input);
    size_t length = bytes / sizeof(*tokens);
    bool valid = bytes > 0 && bytes % sizeof(*tokens) == 0 &&
                 !ferror(input) && fgetc(input) == EOF && !ferror(input);
    if (fclose(input) != 0) valid = false;
    if (!valid) {
        fprintf(stderr, "ERROR: input must contain 1-%d complete int32 tokens\n", MAX_SEQ_LEN);
        return false;
    }
    float* logits = infer(arena, tokens, length);
    if (!logits) return false;
    FILE* output = fopen(output_path, "wb");
    if (!output) {
        perror(output_path);
        return false;
    }
    bool written = fwrite(logits, sizeof(*logits), VOCAB_SIZE, output) == VOCAB_SIZE;
    if (fclose(output) != 0) written = false;
    if (!written) fprintf(stderr, "ERROR: failed to write logits\n");
    return written;
}

int main(int argc, char** argv) {
    gpt_math_lut_init();
#if GPT_WEIGHT_RESIDENT_EXPERIMENT
    resident_init();
#endif
    gpt_multicore_init();
    Arena arena;
    arena_init(&arena, arena_memory, sizeof(arena_memory), 8);
#if GPT_WEIGHT_RESIDENT_EXPERIMENT
    if (argc == 2 && strcmp(argv[1], "resident") == 0) {
        return resident_experiment(&arena) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    for (unsigned mode = 0; mode < GPT_RESIDENT_MODE_COUNT; mode++) {
        if ((argc == 4 && strcmp(argv[1], resident_modes[mode]) == 0) ||
            (argc == 3 && strcmp(argv[1], "generate") == 0 &&
             strcmp(argv[2], resident_modes[mode]) == 0)) {
            resident_select(mode);
            return (argc == 4 ? probe(&arena, argv[2], argv[3]) : generate_benchmark(&arena))
                   ? EXIT_SUCCESS : EXIT_FAILURE;
        }
    }
#endif
#if GPT_MATH_LUT_EXPERIMENT
    if (argc == 2 && strcmp(argv[1], "lut") == 0) {
        return lut_experiment(&arena) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 4) {
        for (unsigned mode = 0; mode < GPT_LUT_MODE_COUNT; mode++) {
            if (strcmp(argv[1], lut_modes[mode]) == 0) {
                gpt_math_lut_mode = mode;
                return probe(&arena, argv[2], argv[3]) ? EXIT_SUCCESS : EXIT_FAILURE;
            }
        }
    }
#endif
#if GPT_WEIGHT_DMA_EXPERIMENT
    if (argc == 2 && strcmp(argv[1], "dma") == 0) {
        return dma_experiment(&arena) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 4) {
        for (unsigned mode = 0; mode < GPT_COPY_MODE_COUNT; mode++) {
            if (strcmp(argv[1], copy_modes[mode]) == 0) {
                gpt_weight_dma_set_mode(mode);
                return probe(&arena, argv[2], argv[3]) ? EXIT_SUCCESS : EXIT_FAILURE;
            }
        }
    }
#endif
#if GPT_ATTENTION_ROW_EXPERIMENT
    if (argc == 2 && strcmp(argv[1], "attention") == 0) {
        return attention_experiment(&arena) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 4) {
        for (unsigned mode = 0; mode < sizeof(attention_modes) / sizeof(*attention_modes); mode++) {
            if (strcmp(argv[1], attention_modes[mode]) == 0) {
                gpt_attention_row_mode = mode;
                return probe(&arena, argv[2], argv[3]) ? EXIT_SUCCESS : EXIT_FAILURE;
            }
        }
    }
#endif
#if GPT_FFN_LAYOUT_EXPERIMENT
    if (argc == 2 && strcmp(argv[1], "staging") == 0) {
        return staging_experiment(&arena) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 4 && strcmp(argv[1], "row_sram_attn") == 0) {
        gpt_ffn_weight_mode = GPT_FFN_ROW_SRAM;
        gpt_stage_attention_weights = true;
        return probe(&arena, argv[2], argv[3]) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 2 && strcmp(argv[1], "weights") == 0) {
        return weight_experiment(&arena) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 4) {
        for (unsigned mode = 0; mode < GPT_FFN_MODE_COUNT; mode++) {
            if (strcmp(argv[1], weight_modes[mode]) == 0) {
                gpt_ffn_weight_mode = mode;
                return probe(&arena, argv[2], argv[3]) ? EXIT_SUCCESS : EXIT_FAILURE;
            }
        }
    }
#endif
    if (argc == 4 && strcmp(argv[1], "probe") == 0) {
        return probe(&arena, argv[2], argv[3]) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 2 && strcmp(argv[1], "generate") == 0) {
        return generate_benchmark(&arena) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc != 1) {
        fprintf(stderr, "Usage: %s [generate | probe input.i32 output.f32"
#if GPT_WEIGHT_RESIDENT_EXPERIMENT
                " | resident | resident_{dma,ffn,all} input.i32 output.f32 | generate resident_{dma,ffn,all}"
#endif
#if GPT_FFN_LAYOUT_EXPERIMENT
                " | weights | staging | {row_flash,packed_flash,row_sram,packed_sram,row_sram_attn} input.i32 output.f32"
#endif
#if GPT_ATTENTION_ROW_EXPERIMENT
                " | attention | attention_{baseline,causal_single,causal_dual,causal_dual_unroll4} input.i32 output.f32"
#endif
#if GPT_WEIGHT_DMA_EXPERIMENT
                " | dma | copy_{sync,dma_blocking,dma_pingpong,dma_pingpong_uncached,dma_pingpong_paced} input.i32 output.f32"
#endif
#if GPT_MATH_LUT_EXPERIMENT
                " | lut | lut_{exact,gelu,exp,both} input.i32 output.f32"
#endif
                "]\n", argv[0]);
        return EXIT_FAILURE;
    }
    return profile(&arena) ? EXIT_SUCCESS : EXIT_FAILURE;
}
#else
int main(void) {
    stdio_init_all();
    pico_memory_init();
    gpt_math_lut_init();
#if GPT_WEIGHT_RESIDENT_EXPERIMENT
    resident_init();
#endif
    gpt_multicore_init();
    Arena arena;
    arena_init(&arena, arena_memory, sizeof(arena_memory), 8);
    while (!stdio_usb_connected()) sleep_ms(10);
    printf("PicoGPT v2%s: flash/XIP model with optional SRAM weight staging, %d heads, %d tokens; /profile repeats, /generate benchmarks 100 new tokens.\n",
           GPT_MODEL_V2_SMALL ? " small" : "", NUM_HEADS, MAX_SEQ_LEN);
    printf("Configuration: matmul_unroll4=%d attention_unroll4=%d multicore=%d fused_gelu=%d profile=%d clock_hz=%" PRIu32 "\n",
           GPT_MATMUL_UNROLL4, GPT_ATTENTION_UNROLL4, GPT_MULTICORE,
           GPT_FFN_FUSE_GELU, GPT_PROFILE_ENABLED, clock_get_hz(clk_sys));
    printf("Weight staging: ffn=%d attention=%d experiment=%d\n",
           GPT_FFN_STAGE_WEIGHTS, GPT_ATTENTION_STAGE_WEIGHTS, GPT_FFN_LAYOUT_EXPERIMENT);
    printf("Attention rows: optimized=%d softmax_unroll4=%d experiment=%d\n",
           GPT_ATTENTION_ROW_OPTIMIZED, GPT_SOFTMAX_UNROLL4, GPT_ATTENTION_ROW_EXPERIMENT);
    printf("DMA staging: enabled=%d experiment=%d buffers=%d\n",
           GPT_WEIGHT_DMA, GPT_WEIGHT_DMA_EXPERIMENT, GPT_WEIGHT_DMA ? 2 : 1);
    printf("Math LUT: enabled=%d experiment=%d table_bytes=%u\n",
           GPT_MATH_LUT, GPT_MATH_LUT_EXPERIMENT, GPT_MATH_LUT_TABLE_BYTES);
#if GPT_MATH_LUT && !GPT_MATH_LUT_EXPERIMENT
    printf("Math LUT mode: GELU-only; softmax uses exact expf.\n");
#endif
#if GPT_WEIGHT_RESIDENT_EXPERIMENT
    printf("Resident startup: copied_bytes=%zu dma_and_verification_us=%" PRIu64 " buffers_retained=2\n",
           resident_startup_bytes, resident_startup_us);
    printf("Resident weight experiment: /resident compares streamed DMA, FFN resident and all projections resident; /res_dma, /res_ffn, /res_all select a mode.\n");
#elif GPT_MATH_LUT_EXPERIMENT
    printf("Math LUT experiment: /lut compares exact, GELU-only, exp-only and combined LUT math.\n");
#elif GPT_WEIGHT_DMA_EXPERIMENT
    printf("DMA staging experiment: /dma compares CPU copy, blocking DMA, cached, uncached and paced ping-pong DMA.\n");
#elif GPT_FFN_LAYOUT_EXPERIMENT
    printf("Weight layout experiment: /weights runs four FFN layouts; /staging compares flash, FFN SRAM and FFN+attention SRAM; buffer=%zu bytes at %p\n",
           sizeof(gpt_weight_staging), (void*)gpt_weight_staging);
#elif GPT_ATTENTION_ROW_EXPERIMENT
    printf("Attention row experiment: /attention compares four compute modes with unchanged weights.\n");
#else
    profile(&arena);
#endif
    pico_memory_report("v2 profile");
    char command[16];
    size_t used = 0;
    while (true) {
        int ch = getchar_timeout_us(10000);
        if (ch == PICO_ERROR_TIMEOUT) continue;
        if (ch == '\n' || ch == '\r') {
            command[used] = '\0';
            if (strcmp(command, "/profile") == 0) profile(&arena);
#if GPT_WEIGHT_RESIDENT_EXPERIMENT
            else if (strcmp(command, "/resident") == 0) {
                resident_experiment(&arena);
                pico_memory_report("resident experiment");
            }
            else if (strcmp(command, "/res_dma") == 0) resident_select(GPT_RESIDENT_DMA);
            else if (strcmp(command, "/res_ffn") == 0) resident_select(GPT_RESIDENT_FFN);
            else if (strcmp(command, "/res_all") == 0) resident_select(GPT_RESIDENT_ALL);
#endif
#if GPT_MATH_LUT_EXPERIMENT
            else if (strcmp(command, "/lut") == 0) {
                lut_experiment(&arena);
                pico_memory_report("LUT experiment");
            }
#endif
#if GPT_ATTENTION_ROW_EXPERIMENT
            else if (strcmp(command, "/attention") == 0) {
                attention_experiment(&arena);
                pico_memory_report("attention experiment");
            }
#endif
#if GPT_WEIGHT_DMA_EXPERIMENT
            else if (strcmp(command, "/dma") == 0) {
                dma_experiment(&arena);
                pico_memory_report("DMA experiment");
            }
#endif
#if GPT_FFN_LAYOUT_EXPERIMENT
            else if (strcmp(command, "/weights") == 0) {
                weight_experiment(&arena);
                pico_memory_report("weight experiment");
            }
            else if (strcmp(command, "/staging") == 0) {
                staging_experiment(&arena);
                pico_memory_report("staging experiment");
            }
#endif
            else if (strcmp(command, "/generate") == 0) {
                generate_benchmark(&arena);
                pico_memory_report("v2 generation");
            } else if (used) printf("ERROR: supported commands are /profile and /generate"
#if GPT_WEIGHT_RESIDENT_EXPERIMENT
                                    ", /resident, /res_dma, /res_ffn and /res_all"
#endif
#if GPT_FFN_LAYOUT_EXPERIMENT
                                    ", /weights and /staging"
#endif
#if GPT_ATTENTION_ROW_EXPERIMENT
                                    ", /attention"
#endif
#if GPT_WEIGHT_DMA_EXPERIMENT
                                    ", /dma"
#endif
#if GPT_MATH_LUT_EXPERIMENT
                                    ", /lut"
#endif
                                    "\n");
            used = 0;
        } else if (used + 1 < sizeof(command)) {
            command[used++] = (char)ch;
        } else {
            printf("ERROR: command too long\n");
            used = 0;
        }
    }
}
#endif

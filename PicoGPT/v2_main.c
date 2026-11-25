#ifndef PICO_ON_DEVICE
#define _POSIX_C_SOURCE 200809L
#endif
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "gpt_model.h"
#include "model_v2/reference.h"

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
#endif

#define ARENA_SIZE (320 * 1024)
#define PROFILE_RUNS 20
static _Alignas(8) uint8_t arena_memory[ARENA_SIZE];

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
    for (size_t i = 0; i < VOCAB_SIZE; i++) {
        float error = fabsf(logits[i] - reference_logits[i]);
        if (error > maximum) maximum = error;
        if (error > 1e-4f + 1e-4f * fabsf(reference_logits[i])) passed = false;
        if (logits[i] > logits[top]) top = i;
    }
    printf("Reference %s: 768 logits, max error %.9g, top token %zu, arena peak %zu/%zu bytes\n",
           passed ? "PASS" : "FAIL", (double)maximum, top, arena->peak, arena->size);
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
        "gelu", "ffn_down_residual", "final_norm", "logits"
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
    Arena arena;
    arena_init(&arena, arena_memory, sizeof(arena_memory), 8);
    if (argc == 4 && strcmp(argv[1], "probe") == 0) {
        return probe(&arena, argv[2], argv[3]) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc != 1) {
        fprintf(stderr, "Usage: %s [probe input.i32 output.f32]\n", argv[0]);
        return EXIT_FAILURE;
    }
    return profile(&arena) ? EXIT_SUCCESS : EXIT_FAILURE;
}
#else
int main(void) {
    stdio_init_all();
    pico_memory_init();
    Arena arena;
    arena_init(&arena, arena_memory, sizeof(arena_memory), 8);
    while (!stdio_usb_connected()) sleep_ms(10);
    printf("PicoGPT v2: flash/XIP weights, 4 heads, 128 tokens; enter /profile to repeat.\n");
    profile(&arena);
    pico_memory_report("v2 profile");
    char command[16];
    size_t used = 0;
    while (true) {
        int ch = getchar_timeout_us(10000);
        if (ch == PICO_ERROR_TIMEOUT) continue;
        if (ch == '\n' || ch == '\r') {
            command[used] = '\0';
            if (strcmp(command, "/profile") == 0) profile(&arena);
            else if (used) printf("ERROR: supported command is /profile\n");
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

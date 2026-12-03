#ifndef GPT_MULTICORE_H
#define GPT_MULTICORE_H

#include <stddef.h>
#include <stdbool.h>

#ifndef GPT_MULTICORE
#define GPT_MULTICORE 0
#endif

#if GPT_MULTICORE
/* Core 0 foreground only; init owns core 1. Calls complete before returning. */
void gpt_multicore_init(void);
void gpt_multicore_matmul(
    const float* a, size_t rows, size_t inner,
    const float* b, size_t columns, const float* residual, float* output
);
void gpt_multicore_gelu(float* data, size_t length);
void gpt_multicore_attention_scores(
    const float* query, const float* key, float* scores, size_t length, size_t width
);
void gpt_multicore_attention_softmax(float* scores, size_t length, bool unrolled);
#if GPT_FFN_LAYOUT_EXPERIMENT
void gpt_multicore_matmul_packed(
    const float* a, size_t rows, size_t inner,
    const float* b, size_t columns, const float* residual, float* output
);
#endif
#else
static inline void gpt_multicore_init(void) {}
#endif

#endif // GPT_MULTICORE_H

#ifndef GPT_WEIGHTS_SELECT_H
#define GPT_WEIGHTS_SELECT_H

#ifndef GPT_MODEL_V2
#define GPT_MODEL_V2 0
#endif
#ifndef GPT_MODEL_V2_SMALL
#define GPT_MODEL_V2_SMALL 0
#endif
#if GPT_MODEL_V2_SMALL && !GPT_MODEL_V2
#error "The small model requires GPT_MODEL_V2"
#endif
#ifndef GPT_FFN_LAYOUT_EXPERIMENT
#define GPT_FFN_LAYOUT_EXPERIMENT 0
#endif
#ifndef GPT_FFN_STAGE_WEIGHTS
#define GPT_FFN_STAGE_WEIGHTS 0
#endif
#ifndef GPT_ATTENTION_STAGE_WEIGHTS
#define GPT_ATTENTION_STAGE_WEIGHTS 0
#endif
#ifndef GPT_ATTENTION_ROW_OPTIMIZED
#define GPT_ATTENTION_ROW_OPTIMIZED 0
#endif
#ifndef GPT_ATTENTION_ROW_EXPERIMENT
#define GPT_ATTENTION_ROW_EXPERIMENT 0
#endif
#ifndef GPT_SOFTMAX_UNROLL4
#define GPT_SOFTMAX_UNROLL4 0
#endif
#ifndef GPT_WEIGHT_DMA
#define GPT_WEIGHT_DMA 0
#endif
#ifndef GPT_WEIGHT_DMA_EXPERIMENT
#define GPT_WEIGHT_DMA_EXPERIMENT 0
#endif
#ifndef GPT_WEIGHT_RESIDENT_EXPERIMENT
#define GPT_WEIGHT_RESIDENT_EXPERIMENT 0
#endif
#ifndef GPT_MATH_LUT
#define GPT_MATH_LUT 0
#endif
#ifndef GPT_MATH_LUT_EXPERIMENT
#define GPT_MATH_LUT_EXPERIMENT 0
#endif

#if GPT_MODEL_V2_SMALL
#include "gpt_weights_v2_small/gpt_weights.h"
#elif GPT_MODEL_V2
#include "gpt_weights_v2/gpt_weights.h"
#else
#include "gpt_weights/gpt_weights.h"
#endif

#endif

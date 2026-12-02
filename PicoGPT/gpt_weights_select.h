#ifndef GPT_WEIGHTS_SELECT_H
#define GPT_WEIGHTS_SELECT_H

#ifndef GPT_MODEL_V2
#define GPT_MODEL_V2 0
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

#if GPT_MODEL_V2
#include "gpt_weights_v2/gpt_weights.h"
#else
#include "gpt_weights/gpt_weights.h"
#endif

#endif

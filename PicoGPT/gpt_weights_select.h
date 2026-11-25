#ifndef GPT_WEIGHTS_SELECT_H
#define GPT_WEIGHTS_SELECT_H

#ifndef GPT_MODEL_V2
#define GPT_MODEL_V2 0
#endif

#if GPT_MODEL_V2
#include "gpt_weights_v2/gpt_weights.h"
#else
#include "gpt_weights/gpt_weights.h"
#endif

#endif

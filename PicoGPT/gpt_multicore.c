#include <stdio.h>

#include "pico/multicore.h"
#include "pico/sem.h"
#include "pico/stdlib.h"

#include "gpt_weights_select.h"
#include "gpt_utils.h"
#include "gpt_attention_kernels.h"

#if !GPT_MULTICORE
#error "Only compile gpt_multicore.c for a multicore build"
#endif

typedef enum { JOB_MATMUL, JOB_GELU, JOB_PACKED, JOB_SCORES, JOB_SOFTMAX } JobKind;

typedef struct {
    JobKind kind;
    const float* a;
    const float* b;
    const float* residual;
    float* output;
    size_t rows;
    size_t inner;
    size_t columns;
    size_t first_row;
    bool unrolled;
} CoreJob;

static CoreJob shared_job;
static semaphore_t work_ready;
static semaphore_t work_done;
static bool initialized;
static bool busy;

static void execute(const CoreJob* job) {
    if (job->kind == JOB_GELU) {
        apply_gelu_single_core(job->output, job->rows);
    } else if (job->kind == JOB_SCORES) {
        attention_scores_rows(job->a, job->b, job->output, job->first_row,
                              job->rows, job->columns, job->inner);
    } else if (job->kind == JOB_SOFTMAX) {
        attention_softmax_rows(job->output, job->first_row, job->rows,
                               job->columns, job->unrolled);
#if GPT_FFN_LAYOUT_EXPERIMENT
    } else if (job->kind == JOB_PACKED) {
        matmul_packed4(job->a, job->rows, job->inner, job->b, job->columns,
                       job->residual, job->output);
#endif
    } else if (job->residual) {
        matmul_with_residual_single_core(job->a, job->rows, job->inner,
                                        job->b, job->columns, job->residual, job->output);
    } else {
        matmul_single_core(job->a, job->rows, job->inner, job->b, job->columns, job->output);
    }
}

static void signal_worker(semaphore_t* semaphore) {
    if (!sem_release(semaphore)) {
        panic("PicoGPT worker semaphore already signaled");
    }
}

static void core1_worker(void) {
    signal_worker(&work_done);
    while (true) {
        sem_acquire_blocking(&work_ready);
        /* Semaphore acquire/release orders the descriptor and tensor accesses. */
        CoreJob job = shared_job;
        execute(&job);
        signal_worker(&work_done);
    }
}

static void require_core0(void) {
    if (get_core_num() != 0 || __get_current_exception() != 0) {
        panic("PicoGPT dispatch requires core 0 foreground context");
    }
}

void gpt_multicore_init(void) {
    require_core0();
    if (initialized) return;
    sem_init(&work_ready, 0, 1);
    sem_init(&work_done, 0, 1);
    multicore_launch_core1(core1_worker);
    sem_acquire_blocking(&work_done);
    initialized = true;
}

static void run_job(CoreJob job) {
    require_core0();
    if (!initialized || busy) {
        panic("PicoGPT worker not initialized or dispatch is reentrant");
    }
    if (job.rows < 2 || (job.kind == JOB_MATMUL && (!job.inner || !job.columns))) {
        execute(&job);
        return;
    }
    busy = true;
    size_t first_rows = job.rows - job.rows / 2;
    bool attention_rows = job.kind == JOB_SCORES || job.kind == JOB_SOFTMAX;
    if (attention_rows) {
        /* Later causal rows have more work: split near half the triangle. */
        size_t target = job.rows * (job.rows + 1) / 4;
        first_rows = 1;
        while (first_rows < job.rows - 1 &&
               first_rows * (first_rows + 1) / 2 < target) first_rows++;
    }
    CoreJob second = job;
    second.rows -= first_rows;
    if (attention_rows) {
        second.first_row += first_rows;
    } else if (job.kind == JOB_GELU) {
        second.output += first_rows;
    } else {
        second.a += first_rows * job.inner;
        second.output += first_rows * job.columns;
        if (second.residual) second.residual += first_rows * job.columns;
    }
    shared_job = second;
    signal_worker(&work_ready);
    job.rows = first_rows;
    execute(&job);
    sem_acquire_blocking(&work_done);
    busy = false;
}

void gpt_multicore_matmul(
    const float* a, size_t rows, size_t inner,
    const float* b, size_t columns, const float* residual, float* output
) {
    run_job((CoreJob){.kind=JOB_MATMUL, .a=a, .b=b, .residual=residual,
                     .output=output, .rows=rows, .inner=inner, .columns=columns});
}

void gpt_multicore_gelu(float* data, size_t length) {
    run_job((CoreJob){.kind=JOB_GELU, .output=data, .rows=length});
}

void gpt_multicore_attention_scores(
    const float* query, const float* key, float* scores, size_t length, size_t width
) {
    run_job((CoreJob){.kind=JOB_SCORES, .a=query, .b=key, .output=scores,
                     .rows=length, .inner=width, .columns=length});
}

void gpt_multicore_attention_softmax(float* scores, size_t length, bool unrolled) {
    run_job((CoreJob){.kind=JOB_SOFTMAX, .output=scores, .rows=length,
                     .columns=length, .unrolled=unrolled});
}

#if GPT_FFN_LAYOUT_EXPERIMENT
void gpt_multicore_matmul_packed(
    const float* a, size_t rows, size_t inner,
    const float* b, size_t columns, const float* residual, float* output
) {
    if (columns % 4 != 0 || !inner || !columns) {
        panic("Packed matmul requires nonzero inner/columns and four-lane output groups");
    }
    run_job((CoreJob){.kind=JOB_PACKED, .a=a, .b=b, .residual=residual,
                     .output=output, .rows=rows, .inner=inner, .columns=columns});
}
#endif

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

__attribute__((noinline))
void run_dram_floor(const float * __restrict__ x, float * __restrict__ out, size_t N) {
    for (size_t i = 0; i < N; i++) {
        out[i] = x[i] * 0.5f;
    }
}

__attribute__((noinline))
void run_sigmoid_gelu(const float * __restrict__ x, float * __restrict__ out, size_t N) {
    for (size_t i = 0; i < N; i++) {
        float xi = x[i];
        out[i] = xi / (1.0f + expf(-1.702f * xi));
    }
}

__attribute__((noinline))
void run_formulai_gelu(const float * __restrict__ x, float * __restrict__ out, size_t N) {
    for (size_t i = 0; i < N; i++) {
        float xi = x[i];
        float ax = fabsf(xi);
        float t = ax < 4.0f ? ax : 4.0f;
        float t2 = t * t;
        float e = t * (0.79705339f + t2 * (-0.13078991f + t2 * (0.01823824f + t2 * (-0.00176158f + t2 * (0.00010883f + t2 * (-0.00000381f + t2 * 0.00000006f))))));
        e = e < 1.0f ? e : 1.0f;
        float s = xi < 0.0f ? -e : e;
        out[i] = 0.5f * xi * (1.0f + s);
    }
}

int main(void) {
    const size_t N = 128000000; // 512 MB oku + 512 MB yaz = 1.024 GB DRAM
    float *x = (float*)aligned_alloc(64, N * sizeof(float));
    float *out = (float*)aligned_alloc(64, N * sizeof(float));
    for (size_t i = 0; i < N; i++) x[i] = -6.0f + 12.0f * ((float)i / N);
    for (size_t i = 0; i < N; i += 1024) out[i] = x[i];
    volatile float sink = out[0];

    double t0, t1;
    // Warmup DRAM floor once
    run_dram_floor(x, out, N); sink += out[N/2];

    t0 = now_ms(); run_dram_floor(x, out, N); t1 = now_ms(); sink += out[N/2];
    double ms_floor = t1 - t0;

    t0 = now_ms(); run_sigmoid_gelu(x, out, N); t1 = now_ms(); sink += out[N/2];
    double ms_sig = t1 - t0;

    t0 = now_ms(); run_formulai_gelu(x, out, N); t1 = now_ms(); sink += out[N/2];
    double ms_fai = t1 - t0;

    printf("DRAM_FLOOR_MS=%.2f\n", ms_floor);
    printf("SIGMOID_GELU_MS=%.2f\n", ms_sig);
    printf("FORMULAI_GELU_MS=%.2f\n", ms_fai);

    free(x); free(out);
    return (int)sink * 0;
}

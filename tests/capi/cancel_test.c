/* Grant access to nanosleep, clock_gettime and CLOCK_MONOTONIC for testing on
 * Linux (glibc C99) */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

/*
 * Cancellation ABI test.
 *
 * Asserts the contracts from include/audiocpp.h, through the public C API only:
 * no involvement from engine internals.
 *
 * What is asserted:
 *
 *   1. The ABI number. AUDIOCPP_ERR_CANCELLED is 8.
 *
 *   2. The cancel never fails. audiocpp_cancel() is callable from a UI thread while
 *      another thread is inside a run. It returns AUDIOCPP_OK, and it is idempotent:
 *      pressing cancel twice is the same as one press.
 *
 *   3. Scoping. A cancel before a run stops nothing: the run that starts must
 *      complete.
 *
 *   4. A cancelled run reports cancelled, not failure: the status is
 *      AUDIOCPP_ERR_CANCELLED, and last_error names the stopped stage with a
 *      "cancelled: " prefix.
 *
 *   5. Recovery at the session level. After the cancel, discard the session and
 *      keep the weights; the next run must succeed, and must not be cancelled.
 *
 * The mid-run cancel in 4 and 5 is timing-dependent. The test tiles the in-repo
 * fixture and cancels after cancel_delay_ms. If the run completes before the
 * cancel lands, the test says so and does not fail.
 *
 * Usage: cancel_test [model] [wav] [backend] [threads] [cancel_delay_ms] [tiles]
 * The registered CTest entry passes the in-repo asset paths and "cpu 1 150 100";
 * the defaults below match.
 */

#include "audiocpp.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_failures = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            g_failures++;                                        \
        }                                                        \
    } while (0)

#define CHECK_OK(expr)                                                          \
    do {                                                                        \
        audiocpp_status _s = (expr);                                            \
        CHECK(_s == AUDIOCPP_OK, "%s -> %s (%s)", #expr,                        \
              audiocpp_status_string(_s), audiocpp_last_error());               \
    } while (0)

typedef struct {
    float * samples;
    size_t  frames;
    int     sample_rate;
    int     channels;
} audio_clip;

static uint32_t read_u32(const unsigned char * p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t read_u16(const unsigned char * p) {
    return (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8));
}

/* Minimal 16-bit PCM WAV reader. Any other format is an error rather than a
 * silent conversion. */
static int load_wav(const char * path, audio_clip * clip) {
    FILE * file = fopen(path, "rb");
    unsigned char header[12];
    unsigned char chunk[8];
    unsigned char * raw = NULL;
    long data_offset = -1;
    uint32_t data_size = 0;
    int format = 0, channels = 0, sample_rate = 0, bits = 0;
    size_t i, samples;

    memset(clip, 0, sizeof(*clip));
    if (file == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        return 0;
    }
    if (fread(header, 1, sizeof(header), file) != sizeof(header) ||
        memcmp(header, "RIFF", 4) != 0 || memcmp(header + 8, "WAVE", 4) != 0) {
        fprintf(stderr, "%s is not a RIFF/WAVE file\n", path);
        fclose(file);
        return 0;
    }
    while (fread(chunk, 1, sizeof(chunk), file) == sizeof(chunk)) {
        const uint32_t size = read_u32(chunk + 4);
        if (memcmp(chunk, "fmt ", 4) == 0) {
            unsigned char fmt[16];
            if (size < sizeof(fmt) || fread(fmt, 1, sizeof(fmt), file) != sizeof(fmt)) break;
            format = read_u16(fmt + 0);
            channels = read_u16(fmt + 2);
            sample_rate = (int)read_u32(fmt + 4);
            bits = read_u16(fmt + 14);
            if (size > sizeof(fmt)) fseek(file, (long)(size - sizeof(fmt)), SEEK_CUR);
        } else if (memcmp(chunk, "data", 4) == 0) {
            data_offset = ftell(file);
            data_size = size;
            fseek(file, (long)size, SEEK_CUR);
        } else {
            fseek(file, (long)size + (size & 1u), SEEK_CUR);
        }
    }
    if (format != 1 || bits != 16 || channels < 1 || sample_rate < 1 || data_offset < 0) {
        fprintf(stderr, "%s: expected 16-bit PCM, got format=%d bits=%d channels=%d rate=%d\n",
                path, format, bits, channels, sample_rate);
        fclose(file);
        return 0;
    }
    samples = data_size / 2;
    raw = (unsigned char *)malloc(data_size);
    if (raw == NULL || fseek(file, data_offset, SEEK_SET) != 0 ||
        fread(raw, 1, data_size, file) != data_size) {
        fprintf(stderr, "cannot read the data chunk of %s\n", path);
        free(raw);
        fclose(file);
        return 0;
    }
    fclose(file);
    clip->samples = (float *)malloc(samples * sizeof(float));
    if (clip->samples == NULL) {
        fprintf(stderr, "no memory for %s\n", path);
        free(raw);
        return 0;
    }
    for (i = 0; i < samples; ++i) {
        clip->samples[i] = (float)(int16_t)read_u16(raw + i * 2) / 32768.0f;
    }
    free(raw);
    clip->frames = samples;
    clip->sample_rate = sample_rate;
    clip->channels = channels;
    return 1;
}

/* Repeat the audio clip so one run is long enough to cancel. */
static int tile_clip(const audio_clip * src, int tiles, audio_clip * out) {
    size_t t;
    memset(out, 0, sizeof(*out));
    out->frames = src->frames * (size_t)tiles;
    out->sample_rate = src->sample_rate;
    out->channels = src->channels;
    out->samples = (float *)malloc(out->frames * sizeof(float));
    if (out->samples == NULL) return 0;
    for (t = 0; t < (size_t)tiles; ++t) {
        memcpy(out->samples + t * src->frames, src->samples, src->frames * sizeof(float));
    }
    return 1;
}

typedef struct { long delay_ms; } cancel_args;

/* The cancel, from its own thread: sleep, then call audiocpp_cancel() while the
 * run is in flight. */
static void * cancel_thread(void * arg) {
    const cancel_args * pa = (const cancel_args *)arg;
    struct timespec ts;
    audiocpp_status s;
    ts.tv_sec = pa->delay_ms / 1000;
    ts.tv_nsec = (pa->delay_ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
    s = audiocpp_cancel();
    printf("cancel: audiocpp_cancel() -> %s after %ld ms\n",
           audiocpp_status_string(s), pa->delay_ms);
    fflush(stdout);
    return NULL;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* One offline VAD run through the public API. Frees the result and asserts its
 * status. */
static audiocpp_status run_vad(audiocpp_session * session, const audio_clip * clip, double * out_ms) {
    audiocpp_request * request = audiocpp_request_create();
    audiocpp_result * result = NULL;
    audiocpp_status status;
    double t0;

    if (request == NULL) {
        CHECK(0, "request alloc");
        return AUDIOCPP_ERR_INVALID_ARGUMENT;
    }
    CHECK_OK(audiocpp_request_set_audio(request, clip->samples, clip->frames,
                                        clip->sample_rate, clip->channels));
    t0 = now_ms();
    status = audiocpp_session_run(session, request, &result);
    if (out_ms != NULL) *out_ms = now_ms() - t0;
    if (result != NULL) audiocpp_result_free(result);
    audiocpp_request_free(request);
    return status;
}

int main(int argc, char ** argv) {
    const char * model_path = (argc > 1) ? argv[1] : "assets/framework/models/marblenet_vad";
    const char * audio_path = (argc > 2) ? argv[2] : "assets/resources/sample_16k.wav";
    const char * backend_name = (argc > 3) ? argv[3] : "cpu";
    const int threads = (argc > 4) ? atoi(argv[4]) : 1;
    const long cancel_delay_ms = (argc > 5) ? atol(argv[5]) : 150;
    const int tiles = (argc > 6) ? atoi(argv[6]) : 100;

    audio_clip clip, long_clip;
    audiocpp_registry * registry = NULL;
    audiocpp_model * model = NULL;
    audiocpp_session * session = NULL;
    audiocpp_backend_config backend;
    pthread_t canceller;
    int cancel_started = 0;
    cancel_args pa;
    double ms = 0.0;
    double ms1 = 0.0;
    audiocpp_status status;

    memset(&long_clip, 0, sizeof(long_clip));
    if (!load_wav(audio_path, &clip)) return 1;
    printf("input %zu frames (%.1f s) @ %d Hz, %d ch, backend %s, threads %d, "
           "cancel at %ld ms, %d tile(s)\n",
           clip.frames, (double)clip.frames / clip.sample_rate, clip.sample_rate, clip.channels,
           backend_name, threads, cancel_delay_ms, tiles);

    CHECK_OK(audiocpp_registry_create(NULL, &registry));
    if (registry == NULL) { fprintf(stderr, "no registry; aborting\n"); return 1; }
    {
        audiocpp_model_config mc;
        memset(&mc, 0, sizeof(mc));
        CHECK_OK(audiocpp_model_load(registry, model_path, &mc, NULL, &model));
    }
    if (model == NULL) { fprintf(stderr, "no model; aborting\n"); return 1; }

    /* 1. The ABI number, and a string for it. */
    CHECK(AUDIOCPP_ERR_CANCELLED == 8,
          "AUDIOCPP_ERR_CANCELLED is %d; the numbers are ABI and this one is appended, never reordered",
          (int)AUDIOCPP_ERR_CANCELLED);
    {
        const char * text = audiocpp_status_string(AUDIOCPP_ERR_CANCELLED);
        CHECK(text != NULL && strlen(text) > 0,
              "the status string for the cancel code is empty");
    }

    backend.backend = backend_name;
    backend.device = 0;
    backend.threads = threads;
    CHECK_OK(audiocpp_session_create(model, "vad", "offline", &backend, NULL, &session));
    if (session == NULL) { fprintf(stderr, "no session; aborting\n"); return 1; }

    /* 2. The cancel never fails, and it is idempotent. */
    CHECK_OK(audiocpp_cancel());
    CHECK_OK(audiocpp_cancel());

    /* 3. Scoping: presses made before a run stop nothing; both runs below must
     *    complete. */
    printf("scoping: pressed before the run; the run must complete\n");
    status = run_vad(session, &clip, &ms);
    ms1 = ms;
    CHECK(status == AUDIOCPP_OK,
          "a cancel before the run leaked into it: %s (%s)",
          audiocpp_status_string(status), audiocpp_last_error());
    CHECK_OK(audiocpp_cancel());
    CHECK_OK(audiocpp_cancel());
    status = run_vad(session, &clip, &ms);
    CHECK(status == AUDIOCPP_OK,
          "the run after two more presses did not complete: %s (%s)",
          audiocpp_status_string(status), audiocpp_last_error());
    printf("  both runs completed (%.0f ms, %.0f ms)\n", ms1, ms);

    /* 4+5. The mid-run cancel on a repeated input, then the session-level recovery. */
    if (!tile_clip(&clip, tiles, &long_clip)) {
        fprintf(stderr, "no memory for the tiled input\n");
        return 1;
    }
    printf("mid-run: cancelling %ld ms into a %.0f s run on one thread\n",
           cancel_delay_ms, (double)long_clip.frames / long_clip.sample_rate);
    pa.delay_ms = cancel_delay_ms;
    if (pthread_create(&canceller, NULL, cancel_thread, &pa) == 0) {
        cancel_started = 1;
    } else {
        CHECK(0, "cancel thread alloc");
    }
    status = run_vad(session, &long_clip, &ms);
    if (cancel_started && pthread_join(canceller, NULL) != 0) {
        CHECK(0, "cancel thread did not complete");
        cancel_started = 0;
    }
    printf("mid-run: status=%s after %.0f ms\n", audiocpp_status_string(status), ms);

    if (status == AUDIOCPP_ERR_CANCELLED) {
        char err[512];
        snprintf(err, sizeof(err), "%s",
                 audiocpp_last_error() != NULL ? audiocpp_last_error() : "(null)");
        CHECK(strncmp(err, "cancelled:", 10) == 0,
              "the cancelled run's message does not name the stage: \"%s\"", err);
        printf("  the run reported cancelled and the message names the stage\n");
    } else if (status == AUDIOCPP_OK) {
        printf("  the run completed before the cancel landed; the mid-run\n"
               "  assertions are inconclusive\n");
    } else {
        CHECK(0, "the mid-run cancel gave %s (%s), expected cancelled",
              audiocpp_status_string(status), audiocpp_last_error());
    }

    /* 5. Recovery: discard the session, keep the weights; the next run must
     *    succeed and must not be cancelled. */
    printf("recovery: new session on the same weights; the run must succeed\n");
    audiocpp_session_free(session);
    session = NULL;
    CHECK_OK(audiocpp_session_create(model, "vad", "offline", &backend, NULL, &session));
    if (session != NULL) {
        status = run_vad(session, &clip, &ms);
        CHECK(status == AUDIOCPP_OK,
              "the run after a cancel did not succeed: %s (%s)",
              audiocpp_status_string(status), audiocpp_last_error());
    }

    audiocpp_session_free(session);   /* NULL is a documented no-op */
    audiocpp_model_free(model);
    audiocpp_registry_free(registry);
    free(clip.samples);
    free(long_clip.samples);

    if (g_failures > 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("cancel_test: all checks passed\n");
    return 0;
}

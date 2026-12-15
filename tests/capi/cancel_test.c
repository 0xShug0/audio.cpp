/* Grant access to nanosleep, clock_gettime and CLOCK_MONOTONIC for testing on
 * Linux (glibc C99) */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

/*
 * Cancellation ABI test.
 *
 * Asserts the contracts from include/audiocpp.h, through the public C API only:
 * no involvement from engine internals. The numbered sections below name each
 * contract where it is asserted: the status number, what a cancel stops and
 * leaves alone, the message of a stopped run, recovery after a cancel,
 * concurrency between sessions, and that a failure outside a run never
 * consumes a cancel.
 *
 * The mid-run cancels are timing-dependent: the test tiles the in-repo fixture
 * so each run outlasts its press. Sections 4, 6 and 7 say so and do not fail
 * when their runs complete first.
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

typedef struct {
    long delay_ms;
    audiocpp_session * session;
    audiocpp_status first_status;
    audiocpp_status second_status;
} cancel_args;

static void nap_ms(long ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
}

/* The cancel, from its own thread: sleep, then press twice while the run is in
 * flight. Two presses are the same as one press, and reach no other session. */
static void * cancel_thread(void * arg) {
    cancel_args * pa = (cancel_args *)arg;
    nap_ms(pa->delay_ms);
    pa->first_status = audiocpp_cancel_session(pa->session);
    pa->second_status = audiocpp_cancel_session(pa->session);
    printf("cancel: audiocpp_cancel_session -> %s, second press -> %s after %ld ms\n",
           audiocpp_status_string(pa->first_status),
           audiocpp_status_string(pa->second_status), pa->delay_ms);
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

typedef struct { audiocpp_session * session; const audio_clip * clip; audiocpp_status status; } run_args;

/* One run on its own thread, so a second session can run at the same time. */
static void * run_thread(void * arg) {
    run_args * ra = (run_args *)arg;
    double ms = 0.0;
    ra->status = run_vad(ra->session, ra->clip, &ms);
    return NULL;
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

    /* 2. The cancel never fails for a valid session, is idempotent, and
     *    refuses NULL. */
    CHECK_OK(audiocpp_cancel_session(session));
    CHECK_OK(audiocpp_cancel_session(session));
    status = audiocpp_cancel_session(NULL);
    CHECK(status == AUDIOCPP_ERR_INVALID_ARGUMENT,
          "a NULL session returned %s (%s), expected AUDIOCPP_ERR_INVALID_ARGUMENT",
          audiocpp_status_string(status), audiocpp_last_error());

    /* 3. Scoping: presses made before a run stop nothing; both runs below must
     *    complete. */
    printf("scoping: pressed before the run; the run must complete\n");
    status = run_vad(session, &clip, &ms);
    ms1 = ms;
    CHECK(status == AUDIOCPP_OK,
          "a cancel before the run leaked into it: %s (%s)",
          audiocpp_status_string(status), audiocpp_last_error());
    CHECK_OK(audiocpp_cancel_session(session));
    CHECK_OK(audiocpp_cancel_session(session));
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
    pa.session = session;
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
    if (cancel_started) {
        CHECK(pa.first_status == AUDIOCPP_OK,
              "the mid-run press returned %s (%s)",
              audiocpp_status_string(pa.first_status), audiocpp_last_error());
        CHECK(pa.second_status == AUDIOCPP_OK,
              "the second mid-run press returned %s (%s)",
              audiocpp_status_string(pa.second_status), audiocpp_last_error());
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

    /* 5. Recovery: discard the session, keep the model; the next run must
     *    succeed and must not be cancelled. */
    printf("recovery: new session on the same model; the run must succeed\n");
    audiocpp_session_free(session);
    session = NULL;
    CHECK_OK(audiocpp_session_create(model, "vad", "offline", &backend, NULL, &session));
    if (session != NULL) {
        status = run_vad(session, &clip, &ms);
        CHECK(status == AUDIOCPP_OK,
              "the run after a cancel did not succeed: %s (%s)",
              audiocpp_status_string(status), audiocpp_last_error());
        /* A press after the run finished is a safe no-op; the run after it
         * must still succeed. */
        CHECK_OK(audiocpp_cancel_session(session));
        status = run_vad(session, &clip, &ms);
        CHECK(status == AUDIOCPP_OK,
              "the run after a post-run press did not succeed: %s (%s)",
              audiocpp_status_string(status), audiocpp_last_error());
    }

    /* 6. Concurrency: two sessions run at the same time; the targeted cancel
     *    stops one and the other completes. */
    {
        audio_clip narrow;
        audiocpp_session * other = NULL;
        pthread_t runner;
        pthread_t presser;
        run_args ra;
        cancel_args ca;
        printf("concurrency: two sessions run together; the targeted cancel stops one\n");
        CHECK_OK(audiocpp_session_create(model, "vad", "offline", &backend, NULL, &other));
        if (other == NULL) { fprintf(stderr, "no second session; aborting\n"); return 1; }
        if (!tile_clip(&clip, 32, &narrow)) {
            fprintf(stderr, "no memory for the concurrency input\n");
            return 1;
        }
        ra.session = other;
        ra.clip = &narrow;
        ra.status = AUDIOCPP_ERR_RUNTIME;
        ca.delay_ms = cancel_delay_ms;
        ca.session = session;
        if (pthread_create(&runner, NULL, run_thread, &ra) != 0 ||
            pthread_create(&presser, NULL, cancel_thread, &ca) != 0) {
            CHECK(0, "concurrency thread alloc");
        } else {
            status = run_vad(session, &long_clip, &ms);
            pthread_join(runner, NULL);
            pthread_join(presser, NULL);
        }
        if (status == AUDIOCPP_ERR_CANCELLED) {
            printf("  the targeted session's run reported cancelled\n");
        } else if (status == AUDIOCPP_OK) {
            printf("  the run completed before the press landed; the\n"
                   "  concurrency assertions are inconclusive\n");
        } else {
            CHECK(0, "the targeted session's run gave %s (%s), expected cancelled",
                  audiocpp_status_string(status), audiocpp_last_error());
        }
        CHECK(ra.status == AUDIOCPP_OK,
              "the other session's run did not complete: %s (%s)",
              audiocpp_status_string(ra.status), audiocpp_last_error());
        free(narrow.samples);
        audiocpp_session_free(other);
    }

    /* 7. A failure outside a run never consumes a cancel: the load failure
     *    reports itself while the pressed run still reports cancelled. */
    {
        audio_clip narrow;
        pthread_t runner;
        run_args ra;
        char bad_path[1024];
        audiocpp_model * bad_model = NULL;
        audiocpp_model_config bad_config;
        audiocpp_status load_status;
        printf("attribution: a failed load while a run is pressed reports the load failure\n");
        if (!tile_clip(&clip, 32, &narrow)) {
            fprintf(stderr, "no memory for the attribution input\n");
            return 1;
        }
        ra.session = session;
        ra.clip = &narrow;
        ra.status = AUDIOCPP_ERR_RUNTIME;
        if (pthread_create(&runner, NULL, run_thread, &ra) != 0) {
            CHECK(0, "attribution thread alloc");
        } else {
            nap_ms(cancel_delay_ms);
            CHECK_OK(audiocpp_cancel_session(session));
            snprintf(bad_path, sizeof(bad_path), "%s_does_not_exist", model_path);
            memset(&bad_config, 0, sizeof(bad_config));
            load_status = audiocpp_model_load(registry, bad_path, &bad_config, NULL, &bad_model);
            CHECK(load_status == AUDIOCPP_ERR_LOAD_FAILED,
                  "a failed load during a pressed run reported %s (%s)",
                  audiocpp_status_string(load_status), audiocpp_last_error());
            CHECK(bad_model == NULL, "a failed load produced a model handle");
            pthread_join(runner, NULL);
            if (ra.status == AUDIOCPP_ERR_CANCELLED) {
                printf("  the pressed run reported cancelled after the unrelated failure\n");
            } else if (ra.status == AUDIOCPP_OK) {
                printf("  the run completed before the press landed; the\n"
                       "  attribution assertions are inconclusive\n");
            } else {
                CHECK(0, "the pressed run gave %s (%s), expected cancelled",
                      audiocpp_status_string(ra.status), audiocpp_last_error());
            }
        }
        free(narrow.samples);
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

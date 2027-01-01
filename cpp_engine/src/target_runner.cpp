#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "neurofuzz_ffi.h"

#include <algorithm>
#include <array>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <sys/time.h>
#include <ucontext.h>

extern "C" {
extern uint8_t g_current_bitmap[65536];
extern uint8_t g_global_bitmap[65536];
int nf_target_fuzz_one(const uint8_t* data, size_t len);
}

namespace {

constexpr size_t kMaxInputBytes = 65536;
constexpr size_t kBitmapSize = 65536;

constexpr std::array<uint8_t, 256> make_count_class_lookup() {
    std::array<uint8_t, 256> lut{};
    lut[0] = 0;
    lut[1] = 1;
    lut[2] = 2;
    lut[3] = 4;
    for (size_t i = 4; i <= 7; ++i) lut[i] = 8;
    for (size_t i = 8; i <= 15; ++i) lut[i] = 16;
    for (size_t i = 16; i <= 31; ++i) lut[i] = 32;
    for (size_t i = 32; i <= 127; ++i) lut[i] = 64;
    for (size_t i = 128; i <= 255; ++i) lut[i] = 128;
    return lut;
}

constexpr std::array<uint8_t, 256> kCountClassLookup = make_count_class_lookup();

// Converts saturating hit counts in g_current_bitmap into 8-bit AFL bucket bitmasks,
// skipping zero 64-bit words in a single check.
inline void classify_current_bitmap() noexcept {
    for (size_t i = 0; i < kBitmapSize; i += sizeof(uint64_t)) {
        uint64_t word = 0;
        std::memcpy(&word, g_current_bitmap + i, sizeof(word));
        if (word == 0) {
            continue;
        }
        for (size_t b = 0; b < sizeof(uint64_t); ++b) {
            g_current_bitmap[i + b] = kCountClassLookup[g_current_bitmap[i + b]];
        }
    }
}

sigjmp_buf g_jmp_buf;
volatile sig_atomic_t g_in_target = 0;
volatile sig_atomic_t g_last_signal = 0;
volatile uintptr_t g_crash_ip = 0;
volatile uintptr_t g_crash_addr = 0;
uint32_t g_timeout_ms = 100;

uint64_t fnv1a_mix(uint64_t hash, uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        hash ^= (value >> (i * 8)) & 0xFFu;
        hash *= 1099511628211ULL;
    }
    return hash;
}

uint64_t compute_crash_hash(int sig, uintptr_t ip, uintptr_t addr) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_mix(h, static_cast<uint64_t>(sig));
    h = fnv1a_mix(h, static_cast<uint64_t>(ip));
    h = fnv1a_mix(h, static_cast<uint64_t>(addr));
    return (h == 0) ? 1ULL : h;
}

void nf_signal_handler(int sig, siginfo_t* info, void* uctx_raw) {
    if (!g_in_target) {
        std::signal(sig, SIG_DFL);
        std::raise(sig);
        return;
    }

    g_last_signal = sig;
    g_crash_addr = (info != nullptr) ? reinterpret_cast<uintptr_t>(info->si_addr) : 0;

#if defined(__x86_64__)
    if (uctx_raw != nullptr) {
        const auto* uctx = static_cast<const ucontext_t*>(uctx_raw);
        g_crash_ip = static_cast<uintptr_t>(uctx->uc_mcontext.gregs[REG_RIP]);
    } else {
        g_crash_ip = 0;
    }
#else
    (void)uctx_raw;
    g_crash_ip = 0;
#endif

    g_in_target = 0;
    siglongjmp(g_jmp_buf, 1);
}

void arm_timeout(uint32_t timeout_ms) {
    if (timeout_ms == 0) {
        return;
    }
    struct itimerval timer {};
    timer.it_value.tv_sec = static_cast<time_t>(timeout_ms / 1000u);
    timer.it_value.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000u) * 1000u);
    setitimer(ITIMER_REAL, &timer, nullptr);
}

void disarm_timeout() {
    struct itimerval timer {};
    setitimer(ITIMER_REAL, &timer, nullptr);
}

int install_signal_handlers() {
    struct sigaction sa {};
    sa.sa_sigaction = nf_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO;

    const int signals[] = {SIGSEGV, SIGABRT, SIGALRM, SIGFPE, SIGILL, SIGBUS};
    for (int sig : signals) {
        if (sigaction(sig, &sa, nullptr) != 0) {
            return -1;
        }
    }
    return 0;
}

} // namespace

extern "C" {

int32_t nf_engine_init(uint32_t timeout_ms) {
    g_timeout_ms = timeout_ms;
    std::memset(g_current_bitmap, 0, sizeof(g_current_bitmap));
    std::memset(g_global_bitmap, 0, sizeof(g_global_bitmap));
    return install_signal_handlers();
}

NfExecResult nf_engine_run_one(const uint8_t* data, size_t len) {
    NfExecResult res {};
    std::memset(g_current_bitmap, 0, sizeof(g_current_bitmap));

    const uint64_t start_cycles = nf_read_rdtscp();

    if (data != nullptr && len > 0) {
        const size_t safe_len = std::min(len, kMaxInputBytes);
        g_last_signal = 0;
        g_crash_ip = 0;
        g_crash_addr = 0;

        if (sigsetjmp(g_jmp_buf, 1) == 0) {
            g_in_target = 1;
            arm_timeout(g_timeout_ms);
            nf_target_fuzz_one(data, safe_len);
            disarm_timeout();
            g_in_target = 0;
        } else {
            disarm_timeout();
            g_in_target = 0;
            const int sig = static_cast<int>(g_last_signal);
            if (sig != SIGALRM) {
                res.crashed = 1;
                res.crash_signal = (sig > 0) ? static_cast<uint16_t>(sig) : 0;
                res.crash_hash = compute_crash_hash(
                    sig,
                    static_cast<uintptr_t>(g_crash_ip),
                    static_cast<uintptr_t>(g_crash_addr));
            }
        }
    }

    const uint64_t end_cycles = nf_read_rdtscp();
    res.exec_cycles = (end_cycles >= start_cycles) ? (end_cycles - start_cycles) : 0;

    classify_current_bitmap();
    const uint32_t new_edges = nf_bitmap_diff_avx2(g_global_bitmap, g_current_bitmap);
    res.new_edge_count = new_edges;
    res.new_edge_found = (new_edges > 0) ? 1 : 0;
    return res;
}

const uint8_t* nf_engine_get_current_bitmap(void) {
    return g_current_bitmap;
}

} // extern "C"

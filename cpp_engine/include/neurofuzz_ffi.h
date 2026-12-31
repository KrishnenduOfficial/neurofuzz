#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t  new_edge_found;   // 1 if AVX2 diff found an unseen edge, else 0
    uint8_t  crashed;          // 1 if target raised SIGSEGV/SIGABRT/ASan error
    uint16_t crash_signal;     // POSIX signal number (e.g., 11 for SIGSEGV; 0 if no crash)
    uint32_t new_edge_count;   // Number of newly discovered edges in this run
    uint64_t exec_cycles;      // RDTSCP cycle delta
    uint64_t crash_hash;       // 64-bit stack hash (0 if no crash)
} NfExecResult;

typedef struct {
    uint16_t byte_offset;      // Index in [0, 1023]
    int8_t   direction;        // +1 (increment) or -1 (decrement)
    uint8_t  reserved;
} NfSaliencyDirective;

// Assembly kernels (asm/)
uint32_t nf_bitmap_diff_avx2(uint8_t* global_map, const uint8_t* current_map);
uint64_t nf_read_rdtscp(void);

// C++ Target Runner (cpp_engine/)
int32_t nf_engine_init(uint32_t timeout_ms);
NfExecResult nf_engine_run_one(const uint8_t* data, size_t len);
const uint8_t* nf_engine_get_current_bitmap(void);

// C++ ONNX Saliency Engine (cpp_engine/)
int32_t nf_onnx_load(const char* model_path);
int32_t nf_onnx_top32_saliency(
    const uint8_t* input_data,
    size_t input_len,
    NfSaliencyDirective* out_directives // Caller-allocated array of 32 structs
);
void nf_onnx_unload(void);

#ifdef __cplusplus
}
#endif
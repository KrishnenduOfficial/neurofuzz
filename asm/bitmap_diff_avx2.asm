bits 64
default rel

section .text
global nf_bitmap_diff_avx2

; uint32_t nf_bitmap_diff_avx2(uint8_t* global_map, const uint8_t* current_map)
; Phase 1 stub: returns 0. Full AVX2 64KB diff loop is implemented in P2-T1.
nf_bitmap_diff_avx2:
    xor eax, eax
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
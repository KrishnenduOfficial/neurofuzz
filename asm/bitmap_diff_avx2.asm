; asm/bitmap_diff_avx2.asm
; AVX2 SIMD 64KB coverage bitmap diff kernel (System V AMD64 ABI)
;
; uint32_t nf_bitmap_diff_avx2(uint8_t* global_map, const uint8_t* current_map)
;   rdi = global_map  (65,536 bytes, updated in place via bitwise OR)
;   rsi = current_map (65,536 bytes, read-only; raw or hit-count bucket bitmasks)
;   eax = count of bytes with at least one newly set coverage bit ((~global & current) != 0)

default rel
bits 64

section .text
global nf_bitmap_diff_avx2

nf_bitmap_diff_avx2:
    xor eax, eax                ; eax = total bytes gaining new coverage bits
    test rdi, rdi               ; null-pointer guard on global_map
    jz .ret_zero
    test rsi, rsi               ; null-pointer guard on current_map
    jz .ret_zero

    vpxor ymm3, ymm3, ymm3      ; ymm3 = constant all-zero vector
    mov ecx, 2048               ; 2048 * 32 bytes = 65,536 bytes

.loop:
    vmovdqu ymm0, [rdi]         ; load 32 bytes from global_map
    vmovdqu ymm1, [rsi]         ; load 32 bytes from current_map

    vpandn ymm4, ymm0, ymm1     ; (~global) & current -> non-zero where new bits appear
    vpcmpeqb ymm4, ymm4, ymm3   ; 0xFF where no new bits, 0x00 where new bits exist
    vpmovmskb edx, ymm4         ; bit=1 where no new bits, bit=0 where new bits exist
    not edx                     ; bit=1 where byte gained at least one new bit
    popcnt edx, edx             ; count bytes with newly discovered edge/bucket bits
    add eax, edx                ; accumulate into return count

    vpor ymm2, ymm0, ymm1       ; merge current_map bits into global_map
    vmovdqu [rdi], ymm2         ; write updated global_map chunk

    add rdi, 32
    add rsi, 32
    dec ecx
    jnz .loop

    vzeroupper                  ; clean upper YMM state before returning
.ret_zero:
    ret

section .note.GNU-stack noalloc noexec nowrite progbits

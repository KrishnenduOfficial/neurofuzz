; asm/bitmap_diff_avx2.asm
; AVX2 SIMD 64KB coverage bitmap diff kernel (System V AMD64 ABI)
;
; uint32_t nf_bitmap_diff_avx2(uint8_t* global_map, const uint8_t* current_map)
;   rdi = global_map  (65,536 bytes, updated in place)
;   rsi = current_map (65,536 bytes, read-only)
;   eax = count of bytes transitioning from 0 -> non-zero

default rel
bits 64

section .text
global nf_bitmap_diff_avx2

nf_bitmap_diff_avx2:
    xor eax, eax                ; eax = total newly discovered edges
    test rdi, rdi               ; null-pointer guard on global_map
    jz .ret_zero
    test rsi, rsi               ; null-pointer guard on current_map
    jz .ret_zero

    vpxor ymm3, ymm3, ymm3      ; ymm3 = constant all-zero vector
    mov ecx, 2048               ; 2048 * 32 bytes = 65,536 bytes

.loop:
    vmovdqu ymm0, [rdi]         ; load 32 bytes from global_map
    vmovdqu ymm1, [rsi]         ; load 32 bytes from current_map

    vpcmpeqb ymm4, ymm0, ymm3   ; 0xFF where global == 0, else 0x00
    vpcmpeqb ymm5, ymm1, ymm3   ; 0xFF where current == 0, else 0x00
    vpandn ymm4, ymm5, ymm4     ; (~ymm5) & ymm4 -> 0xFF where (current != 0) && (global == 0)

    vpmovmskb edx, ymm4         ; extract 32-bit mask from byte MSBs
    popcnt edx, edx             ; count new edges in this 32-byte lane
    add eax, edx                ; accumulate into return count

    vpor ymm2, ymm0, ymm1       ; merge current_map into global_map
    vmovdqu [rdi], ymm2         ; write updated global_map chunk

    add rdi, 32
    add rsi, 32
    dec ecx
    jnz .loop

    vzeroupper                  ; clean upper YMM state before returning
.ret_zero:
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
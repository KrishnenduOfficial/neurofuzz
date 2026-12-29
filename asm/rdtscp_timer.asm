bits 64
default rel

section .text
global nf_read_rdtscp

; uint64_t nf_read_rdtscp(void)
nf_read_rdtscp:
    rdtscp
    shl rdx, 32
    or rax, rdx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
// Author: @nnn112358 (https://github.com/nnn112358)
/* Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
 * SPDX-License-Identifier: Apache-2.0
 * ESP32-P4 rev v3 (xespv) PIE int8 / Q4_1 行列積カーネル (.iram1 常駐)
 * Workarounds for ESP-IDF v5.5.5:
 *   1. q3 is never used (portasm.S does not save q3 on context switch)
 *   2. esp.lp.setup is avoided (hwlp_restore_if_used bug on rev301)
 */
    .section .data, "aw", @progbits
    .balign 16
.Lpie_mask_0f:
    .byte 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15

    .section .iram1.pie_gemv_s8_16, "ax", @progbits
    .option norvc
    .global pie_gemv_s8_16
    .type   pie_gemv_s8_16, @function
    .balign 4
pie_gemv_s8_16:
    esp.zero.qacc
    beqz    a2, .Ldone
    esp.vld.128.ip  q1, a1, 16
    esp.vld.128.ip  q2, a1, 16
    addi    a4, a2, -1
    beqz    a4, .Llast
.Lchunk:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 14
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 15
    addi    a4, a4, -1
    bnez    a4, .Lchunk
.Llast:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc          q4, q0, 14
    esp.vsmulas.s8.qacc          q5, q0, 15
.Ldone:
    esp.st.qacc.l.l.128.ip  a3, 16
    esp.st.qacc.l.h.128.ip  a3, 16
    esp.st.qacc.h.l.128.ip  a3, 16
    esp.st.qacc.h.h.128.ip  a3, 16
    fence
    ret
    .size   pie_gemv_s8_16, .-pie_gemv_s8_16

    .section .iram1.pie_gemv_s8_16_multi, "ax", @progbits
    .option norvc
    .global pie_gemv_s8_16_multi
    .type   pie_gemv_s8_16_multi, @function
    .balign 4
pie_gemv_s8_16_multi:
    blez    a3, .Lm_exit
    blez    a2, .Lm_exit
    mv      t0, a0
    addi    t2, a2, -1
.Lm_block:
    esp.zero.qacc
    mv      a0, t0
    esp.vld.128.ip  q1, a1, 16
    esp.vld.128.ip  q2, a1, 16
    mv      t1, t2
    beqz    t1, .Lm_last
.Lm_chunk:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 14
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 15
    addi    t1, t1, -1
    bnez    t1, .Lm_chunk
.Lm_last:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc          q4, q0, 14
    esp.vsmulas.s8.qacc          q5, q0, 15
    esp.st.qacc.l.l.128.ip  a4, 16
    esp.st.qacc.l.h.128.ip  a4, 16
    esp.st.qacc.h.l.128.ip  a4, 16
    esp.st.qacc.h.h.128.ip  a4, 16
    addi    a3, a3, -1
    bnez    a3, .Lm_block
    fence
.Lm_exit:
    ret
    .size   pie_gemv_s8_16_multi, .-pie_gemv_s8_16_multi

    .section .iram1.pie_gemm_s8_16_mf, "ax", @progbits
    .option norvc
    .global pie_gemm_s8_16_mf
    .type   pie_gemm_s8_16_mf, @function
    .balign 4
pie_gemm_s8_16_mf:
    blez    a3, .Lmf_exit
    blez    a2, .Lmf_exit
    mv      t0, a1
    addi    t2, a2, -1
.Lmf_frame:
    esp.zero.qacc
    mv      a1, t0
    esp.vld.128.ip  q1, a1, 16
    esp.vld.128.ip  q2, a1, 16
    mv      t1, t2
    beqz    t1, .Lmf_last
.Lmf_chunk:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 14
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 15
    addi    t1, t1, -1
    bnez    t1, .Lmf_chunk
.Lmf_last:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc          q4, q0, 14
    esp.vsmulas.s8.qacc          q5, q0, 15
    esp.st.qacc.l.l.128.ip  a4, 16
    esp.st.qacc.l.h.128.ip  a4, 16
    esp.st.qacc.h.l.128.ip  a4, 16
    esp.st.qacc.h.h.128.ip  a4, 16
    addi    a3, a3, -1
    bnez    a3, .Lmf_frame
    fence
.Lmf_exit:
    ret
    .size   pie_gemm_s8_16_mf, .-pie_gemm_s8_16_mf

    .section .iram1.pie_gemm_s8_16_blk_mf, "ax", @progbits
    .option norvc
    .global pie_gemm_s8_16_blk_mf
    .type   pie_gemm_s8_16_blk_mf, @function
    .balign 4
pie_gemm_s8_16_blk_mf:
    blez    a3, .Lbmf_ret_imm
    blez    a4, .Lbmf_ret_imm
    blez    a2, .Lbmf_ret_imm
    addi    sp, sp, -32
    sw      s0,  0(sp)
    sw      s1,  4(sp)
    sw      s2,  8(sp)
    sw      s3, 12(sp)
    sw      s4, 16(sp)
    sw      s5, 20(sp)
    mv      s0, a0
    mv      s1, a1
    slli    s2, a3, 6
    addi    s2, s2, -64
    mv      s3, a3
    mv      s4, a4
    mv      s5, a5
    addi    t2, a2, -1
.Lbmf_blk:
    mv      a0, s0
    mv      a5, s5
    mv      t0, s4
.Lbmf_frame:
    esp.zero.qacc
    mv      a1, s1
    esp.vld.128.ip  q1, a1, 16
    esp.vld.128.ip  q2, a1, 16
    mv      t1, t2
    beqz    t1, .Lbmf_last
.Lbmf_chunk:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 14
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 15
    addi    t1, t1, -1
    bnez    t1, .Lbmf_chunk
.Lbmf_last:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc          q4, q0, 14
    esp.vsmulas.s8.qacc          q5, q0, 15
    esp.st.qacc.l.l.128.ip  a5, 16
    esp.st.qacc.l.h.128.ip  a5, 16
    esp.st.qacc.h.l.128.ip  a5, 16
    esp.st.qacc.h.h.128.ip  a5, 16
    add     a5, a5, s2
    addi    t0, t0, -1
    bnez    t0, .Lbmf_frame
    mv      s1, a1
    addi    s5, s5, 64
    addi    s3, s3, -1
    bnez    s3, .Lbmf_blk
    fence
    lw      s0,  0(sp)
    lw      s1,  4(sp)
    lw      s2,  8(sp)
    lw      s3, 12(sp)
    lw      s4, 16(sp)
    lw      s5, 20(sp)
    addi    sp, sp, 32
.Lbmf_ret_imm:
    ret
    .size   pie_gemm_s8_16_blk_mf, .-pie_gemm_s8_16_blk_mf

    .section .iram1.pie_gemm_q4_grp_mf, "ax", @progbits
    .option norvc
    .global pie_gemm_q4_grp_mf
    .type   pie_gemm_q4_grp_mf, @function
    .balign 4
pie_gemm_q4_grp_mf:
    blez    a4, .Lq4_ret_imm
    blez    a3, .Lq4_ret_imm
    /* 16 B of saved registers, then the unpacked group (up to 2048 B): offsets stay within imm12 */
    li      t0, 2064
    sub     sp, sp, t0
    sw      s0, 0(sp)
    sw      s1, 4(sp)
    li      s1, 4
    esp.movx.w.sar  s1
    la      s1, .Lpie_mask_0f
    esp.vld.128.ip  q7, s1, 0
    addi    s0, sp, 16
    slli    t0, a3, 3
.Lq4_unp:
    esp.vld.128.ip  q1, a1, 16
    esp.andq        q4, q1, q7
    esp.vsr.u32     q5, q1
    esp.andq        q5, q5, q7
    esp.vst.128.ip  q4, s0, 16
    esp.vst.128.ip  q5, s0, 16
    addi    t0, t0, -1
    bnez    t0, .Lq4_unp
    slli    t3, a3, 4
    sub     t3, a2, t3
    addi    t2, a3, -1
.Lq4_frame:
    esp.zero.qacc
    addi    a1, sp, 16
    esp.vld.128.ip  q1, a1, 16
    esp.vld.128.ip  q2, a1, 16
    mv      t1, t2
    beqz    t1, .Lq4_last
.Lq4_chunk:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 14
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 15
    addi    t1, t1, -1
    bnez    t1, .Lq4_chunk
.Lq4_last:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc          q4, q0, 14
    esp.vsmulas.s8.qacc          q5, q0, 15
    esp.st.qacc.l.l.128.ip  a5, 16
    esp.st.qacc.l.h.128.ip  a5, 16
    esp.st.qacc.h.l.128.ip  a5, 16
    esp.st.qacc.h.h.128.ip  a5, 16
    add     a0, a0, t3
    addi    a4, a4, -1
    bnez    a4, .Lq4_frame
    fence
    lw      s0, 0(sp)
    lw      s1, 4(sp)
    li      t0, 2064
    add     sp, sp, t0
.Lq4_ret_imm:
    ret
    .size   pie_gemm_q4_grp_mf, .-pie_gemm_q4_grp_mf

    .section .iram1.pie_unpack_q4_to_s8, "ax", @progbits
    .option norvc
    .global pie_unpack_q4_to_s8
    .type   pie_unpack_q4_to_s8, @function
    .balign 4
pie_unpack_q4_to_s8:
    blez    a2, .Luq4_done
    li      a3, 4
    esp.movx.w.sar  a3
    la      a3, .Lpie_mask_0f
    esp.vld.128.ip  q7, a3, 0
.Luq4_loop:
    esp.vld.128.ip  q1, a0, 16
    esp.andq        q4, q1, q7
    esp.vsr.u32     q5, q1
    esp.andq        q5, q5, q7
    esp.vst.128.ip  q4, a1, 16
    esp.vst.128.ip  q5, a1, 16
    addi    a2, a2, -1
    bnez    a2, .Luq4_loop
    fence
.Luq4_done:
    ret
    .size   pie_unpack_q4_to_s8, .-pie_unpack_q4_to_s8

    .section .iram1.pie_gemm_q4_row_mf, "ax", @progbits
    .option norvc
    .global pie_gemm_q4_row_mf
    .type   pie_gemm_q4_row_mf, @function
    .balign 4
pie_gemm_q4_row_mf:
    blez    a4, .Lq4r_ret_imm
    blez    a3, .Lq4r_ret_imm
    addi    sp, sp, -32
    sw      s0,  0(sp)
    sw      s1,  4(sp)
    sw      s2,  8(sp)
    sw      s3, 12(sp)
    sw      s4, 16(sp)
    sw      s5, 20(sp)
    mv      s2, a0
    mv      s1, a1
    mv      s3, a3
    mv      s4, a4
    mv      s5, a5
    mv      t6, a6
    li      t5, 1
    li      a0, 4
    esp.movx.w.sar  a0
    la      a0, .Lpie_mask_0f
    esp.vld.128.ip  q7, a0, 0
.Lq4r_ktile:
    li      t4, 16
    bge     s3, t4, .Lq4r_kc_ok
    mv      t4, s3
.Lq4r_kc_ok:
    mv      a1, s1
    mv      s0, t6
    slli    t0, t4, 3
.Lq4r_unp:
    /* Alternate two independent unpack chains. Each K chunk has 8 pairs. */
    esp.vld.128.ip  q1, a1, 16
    esp.vld.128.ip  q2, a1, 16
    esp.vsr.u32     q5, q1
    esp.vsr.u32     q6, q2
    esp.andq        q4, q1, q7
    esp.andq        q5, q5, q7
    esp.andq        q1, q2, q7
    esp.andq        q6, q6, q7
    esp.vst.128.ip  q4, s0, 16
    esp.vst.128.ip  q5, s0, 16
    esp.vst.128.ip  q1, s0, 16
    esp.vst.128.ip  q6, s0, 16
    addi            t0, t0, -2
    bnez            t0, .Lq4r_unp
    mv      s1, a1
    mv      a0, s2
    mv      a5, s5
    slli    t3, t4, 4
    sub     t3, a2, t3
    addi    t2, t4, -1
    mv      t0, s4
.Lq4r_frame:
    beqz    t5, .Lq4r_ld_acc
    esp.zero.qacc
    j       .Lq4r_acc_ready
.Lq4r_ld_acc:
    mv                      a4, a5
    esp.ld.qacc.l.l.128.ip  a4, 16
    esp.ld.qacc.l.h.128.ip  a4, 16
    esp.ld.qacc.h.l.128.ip  a4, 16
    esp.ld.qacc.h.h.128.ip  a4, 16
.Lq4r_acc_ready:
    mv      a1, t6
    esp.vld.128.ip  q1, a1, 16
    esp.vld.128.ip  q2, a1, 16
    /* Four K groups per iteration. Preload the next activation while the
       current vector is in use. Never read past the last packed weight. */
    .macro q4_dot curr, next, last=0
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, \curr, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, \curr, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, \curr, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, \curr, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, \curr, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, \curr, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, \curr, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, \curr, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, \curr, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, \curr, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, \curr, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, \curr, 11
    .if !\last
    esp.vld.128.ip               \next, a0, 16
    .endif
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, \curr, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, \curr, 13
    .if \last
    esp.vsmulas.s8.qacc          q4, \curr, 14
    esp.vsmulas.s8.qacc          q5, \curr, 15
    .else
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, \curr, 14
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, \curr, 15
    .endif
    .endm
    andi    t1, t4, 3
    bnez    t1, .Lq4r_generic
    addi    t1, t4, -4
    esp.vld.128.ip q0, a0, 16
    beqz    t1, .Lq4r_final4
    .balign 8
.Lq4r_groups:
    q4_dot q0,q6
    q4_dot q6,q0
    q4_dot q0,q6
    q4_dot q6,q0
    addi    t1, t1, -4
    bnez    t1, .Lq4r_groups
.Lq4r_final4:
    q4_dot q0,q6
    q4_dot q6,q0
    q4_dot q0,q6
    q4_dot q6,q0,1
    j .Lq4r_store
    .purgem q4_dot
.Lq4r_generic:
    mv      t1, t2
    beqz    t1, .Lq4r_last
.Lq4r_chunk:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 14
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 15
    addi    t1, t1, -1
    bnez    t1, .Lq4r_chunk
.Lq4r_last:
    esp.vld.128.ip               q0, a0, 16
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 0
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 1
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 2
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 3
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 4
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 5
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 6
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 7
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 8
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 9
    esp.vsmulas.s8.qacc.ld.incp  q1, a1, q4, q0, 10
    esp.vsmulas.s8.qacc.ld.incp  q2, a1, q5, q0, 11
    esp.vsmulas.s8.qacc.ld.incp  q4, a1, q1, q0, 12
    esp.vsmulas.s8.qacc.ld.incp  q5, a1, q2, q0, 13
    esp.vsmulas.s8.qacc          q4, q0, 14
    esp.vsmulas.s8.qacc          q5, q0, 15
.Lq4r_store:
    esp.st.qacc.l.l.128.ip  a5, 16
    esp.st.qacc.l.h.128.ip  a5, 16
    esp.st.qacc.h.l.128.ip  a5, 16
    esp.st.qacc.h.h.128.ip  a5, 16
    add     a0, a0, t3
    addi    t0, t0, -1
    bnez    t0, .Lq4r_frame
    slli    t0, t4, 4
    add     s2, s2, t0
    sub     s3, s3, t4
    li      t5, 0
    bnez    s3, .Lq4r_ktile
    fence
    lw      s0,  0(sp)
    lw      s1,  4(sp)
    lw      s2,  8(sp)
    lw      s3, 12(sp)
    lw      s4, 16(sp)
    lw      s5, 20(sp)
    addi    sp, sp, 32
.Lq4r_ret_imm:
    ret
    .size   pie_gemm_q4_row_mf, .-pie_gemm_q4_row_mf

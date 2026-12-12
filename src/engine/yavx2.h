/*
 * yavx2.h -- AVX2 + FMA 内核接口
 *
 * 使用约定（重要）：
 *   1. 本头文件里的所有函数都假定调用方已经确认 yavx2_ok() 为真。
 *      未确认就调用，在没有 AVX2 的机器上会 #UD 直接崩溃。
 *   2. 实现放在独立的 yavx2.c，该文件单独用 /arch:AVX2 编译；
 *      其余文件保持默认（不然整库的 obj 都会含 VEX 指令）。
 *   3. 只有在内核确实带来收益时才调用；小张量交给 SSE2 路径更划算。
 */
#ifndef YOLO_YAVX2_H
#define YOLO_YAVX2_H

#include "ycommon.h"

/* AVX2 + FMA3 是否都可用（两者缺一不可） */
YAPI int yavx2_ok(void);

/* y[k*HW + i] = bias[k] + sum_c w[k*C+c] * x[c*HW+i] */
YAPI void yavx2_conv1x1(const float* x, const float* w, const float* bias,
                        float* y, int C, int K, int HW);

/*
 * 1x1 卷积（寄存器分块 GEMM），只处理输出位置区间 [m0, m1)。
 * 调用方按 M 切成若干区间并行，区间内部再按 L2 容量分块。
 * 布局：x = [C][M]，y = [K][M]，w = [K][C]，与 NCHW 的平面布局天然一致。
 */
YAPI void yavx2_conv1x1_m(const float* x, const float* w, const float* bias,
                          float* y, int C, int K, int M, int m0, int m1, int epi);

/*
 * 一般卷积的 GEMM：a = [M][Kd]（im2col 结果），w = [K][Kd]，y = [K][ldy]。
 * 一次算 4 个输出通道，col 读量降到 1/4。
 * 1x1 卷积若不想单独写内核，也可以 lda = ldy = HW 直接用它。
 */
YAPI void yavx2_gemm_nt(const float* a, int lda, const float* w,
                        const float* bias, float* y, int ldy,
                        int Kd, int K, int m0, int m1, int epi);

/*
 * im2col 的 AVX2 版：一次 8 个输出位置 + 8x8 转置。
 *
 * 与标量 im2col_rows **逐位相同**（只是搬运方式不同，值和顺序都不变）。
 *
 * 参数与 im2col_rows 一致，但只处理 ow 的 [0, OW & ~7) 部分；
 * 不足 8 的尾部由调用方用标量补齐。
 *
 * 返回：1=已完成（调用方不要再跑这部分）；0=条件不满足，调用方必须回落标量。
 * 回落条件见 patch_h3_im2col_vec.py 的模块说明。
 */
YAPI int  yavx2_im2col_rows(const float* x, float* col,
                            int C, int H, int W,
                            int kh, int kw, int sh, int sw, int ph, int pw,
                            int dh, int dw, int OW,
                            int ow_begin, int ow_end,
                            int oh_begin, int oh_end, int act);

/* 点积 */
YAPI float yavx2_dot(const float* a, const float* b, int n);

/* sigmoid（逐元素） */
/* epi=1 时 kernel 在写出输出的瞬间做 SiLU（Conv->SiLU 融合） */
YAPI void yavx2_silu(const float* x, float* y, int n);

YAPI void yavx2_sigmoid(const float* x, float* y, int n);

/* ReLU / LeakyReLU（slope=0 即 ReLU） */
YAPI void yavx2_silu(const float* x, float* y, int n);

YAPI void yavx2_relu(const float* x, float* y, int n, float slope);

/*
 * 同形二元运算。
 * op: 0=add 1=sub 2=mul 3=div
 */
YAPI void yavx2_binop(int op, const float* a, const float* b, float* y, int n);

/* depthwise 3x3，stride=1，pad 由调用方给出（YOLO 的 PSA 块为 1） */
YAPI void yavx2_depthwise3x3(const float* x, const float* w, const float* bias,
                             float* y, int C, int H, int W, int pad, int epi);

#endif /* YOLO_YAVX2_H */

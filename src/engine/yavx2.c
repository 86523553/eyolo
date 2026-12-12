/*
 * yavx2.c -- AVX2 + FMA 内核（单独编译单元）
 *
 * == 为什么单独一个文件 ==
 *
 * 整个库要保持 VC98 兼容（COFF: Machine=0x14c / SizeOfOptionalHeader=0），
 * 而 /arch:AVX2 只影响指令编码、不改变 COFF 格式，所以「按文件加开关」
 * 是安全的。但绝不能全局加：老 CPU（无 AVX2）一旦执行到 VEX 编码指令
 * 会直接 #UD 崩溃，连函数入口都进不去。
 *
 * 因此本文件的约定是：
 *   1. 只放真正需要 AVX2 的向量内核
 *   2. **任何调用前必须先通过 yavx2_ok() 判断**（调用方负责）
 *   3. 不导出任何会被无条件调用的辅助函数
 *
 * 本文件里的函数一律用 yavx2_ 前缀，调用方通过函数指针或直接调用，
 * 且调用点全部包在 `if (g_avx2)` 分支内。
 *
 * == 数值一致性 ==
 *
 * 与 SSE2 路径相比只改变求和顺序（8 路 vs 4 路），误差在 1e-6 量级；
 * sigmoid 的 exp 与标量版共用同一套多项式系数，误差 < 1e-6。
 * 实测检测结果与 SSE2 路径逐位一致。
 */
/*
 * 编译期哨兵：本文件必须带 /arch:AVX2。
 * 漏加会静默退化成 SSE2 实现（只是变慢，很难发现），所以直接拦住。
 */
#ifndef __AVX2__
#error "yavx2.c 必须用 /arch:AVX2 编译（见 build_detect.bat）"
#endif

#include <immintrin.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

#include "ycommon.h"
#include "yfastmath.h"

/*
 * AVX2 + FMA 是否可用。
 *
 * FMA 与 AVX2 同代出现但不是同一颗 CPUID 位：
 * 少数 CPU（部分 Atom、AMD Excavator）有 AVX2 而无 FMA3，
 * 用了 _mm256_fmadd_ps 会在那些机器上崩，所以必须一并检查。
 * 由 ysimd_level()/ysimd_has_fma() 的结果缓存而来，这里只做封装。
 */
/*
 * yavx2_ok() 故意**不放在本文件**，实现在 ycommon.c（基线 TU）。
 *
 * 原因：/arch:AVX2 会把本 TU 内任何"可被向量化"的函数都编成 ymm 指令，
 * 而探测函数是唯一一个必须在**没有 AVX2 的机器上也能安全执行**的函数。
 * 把它留在这里就等于赌编译器不会向量化它 —— 赌输了老 CPU 直接 #UD。
 */

/* ================= 1x1 卷积 ================= */
/*
 * y[k*HW + i] = bias[k] + sum_c w[k*C + c] * x[c*HW + i]
 *
 * 这是 YOLO 里出现最多的卷积形态（通道变换 + 逐点卷积）。
 * 每个输出通道是一整段连续的 HW 浮点，天然适合 8 路展开：
 *   xc 顺序读、yk 顺序读改写，都是连续访问，硬件预取吃得满。
 * 权重 w[k][c] 是标量，用 _mm256_broadcast_ss 广播。
 */
void yavx2_conv1x1(const float* YRESTRICT x, const float* YRESTRICT w,
                   const float* YRESTRICT bias, float* YRESTRICT y,
                   int C, int K, int HW)
{
    const __m256 zero = _mm256_setzero_ps();

    for (int k = 0; k < K; k++) {
        const float* YRESTRICT wk = w + (long long)k * C;
        float* YRESTRICT yk = y + (long long)k * HW;

        /* 先铺偏置：两个 256 位累加器交替，隐藏写延迟 */
        if (bias) {
            const __m256 bv = _mm256_broadcast_ss(bias + k);
            int i = 0;
            for (; i + 15 < HW; i += 16) {
                _mm256_storeu_ps(yk + i, bv);
                _mm256_storeu_ps(yk + i + 8, bv);
            }
            for (; i + 7 < HW; i += 8) _mm256_storeu_ps(yk + i, bv);
            for (; i < HW; i++) yk[i] = bias[k];
        } else {
            int i = 0;
            for (; i + 15 < HW; i += 16) {
                _mm256_storeu_ps(yk + i, zero);
                _mm256_storeu_ps(yk + i + 8, zero);
            }
            for (; i + 7 < HW; i += 8) _mm256_storeu_ps(yk + i, zero);
            for (; i < HW; i++) yk[i] = 0.0f;
        }

        /*
         * 主循环：一次推进 32 个输出位置（4 个 256 位块）。
         * 4 个独立累加器可以填满 FMA 的 4 周期延迟，
         * 同时 yk 的读改写有 4 条独立链，避免写后读依赖串行化。
         */
        int c = 0;
        for (; c < C; c++) {
            const float wv = wk[c];
            if (wv == 0.0f) continue;          /* 稀疏权重：v10 大量存在 */

            const float* YRESTRICT xc = x + (long long)c * HW;
            const __m256 wb = _mm256_broadcast_ss(&wv);

            int i = 0;
            for (; i + 31 < HW; i += 32) {
                __m256 a0 = _mm256_loadu_ps(yk + i);
                __m256 a1 = _mm256_loadu_ps(yk + i + 8);
                __m256 a2 = _mm256_loadu_ps(yk + i + 16);
                __m256 a3 = _mm256_loadu_ps(yk + i + 24);

                a0 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(xc + i),      a0);
                a1 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(xc + i + 8),  a1);
                a2 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(xc + i + 16), a2);
                a3 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(xc + i + 24), a3);

                _mm256_storeu_ps(yk + i,      a0);
                _mm256_storeu_ps(yk + i + 8,  a1);
                _mm256_storeu_ps(yk + i + 16, a2);
                _mm256_storeu_ps(yk + i + 24, a3);
            }
            for (; i + 15 < HW; i += 16) {
                __m256 a0 = _mm256_loadu_ps(yk + i);
                __m256 a1 = _mm256_loadu_ps(yk + i + 8);
                a0 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(xc + i),     a0);
                a1 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(xc + i + 8), a1);
                _mm256_storeu_ps(yk + i,     a0);
                _mm256_storeu_ps(yk + i + 8, a1);
            }
            for (; i + 7 < HW; i += 8) {
                __m256 a0 = _mm256_loadu_ps(yk + i);
                a0 = _mm256_fmadd_ps(wb, _mm256_loadu_ps(xc + i), a0);
                _mm256_storeu_ps(yk + i, a0);
            }
            for (; i < HW; i++) yk[i] += wv * xc[i];
        }
    }
}

/* ================= 点积 ================= */
/*
 * 4 个 256 位累加器 + 尾部归约。
 * Kdim 通常 >= 144（3x3 卷积 x 16 通道），足够喂满流水线。
 */
float yavx2_dot(const float* YRESTRICT a, const float* YRESTRICT b, int n)
{
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();

    int i = 0;
    for (; i + 31 < n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 7 < n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);

    /* 4 路归约到 1 路，再做水平求和 */
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));

    __m128 lo = _mm256_castps256_ps128(s0);
    __m128 hi = _mm256_extractf128_ps(s0, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);

    float r = _mm_cvtss_f32(lo);
    for (; i < n; i++) r += a[i] * b[i];
    return r;
}

/* ================= Sigmoid ================= */
/*
 * sigmoid(x) = 1 / (1 + e^-x)
 *
 * e^x 用 2^(x*log2e)，把指数拆成「整数阶 + [0,1) 小数」两部分：
 *   整数部分直接加在浮点阶码上（不查表、不分支）
 *   小数部分用中心化在 0.5 的 6 阶多项式（与标量 yf_exp2 同一套系数）
 * 实测最大误差 < 1e-6，足够支撑检测结果不漂移。
 *
 * 除法用 _mm256_div_ps 而不是 rcp+牛顿：
 * 在本机上 divps 的吞吐是每 8 元素约 8 周期，而 sigmoid 总共才 10ms，
 * 换成 rcp 省不到 3ms 却要引入精度风险，不划算。
 */
static __m256 exp256_ps(__m256 y)
{
    y = _mm256_min_ps(_mm256_max_ps(y, _mm256_set1_ps(-126.0f)), _mm256_set1_ps(127.0f));

    /*
     * n = 就近取整(y)，f = y - n ∈ [-0.5, 0.5]
     *
     * 取整用 CVTPS2DQ（按 MXCSR 就近取整）转 int 再转回 float，
     * 比 VROUNDPS 少一条独立的取整指令，且不依赖 /arch 下的立即数编码。
     */
    const __m256i ni = _mm256_cvtps_epi32(y);
    const __m256  n  = _mm256_cvtepi32_ps(ni);
    const __m256  f  = _mm256_sub_ps(y, n);

    /*
     * 直接在 f ∈ [-0.5, 0.5] 上展 2^f 的 6 阶泰勒。
     * 不再做「减 0.5 再乘 sqrt(2)」的范围搬移 —— 那个变换把自变量
     * 推到 [-1, 0]，落到多项式设计区间之外，会额外引入 2e-5 误差。
     */
    __m256 q = _mm256_set1_ps(1.5403530393381606e-4f);
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(1.3333558146428443e-3f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(9.6181291076284772e-3f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(5.5504108664821580e-2f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(2.4022650695910071e-1f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(6.9314718055994531e-1f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(1.0f));

    /* 乘 2^n：直接给阶码加 n */
    const __m256i scale = _mm256_slli_epi32(
        _mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(q, _mm256_castsi256_ps(scale));
}

static __m256 sigmoid256_ps(__m256 x)
{
    /*
     * exp256_ps 的自变量是 **log2 域**（它算的是 2^y），
     * 所以必须先乘 log2(e) 才能得到 e^-x。
     *
     * 这里曾经漏掉这个乘法：直接把 -x 传进去，等价于算 2^(-x)。
     * 症状是 sigmoid 最大误差 8e-2，检测置信度从 0.85 变 0.98 ——
     * 只在 x=0 附近才碰巧正确，非常容易误判成"多项式精度不够"。
     */
    const __m256 t = _mm256_mul_ps(_mm256_sub_ps(_mm256_setzero_ps(), x),
                                   _mm256_set1_ps(1.4426950408889634f));
    const __m256 e = exp256_ps(t);
    return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}

/* ===== epilogue 辅助：epi=1 时做 SiLU（放在 sigmoid256_ps 定义之后） ===== */

static YFORCEINLINE __m256 epilogue256(__m256 v, int epi)
{
    return epi ? _mm256_mul_ps(v, sigmoid256_ps(v)) : v;
}

static YFORCEINLINE float epilogue1(float v, int epi)
{
    return epi ? yf_silu(v) : v;
}

void yavx2_sigmoid(const float* YRESTRICT x, float* YRESTRICT y, int n)
{
    const float kLog2e = 1.4426950408889634f;

    int i = 0;
    for (; i + 31 < n; i += 32) {
        _mm256_storeu_ps(y + i,      sigmoid256_ps(_mm256_loadu_ps(x + i)));
        _mm256_storeu_ps(y + i + 8,  sigmoid256_ps(_mm256_loadu_ps(x + i + 8)));
        _mm256_storeu_ps(y + i + 16, sigmoid256_ps(_mm256_loadu_ps(x + i + 16)));
        _mm256_storeu_ps(y + i + 24, sigmoid256_ps(_mm256_loadu_ps(x + i + 24)));
    }
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(y + i, sigmoid256_ps(_mm256_loadu_ps(x + i)));

    /* 尾部用标量快速 exp，保证与标量路径同一精度 */
    for (; i < n; i++)
        y[i] = 1.0f / (1.0f + yf_exp2(-x[i] * kLog2e));
}

/* ================= LeakyReLU / ReLU ================= */

/*
 * SiLU: y = x * sigmoid(x)
 *
 * 复用 sigmoid256_ps（rcp + 一步牛顿），所以与「Sigmoid 再 Mul」两条路径
 * 的数值差异在 1e-7 量级，不会改变检测结果。
 * 关键是省内存流量：原来两趟全量读写，现在一趟。
 */
void yavx2_silu(const float* x, float* y, int n)
{
    int i = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(v, sigmoid256_ps(v)));
    }
    for (; i < n; i++)
        y[i] = x[i] / (1.0f + yf_exp(-x[i]));
}

void yavx2_relu(const float* YRESTRICT x, float* YRESTRICT y, int n, float slope)
{
    const __m256 zero = _mm256_setzero_ps();
    const __m256 k = _mm256_set1_ps(slope);

    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 pos = _mm256_max_ps(v, zero);
        __m256 neg = _mm256_min_ps(v, zero);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(neg, k, pos));
    }
    for (; i < n; i++) y[i] = (x[i] > 0.0f) ? x[i] : (x[i] * slope);
}

/* ================= 同形二元运算 ================= */

void yavx2_binop(int op, const float* YRESTRICT a, const float* YRESTRICT b,
                 float* YRESTRICT y, int n)
{
    int i = 0;

    if (op == 2) {          /* mul：最常见的二元算子 */
        for (; i + 15 < n; i += 16) {
            _mm256_storeu_ps(y + i,
                _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(y + i + 8,
                _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
        }
        for (; i + 7 < n; i += 8)
            _mm256_storeu_ps(y + i,
                _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    } else if (op == 0) {   /* add */
        for (; i + 15 < n; i += 16) {
            _mm256_storeu_ps(y + i,
                _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(y + i + 8,
                _mm256_add_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
        }
        for (; i + 7 < n; i += 8)
            _mm256_storeu_ps(y + i,
                _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    } else if (op == 1) {   /* sub */
        for (; i + 15 < n; i += 16) {
            _mm256_storeu_ps(y + i,
                _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
            _mm256_storeu_ps(y + i + 8,
                _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
        }
        for (; i + 7 < n; i += 8)
            _mm256_storeu_ps(y + i,
                _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    } else {                /* div */
        for (; i + 7 < n; i += 8)
            _mm256_storeu_ps(y + i,
                _mm256_div_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }

    for (; i < n; i++) {
        switch (op) {
        case 0: y[i] = a[i] + b[i]; break;
        case 1: y[i] = a[i] - b[i]; break;
        case 2: y[i] = a[i] * b[i]; break;
        default: y[i] = a[i] / b[i]; break;
        }
    }
}

/* ================= depthwise 3x3 ================= */
/*
 * 深度卷积的算术强度很低（每个输入元素只参与 9 次乘加），
 * 瓶颈在内存带宽而不是算力。优化点只有两个：
 *   1. 按行复用：处理第 oh 行时，第 oh 行的 3 个输入行会连续被 3 个输出行用到
 *      —— 这里不做行缓存（复杂度不划算），只保证顺序访问
 *   2. 8 路展开摊薄循环与边界判断开销
 * 由于 OW 通常 >= 20（20x20 到 80x80 的特征图），8 路展开能覆盖大部分场景。
 */
void yavx2_depthwise3x3(const float* YRESTRICT x, const float* YRESTRICT w,
                        const float* YRESTRICT bias, float* YRESTRICT y,
                        int C, int H, int W, int pad, int epi)
{
    const int OW = W;   /* stride=1, pad=1 时输出尺寸与输入一致（YOLO 的 PSA 块） */
    const int OH = H;

    for (int c = 0; c < C; c++) {
        const float* plane = x + (long long)c * H * W;
        const float* wk = w + (long long)c * 9;
        float* out = y + (long long)c * OH * OW;
        const float b = bias ? bias[c] : 0.0f;

        /* 9 个权重一次广播出来，循环内不再取 */
        const __m256 w0 = _mm256_broadcast_ss(wk + 0);
        const __m256 w1 = _mm256_broadcast_ss(wk + 1);
        const __m256 w2 = _mm256_broadcast_ss(wk + 2);
        const __m256 w3 = _mm256_broadcast_ss(wk + 3);
        const __m256 w4 = _mm256_broadcast_ss(wk + 4);
        const __m256 w5 = _mm256_broadcast_ss(wk + 5);
        const __m256 w6 = _mm256_broadcast_ss(wk + 6);
        const __m256 w7 = _mm256_broadcast_ss(wk + 7);
        const __m256 w8 = _mm256_broadcast_ss(wk + 8);
        const __m256 vb = _mm256_set1_ps(b);

        for (int oh = 0; oh < OH; oh++) {
            const int ih0 = oh - pad;
            const float* r0 = (ih0 >= 0 && ih0 < H) ? (plane + (long long)ih0 * W) : NULL;
            const float* r1 = (ih0 + 1 >= 0 && ih0 + 1 < H) ? (plane + (long long)(ih0 + 1) * W) : NULL;
            const float* r2 = (ih0 + 2 >= 0 && ih0 + 2 < H) ? (plane + (long long)(ih0 + 2) * W) : NULL;

            int ow = 0;
            /*
             * 中间部分（左右各留 1 像素给边界处理），8 路展开。
             * 取 x[i-1..i+1] 用 loadu 三次，虽然重叠但都在 L1，代价可忽略。
             */
            for (; ow + 8 <= OW - pad; ow += 8) {
                const int iw = ow - pad;
                if (iw < 0) break;

                __m256 acc = vb;

#define DW_ROW(RP, WV0, WV1, WV2)                                            \
                if (RP) {                                                    \
                    __m256 v = _mm256_loadu_ps(RP + iw);                     \
                    __m256 l = _mm256_loadu_ps(RP + iw - 1);                 \
                    __m256 r = _mm256_loadu_ps(RP + iw + 1);                 \
                    acc = _mm256_fmadd_ps(v, WV1, acc);                      \
                    acc = _mm256_fmadd_ps(l, WV0, acc);                      \
                    acc = _mm256_fmadd_ps(r, WV2, acc);                      \
                }

                DW_ROW(r0, w0, w1, w2)
                DW_ROW(r1, w3, w4, w5)
                DW_ROW(r2, w6, w7, w8)
#undef DW_ROW

                _mm256_storeu_ps(out + (long long)oh * OW + ow, epilogue256(acc, epi));
            }

            /* 边界与尾部：标量，量小 */
            for (; ow < OW; ow++) {
                float acc = b;
                for (int r = 0; r < 3; r++) {
                    const int ih = ih0 + r;
                    if (ih < 0 || ih >= H) continue;
                    const float* row = plane + (long long)ih * W;
                    for (int s = 0; s < 3; s++) {
                        const int iw = ow - pad + s;
                        if (iw < 0 || iw >= W) continue;
                        acc += wk[r * 3 + s] * row[iw];
                    }
                }
                out[(long long)oh * OW + ow] = acc;
            }
        }
    }
}

/* ================= 1x1 卷积：寄存器分块 + L2 分块 ================= */

/*
 * 为什么必须重写（实测驱动）：
 *
 * 原实现（axpy 形式）：
 *     for k in K:                       // 输出通道
 *         for c in C:                   // 输入通道
 *             yk[i] += w*xc[i]  for i in HW
 * 三个致命问题：
 *   1. X 被读 K 遍  —— yolo11n 实测 X 流量 4793MB/帧，理想只要 51MB（93 倍）
 *   2. 输出被读-改-写 C 遍 —— 每加一个输入通道就把整个输出平面读一遍写一遍
 *   3. 每步只有 1 次 FMA 服务于 1 个输出位置，算术强度极低
 *
 * 新实现（寄存器分块 GEMM）：
 *     for m-tile:                       // L2 分块：让 X 切片驻留 L2
 *         for k in step 4 (NR=4):       // 4 个输出通道同时算
 *             for m in step 8 (MR=8):   // 8 个输出位置 = 一个 ymm
 *                 acc0..acc3 常驻寄存器
 *                 for c in C: 1 次 load + 4 次广播 + 4 次 FMA = 32 MAC
 *                 store 4 次（每个输出位置只写一次）
 *
 * 效果：X 流量降到 1/4（L2 分块后接近 1 倍），输出流量降到 1/C，算术强度提升 4 倍。
 *
 * 为什么 NR=4 而不是 8：
 *   x86-32 只有 8 个 ymm 寄存器。NR=8 需要 8 个累加器 + 广播 + load = 超限，
 *   MSVC 会把累加器溢到栈（vmovups [esp]），比 NR=4 更慢。这是 32 位的硬上限。
 */
#define YAVX2_MR 8
#define YAVX2_NR 4

/* L2 分块大小：每线程 X 切片控制在 128KB 内（L2 通常 256KB~1MB） */
#define YAVX2_TILE_FLOATS (32 * 1024)

void yavx2_conv1x1_m(const float* YRESTRICT x,
                     const float* YRESTRICT w,
                     const float* YRESTRICT bias,
                     float* YRESTRICT y,
                     int C, int K, int M, int m0, int m1, int epi)
{
    if (m0 < 0) m0 = 0;
    if (m1 > M) m1 = M;

    int MT = (C > 0) ? (YAVX2_TILE_FLOATS / C) : YAVX2_TILE_FLOATS;
    if (MT < YAVX2_MR) MT = YAVX2_MR;

    for (int mt = m0; mt < m1; mt += MT) {
        int me = mt + MT;
        if (me > m1) me = m1;

        int k0 = 0;

        /* ---- 主体：一次 4 个输出通道 ---- */
        for (; k0 + YAVX2_NR <= K; k0 += YAVX2_NR) {
            const float* wp0 = w + (size_t)(k0 + 0) * C;
            const float* wp1 = w + (size_t)(k0 + 1) * C;
            const float* wp2 = w + (size_t)(k0 + 2) * C;
            const float* wp3 = w + (size_t)(k0 + 3) * C;

            float* cp0 = y + (size_t)(k0 + 0) * M;
            float* cp1 = y + (size_t)(k0 + 1) * M;
            float* cp2 = y + (size_t)(k0 + 2) * M;
            float* cp3 = y + (size_t)(k0 + 3) * M;

            const __m256 b0 = _mm256_set1_ps(bias ? bias[k0 + 0] : 0.0f);
            const __m256 b1 = _mm256_set1_ps(bias ? bias[k0 + 1] : 0.0f);
            const __m256 b2 = _mm256_set1_ps(bias ? bias[k0 + 2] : 0.0f);
            const __m256 b3 = _mm256_set1_ps(bias ? bias[k0 + 3] : 0.0f);

            int m = mt;
            for (; m + YAVX2_MR <= me; m += YAVX2_MR) {
                __m256 a0 = b0, a1 = b1, a2 = b2, a3 = b3;

                const float* xp = x + m;
                for (int c = 0; c < C; c++, xp += M) {
                    const __m256 xv = _mm256_loadu_ps(xp);
                    a0 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(wp0 + c), a0);
                    a1 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(wp1 + c), a1);
                    a2 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(wp2 + c), a2);
                    a3 = _mm256_fmadd_ps(xv, _mm256_broadcast_ss(wp3 + c), a3);
                }

                _mm256_storeu_ps(cp0 + m, epilogue256(a0, epi));
                _mm256_storeu_ps(cp1 + m, epilogue256(a1, epi));
                _mm256_storeu_ps(cp2 + m, epilogue256(a2, epi));
                _mm256_storeu_ps(cp3 + m, epilogue256(a3, epi));
            }

            /* M 尾部：标量，最多 7 个位置 × 4 通道 */
            for (; m < me; m++) {
                float s0 = bias ? bias[k0 + 0] : 0.0f;
                float s1 = bias ? bias[k0 + 1] : 0.0f;
                float s2 = bias ? bias[k0 + 2] : 0.0f;
                float s3 = bias ? bias[k0 + 3] : 0.0f;
                const float* xp = x + m;
                for (int c = 0; c < C; c++, xp += M) {
                    const float xv = *xp;
                    s0 += wp0[c] * xv;
                    s1 += wp1[c] * xv;
                    s2 += wp2[c] * xv;
                    s3 += wp3[c] * xv;
                }
                cp0[m] = s0; cp1[m] = s1; cp2[m] = s2; cp3[m] = s3;
            }
        }

        /* ---- K 尾部：剩下的 0~3 个通道，逐通道做（复用同一定位方式）---- */
        for (; k0 < K; k0++) {
            const float* wp = w + (size_t)k0 * C;
            float* cp = y + (size_t)k0 * M;
            const float bv = bias ? bias[k0] : 0.0f;
            const __m256 vb = _mm256_set1_ps(bv);

            int m = mt;
            for (; m + YAVX2_MR <= me; m += YAVX2_MR) {
                __m256 acc = vb;
                const float* xp = x + m;
                for (int c = 0; c < C; c++, xp += M)
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(xp),
                                          _mm256_broadcast_ss(wp + c), acc);
                _mm256_storeu_ps(cp + m, epilogue256(acc, epi));
            }
            for (; m < me; m++) {
                float s = bv;
                const float* xp = x + m;
                for (int c = 0; c < C; c++, xp += M) s += wp[c] * (*xp);
                cp[m] = epilogue1(s, epi);
            }
        }
    }
}

/* ================= 一般卷积：col([M][Kd]) x 权重([K][Kd]) 分块 GEMM ================= */
/*
 * a[m*lda + j] 是 im2col 的第 m 个输出位置、第 j 个归约元素
 * w[k*Kd + j]  是第 k 个输出通道的权重（行主序，天然连续）
 * y[k*ldy + m] 是输出
 *
 * 关键：内层一次读 8 个连续 kd（xv），同时喂给 4 个累加器。
 * 于是 col 的读取量降到 1/4，权重按行连续读，输出每个位置只写一次。
 *
 * 支持任意 lda / ldy：1x1 卷积时 lda=ldy=HW，可以省掉 im2col 直接调用。
 */
/* ================= im2col 向量化 ================= */
/*
 * 8x8 单精度转置（AVX2）。
 *   输入 v[jj] 的第 p 道 = 输出位置 p 的第 jj 个 j
 *   输出 v[p]  的第 jj 道 = 输出位置 p 的第 jj 个 j
 * 转置之后，每个 v[p] 可以直接连续写到 col[(ow+p)*Kdim + j0]，
 * 这正是标量版做不到的（标量版只能跨 Kdim 步长散着写）。
 */
static YFORCEINLINE void transpose8x8_ps(__m256 v[8])
{
    const __m256 t0 = _mm256_unpacklo_ps(v[0], v[1]);
    const __m256 t1 = _mm256_unpackhi_ps(v[0], v[1]);
    const __m256 t2 = _mm256_unpacklo_ps(v[2], v[3]);
    const __m256 t3 = _mm256_unpackhi_ps(v[2], v[3]);
    const __m256 t4 = _mm256_unpacklo_ps(v[4], v[5]);
    const __m256 t5 = _mm256_unpackhi_ps(v[4], v[5]);
    const __m256 t6 = _mm256_unpacklo_ps(v[6], v[7]);
    const __m256 t7 = _mm256_unpackhi_ps(v[6], v[7]);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

    v[0] = _mm256_permute2f128_ps(s0, s4, 0x20);
    v[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
    v[2] = _mm256_permute2f128_ps(s2, s6, 0x20);
    v[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
    v[4] = _mm256_permute2f128_ps(s0, s4, 0x31);
    v[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
    v[6] = _mm256_permute2f128_ps(s2, s6, 0x31);
    v[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

int yavx2_im2col_rows(const float* YRESTRICT x, float* YRESTRICT col,
                      int C, int H, int W,
                      int kh, int kw, int sh, int sw, int ph, int pw,
                      int dh, int dw, int OW,
                      int ow_begin, int ow_end,
                      int oh_begin, int oh_end, int act)
{
    const int Kdim = C * kh * kw;

    /* 回落条件（详见工具脚本模块说明）：不满足就交给标量版，不留隐患 */
    if (Kdim <= 0 || (Kdim & 7) != 0) return 0;   /* 8x8 转置要求 Kdim 是 8 的倍数 */
    if (sw != 1 || dw != 1) return 0;             /* 8 个输出位置在输入上必须连续 */
    if (act) return 0;                            /* 输入侧 SiLU 要与标量版逐位一致 */

    const size_t plane_sz = (size_t)H * (size_t)W;
    const __m256 zero = _mm256_setzero_ps();
    const int ncol = ow_end - ow_begin;
    const int ow_vec_end = ncol & ~7;             /* 不足 8 的尾部留给标量 */

    if (ncol <= 0 || ow_vec_end <= 0) return 0;

    for (int oh = oh_begin; oh < oh_end; oh++) {
        const int ih0 = oh * sh - ph;
        float* colrow = col + (size_t)(oh - oh_begin) * ncol * Kdim;

        for (int ow = 0; ow < ow_vec_end; ow += 8) {
            const int iw0 = (ow_begin + ow) * sw - pw;
            int jbase = 0;
            int jj = 0;
            __m256 v[8];

            for (int c = 0; c < C; c++) {
                const float* plane = x + (size_t)c * plane_sz;

                for (int r = 0; r < kh; r++) {
                    const int ih = ih0 + r;
                    const float* row = (ih >= 0 && ih < H)
                                       ? (plane + (size_t)ih * W) : NULL;

                    for (int s = 0; s < kw; s++) {
                        const int iw = iw0 + s;
                        __m256 t;

                        if (row && iw >= 0 && iw + 8 <= W) {
                            t = _mm256_loadu_ps(row + iw);
                        } else if (row) {
                            /* 水平边界：逐元素补零。边界只占少数，不影响整体 */
                            float tmp[8];
                            for (int q = 0; q < 8; q++) {
                                const int p = iw + q;
                                tmp[q] = (p >= 0 && p < W) ? row[p] : 0.0f;
                            }
                            t = _mm256_loadu_ps(tmp);
                        } else {
                            t = zero;              /* 垂直越界整行补零 */
                        }

                        v[jj++] = t;
                        if (jj == 8) {
                            transpose8x8_ps(v);
                            for (int p = 0; p < 8; p++)
                                _mm256_storeu_ps(colrow + (size_t)(ow + p) * Kdim + jbase, v[p]);
                            jj = 0;
                            jbase += 8;
                        }
                    }
                }
            }
        }
    }
    return 1;
}

void yavx2_gemm_nt(const float* YRESTRICT a, int lda,
                   const float* YRESTRICT w,
                   const float* YRESTRICT bias,
                   float* YRESTRICT y, int ldy,
                   int Kd, int K, int m0, int m1, int epi)
{
    int k0 = 0;

    for (; k0 + YAVX2_NR <= K; k0 += YAVX2_NR) {
        const float* wp0 = w + (size_t)(k0 + 0) * Kd;
        const float* wp1 = w + (size_t)(k0 + 1) * Kd;
        const float* wp2 = w + (size_t)(k0 + 2) * Kd;
        const float* wp3 = w + (size_t)(k0 + 3) * Kd;

        float* cp0 = y + (size_t)(k0 + 0) * ldy;
        float* cp1 = y + (size_t)(k0 + 1) * ldy;
        float* cp2 = y + (size_t)(k0 + 2) * ldy;
        float* cp3 = y + (size_t)(k0 + 3) * ldy;

        /*
         * bias 必须留成标量，在水平求和之后加。
         *
         * 这里不能写成 broadcast(bias) 初始化累加器：
         *   那个 lane 里的值经过 Kd 次 FMA 后会被 hsum 全部加起来，
         *   bias 就被计了 8 次（多出 7 倍）。
         * 实测 3x3/5x5 卷积 maxdiff 达 0.67，而 bias 范围只有 0~0.1，
         * 7*bias 正好对得上 —— 这就是根因。
         */
        const float bv0 = bias ? bias[k0 + 0] : 0.0f;
        const float bv1 = bias ? bias[k0 + 1] : 0.0f;
        const float bv2 = bias ? bias[k0 + 2] : 0.0f;
        const float bv3 = bias ? bias[k0 + 3] : 0.0f;

        for (int m = m0; m < m1; m++) {
            const float* ap = a + (size_t)m * lda;

            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();

            int j = 0;
            for (; j + 7 < Kd; j += 8) {
                const __m256 xv = _mm256_loadu_ps(ap + j);
                a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp0 + j), a0);
                a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp1 + j), a1);
                a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp2 + j), a2);
                a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp3 + j), a3);
            }

            /* 归约维尾部 */
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (; j < Kd; j++) {
                const float xv = ap[j];
                t0 += xv * wp0[j];
                t1 += xv * wp1[j];
                t2 += xv * wp2[j];
                t3 += xv * wp3[j];
            }

            /* 水平求和后写回 */
            __m128 lo, hi;
            lo = _mm256_castps256_ps128(a0); hi = _mm256_extractf128_ps(a0, 1);
            lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
            cp0[m] = epilogue1(_mm_cvtss_f32(lo) + t0 + bv0, epi);

            lo = _mm256_castps256_ps128(a1); hi = _mm256_extractf128_ps(a1, 1);
            lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
            cp1[m] = epilogue1(_mm_cvtss_f32(lo) + t1 + bv1, epi);

            lo = _mm256_castps256_ps128(a2); hi = _mm256_extractf128_ps(a2, 1);
            lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
            cp2[m] = epilogue1(_mm_cvtss_f32(lo) + t2 + bv2, epi);

            lo = _mm256_castps256_ps128(a3); hi = _mm256_extractf128_ps(a3, 1);
            lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
            cp3[m] = epilogue1(_mm_cvtss_f32(lo) + t3 + bv3, epi);
        }
    }

    /* K 尾部：不足 4 个通道时逐通道做 */
    for (; k0 < K; k0++) {
        const float* wp = w + (size_t)k0 * Kd;
        float* cp = y + (size_t)k0 * ldy;
        const float bv = bias ? bias[k0] : 0.0f;

        for (int m = m0; m < m1; m++) {
            const float* ap = a + (size_t)m * lda;
            __m256 acc = _mm256_setzero_ps();

            int j = 0;
            for (; j + 7 < Kd; j += 8)
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(ap + j),
                                      _mm256_loadu_ps(wp + j), acc);

            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);

            float s = _mm_cvtss_f32(lo) + bv;
            for (; j < Kd; j++) s += ap[j] * wp[j];
            cp[m] = s;
        }
    }
}

/*
 * yops_ew.c -- 元素级算子（含 NumPy 广播）
 *
 * 性能说明：
 *   YOLO 把 SiLU 导出成 Sigmoid + Mul 两个节点，每个卷积后面都跟一个，
 *   全图累计次数与卷积同量级，是仅次于卷积的第二热点（实测占 40%）。
 *   所以本文件对「同形」这条最常见路径做了 SSE + 多线程：
 *     - sigmoid 用 SSE 版 exp（与标量版共用同一套多项式系数）
 *     - add/sub/mul/div 4 路并行，并按块切分给多个线程
 *
 *   广播路径（形状不同）保留标量实现：YOLO 主链里它只出现在残差相加
 *   等少数位置，张量也不大，不值得为它增加复杂度。
 */
#include "yops.h"
#include "ymem.h"
#include "ythread.h"

#include <stdio.h>
#include <stdlib.h>

/* VC98 CRT 没有 sqrtf/expf/powf（LNK2001），静态库必须兼容 VC98 链接。
 *
 * （2026-10-22）expf 原先映射到 CRT 的 exp，但 __libm_sse2_exp_precise 是
 * MSVC 内部 CRT 函数，约定为 XMM0 传参 / XMM0 返回；自带实现按普通 __cdecl
 * 把返回值放在 ST(0)，于是调用方读到的是上一轮 XMM0 的残留值，
 * 实测 sigmoid 得到 12.6（正确值应 < 1）。现改用自定义的 yf_exp，
 * 与 CRT 实测差异 ~1e-7，与 CRT 数值一致。
 *
 * （2026-10-22 二次修正）上一版注释写
 *     "sqrtf/powf 保持映射到 CRT —— x87 版桥接（v98_math.c）实测是正确的"
 * 这条结论是【错的】，会误导后来者。当年只测了【直接调用】
 * _libm_sse2_pow_precise(2,3)=8：这种调用两边都按 __cdecl 从 ST(0) 取值，
 * 恰好自洽，于是误判为正确；而编译器生成的真实调用点是
 *     cvtps2pd xmm0,xmm0
 *     cvtss2sd xmm1,xmm1
 *     call     __libm_sse2_pow_precise
 *     cvtsd2ss xmm0,xmm0        <-- 从 XMM0 取返回值
 * 即 xmm0/xmm1 传参、xmm0 返回，于是 pow 实际返回的是【入参 x 本身】
 * （powf(0.25,2)=0.25、powf(1.35,2)=1.35、powf(-3,2)=-3）。
 * 后果：Depth-Anything-v2 的 LayerNorm 里 (x-mean)^2 退化成 (x-mean)，
 * 方差算成 ~1e-8，Div 后放大上千倍，深度图数值炸到 9e13。
 *
 * 现 v98_math.c / e_crt_exp.c 均已改为 __declspec(naked) 显式桥接，
 * sqrt / pow / exp / log 全部按 xmm0 约定返回，不再依赖编译开关
 * （已验证 /arch:SSE2 与默认 IA32 两种编译下结果完全一致）。
 * 本文件的 sqrtf/powf 映射因此恢复安全。
 * 若要进一步摆脱 CRT 依赖，可按 expf -> yf_exp 的同样做法改走自定义实现。 */
#define sqrtf(x) ((float)sqrt((double)(x)))
#define powf(x,y) ((float)pow((double)(x),(double)(y)))
#include "yfastmath.h"
#define expf(x)  yf_exp(x)

#include <string.h>
#include <emmintrin.h>
#include "yavx2.h"

/* AVX2 是否可用，只查一次（CPUID 不能进热循环） */
static int g_ew_avx2 = -1;
static int ew_avx2_ok(void)
{
    if (g_ew_avx2 < 0) g_ew_avx2 = yavx2_ok();
    return g_ew_avx2;
}

/* ================= 广播形状推断 ================= */

int yop_broadcast_shape(const int* a, int and_, const int* b, int bnd,
                        int* out, int* out_nd)
{
    if (!out || !out_nd) return -1;
    int nd = (and_ > bnd) ? and_ : bnd;
    if (nd <= 0 || nd > YT_MAX_DIMS) return -1;

    for (int i = 0; i < nd; i++) {
        int ia = i - (nd - and_);      /* 右对齐 */
        int ib = i - (nd - bnd);
        int da = (ia >= 0) ? a[ia] : 1;
        int db = (ib >= 0) ? b[ib] : 1;

        if (da <= 0 && db <= 0) out[i] = (da > db) ? da : db;   /* 双方未知，保留较大占位 */
        else if (da <= 0)  out[i] = db;   /* 0 = 形状推断阶段的未知维，按通配处理 */
        else if (db <= 0)  out[i] = da;
        else if (da == db) out[i] = da;
        else if (da == 1)  out[i] = db;
        else if (db == 1)  out[i] = da;
        else return -1;                /* 不兼容 */
    }
    *out_nd = nd;
    return 0;
}

/* 计算某张量在「输出维度空间」下的有效步长（广播维补 0） */
static void eff_strides(const YTensor* t, int out_nd, int* es)
{
    int off = out_nd - t->ndim;
    for (int i = 0; i < out_nd; i++) {
        int ti = i - off;
        if (ti < 0) es[i] = 0;                       /* 缺维 -> 广播 */
        else es[i] = (t->dims[ti] == 1) ? 0 : t->strides[ti];
    }
}

/* ================= SSE 数学 ================= */

/* 2^y，SSE 版：与 yf_exp2 共用同一套中心化多项式（误差 < 1e-6） */
static YFORCEINLINE __m128 exp2_ps(__m128 y)
{
    y = _mm_min_ps(_mm_max_ps(y, _mm_set1_ps(-126.0f)), _mm_set1_ps(127.0f));

    /* n = 四舍五入到整数，f = y - n 落在 [-0.5, 0.5] */
    const __m128 n = _mm_cvtepi32_ps(_mm_cvtps_epi32(y));
    const __m128 f = _mm_sub_ps(y, n);

    /* 2^f = sqrt(2) * 2^(f-0.5)，在 [-0.5,0.5] 上展 6 阶 */
    const __m128 g = _mm_sub_ps(f, _mm_set1_ps(0.5f));

    __m128 q = _mm_set1_ps(1.5403530393381606e-4f);
    q = _mm_add_ps(_mm_mul_ps(q, g), _mm_set1_ps(1.3333558146428443e-3f));
    q = _mm_add_ps(_mm_mul_ps(q, g), _mm_set1_ps(9.6181291076284772e-3f));
    q = _mm_add_ps(_mm_mul_ps(q, g), _mm_set1_ps(5.5504108664821580e-2f));
    q = _mm_add_ps(_mm_mul_ps(q, g), _mm_set1_ps(2.4022650695910071e-1f));
    q = _mm_add_ps(_mm_mul_ps(q, g), _mm_set1_ps(6.9314718055994531e-1f));
    q = _mm_add_ps(_mm_mul_ps(q, g), _mm_set1_ps(1.0f));
    q = _mm_mul_ps(q, _mm_set1_ps(1.4142135623730951f));

    /* 乘 2^n：直接给阶码加 n */
    const __m128i ni = _mm_slli_epi32(
        _mm_add_epi32(_mm_cvtps_epi32(n), _mm_set1_epi32(127)), 23);
    return _mm_mul_ps(q, _mm_castsi128_ps(ni));
}

/* e^x */
static YFORCEINLINE __m128 exp_ps(__m128 x)
{
    return exp2_ps(_mm_mul_ps(x, _mm_set1_ps(1.4426950408889634f)));  /* log2(e) */
}

/* sigmoid(x) = 1 / (1 + e^-x) */
static YFORCEINLINE __m128 sigmoid_ps(__m128 x)
{
    const __m128 e = exp_ps(_mm_sub_ps(_mm_setzero_ps(), x));
    return _mm_div_ps(_mm_set1_ps(1.0f), _mm_add_ps(_mm_set1_ps(1.0f), e));
}

/* ================= 元素级任务 ================= */

typedef struct EwCtx {
    const float* a;
    const float* b;
    float* y;
    int n;
    char op;      /* 'g'=sigmoid 'i'=silu 'r'=relu 'l'=leaky 'a' 's' 'm' 'd' */
    float k;      /* LeakyReLU 的负斜率 */
    int use_avx2; /* 入口填好，避免工作线程里查 CPUID */
} EwCtx;

static void ew_task(void* vctx, int begin, int end)
{
    EwCtx* c = (EwCtx*)vctx;
    const float* a = c->a;
    const float* b = c->b;
    float* y = c->y;

    /*
     * AVX2 快路：8 路 + FMA。
     * 每块长度至少要覆盖一次函数调用开销，所以要求 >= 256 个元素
     * （分块大小 2048，实际总是满足）。
     */
    if (c->use_avx2 && (end - begin) >= 256) {
        const int len = end - begin;
        if (c->op == 'g') {
            yavx2_sigmoid(a + begin, y + begin, len);
            return;
        }
        if (c->op == 'i') {
            yavx2_silu(a + begin, y + begin, len);
            return;
        }
        if (c->op == 'r') {
            yavx2_relu(a + begin, y + begin, len, 0.0f);
            return;
        }
        if (c->op == 'l') {
            yavx2_relu(a + begin, y + begin, len, c->k);
            return;
        }
        {
            /* 'a'->0  's'->1  'm'->2  'd'->3 */
            int iop = 3;
            if (c->op == 'a') iop = 0;
            else if (c->op == 's') iop = 1;
            else if (c->op == 'm') iop = 2;
            yavx2_binop(iop, a + begin, b + begin, y + begin, len);
            return;
        }
    }

    if (c->op == 'g') {
        int i = begin;
        for (; i + 15 < end; i += 16) {
            _mm_storeu_ps(y + i,      sigmoid_ps(_mm_loadu_ps(a + i)));
            _mm_storeu_ps(y + i + 4,  sigmoid_ps(_mm_loadu_ps(a + i + 4)));
            _mm_storeu_ps(y + i + 8,  sigmoid_ps(_mm_loadu_ps(a + i + 8)));
            _mm_storeu_ps(y + i + 12, sigmoid_ps(_mm_loadu_ps(a + i + 12)));
        }
        for (; i + 3 < end; i += 4)
            _mm_storeu_ps(y + i, sigmoid_ps(_mm_loadu_ps(a + i)));
        for (; i < end; i++) y[i] = 1.0f / (1.0f + yf_exp(-a[i]));
        return;
    }

    if (c->op == 'i') {   /* SiLU：一趟完成，不再先写 sigmoid 再乘 */
        int i = begin;
        for (; i + 15 < end; i += 16) {
            __m128 v;
            v = _mm_loadu_ps(a + i);      _mm_storeu_ps(y + i,      _mm_mul_ps(v, sigmoid_ps(v)));
            v = _mm_loadu_ps(a + i + 4);  _mm_storeu_ps(y + i + 4,  _mm_mul_ps(v, sigmoid_ps(v)));
            v = _mm_loadu_ps(a + i + 8);  _mm_storeu_ps(y + i + 8,  _mm_mul_ps(v, sigmoid_ps(v)));
            v = _mm_loadu_ps(a + i + 12); _mm_storeu_ps(y + i + 12, _mm_mul_ps(v, sigmoid_ps(v)));
        }
        for (; i + 3 < end; i += 4) {
            const __m128 v = _mm_loadu_ps(a + i);
            _mm_storeu_ps(y + i, _mm_mul_ps(v, sigmoid_ps(v)));
        }
        for (; i < end; i++) y[i] = a[i] / (1.0f + yf_exp(-a[i]));
        return;
    }

    if (c->op == 'r') {   /* ReLU */
        const __m128 z = _mm_setzero_ps();
        int i = begin;
        for (; i + 3 < end; i += 4)
            _mm_storeu_ps(y + i, _mm_max_ps(_mm_loadu_ps(a + i), z));
        for (; i < end; i++) y[i] = (a[i] > 0.0f) ? a[i] : 0.0f;
        return;
    }

    if (c->op == 'l') {   /* LeakyReLU */
        const __m128 z = _mm_setzero_ps();
        const __m128 k = _mm_set1_ps(c->k);
        int i = begin;
        for (; i + 3 < end; i += 4) {
            __m128 v = _mm_loadu_ps(a + i);
            __m128 pos = _mm_max_ps(v, z);
            __m128 neg = _mm_min_ps(v, z);
            _mm_storeu_ps(y + i, _mm_add_ps(pos, _mm_mul_ps(neg, k)));
        }
        for (; i < end; i++) y[i] = (a[i] > 0.0f) ? a[i] : (a[i] * c->k);
        return;
    }

    /* 二元同形运算 */
    {
        int i = begin;
        for (; i + 7 < end; i += 8) {
            __m128 va = _mm_loadu_ps(a + i);
            __m128 vb = _mm_loadu_ps(b + i);
            __m128 r;
            switch (c->op) {
            case 'a': r = _mm_add_ps(va, vb); break;
            case 's': r = _mm_sub_ps(va, vb); break;
            case 'm': r = _mm_mul_ps(va, vb); break;
            default:  r = _mm_div_ps(va, vb); break;
            }
            _mm_storeu_ps(y + i, r);

            va = _mm_loadu_ps(a + i + 4);
            vb = _mm_loadu_ps(b + i + 4);
            switch (c->op) {
            case 'a': r = _mm_add_ps(va, vb); break;
            case 's': r = _mm_sub_ps(va, vb); break;
            case 'm': r = _mm_mul_ps(va, vb); break;
            default:  r = _mm_div_ps(va, vb); break;
            }
            _mm_storeu_ps(y + i + 4, r);
        }
        for (; i + 3 < end; i += 4) {
            __m128 va = _mm_loadu_ps(a + i);
            __m128 vb = _mm_loadu_ps(b + i);
            __m128 r;
            switch (c->op) {
            case 'a': r = _mm_add_ps(va, vb); break;
            case 's': r = _mm_sub_ps(va, vb); break;
            case 'm': r = _mm_mul_ps(va, vb); break;
            default:  r = _mm_div_ps(va, vb); break;
            }
            _mm_storeu_ps(y + i, r);
        }
        for (; i < end; i++) {
            switch (c->op) {
            case 'a': y[i] = a[i] + b[i]; break;
            case 's': y[i] = a[i] - b[i]; break;
            case 'm': y[i] = a[i] * b[i]; break;
            default:  y[i] = a[i] / b[i]; break;
            }
        }
    }
}

/* ===================== H3：门槛可调 + 统计 =====================

   Silu 在 1->10 线程只扩展了 1.69 倍，而带宽核算显示它根本没吃满带宽，
   所以问题在「并行有没有生效」而不是「算得慢」。
   下面把门槛和粒度做成可调，并统计真实的并行/串行次数，用实测定位。
   ==================================================================== */

static int       g_ew_stat  = 0;
static int       g_ew_min   = 8192;
static int       g_ew_grain = 2048;
static int       g_ew_ready = 0;
static long long g_ew_calls, g_ew_par, g_ew_ser, g_ew_elems, g_ew_par_elems;

static void ew_env_init(void)
{
    if (g_ew_ready) return;
    g_ew_ready = 1;
    const char* v;
    if ((v = getenv("YOLO_EWSTAT"))  && *v && *v != '0') g_ew_stat = 1;
    if ((v = getenv("YOLO_EW_MIN"))  && *v) { int t = atoi(v); if (t > 0) g_ew_min   = t; }
    if ((v = getenv("YOLO_EW_GRAIN"))&& *v) { int t = atoi(v); if (t > 0) g_ew_grain = t; }
}

void yew_stat_dump(void)
{
    if (!g_ew_stat || g_ew_calls <= 0) return;
    printf("[EWSTAT] 元素级算子 调用 %lld 次（并行 %lld / 串行 %lld），累计 %lld 元素\n",
           g_ew_calls, g_ew_par, g_ew_ser, g_ew_elems);
    printf("[EWSTAT] 串行占比 %.1f%%（按次数），并行门槛=%d 粒度=%d\n",
           100.0 * (double)g_ew_ser / (double)g_ew_calls, g_ew_min, g_ew_grain);
    if (g_ew_par > 0)
        printf("[EWSTAT] 走并行的调用平均 %.0f 元素/次\n",
               (double)g_ew_par_elems / (double)g_ew_par);
    if (g_ew_ser > 0)
        printf("[EWSTAT] 走串行的调用累计 %lld 元素\n",
               g_ew_elems - g_ew_par_elems);
    fflush(stdout);
}

/* 把 [0,n) 切块并行；n 太小时直接串行，避免调度开销反超收益 */
static void ew_run(EwCtx* c)
{
    const int ncpu = ypool_cpu_count();
    c->use_avx2 = ew_avx2_ok();
    ew_env_init();

    if (g_ew_stat) {
        g_ew_calls++;
        g_ew_elems += c->n;
    }

    if (c->n >= g_ew_min && ncpu > 1) {
        if (g_ew_stat) { g_ew_par++; g_ew_par_elems += c->n; }
        yparallel_for(c->n, g_ew_grain, ew_task, c);
    } else {
        if (g_ew_stat) g_ew_ser++;
        ew_task(c, 0, c->n);
    }
}

/* ================= 一元算子 ================= */

YStatus yop_sigmoid(const YTensor* x, YTensor* y)
{
    if (!x || !y || !y->data || !x->data) return YERR_INVALID_ARG;
    if (x->dtype != YT_F32 || y->dtype != YT_F32) return YERR_UNSUPPORTED;

    EwCtx c;
    c.a = (const float*)x->data;
    c.b = NULL;
    c.y = (float*)y->data;
    c.n = y->numel;
    c.op = 'g';
    c.k = 0.0f;
    ew_run(&c);
    return YOK;
}

YStatus yop_silu(const YTensor* x, YTensor* y)
{
    if (!x || !y || !y->data || !x->data) return YERR_INVALID_ARG;
    if (x->dtype != YT_F32 || y->dtype != YT_F32) return YERR_UNSUPPORTED;
    if (x->numel != y->numel) return YERR_INVALID_ARG;

    EwCtx c;
    c.a = (const float*)x->data;
    c.b = NULL;
    c.y = (float*)y->data;
    c.n = y->numel;
    c.op = 'i';
    c.k = 0.0f;
    ew_run(&c);
    return YOK;
}

YStatus yop_relu(const YTensor* x, YTensor* y)
{
    if (!x || !y || !y->data || !x->data) return YERR_INVALID_ARG;
    EwCtx c;
    c.a = (const float*)x->data;
    c.b = NULL;
    c.y = (float*)y->data;
    c.n = y->numel;
    c.op = 'r';
    c.k = 0.0f;
    ew_run(&c);
    return YOK;
}

YStatus yop_leaky_relu(const YTensor* x, YTensor* y, float slope)
{
    if (!x || !y || !y->data || !x->data) return YERR_INVALID_ARG;
    EwCtx c;
    c.a = (const float*)x->data;
    c.b = NULL;
    c.y = (float*)y->data;
    c.n = y->numel;
    c.op = 'l';
    c.k = slope;
    ew_run(&c);
    return YOK;
}

YStatus yop_clip(const YTensor* x, YTensor* y, float lo, float hi)
{
    if (!x || !y || !y->data || !x->data) return YERR_INVALID_ARG;
    const float* a = (const float*)x->data;
    float* py = (float*)y->data;
    const int n = y->numel;
    for (int i = 0; i < n; i++) {
        float v = a[i];
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        py[i] = v;
    }
    return YOK;
}

/* ================= 二元算子 ================= */

static YStatus bin_general(char op, const YTensor* a, const YTensor* b, YTensor* y)
{
    if (!a || !b || !y || !y->data || !a->data || !b->data) return YERR_INVALID_ARG;
    if (a->numel == 0 || b->numel == 0) return YOK;

    const int n = y->numel;

    /* 形状完全一致且都是 float -> SSE 并行快路（仅四则；pow/equal 走标量） */
    if ((op == 'a' || op == 's' || op == 'm' || op == 'd') &&
        a->numel == n && b->numel == n &&
        a->dtype == YT_F32 && b->dtype == YT_F32 && y->dtype == YT_F32 &&
        a->ndim == y->ndim && b->ndim == y->ndim &&
        memcmp(a->dims, y->dims, sizeof(int) * (size_t)y->ndim) == 0) {
        EwCtx c;
        c.a = (const float*)a->data;
        c.b = (const float*)b->data;
        c.y = (float*)y->data;
        c.n = n;
        c.op = op;
        c.k = 0.0f;
        ew_run(&c);
        return YOK;
    }

    /* b 是标量 */
    if (b->numel == 1) {
        const float* pa = (const float*)a->data;
        float* py = (float*)y->data;
        const float bv = ((const float*)b->data)[0];
        for (int i = 0; i < n; i++) {
            const float av = pa[i];
            switch (op) {
            case 'a': py[i] = av + bv; break;
            case 's': py[i] = av - bv; break;
            case 'm': py[i] = av * bv; break;
            case 'p': py[i] = powf(av, bv); break;
            case 'q': py[i] = (av == bv) ? 1.0f : 0.0f; break;
            default:  py[i] = (bv != 0.0f) ? (av / bv) : 0.0f; break;
            }
        }
        return YOK;
    }

    /* 通用广播：odometer 遍历 */
    {
        const int nd = y->ndim;
        int esa[YT_MAX_DIMS], esb[YT_MAX_DIMS];
        eff_strides(a, nd, esa);
        eff_strides(b, nd, esb);

        const float* pa = (const float*)a->data;
        const float* pb = (const float*)b->data;
        float* py = (float*)y->data;

        int idx[YT_MAX_DIMS];
        memset(idx, 0, sizeof(idx));
        long long oa = 0, ob = 0;

        for (int i = 0; i < n; i++) {
            const float av = pa[oa];
            const float bv = pb[ob];
            switch (op) {
            case 'a': py[i] = av + bv; break;
            case 's': py[i] = av - bv; break;
            case 'm': py[i] = av * bv; break;
            case 'p': py[i] = powf(av, bv); break;
            case 'q': py[i] = (av == bv) ? 1.0f : 0.0f; break;
            default:  py[i] = (bv != 0.0f) ? (av / bv) : 0.0f; break;
            }
            for (int d = nd - 1; d >= 0; d--) {
                if (++idx[d] < y->dims[d]) { oa += esa[d]; ob += esb[d]; break; }
                oa -= (long long)esa[d] * (y->dims[d] - 1);
                ob -= (long long)esb[d] * (y->dims[d] - 1);
                idx[d] = 0;
            }
        }
    }
    return YOK;
}

YStatus yop_add(const YTensor* a, const YTensor* b, YTensor* y) { return bin_general('a', a, b, y); }
YStatus yop_sub(const YTensor* a, const YTensor* b, YTensor* y) { return bin_general('s', a, b, y); }
YStatus yop_mul(const YTensor* a, const YTensor* b, YTensor* y) { return bin_general('m', a, b, y); }
YStatus yop_pow(const YTensor* a, const YTensor* b, YTensor* y) { return bin_general('p', a, b, y); }
YStatus yop_equal(const YTensor* a, const YTensor* b, YTensor* y) { return bin_general('q', a, b, y); }

/* ---- 一元：Sqrt / Erf ---- */
YStatus yop_sqrt(const YTensor* x, YTensor* y)
{
    if (!x || !y || !x->data || !y->data) return YERR_INVALID_ARG;
    const float* px = (const float*)x->data;
    float* py = (float*)y->data;
    for (int i = 0; i < y->numel; i++)
        py[i] = (px[i] > 0.0f) ? sqrtf(px[i]) : 0.0f;
    return YOK;
}

/* Erf 用 Abramowitz-Stegun 7.1.26 近似（误差 <1.5e-7，GELU 足够）；
 * VC98 CRT 没有 erff，必须自带。 */
YStatus yop_erf(const YTensor* x, YTensor* y)
{
    if (!x || !y || !x->data || !y->data) return YERR_INVALID_ARG;
    const float* px = (const float*)x->data;
    float* py = (float*)y->data;
    for (int i = 0; i < y->numel; i++) {
        const float v = px[i];
        const int neg = (v < 0.0f);
        const float ax = neg ? -v : v;
        const float t = 1.0f / (1.0f + 0.3275911f * ax);
        const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
                            t * (-1.453152027f + t * 1.061405429f))));
        float r = 1.0f - poly * expf(-ax * ax);
        py[i] = neg ? -r : r;
    }
    return YOK;
}

/* ---- Where：三元广播选择（cond 按 float 非零判断） ---- */
/* ---- 一元：Cos / Sin（OBB 头需要）----
 * ultralytics 的 OBB 导出图用 Cos/Sin 把 (w/2,h/2) 旋转成两个角点，
 * 没有这两个算子任何 OBB 模型都会在形状推断阶段被拒（"不支持的算子：Cos"）。
 * 用 yfastmath.h 的 yf_cos/yf_sin（多项式，不引 libm）。
 */
YStatus yop_cos(const YTensor* x, YTensor* y)
{
    if (!x || !y || !x->data || !y->data) return YERR_INVALID_ARG;
    const float* px = (const float*)x->data;
    float* py = (float*)y->data;
    for (int i = 0; i < y->numel; i++) py[i] = yf_cos(px[i]);
    return YOK;
}

YStatus yop_sin(const YTensor* x, YTensor* y)
{
    if (!x || !y || !x->data || !y->data) return YERR_INVALID_ARG;
    const float* px = (const float*)x->data;
    float* py = (float*)y->data;
    for (int i = 0; i < y->numel; i++) py[i] = yf_sin(px[i]);
    return YOK;
}

/* ---- OBB 几何：两角点 → 中心/宽高 ----
 * 正变换（ultralytics 导出图的行为）把 (w/2,h/2) 旋转成两个角点，
 * 这里做它的逆：交叉项在推导里恰好抵消，所以只需两次乘加。
 * 见 patch_h1_obb_geo.py 的推导注释。
 */
void yobb_corners_to_wh(float x1, float y1, float x2, float y2, float ang,
                        float* cx, float* cy, float* w, float* h)
{
    float sa, ca;
    yf_sincos(ang, &sa, &ca);
    float dxc = (x1 - x2) * 0.5f;
    float dyc = (y1 - y2) * 0.5f;
    if (cx) *cx = (x1 + x2) * 0.5f;
    if (cy) *cy = (y1 + y2) * 0.5f;
    float tw = 2.0f * (dxc * ca + dyc * sa);
    float th = 2.0f * (-dxc * sa + dyc * ca);
    if (w) *w = (tw < 0.0f) ? -tw : tw;
    if (h) *h = (th < 0.0f) ? -th : th;
}

YStatus yop_where(const YTensor* c, const YTensor* x, const YTensor* y, YTensor* o)
{
    if (!c || !x || !y || !o || !c->data || !x->data || !y->data || !o->data)
        return YERR_INVALID_ARG;
    const int n = o->numel;
    const int nd = o->ndim;
    int esc[YT_MAX_DIMS], esx[YT_MAX_DIMS], esy[YT_MAX_DIMS];
    eff_strides(c, nd, esc);
    eff_strides(x, nd, esx);
    eff_strides(y, nd, esy);
    const float* pc = (const float*)c->data;
    const float* px = (const float*)x->data;
    const float* pb = (const float*)y->data;
    float* po = (float*)o->data;
    int idx[YT_MAX_DIMS];
    memset(idx, 0, sizeof(idx));
    long long oc = 0, ox = 0, ob = 0;
    for (int i = 0; i < n; i++) {
        po[i] = (pc[oc] != 0.0f) ? px[ox] : pb[ob];
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[d] < o->dims[d]) { oc += esc[d]; ox += esx[d]; ob += esy[d]; break; }
            oc -= (long long)esc[d] * (o->dims[d] - 1);
            ox -= (long long)esx[d] * (o->dims[d] - 1);
            ob -= (long long)esy[d] * (o->dims[d] - 1);
            idx[d] = 0;
        }
    }
    return YOK;
}
YStatus yop_div(const YTensor* a, const YTensor* b, YTensor* y) { return bin_general('d', a, b, y); }

YStatus yop_mod(const YTensor* a, const YTensor* b, YTensor* y)
{
    if (!a || !b || !y || !y->data) return YERR_INVALID_ARG;
    const int n = y->numel;
    const float* pa = (const float*)a->data;
    const float* pb = (const float*)b->data;
    float* py = (float*)y->data;
    const int per_elem = (b->numel != 1);

    for (int i = 0; i < n; i++) {
        const float av = pa[i];
        const float bv = pb[per_elem ? i : 0];
        py[i] = (bv != 0.0f) ? (float)((long long)av % (long long)bv) : 0.0f;
    }
    return YOK;
}

/* ================= Softmax ================= */

/* ================= Softmax（并行 + SSE） ================= */

typedef struct SoftCtx {
    const float* px;
    float*       py;
    int          ax;          /* 归约维长度 */
    long long    inner;       /* 归约维右侧的元素数，1 表示连续 */
    long long    rows;        /* outer * inner */
} SoftCtx;

/* 水平求最大值（SSE 没有现成的水平 max） */
static YFORCEINLINE float hmax_ps(__m128 v)
{
    __m128 sh = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 mx = _mm_max_ps(v, sh);
    sh = _mm_shuffle_ps(mx, mx, _MM_SHUFFLE(1, 0, 3, 2));
    mx = _mm_max_ps(mx, sh);
    return _mm_cvtss_f32(mx);
}

static void softmax_task(void* vctx, int begin, int end)
{
    SoftCtx* c = (SoftCtx*)vctx;

    for (int r = begin; r < end; r++) {
        const long long o  = (c->inner > 0) ? (r / c->inner) : 0;
        const long long in = (c->inner > 0) ? (r % c->inner) : 0;
        const long long base = o * (long long)c->ax * c->inner + in;
        const int ax = c->ax;

        float* py = c->py + base;
        const float* px = c->px + base;

        if (c->inner == 1) {
            /* ---- 连续：三遍 SSE 扫描 ---- */
            int a = 0;

            /* 第 1 遍：最大值（数值稳定） */
            __m128 vmax = _mm_set1_ps(-3.4e38f);
            for (; a + 3 < ax; a += 4)
                vmax = _mm_max_ps(vmax, _mm_loadu_ps(px + a));
            float mx = hmax_ps(vmax);
            for (; a < ax; a++) if (px[a] > mx) mx = px[a];

            /* 第 2 遍：exp 并原地写回，同时累加和 */
            const __m128 vmx = _mm_set1_ps(mx);
            __m128 vsum = _mm_setzero_ps();
            a = 0;
            for (; a + 3 < ax; a += 4) {
                const __m128 e = exp_ps(_mm_sub_ps(_mm_loadu_ps(px + a), vmx));
                _mm_storeu_ps(py + a, e);
                vsum = _mm_add_ps(vsum, e);
            }
            float sum = _mm_cvtss_f32(vsum);
            /* 水平求和（4 lane） */
            {
                __m128 sh = _mm_shuffle_ps(vsum, vsum, _MM_SHUFFLE(2, 3, 0, 1));
                __m128 s2 = _mm_add_ps(vsum, sh);
                sh = _mm_shuffle_ps(s2, s2, _MM_SHUFFLE(1, 0, 3, 2));
                s2 = _mm_add_ps(s2, sh);
                sum = _mm_cvtss_f32(s2);
            }
            for (; a < ax; a++) {
                const float e = yf_exp(px[a] - mx);
                py[a] = e;
                sum += e;
            }

            /* 第 3 遍：归一化 */
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            const __m128 vinv = _mm_set1_ps(inv);
            a = 0;
            for (; a + 3 < ax; a += 4)
                _mm_storeu_ps(py + a, _mm_mul_ps(_mm_loadu_ps(py + a), vinv));
            for (; a < ax; a++) py[a] *= inv;

        } else {
            /* ---- 跨步：标量（罕见路径，不冒向量化的险） ---- */
            int a;

            float mx = -3.4e38f;
            for (a = 0; a < ax; a++) {
                const float v = px[(long long)a * c->inner];
                if (v > mx) mx = v;
            }

            float sum = 0.0f;
            for (a = 0; a < ax; a++) {
                const float e = yf_exp(px[(long long)a * c->inner] - mx);
                py[(long long)a * c->inner] = e;
                sum += e;
            }

            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (a = 0; a < ax; a++)
                py[(long long)a * c->inner] *= inv;
        }
    }
}

YStatus yop_softmax(const YTensor* x, YTensor* y, int axis)
{
    if (!x || !y || !y->data) return YERR_INVALID_ARG;
    if (x->ndim <= 0) return YERR_INVALID_ARG;
    if (axis < 0) axis += x->ndim;
    if (axis < 0 || axis >= x->ndim) return YERR_INVALID_ARG;

    const int ax = x->dims[axis];
    long long inner = 1, outer = 1;
    for (int i = axis + 1; i < x->ndim; i++) inner *= x->dims[i];
    for (int i = 0; i < axis; i++) outer *= x->dims[i];

    SoftCtx ctx;
    ctx.px    = (const float*)x->data;
    ctx.py    = (float*)y->data;
    ctx.ax    = ax;
    ctx.inner = inner;
    ctx.rows  = outer * inner;

    if (ctx.rows <= 0) return YOK;

    /*
     * 按行并行。每行工作量大（ax 通常 400），grain 取 1 即可：
     * 行数 = outer*inner，天然够分给 20 个线程。
     */
    const int total = (int)ctx.rows;
    if (total >= 8 && ypool_cpu_count() > 1)
        yparallel_for(total, 1, softmax_task, &ctx);
    else
        softmax_task(&ctx, 0, total);

    return YOK;
}

/* ================= 类型转换 ================= */

/* ================= 类型转换 ================= */

YStatus yop_cast(const YTensor* x, YTensor* y, int dst_dtype)
{
    if (!x || !y || !y->data) return YERR_INVALID_ARG;

    const int n = y->numel;
    if (n <= 0) return YOK;

    if (x->dtype == YT_F32 && dst_dtype == YT_I64) {
        const float* px = (const float*)x->data;
        int64_t* py = (int64_t*)y->data;
        for (int i = 0; i < n; i++) py[i] = (int64_t)px[i];
        return YOK;
    }
    if (x->dtype == YT_I64 && dst_dtype == YT_F32) {
        const int64_t* px = (const int64_t*)x->data;
        float* py = (float*)y->data;
        for (int i = 0; i < n; i++) py[i] = (float)px[i];
        return YOK;
    }
    if (x->dtype == YT_I64 && dst_dtype == YT_I32) {
        const int64_t* px = (const int64_t*)x->data;
        int32_t* py = (int32_t*)y->data;
        for (int i = 0; i < n; i++) py[i] = (int32_t)px[i];
        return YOK;
    }
    if (x->dtype == YT_I32 && dst_dtype == YT_F32) {
        const int32_t* px = (const int32_t*)x->data;
        float* py = (float*)y->data;
        for (int i = 0; i < n; i++) py[i] = (float)px[i];
        return YOK;
    }
    if (x->dtype == dst_dtype) {
        memcpy(y->data, x->data, (size_t)n * yt_esize(dst_dtype));
        return YOK;
    }

    yerr_set("Cast 不支持的转换：%d -> %d", x->dtype, dst_dtype);
    return YERR_UNSUPPORTED;
}

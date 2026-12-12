/*
 * yops_conv.c -- 卷积/池化/插值/矩阵乘（性能核心）
 *
 * == 三条设计主线 ==
 *
 * 1. 工作区复用（最重要的一条）
 *    旧实现每次调用都用 yalloc 拿 im2col 缓冲，而 yalloc 走 VirtualAlloc：
 *    一次 3x3 卷积在 320x320 上要 59MB，每帧每个节点都重新申请/释放，
 *    光是缺页和清零就能吃掉大半时间。改为模块级常驻工作区，按需增长、永不缩小。
 *
 * 2. 分块 im2col
 *    按输出行分块（整行对齐），使 col 缓冲落在 L2 内（<= 256KB），
 *    避免「写满几十 MB 再回头读」造成的缓存全失效。
 *
 * 3. 并行 + SSE2
 *    - 并行维度统一取「输出通道」：各线程写不同输出平面，无数据竞争、无锁
 *    - 点积用双累加器 SSE2（x86 下 SSE2 必然可用，无需运行时判断）
 *    - AVX2 后续用 cpu_dispatch 单独加入，不在本文件引入 /arch 依赖
 *
 * 一般卷积的循环顺序：
 *    for k in 输出通道（并行切分）
 *      for m in 本块输出位置
 *        dot(col[m*Kdim ..], w[k*Kdim ..])
 *    → col 顺序流式读、输出顺序写、权重行常驻 L1。
 */
#include "yops.h"
#include "ymem.h"
#include "ythread.h"
#include "yfastmath.h"

#include <string.h>
#include <stdio.h>
#include <emmintrin.h>   /* SSE2 */
#include "yavx2.h"

/*
 * AVX2 是否可用，只查一次。
 * CPUID 每条几十周期，不能放进热循环；且 ysimd_level() 内部有全局缓存，
 * 这里再加一层避免重复函数调用。
 */
static int g_avx2 = -1;
static int avx2_enabled(void)
{
    if (g_avx2 < 0) g_avx2 = yavx2_ok();
    return g_avx2;
}

/* ================= 常驻工作区 ================= */

static float* g_ws     = NULL;
static size_t g_ws_cap = 0;     /* 字节数 */

/*
 * 取一块至少 bytes 字节的工作区。
 * 只在不够时扩容，永不缩小 —— 推理循环里第二次调用起就是零开销。
 * 卷积不可重入（同一时刻只有一个节点在执行），故无需加锁。
 */
static float* ws_get(size_t bytes)
{
    if (bytes <= g_ws_cap) return g_ws;

    if (g_ws) {
        yfree(g_ws, g_ws_cap);
        g_ws = NULL;
        g_ws_cap = 0;
    }
    size_t want = bytes + bytes / 4;      /* 多留 25%，减少形状小幅变化时的反复扩容 */
    g_ws = (float*)yalloc(want);
    if (!g_ws) {
        yerr_set("卷积工作区分配失败：需要 %u 字节", (unsigned)want);
        return NULL;
    }
    g_ws_cap = want;
    return g_ws;
}

YAPI void yconv_release_workspace(void)
{
    if (g_ws) {
        yfree(g_ws, g_ws_cap);
        g_ws = NULL;
        g_ws_cap = 0;
    }
}

/* ================= SSE2 点积 ================= */

/* 水平求和（SSE2 没有 hadd，用两次 shuffle 代替） */
static YFORCEINLINE float hsum_ps(__m128 v)
{
    __m128 sh = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 s  = _mm_add_ps(v, sh);
    sh = _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 0, 3, 2));
    s  = _mm_add_ps(s, sh);
    return _mm_cvtss_f32(s);
}

/*
 * 双累加器点积：两条独立累加链可并行发射；
 * 单累加器会被 add 的 4 周期延迟卡住（每 4 个元素才出一次结果）。
 */
static YFORCEINLINE float dot_sse2(const float* YRESTRICT a,
                                   const float* YRESTRICT b, int n)
{
    __m128 s0 = _mm_setzero_ps();
    __m128 s1 = _mm_setzero_ps();

    int i = 0;
    for (; i + 15 < n; i += 16) {
        s0 = _mm_add_ps(s0, _mm_mul_ps(_mm_loadu_ps(a + i),      _mm_loadu_ps(b + i)));
        s1 = _mm_add_ps(s1, _mm_mul_ps(_mm_loadu_ps(a + i + 4),  _mm_loadu_ps(b + i + 4)));
        s0 = _mm_add_ps(s0, _mm_mul_ps(_mm_loadu_ps(a + i + 8),  _mm_loadu_ps(b + i + 8)));
        s1 = _mm_add_ps(s1, _mm_mul_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12)));
    }
    for (; i + 7 < n; i += 8) {
        s0 = _mm_add_ps(s0, _mm_mul_ps(_mm_loadu_ps(a + i),     _mm_loadu_ps(b + i)));
        s1 = _mm_add_ps(s1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
    }
    for (; i + 3 < n; i += 4)
        s0 = _mm_add_ps(s0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));

    float r = hsum_ps(_mm_add_ps(s0, s1));
    for (; i < n; i++) r += a[i] * b[i];
    return r;
}

/* 标量版本：K 很小时比 SSE2 更快（省掉打包与水平求和） */
static YFORCEINLINE float dot_scalar(const float* YRESTRICT a,
                                     const float* YRESTRICT b, int n)
{
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float r = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) r += a[i] * b[i];
    return r;
}

/* ================= GEMM ================= */

/*
 * ygemm 的行区间版本。
 *
 * C[m,n] = sum_k A[m,k] * B[k,n]，B 是 [K,N] 行主序。
 * 注意与 ygemm_nt 的区别：NT 版把 B 当 [N,K] 用（权重按输出通道行主序），
 * 两者不可混用——曾经混用过一次，GEMM 单测立刻报错。
 *
 * 循环用 ikj：A[i,k] 广播到 C 的整行，内层 j 连续，
 * B 的行也能顺序读，是这套布局下最快的写法。
 *
 * 每个 i 只写 C 的第 i 行，所以按 i 切分可以安全并行。
 */
static void ygemm_rows(int M, int N, int K,
                       const float* YRESTRICT A, const float* YRESTRICT B,
                       float* YRESTRICT C, int i0, int i1)
{
    if (i1 > M) i1 = M;

    for (int i = i0; i < i1; i++) {
        const float* YRESTRICT arow = A + (long long)i * K;
        float* YRESTRICT crow = C + (long long)i * N;

        memset(crow, 0, (size_t)N * sizeof(float));

        for (int k = 0; k < K; k++) {
            const float av = arow[k];
            if (av == 0.0f) continue;                  /* 稀疏权重 */

            const float* YRESTRICT brow = B + (long long)k * N;
            const __m128 a = _mm_set1_ps(av);

            int j = 0;
            for (; j + 7 < N; j += 8) {
                _mm_storeu_ps(crow + j,
                    _mm_add_ps(_mm_loadu_ps(crow + j),
                               _mm_mul_ps(a, _mm_loadu_ps(brow + j))));
                _mm_storeu_ps(crow + j + 4,
                    _mm_add_ps(_mm_loadu_ps(crow + j + 4),
                               _mm_mul_ps(a, _mm_loadu_ps(brow + j + 4))));
            }
            for (; j + 3 < N; j += 4)
                _mm_storeu_ps(crow + j,
                    _mm_add_ps(_mm_loadu_ps(crow + j),
                               _mm_mul_ps(a, _mm_loadu_ps(brow + j))));
            for (; j < N; j++) crow[j] += av * brow[j];
        }
    }
}

void ygemm(int M, int N, int K,
           const float* YRESTRICT A, const float* YRESTRICT B,
           float* YRESTRICT C)
{
    ygemm_rows(M, N, K, A, B, C, 0, M);
}

/* MatMul 并行任务：每个外积只写自己那几行 C */
typedef struct MMctx {
    int M, N, K;
    const float* A;
    const float* B;
    float* C;
} MMctx;

static void matmul_task(void* vctx, int b, int e)
{
    MMctx* c = (MMctx*)vctx;
    ygemm_rows(c->M, c->N, c->K, c->A, c->B, c->C, b, e);
}

void ygemm_nt(int M, int N, int K,
              const float* YRESTRICT A, const float* YRESTRICT B,
              float* YRESTRICT C)
{
    /* C[m,n] = sum_k A[m,k] * B[n,k]，B 为 [N,K] 行主序（Conv 权重布局） */
    for (int i = 0; i < M; i++) {
        const float* arow = A + (long long)i * K;
        float* crow = C + (long long)i * N;
        for (int n = 0; n < N; n++)
            crow[n] = dot_sse2(arow, B + (long long)n * K, K);
    }
}

/* ================= im2col（按输出行分块） ================= */

static void im2col_rows(const float* px, float* col,
                        int C, int H, int W,
                        int kh, int kw, int sh, int sw, int ph, int pw,
                        int dh, int dw, int OW,
                        int ow_base, int ncol,
                        int ow_begin, int ow_end,
                        int oh_begin, int oh_end,
                        int act)
{
    const int Kdim = C * kh * kw;
    /* act=1: 边拷边激活 SiLU（Conv 前面的 Silu 已融合进本次读取） */
#define IM2COL_SRC(row_, i_) (act ? yf_silu((row_)[i_]) : (row_)[i_])

    for (int oh = oh_begin; oh < oh_end; oh++) {
        const int ih0 = oh * sh - ph;
        /*
         * 落点必须是「块内相对下标」，跨距必须是「块宽 ncol」：
         * 本函数既可能被独占调用（ow_begin == ow_base），也可能被拿去
         * 给 AVX2 向量版补尾部（ow_begin = 尾起点 > ow_base）。
         * 后者若用 (ow_end - ow_begin) 当跨距，尾部几列会覆盖掉向量版
         * 刚写好的前几列 —— OW 不是 8 的倍数时输出直接变成垃圾。
         */
        for (int ow = ow_begin; ow < ow_end; ow++) {
            const int iw0 = ow * sw - pw;
            float* dst = col + ((long long)(oh - oh_begin) * ncol
                                + (ow - ow_base)) * Kdim;

            for (int c = 0; c < C; c++) {
                const float* plane = px + (long long)c * H * W;
                for (int r = 0; r < kh; r++) {
                    const int ih = ih0 + r * dh;
                    if (ih < 0 || ih >= H) {
                        memset(dst, 0, (size_t)kw * sizeof(float));
                        dst += kw;
                        continue;
                    }
                    const float* row = plane + (long long)ih * W;
                    if (dw == 1) {
                        /* 常见情形：先判断边界，内层无分支 */
                        const int lo = (iw0 < 0) ? -iw0 : 0;
                        const int hi = (iw0 + kw > W) ? (W - iw0) : kw;
                        int s = 0;
                        for (; s < lo && s < kw; s++) *dst++ = 0.0f;
                        for (; s < hi; s++)            *dst++ = IM2COL_SRC(row, iw0 + s);
                        for (; s < kw; s++)            *dst++ = 0.0f;
                    } else {
                        for (int s = 0; s < kw; s++) {
                            const int iw = iw0 + s * dw;
                            *dst++ = (iw < 0 || iw >= W) ? 0.0f : IM2COL_SRC(row, iw);
                        }
                    }
                }
            }
        }
    }
}

/* ================= 并行任务 ================= */

typedef struct ConvCtx {
    /* 输入输出 */
    const float* px;
    const float* wptr;
    const float* bias;
    float*       py;

    /* 布局 */
    int C, H, W;
    int K, OH, OW;   /* K = 输出通道数（1x1 分块内核按它切通道块） */

    /* depthwise 用 */
    int kh, kw, sh, sw, ph, pwd;

    /* 一般卷积用 */
    float* col;
    int Kdim;
    int m_begin, m_end;

    int use_avx2;      /* 由入口处单线程查询后填入，避免多线程里查 CPUID */
    int epi;           /* 1 = 输出写出时做 SiLU（Conv->SiLU 融合） */
    int in_act;        /* 1 = 读取输入时顺带 SiLU */
} ConvCtx;

/* ---------- 1x1 卷积：AVX2 分块 GEMM（按输出位置并行） ---------- */
/*
 * 1x1 的输出位置（M）和输出通道（K）都适合并行，但两者不能同时用：
 * 按 K 并行会让每个线程各自重读一遍 X，X 流量放大到线程数倍。
 * 按 M 并行时每个线程只读自己那段 X，且只写自己那段输出，没有重复流量。
 * 所以 AVX2 路径统一按 M 切，且在任务内部再按 L2 容量分块。
 */
static void conv1x1_m_task(void* vctx, int mbegin, int mend)
{
    ConvCtx* c = (ConvCtx*)vctx;
    const int HW = c->H * c->W;
        yavx2_conv1x1_m(c->px, c->wptr, c->bias, c->py, c->C, c->K, HW, mbegin, mend, c->epi);
}

/* ---------- 1x1 卷积：SSE2 回落（按输出通道并行） ---------- */
static void conv1x1_task(void* vctx, int kbegin, int kend)
{
    ConvCtx* c = (ConvCtx*)vctx;
    const int HW = c->H * c->W;

    for (int k = kbegin; k < kend; k++) {
        const float* wk = c->wptr + (long long)k * c->C;
        float* yk = c->py + (long long)k * HW;
        const float bias = c->bias ? c->bias[k] : 0.0f;

        /* 先铺偏置 */
        {
            const __m128 bv = _mm_set1_ps(bias);
            int i = 0;
            for (; i + 15 < HW; i += 16) {
                _mm_storeu_ps(yk + i,      bv);
                _mm_storeu_ps(yk + i + 4,  bv);
                _mm_storeu_ps(yk + i + 8,  bv);
                _mm_storeu_ps(yk + i + 12, bv);
            }
            for (; i + 3 < HW; i += 4) _mm_storeu_ps(yk + i, bv);
            for (; i < HW; i++) yk[i] = bias;
        }

        for (int ch = 0; ch < c->C; ch++) {
            const float wv = wk[ch];
            if (wv == 0.0f) continue;                 /* 稀疏权重（v10 常见） */
            const float* xc = c->px + (long long)ch * HW;
            const __m128 w = _mm_set1_ps(wv);

            int i = 0;
            for (; i + 15 < HW; i += 16) {
                _mm_storeu_ps(yk + i,
                    _mm_add_ps(_mm_loadu_ps(yk + i),
                               _mm_mul_ps(w, _mm_loadu_ps(xc + i))));
                _mm_storeu_ps(yk + i + 4,
                    _mm_add_ps(_mm_loadu_ps(yk + i + 4),
                               _mm_mul_ps(w, _mm_loadu_ps(xc + i + 4))));
                _mm_storeu_ps(yk + i + 8,
                    _mm_add_ps(_mm_loadu_ps(yk + i + 8),
                               _mm_mul_ps(w, _mm_loadu_ps(xc + i + 8))));
                _mm_storeu_ps(yk + i + 12,
                    _mm_add_ps(_mm_loadu_ps(yk + i + 12),
                               _mm_mul_ps(w, _mm_loadu_ps(xc + i + 12))));
            }
            for (; i + 3 < HW; i += 4)
                _mm_storeu_ps(yk + i,
                    _mm_add_ps(_mm_loadu_ps(yk + i),
                               _mm_mul_ps(w, _mm_loadu_ps(xc + i))));
            for (; i < HW; i++) yk[i] += wv * xc[i];
        }
    }
}

/* ---------- 一般卷积：col 已展开，按输出通道并行做点积 ---------- */
static void conv_gemm_task(void* vctx, int kbegin, int kend)
{
    ConvCtx* c = (ConvCtx*)vctx;
    const int rows = c->m_end - c->m_begin;

    /*
     * AVX2 快路：一次算 4 个输出通道，col 的每块只读一次就服务 4 个通道
     * （原来每个输出通道都要把整段 col 重读一遍，重读 K_g 遍）。
     * 注意 py 要偏移到 m_begin，因为 col 的下标是「本块内」的位置。
     */
    if (c->use_avx2 && c->Kdim >= 32) {
        /*
         * kbegin/kend 是并行切出来的通道区间，三处基址都要跟着偏移：
         *   权重  wptr + kbegin*Kdim
         *   偏置  bias + kbegin
         *   输出  py   + kbegin*OHW + m_begin
         * 漏掉任何一个都会把结果写到错误的通道上（表现为全图零检出）。
         */
        const int ldy = c->OH * c->OW;
        yavx2_gemm_nt(c->col, c->Kdim,
                      c->wptr + (size_t)kbegin * c->Kdim,
                      c->bias ? (c->bias + kbegin) : NULL,
                      c->py + (size_t)kbegin * ldy + c->m_begin, ldy,
                      c->Kdim, kend - kbegin, 0, rows, c->epi);
        return;
    }

    for (int k = kbegin; k < kend; k++) {
        const float* wk = c->wptr + (long long)k * c->Kdim;
        float* dst = c->py + (long long)k * (c->OH * c->OW) + c->m_begin;
        const float bias = c->bias ? c->bias[k] : 0.0f;

        if (c->Kdim < 32) {
            for (int m = 0; m < rows; m++)
                dst[m] = dot_scalar(c->col + (long long)m * c->Kdim, wk, c->Kdim) + bias;
        } else {
            for (int m = 0; m < rows; m++)
                dst[m] = dot_sse2(c->col + (long long)m * c->Kdim, wk, c->Kdim) + bias;
        }
    }
}

/* ---------- 一般卷积：任务 = 行区间，内部自带 im2col ---------- */

/*
 * 为什么把 im2col 搬进任务里（实测驱动）：
 *
 * 旧结构：
 *     for oh_tile:                       // 每个 tile 一次
 *         im2col_rows(...)               // ← 完全串行
 *         yparallel_for(K_g, 2, gemm)    // ← 一次屏障
 *
 * 两个硬伤：
 *   1. rows_per_tile 算出来常常是 1 行（col 缓冲只给了 64K floats），
 *      于是 OH=80 的层要起 80 次 yparallel_for。全模型约 1200 次屏障，
 *      按 30us/次 ≈ 36ms —— 这是隐藏在 Conv 里的纯开销。
 *   2. im2col 全串行，163MB/帧的写入量，6-8GB/s 下要 20-27ms。
 *
 * 新结构：
 *     yparallel_for(任务数, 1, conv_tile_task)   // 一次屏障
 *         └ 任务内部：for 子块: im2col -> GEMM    // im2col 也被并行化
 *
 * 每任务用自己的 col 缓冲（按任务号索引），所以没有数据竞争，
 * 也不需要任何锁或同步。
 */
/*
 * ===== Conv 成本归因开关（仅测量用，正式路径不受影响）=====
 * 目的：把 Conv 的耗时拆成 im2col 和 GEMM 两部分，用差值定位真瓶颈。
 * 之前凭估算认定「col 被重读 K/4 遍」是瓶颈，做了 L2 分块反而更慢，
 * 说明估算是错的 —— 所以改成实测。
 */
/*
 * 非 AVX2 路径的 epilogue 辅助。
 * 与 yavx2.c 里的 epilogue1 同义，但各自持有 static 副本
 * （跨编译单元共享会破坏 AVX2 隔离约定）。
 */
static YFORCEINLINE float epilogue1(float v, int epi)
{
    /* yf_silu 来自 yfastmath.h（static inline），与本文件共享同一组系数 */
    return epi ? yf_silu(v) : v;
}

static int conv_skip_gemm(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("YOLO_CONV_SKIP_GEMM");
        v = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return v;
}

static int conv_skip_im2col(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("YOLO_CONV_SKIP_IM2COL");
        v = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return v;
}

/* H3：AVX2 向量版 im2col 的 A/B 开关，=1 强制回落标量 */
static int conv_skip_im2col_vec(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("YOLO_CONV_SKIP_IM2COL_VEC");
        v = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return v;
}

/* 1x1 / depthwise 各有独立分支，必须单独关才能做完整归因 */
static int conv_skip_1x1(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("YOLO_CONV_SKIP_1X1");
        v = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return v;
}

static int conv_skip_dw(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("YOLO_CONV_SKIP_DW");
        v = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return v;
}

typedef struct ConvTileCtx {
    const float* xg;        /* 本 group 的输入 */
    const float* wg;
    const float* bg;
    float*       yg;
    float*       col_pool;  /* ntasks * mt_rows * OW * Kdim */

    int C, H, W;
    int K, OH, OW;
    int kh, kw, sh, sw, ph, pw, dh, dw;

    int Kdim;
    int rows_per_task;      /* 每个任务负责多少输出行 */
    int mt_rows;            /* 任务内部子块行数（控制 col 缓冲尺寸） */
    int ow_blk;             /* H3：OW 分块大小，使 col 块装得进 L2 */
    size_t task_stride;     /* 相邻任务的 col 偏移（float 个数） */

    int use_avx2;
    int epi;           /* 1 = 输出写出时做 SiLU（Conv->SiLU 融合） */
    int in_act;        /* 1 = 读取输入时顺带 SiLU（Silu->Conv 输入侧融合） */
} ConvTileCtx;

static void conv_tile_task(void* vctx, int tbegin, int tend)
{
    ConvTileCtx* c = (ConvTileCtx*)vctx;

    /* 一次性诊断（环境变量 YOLO_CONVDIAG=1 打开） */
    {
        static int s_diag = -1;
        if (s_diag < 0) {
            const char* e = getenv("YOLO_CONVDIAG");
            s_diag = (e && e[0] && e[0] != '0') ? 1 : 0;
        }
        if (s_diag && tbegin == 0) {
            printf("  [conv] C=%d K=%d Kdim=%d H=%d W=%d OH=%d OW=%d "
                   "k=%dx%d s=%d,%d p=%d,%d d=%d,%d\n",
                   c->C, c->K, c->Kdim, c->H, c->W, c->OH, c->OW,
                   c->kh, c->kw, c->sh, c->sw, c->ph, c->pw, c->dh, c->dw);
            printf("         rows_per_task=%d mt_rows=%d task_stride=%u avx2=%d\n",
                   c->rows_per_task, c->mt_rows, (unsigned)c->task_stride, c->use_avx2);
            /* 预测 col[0..Kdim) 的头几个值：第 0 行第 0 列的 3x3 窗口 */
            if (c->C > 0 && c->kh <= 3 && c->kw <= 3) {
                printf("         预期 col[0..%d] = 第0行第0列的窗口\n", c->kh * c->kw - 1);
            }
        }
    }

    for (int t = tbegin; t < tend; t++) {
        const int oh0 = t * c->rows_per_task;
        if (oh0 >= c->OH) break;
        int oh1 = oh0 + c->rows_per_task;
        if (oh1 > c->OH) oh1 = c->OH;

        /* 任务号即缓冲下标：t 在 [0, ntasks) 内唯一，故不会互相踩 */
        float* col = c->col_pool + (size_t)t * c->task_stride;

        for (int r0 = oh0; r0 < oh1; r0 += c->mt_rows) {
            int r1 = r0 + c->mt_rows;
            if (r1 > oh1) r1 = oh1;

            /*
             * H3：yavx2_gemm_nt 外层按 4 个输出通道分块、内层扫 m，
             * 所以 col 会被整体读 K/4 遍。mt_rows 被 clamp 成 1 之后，
             * 单行 col 仍有 OW*Kdim*4 字节（OW=80 Kdim=1152 时是 368KB），
             * 超过 256KB 的 L2 —— 那 32 遍重读全部落到 L3/DRAM。
             * 这里再按 OW 切一刀，让 col 块真正装进 L2，重读就变成 L2 命中。
             *
             * 数值纪律：每个输出值仍按 j = 0..Kdim 同一顺序累加，
             * 切块只改变调用粒度，不重排任何一条加法，故逐位相同。
             */
            for (int ob0 = 0; ob0 < c->OW; ob0 += c->ow_blk) {
                int ob1 = ob0 + c->ow_blk;
                if (ob1 > c->OW) ob1 = c->OW;
                const int ncol = ob1 - ob0;

                if (!conv_skip_im2col()) {
                    /*
                     * H3：优先走 AVX2 向量版（一次 8 个输出位置 + 8x8 转置）。
                     * 与标量版逐位相同，只是搬得更快；实测 im2col 占全前向约 44%。
                     * 条件不满足时它返回 0，这里整段回落标量，不留死角。
                     * 向量版只覆盖块内 ow 的 [0, ncol & ~7)，尾部仍用标量补齐。
                     */
                    int ow_done = ob0;
                    if (c->use_avx2 && !conv_skip_im2col_vec()) {
                        if (yavx2_im2col_rows(c->xg, col, c->C, c->H, c->W,
                                              c->kh, c->kw, c->sh, c->sw,
                                              c->ph, c->pw, c->dh, c->dw,
                                              c->OW, ob0, ob1, r0, r1,
                                              c->in_act))
                            ow_done = ob0 + (ncol & ~7);
                    }
                    if (ow_done < ob1)
                        im2col_rows(c->xg, col, c->C, c->H, c->W,
                                    c->kh, c->kw, c->sh, c->sw,
                                    c->ph, c->pw, c->dh, c->dw,
                                    c->OW, ob0, ncol, ow_done, ob1,
                                    r0, r1, c->in_act);
                }

                /* 诊断：抽样验证 col 内容与「直接取窗口」是否一致（只看首块） */
                if (ob0 == 0 && getenv("YOLO_CONVDIAG") && r0 == 0 && tbegin == 0) {
                    int ih0 = 0 * c->sh - c->ph;
                    printf("         col 抽样（c0 的窗口，oh=0 ow=0）:");
                    for (int q = 0; q < c->kh * c->kw && q < 9; q++) {
                        int r = q / c->kw, s = q % c->kw;
                        int ih = ih0 + r * c->dh, iw = 0 * c->sw - c->pw + s * c->dw;
                        float ref = 0.0f;
                        if (ih >= 0 && ih < c->H && iw >= 0 && iw < c->W)
                            ref = c->xg[(long long)0 * c->H * c->W + (long long)ih * c->W + iw];
                        {
                            float dd = col[q] - ref;
                            if (dd < 0.0f) dd = -dd;
                            printf(" [%d]col=%.4f/ref=%.4f%s", q, (double)col[q], (double)ref,
                                   (dd > 1e-6f) ? "<-diff" : "");
                        }
                    }
                    printf("\n");
                    /* 再看 c1 的窗口起点（偏移 Kdim） */
                    if (c->C > 1) {
                        int Kd = c->kh * c->kw * 1;
                        printf("         c1 起点 col[%d..%d]:", Kd, Kd + 2);
                        for (int q = 0; q < 3; q++)
                            printf(" %.4f", (double)col[Kd + q]);
                        printf("\n");
                    }
                }

                if (conv_skip_gemm()) {
                    /* 只测 im2col：输出清零，保证后续算子拿到确定值 */
                    continue;
                }

                if (c->use_avx2 && c->Kdim >= 32) {
                    /*
                     * K 方向一次走完所有输出通道（并行度已用在 M 上，这里不再切 K）。
                     * 同一 oh 内 ncol 个 ow 在输出里是连续的，故可以一次 GEMM 走完；
                     * 跨 oh 要按 OW 跨步，只能逐行调。
                     */
                    for (int oh = r0; oh < r1; oh++) {
                        yavx2_gemm_nt(col + (size_t)(oh - r0) * ncol * c->Kdim,
                                      c->Kdim,
                                      c->wg, c->bg,
                                      c->yg + (long long)oh * c->OW + ob0,
                                      c->OH * c->OW,
                                      c->Kdim, c->K, 0, ncol, c->epi);
                    }
                } else {
                    for (int k = 0; k < c->K; k++) {
                        const float* wk   = c->wg + (long long)k * c->Kdim;
                        float*       base = c->yg + (long long)k * (c->OH * c->OW);
                        const float  bias = c->bg ? c->bg[k] : 0.0f;

                        for (int oh = r0; oh < r1; oh++) {
                            const float* a0 = col + (size_t)(oh - r0) * ncol * c->Kdim;
                            float*       dst = base + (long long)oh * c->OW + ob0;

                            if (c->Kdim < 32) {
                                for (int m = 0; m < ncol; m++)
                                    dst[m] = epilogue1(dot_scalar(a0 + (long long)m * c->Kdim, wk, c->Kdim) + bias, c->epi);
                            } else {
                                for (int m = 0; m < ncol; m++)
                                    dst[m] = epilogue1(dot_sse2(a0 + (long long)m * c->Kdim, wk, c->Kdim) + bias, c->epi);
                            }
                        }
                    }
                }
            }
        }
    }
}

/* ---------- depthwise：按通道并行 ---------- */
static void depthwise_task(void* vctx, int cbegin, int cend)
{
    ConvCtx* c = (ConvCtx*)vctx;
    const int HW = c->H * c->W;
    const int OHW = c->OH * c->OW;

    /*
     * AVX2 快路：仅 3x3 / stride=1 / 膨胀=1 的深度卷积
     * （YOLO 的 PSA 块里的 pe 卷积正是这个形态）。
     */
    if (c->use_avx2 && c->kh == 3 && c->kw == 3 &&
        c->sh == 1 && c->sw == 1 &&
        c->ph == c->pwd && c->W >= 16) {
        yavx2_depthwise3x3(c->px + (long long)cbegin * HW,
                           c->wptr + (long long)cbegin * 9,
                           c->bias ? (c->bias + cbegin) : NULL,
                           c->py + (long long)cbegin * OHW,
                           cend - cbegin, c->H, c->W, c->ph, c->epi);
        return;
    }

    for (int ch = cbegin; ch < cend; ch++) {
        const float* plane = c->px + (long long)ch * HW;
        const float* wk = c->wptr + (long long)ch * c->kh * c->kw;
        float* out = c->py + (long long)ch * OHW;
        const float bias = c->bias ? c->bias[ch] : 0.0f;

        for (int oh = 0; oh < c->OH; oh++) {
            const int ih0 = oh * c->sh - c->ph;
            for (int ow = 0; ow < c->OW; ow++) {
                const int iw0 = ow * c->sw - c->pwd;
                float acc = bias;
                for (int r = 0; r < c->kh; r++) {
                    const int ih = ih0 + r;
                    if (ih < 0 || ih >= c->H) continue;
                    const float* row = plane + (long long)ih * c->W;
                    const float* wr = wk + r * c->kw;
                    for (int s = 0; s < c->kw; s++) {
                        const int iw = iw0 + s;
                        if (iw < 0 || iw >= c->W) continue;
                        acc += wr[s] * row[iw];
                    }
                }
                out[oh * c->OW + ow] = epilogue1(acc, c->epi);
            }
        }
    }
}

/* ================= Conv 入口 ================= */

/* 让 col 缓冲保持在 L2 内：约 256KB */
/*
 * 每任务 col 缓冲的目标字节数。
 * 取 256KB：约等于本机 L2 的一半，既能装下 im2col 的一个子块，
 * 又不会把共用的输入/权重挤出去。
 * （旧值 64K floats = 256KB 的「总缓冲」，分给每个 tile 后只剩 1 行，
 *   导致每层几十次 yparallel_for，见 conv_tile_task 的注释）
 */
#define CONV_TASK_COL_BYTES  (256 * 1024)

/*
 * H3：GEMM 会按 4 个输出通道把 col 读 K/4 遍，所以 col 块必须真正装进 L2。
 * i9-10900K 的 L2 是 256KB/核，默认取一半，另一半留给权重与输出；
 * 超线程的两个逻辑核共享同一份 L2，线程数超过物理核时实际可用还要再打折。
 * 可用环境变量 YOLO_CONV_L2KB 覆盖（单位 KB），不开编译器就能扫参数。
 */
static int conv_l2_target_bytes(void)
{
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("YOLO_CONV_L2KB");
        int kb = 128;
        if (e && e[0]) {
            int t = atoi(e);
            if (t >= 8 && t <= 8192) kb = t;
        }
        v = kb * 1024;
    }
    return v;
}

/* 旧路径遗留，保留以免其他地方引用（分支 3 已改用 CONV_TASK_COL_BYTES） */
#define CONV_COL_TARGET_FLOATS  (64 * 1024)

YStatus yop_conv(const YTensor* x, const YTensor* w, const YTensor* b,
                 YTensor* y, int group,
                 int ph, int pw, int sh, int sw, int dh, int dw)
{
    return yop_conv_ex(x, w, b, y, group, ph, pw, sh, sw, dh, dw, 0, 0);
}

YStatus yop_conv_ex(const YTensor* x, const YTensor* w, const YTensor* b,
                    YTensor* y, int group,
                    int ph, int pw, int sh, int sw, int dh, int dw, int epi,
                    int in_act)
{
    if (!x || !w || !y || !y->data) return YERR_INVALID_ARG;
    if (x->ndim != 4 || w->ndim != 4 || y->ndim != 4) {
        yerr_set("Conv 仅支持 4 维张量");
        return YERR_UNSUPPORTED;
    }
    if (group <= 0) group = 1;

    const int N = x->dims[0], C = x->dims[1], H = x->dims[2], W = x->dims[3];
    const int K = w->dims[0];
    const int kh = w->dims[2], kw = w->dims[3];
    const int OH = y->dims[2], OW = y->dims[3];

    const float* px = (const float*)x->data;
    const float* wsrc = (const float*)w->data;
    const float* bsrc = b ? (const float*)b->data : NULL;
    float* py = (float*)y->data;

    const int HW = H * W;
    const int OHW = OH * OW;
    /*
     * 判断用 CPU 核心数，不用 ypool_threads()：
     * 后者在池尚未初始化时返回 1，会导致永远走串行、池永远建不起来。
     */
    const int ncpu = ypool_cpu_count();
    const int nthreads = (ncpu > 1) ? ncpu : 1;

    ConvCtx base;
    memset(&base, 0, sizeof(base));
    base.kh = kh; base.kw = kw;
    base.sh = sh; base.sw = sw;
    base.ph = ph; base.pwd = pw;
    base.H = H; base.W = W;
    base.OH = OH; base.OW = OW;
    base.use_avx2 = avx2_enabled();
    base.epi = epi;
    base.in_act = in_act;

    /* ---------- 分支 1：depthwise（group == C == K） ---------- */
    if (group == C && K == C) {
        for (int n = 0; n < N; n++) {
            ConvCtx ctx = base;
            ctx.px   = px + (long long)n * C * HW;
            ctx.wptr = wsrc;
            ctx.bias = bsrc;
            ctx.py   = py + (long long)n * C * OHW;
            ctx.C    = C;

            if (conv_skip_dw()) continue;
            if (C >= 8 && nthreads > 1)
                yparallel_for(C, 2, depthwise_task, &ctx);
            else
                depthwise_task(&ctx, 0, C);
        }
        return YOK;
    }

    /* ---------- 分支 2：1x1、stride=1、无 pad、group=1 ---------- */
    if (kh == 1 && kw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0 && group == 1) {
        for (int n = 0; n < N; n++) {
            ConvCtx ctx = base;
            ctx.px   = px + (long long)n * C * HW;
            ctx.wptr = wsrc;
            ctx.bias = bsrc;
            ctx.py   = py + (long long)n * K * OHW;
            ctx.C    = C;
            ctx.K    = K;

            /*
             * AVX2：按输出位置 M 并行（每个线程读自己那段 X，零重复流量）。
             * 粒度取 HW/线程数的量级，但至少 64 个位置，避免任务过碎。
             */
            if (conv_skip_1x1()) continue;

            if (ctx.use_avx2 && HW >= 256) {
                int grain = HW / (nthreads * 4);
                if (grain < 64) grain = 64;
                if (grain > HW) grain = HW;
                if (nthreads > 1 && HW >= grain * 2)
                    yparallel_for(HW, grain, conv1x1_m_task, &ctx);
                else
                    conv1x1_m_task(&ctx, 0, HW);
            } else if (K >= 4 && nthreads > 1) {
                yparallel_for(K, 2, conv1x1_task, &ctx);
            } else {
                conv1x1_task(&ctx, 0, K);
            }
        }
        return YOK;
    }

    /* ---------- 分支 3：一般卷积（im2col + GEMM），一算子一次屏障 ---------- */
    const int Cin_g = C / group;
    const int K_g   = K / group;
    const int Kdim  = Cin_g * kh * kw;
    if (Kdim <= 0) {
        yerr_set("Conv 归约维长度为 0（C=%d group=%d kh=%d kw=%d）", C, group, kh, kw);
        return YERR_INVALID_ARG;
    }

    /*
     * 任务数 = min(线程数, OH)：一个输出行区间一个任务。
     * 不再用「每 tile 一次 yparallel_for」——那个粒度下 80 行的层要起 80 次，
     * 屏障开销比计算本身还大。
     */
    int ntasks = nthreads;
    if (ntasks > OH) ntasks = OH;
    if (ntasks < 1) ntasks = 1;

    int rows_per_task = (OH + ntasks - 1) / ntasks;

    /*
     * 任务内部的子块行数：让每任务 col 缓冲落在 256KB 左右。
     * 太小 -> im2col/GEMM 调用次数多；太大 -> 挤掉 L2。
     */
    int mt_rows = (int)(CONV_TASK_COL_BYTES / ((size_t)OW * Kdim * sizeof(float)));
    if (mt_rows < 1) mt_rows = 1;
    if (mt_rows > rows_per_task) mt_rows = rows_per_task;

    /*
     * 32 位进程地址空间有限，col 总量封顶 16MB。
     * 超了就减任务数（不影响正确性，只影响并行度）。
     */
    /*
     * H3：mt_rows 被 clamp 成 1 之后，单个输出行的 col 仍可能超过 L2
     * （OW=80 Kdim=1152 时是 368KB > 256KB）。这里再按 OW 切一刀，
     * 目标是 col 块不超过 L2 目标值，另一半留给权重与输出。
     * 向下对齐到 8，免得把向量 im2col 的 8 宽块切碎。
     */
    int ow_blk = OW;
    {
        const size_t l2 = (size_t)conv_l2_target_bytes();
        const size_t tile = (size_t)mt_rows * OW * Kdim * sizeof(float);
        if (tile > l2) {
            ow_blk = (int)(l2 / ((size_t)mt_rows * Kdim * sizeof(float)));
            ow_blk &= ~7;
            if (ow_blk < 8) ow_blk = 8;
            if (ow_blk > OW) ow_blk = OW;
        }
    }

    while (ntasks > 1 &&
           (size_t)ntasks * mt_rows * ow_blk * Kdim * sizeof(float) > (16u << 20))
        ntasks--;

    const size_t task_stride = (size_t)mt_rows * ow_blk * Kdim;
    float* col = ws_get((size_t)ntasks * task_stride * sizeof(float));
    if (!col) return YERR_OUT_OF_MEMORY;

    for (int n = 0; n < N; n++) {
        for (int g = 0; g < group; g++) {
            ConvTileCtx tc;
            memset(&tc, 0, sizeof(tc));
            tc.xg   = px + ((long long)n * C + (long long)g * Cin_g) * HW;
            tc.yg   = py + ((long long)n * K + (long long)g * K_g) * OHW;
            tc.wg   = wsrc + (long long)g * K_g * Kdim;
            tc.bg   = bsrc ? (bsrc + g * K_g) : NULL;
            tc.col_pool = col;

            tc.C = Cin_g; tc.H = H; tc.W = W;
            tc.K = K_g;   tc.OH = OH; tc.OW = OW;
            tc.kh = kh; tc.kw = kw;
            tc.sh = sh; tc.sw = sw;
            tc.ph = ph; tc.pw = pw;
            tc.dh = dh; tc.dw = dw;

            tc.Kdim = Kdim;
            tc.rows_per_task = rows_per_task;
            tc.mt_rows = mt_rows;
            tc.ow_blk = ow_blk;
            tc.task_stride = task_stride;
            tc.use_avx2 = base.use_avx2;
            tc.epi = base.epi;
            tc.in_act = base.in_act;

            if (ntasks > 1)
                yparallel_for(ntasks, 1, conv_tile_task, &tc);
            else
                conv_tile_task(&tc, 0, 1);
        }
    }
    return YOK;
}

/* ================= MaxPool ================= */

typedef struct PoolCtx {
    const float* px;
    float* py;
    int C, H, W, OH, OW, kh, kw, sh, sw, ph, pw;
} PoolCtx;

static void maxpool_task(void* vctx, int cbegin, int cend)
{
    PoolCtx* c = (PoolCtx*)vctx;
    const int HW = c->H * c->W;
    const int OHW = c->OH * c->OW;

    for (int ch = cbegin; ch < cend; ch++) {
        const float* plane = c->px + (long long)ch * HW;
        float* out = c->py + (long long)ch * OHW;

        for (int oh = 0; oh < c->OH; oh++) {
            const int ih0 = oh * c->sh - c->ph;
            for (int ow = 0; ow < c->OW; ow++) {
                const int iw0 = ow * c->sw - c->pw;
                float best = -3.4e38f;
                for (int r = 0; r < c->kh; r++) {
                    const int ih = ih0 + r;
                    if (ih < 0 || ih >= c->H) continue;
                    const float* row = plane + (long long)ih * c->W;
                    for (int s = 0; s < c->kw; s++) {
                        const int iw = iw0 + s;
                        if (iw < 0 || iw >= c->W) continue;
                        const float v = row[iw];
                        if (v > best) best = v;
                    }
                }
                out[oh * c->OW + ow] = best;
            }
        }
    }
}

YStatus yop_maxpool(const YTensor* x, YTensor* y,
                    int kh, int kw, int sh, int sw, int ph, int pw)
{
    if (!x || !y || !y->data) return YERR_INVALID_ARG;
    if (x->ndim != 4) return YERR_UNSUPPORTED;

    const int NC = x->dims[0] * x->dims[1];

    PoolCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.px = (const float*)x->data;
    ctx.py = (float*)y->data;
    ctx.C  = x->dims[1];
    ctx.H  = x->dims[2]; ctx.W = x->dims[3];
    ctx.OH = y->dims[2]; ctx.OW = y->dims[3];
    ctx.kh = kh; ctx.kw = kw; ctx.sh = sh; ctx.sw = sw;
    ctx.ph = ph; ctx.pw = pw;

    if (NC >= 8 && ypool_cpu_count() > 1)
        yparallel_for(NC, 2, maxpool_task, &ctx);
    else
        maxpool_task(&ctx, 0, NC);

    return YOK;
}

/* ================= Resize =================
 *
 * E2 重写。
 *
 * 以前的样子：只认 mode 属性里有没有 "linear" 子串，坐标一律按 half_pixel 算。
 * 实测 models/ 下 22 个 Resize 节点 —— 15 个 asymmetric、5 个 align_corners、
 * 1 个 cubic+half_pixel，**没有一个是 half_pixel**，等于全错；
 * 而且 "cubic" 不含 "linear"，被当成 nearest 兜底，depth-anything 那一个错得最离谱。
 * 这类错误不崩、不报 NaN、肉眼看图也看不出来，只有逐元素对拍能发现。
 *
 * 坐标公式与抗锯齿核都照 ONNX Resize-18，用 33 个合成用例与 onnxruntime 对拍验证
 * （见 构建/工具/gen_resize_cases.py 与 cmp_resize.py）。
 */

/* 抽头表：预计算后主循环只做乘加。抗锯齿时抽头数随缩放比变化，故用扁平数组 + 步长。 */
typedef struct {
    int   max_taps;   /* 每个输出坐标最多几个抽头 */
    int*  n;          /* [out_size] 实际抽头数 */
    int*  idx;        /* [out_size * max_taps] */
    float* w;         /* [out_size * max_taps] */
} RzTaps;

/*
 * 自己实现 floor / ceil，不碰 CRT。
 * 引擎不链 CRT（静态库要能被 VC98 链接），math.h 那两个单精度取整函数
 * 是真正的 CRT 函数，一旦引用就多一个无法解析的外部符号（实测 LNK2019）。
 * (int) 是朝零截断，再用 (float)i 与 x 比一次修正即可。
 * 值域安全：坐标量级就是图像尺寸，远小于 2^24，(float)i 精确。
 */
static int rz_floori(float x)
{
    int i = (int)x;
    return ((float)i > x) ? (i - 1) : i;
}

static int rz_ceili(float x)
{
    int i = (int)x;
    return ((float)i < x) ? (i + 1) : i;
}

static int rz_clampi(int v, int hi)
{
    if (v < 0) return 0;
    if (v > hi - 1) return hi - 1;
    return v;
}

/* 三角形核（linear 的抗锯齿核），半径 1 */
static float rz_tri_w(float d)
{
    float ad = (d < 0.0f) ? -d : d;
    return (ad < 1.0f) ? (1.0f - ad) : 0.0f;
}

/* 双三次卷积核（Mitchell 族，a = cubic_coeff_a，默认 -0.75），半径 2 */
static float rz_cubic_w(float d, float a)
{
    float ad = (d < 0.0f) ? -d : d;
    if (ad < 1.0f)      return ((a + 2.0f) * ad - (a + 3.0f)) * ad * ad + 1.0f;
    else if (ad < 2.0f) return ((a * ad - 5.0f * a) * ad + 8.0f * a) * ad - 4.0f * a;
    return 0.0f;
}

/*
 * 按 coordinate_transformation_mode 把输出坐标 i 映射回输入坐标。
 * scale = out_size / in_size（与 ONNX 规范一致）。
 */
static float rz_coord(int ctm, float i, float in_size, float out_size,
                      float scale, const float* roi, int axis, int rank)
{
    float x;
    switch (ctm) {
    case YRZCTM_PYTORCH:
        x = (out_size > 1.0f) ? ((i + 0.5f) / scale - 0.5f) : 0.0f;
        break;
    case YRZCTM_ALIGN:
        x = (out_size > 1.0f) ? (i * (in_size - 1.0f) / (out_size - 1.0f)) : 0.0f;
        break;
    case YRZCTM_TFCR: {
        float st = roi ? roi[axis]        : 0.0f;
        float en = roi ? roi[rank + axis] : 1.0f;
        x = (out_size > 1.0f)
            ? (st * (in_size - 1.0f) + i * (en - st) * (in_size - 1.0f) / (out_size - 1.0f))
            : (0.5f * (st + en) * (in_size - 1.0f));
        break;
    }
    case YRZCTM_ASYM:
        x = i / scale;
        break;
    case YRZCTM_HALF:
    default:
        x = (i + 0.5f) / scale - 0.5f;
        break;
    }
    return x;
}

/* nearest_mode 的四档取整。规范里 round_prefer_floor 是「0.5 时向下」，
   不是 floor(x+0.5)（后者会把 2.5 取成 3）。 */
static int rz_round_nm(int nm, float x, int in_size)
{
    int r;
    switch (nm) {
    case YRZNM_FLOOR:
        r = rz_floori(x);
        break;
    case YRZNM_CEIL:
        r = rz_ceili(x);
        break;
    case YRZNM_RPC: {
        float ce = (float)rz_ceili(x);
        r = (ce - x == 0.5f) ? (int)ce : rz_floori(x + 0.5f);
        break;
    }
    case YRZNM_RPF:
    default: {
        float fl = (float)rz_floori(x);
        r = (x - fl == 0.5f) ? (int)fl : rz_floori(x + 0.5f);
        break;
    }
    }
    return rz_clampi(r, in_size);
}

/*
 * 预计算某一维上全部输出坐标的抽头。
 *
 * 抗锯齿核是用「单位冲激」反解出来的（probe_aa_kernel.py），不是拍脑袋：
 *   support = max(in_size/out_size, 1.0)          —— 只在缩小（inv>1）时展宽
 *   核半径 R：linear=1（三角形），cubic=2（三次核）
 *   w(k) = W( (k - x) / support )
 *   k ∈ [ceil(x - R*support), floor(x + R*support)]
 *   越界：exclude_outside=1 丢弃；=0 夹到边缘像素（多个 k 会并到同一像素，要累加）
 *   最后按保留权重之和归一化
 */
static void rz_build_taps(RzTaps* t, int out_size, int in_size, float scale,
                          const YResizeCfg* cfg, const float* roi, int axis, int rank)
{
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 1.0f;
    const float support = (inv > 1.0f) ? inv : 1.0f;
    const int   R = (cfg->mode == YRZ_CUBIC) ? 2 : 1;
    const int   aa = (cfg->aa && cfg->mode != YRZ_NEAREST) ? 1 : 0;
    float* acc = NULL;
    int i;

    if (aa) acc = (float*)yalloc((size_t)in_size * sizeof(float));

    for (i = 0; i < out_size; i++) {
        const float x = rz_coord(cfg->ctm, (float)i, (float)in_size, (float)out_size,
                                 scale, roi, axis, rank);
        int*   di = &t->idx[(size_t)i * (size_t)t->max_taps];
        float* dw = &t->w[(size_t)i * (size_t)t->max_taps];

        if (cfg->mode == YRZ_NEAREST) {
            t->n[i] = 1;
            di[0] = rz_round_nm(cfg->nm, x, in_size);
            dw[0] = 1.0f;
            continue;
        }

        if (!aa) {
            if (cfg->mode == YRZ_LINEAR) {
                int x0 = rz_floori(x);
                float fx = x - (float)x0;
                t->n[i] = 2;
                di[0] = rz_clampi(x0, in_size);
                di[1] = rz_clampi(x0 + 1, in_size);
                dw[0] = 1.0f - fx;
                dw[1] = fx;
            } else {
                int base = rz_floori(x);
                int k;
                t->n[i] = 4;
                for (k = 0; k < 4; k++) {
                    int xi = base - 1 + k;
                    di[k] = rz_clampi(xi, in_size);
                    dw[k] = rz_cubic_w(x - (float)xi, cfg->ca);
                }
            }
            continue;
        }

        /* ---- antialias ---- */
        {
            int lo = rz_ceili(x - (float)R * support);
            int hi = rz_floori(x + (float)R * support);
            int lo_c = in_size, hi_c = -1;      /* 实际被写过的下标范围 */
            double tot = 0.0;
            int k, n = 0;
            for (k = 0; k < in_size; k++) acc[k] = 0.0f;
            for (k = lo; k <= hi; k++) {
                float d = ((float)k - x) / support;
                float w = (cfg->mode == YRZ_CUBIC) ? rz_cubic_w(d, cfg->ca) : rz_tri_w(d);
                int ci = k;
                if (w == 0.0f) continue;
                if (ci < 0 || ci > in_size - 1) {
                    if (cfg->eo) continue;       /* 丢弃越界抽头 */
                    ci = rz_clampi(ci, in_size); /* 夹到边缘像素 */
                }
                acc[ci] += w;
                if (ci < lo_c) lo_c = ci;
                if (ci > hi_c) hi_c = ci;
            }
            for (k = lo_c; k <= hi_c; k++) tot += (double)acc[k];
            if (tot == 0.0) { t->n[i] = 0; continue; }
            for (k = lo_c; k <= hi_c; k++) {
                if (acc[k] == 0.0f) continue;
                if (n >= t->max_taps) break;     /* 兜底：不该发生，max_taps 已留余量 */
                di[n] = k;
                dw[n] = (float)((double)acc[k] / tot);
                n++;
            }
            t->n[i] = n;
        }
    }
    if (acc) yfree(acc, (size_t)in_size * sizeof(float));
}

/* H3：Resize 的按通道并行任务上下文。通道间无重叠，故不需要任何同步。 */
typedef struct RzCtx {
    const float* px;
    float*       py;
    int H, W, OH, OW;
    int max_ty, max_tx;
    const int*   ty_n;
    const int*   ty_idx;
    const float* ty_w;
    const int*   tx_n;
    const int*   tx_idx;
    const float* tx_w;
} RzCtx;

/* 单个输出像素的累加顺序与串行版完全一致：先 a 后 b，yn*xn 次乘加。 */
static void resize_task(void* vctx, int pbegin, int pend)
{
    RzCtx* c = (RzCtx*)vctx;
    const int H = c->H, W = c->W, OH = c->OH, OW = c->OW;
    const int mt = c->max_ty, mx = c->max_tx;

    for (int p = pbegin; p < pend; p++) {
        const float* src = c->px + (long long)p * H * W;
        float*       dst = c->py + (long long)p * OH * OW;
        for (int oh = 0; oh < OH; oh++) {
            const int*   yi = &c->ty_idx[(size_t)oh * (size_t)mt];
            const float* yw = &c->ty_w[(size_t)oh * (size_t)mt];
            const int    yn = c->ty_n[oh];
            for (int ow = 0; ow < OW; ow++) {
                const int*   xi = &c->tx_idx[(size_t)ow * (size_t)mx];
                const float* xw = &c->tx_w[(size_t)ow * (size_t)mx];
                const int    xn = c->tx_n[ow];
                float acc = 0.0f;
                for (int a = 0; a < yn; a++) {
                    const float wa = yw[a];
                    const float* row = src + (long long)yi[a] * W;
                    for (int b = 0; b < xn; b++)
                        acc += wa * xw[b] * row[xi[b]];
                }
                dst[(long long)oh * OW + ow] = acc;
            }
        }
    }
}

YStatus yop_resize_ex(const YTensor* x, YTensor* y, const YResizeCfg* cfg)
{
    YResizeCfg d;
    RzTaps ty, tx;
    int NC, H, W, OH, OW;
    int max_ty, max_tx;
    const float* px;
    float* py;
    float invy, invx;

    if (!x || !y || !y->data) return YERR_INVALID_ARG;
    if (x->ndim != 4 || y->ndim != 4) return YERR_UNSUPPORTED;

    if (cfg) {
        d = *cfg;
    } else {
        d.mode = YRZ_NEAREST; d.ctm = YRZCTM_HALF; d.nm = YRZNM_RPF;
        d.aa = 0; d.eo = 0; d.ca = -0.75f; d.roi = NULL;
    }
    if (d.ca == 0.0f) d.ca = -0.75f;   /* 属性缺失时 find_attr 给 0，回规范默认 */

    NC = x->dims[0] * x->dims[1];
    H = x->dims[2]; W = x->dims[3];
    OH = y->dims[2]; OW = y->dims[3];
    if (H <= 0 || W <= 0 || OH <= 0 || OW <= 0) return YERR_INVALID_ARG;

    /* 抽头数上界：抗锯齿时核宽随缩放比增长，给足余量并设上限防内存失控 */
    invy = (float)H / (float)OH;
    invx = (float)W / (float)OW;
    max_ty = max_tx = 4;
    if (d.aa && d.mode != YRZ_NEAREST) {
        int Ry = (d.mode == YRZ_CUBIC) ? 2 : 1;
        float sy = (invy > 1.0f) ? invy : 1.0f;
        float sx = (invx > 1.0f) ? invx : 1.0f;
        max_ty = (int)(2.0f * (float)Ry * sy) + 8;
        max_tx = (int)(2.0f * (float)Ry * sx) + 8;
        if (max_ty > 4096 || max_tx > 4096) {
            yerr_set("Resize 抗锯齿的缩放比过大（%d->%d），核宽超出实现上限", H, OH);
            return YERR_UNSUPPORTED;
        }
    }

    ty.max_taps = max_ty; tx.max_taps = max_tx;
    ty.n = (int*)yalloc((size_t)OH * sizeof(int));
    tx.n = (int*)yalloc((size_t)OW * sizeof(int));
    ty.idx = (int*)yalloc((size_t)OH * (size_t)max_ty * sizeof(int));
    ty.w = (float*)yalloc((size_t)OH * (size_t)max_ty * sizeof(float));
    tx.idx = (int*)yalloc((size_t)OW * (size_t)max_tx * sizeof(int));
    tx.w = (float*)yalloc((size_t)OW * (size_t)max_tx * sizeof(float));
    if (!ty.n || !tx.n || !ty.idx || !ty.w || !tx.idx || !tx.w) {
        if (ty.n) yfree(ty.n, (size_t)OH * sizeof(int));
        if (tx.n) yfree(tx.n, (size_t)OW * sizeof(int));
        if (ty.idx) yfree(ty.idx, (size_t)OH * (size_t)max_ty * sizeof(int));
        if (ty.w) yfree(ty.w, (size_t)OH * (size_t)max_ty * sizeof(float));
        if (tx.idx) yfree(tx.idx, (size_t)OW * (size_t)max_tx * sizeof(int));
        if (tx.w) yfree(tx.w, (size_t)OW * (size_t)max_tx * sizeof(float));
        return YERR_OUT_OF_MEMORY;
    }

    /* 注意：轴 2/3 才是空间维，roi 的下标也要跟着用 2/3（roi 长度 = 2*rank） */
    rz_build_taps(&ty, OH, H, (float)OH / (float)H, &d, d.roi, 2, 4);
    rz_build_taps(&tx, OW, W, (float)OW / (float)W, &d, d.roi, 3, 4);

    px = (const float*)x->data;
    py = (float*)y->data;

    /*
     * H3：原来这里是纯串行的通道循环 —— 36 次 Resize 调用占了全前向 6.3%，
     * 而 1 线程与 10 线程耗时几乎一样，正是因为压根没并行。
     * 通道之间读写完全不相交（各通道独占自己的 H*W / OH*OW 平面），
     * 按通道切是最干净的分法：无需同步，且不改变单个像素的累加顺序。
     */
    {
        RzCtx rc;
        rc.px = px;  rc.py = py;
        rc.H = H; rc.W = W; rc.OH = OH; rc.OW = OW;
        rc.max_ty = max_ty; rc.max_tx = max_tx;
        rc.ty_n = ty.n;   rc.ty_idx = ty.idx;   rc.ty_w = ty.w;
        rc.tx_n = tx.n;   rc.tx_idx = tx.idx;   rc.tx_w = tx.w;

        const int ncpu = ypool_cpu_count();
        if (NC >= 2 && ncpu > 1) {
            /* 每线程约 4 个任务，够均衡又不至于任务过碎 */
            int grain = NC / (ncpu * 4);
            if (grain < 1) grain = 1;
            yparallel_for(NC, grain, resize_task, &rc);
        } else {
            resize_task(&rc, 0, NC);
        }
    }

    yfree(tx.w, (size_t)OW * (size_t)max_tx * sizeof(float));
    yfree(tx.idx, (size_t)OW * (size_t)max_tx * sizeof(int));
    yfree(ty.w, (size_t)OH * (size_t)max_ty * sizeof(float));
    yfree(ty.idx, (size_t)OH * (size_t)max_ty * sizeof(int));
    yfree(tx.n, (size_t)OW * sizeof(int));
    yfree(ty.n, (size_t)OH * sizeof(int));
    return YOK;
}

YStatus yop_resize(const YTensor* x, YTensor* y, int bilinear)
{
    YResizeCfg d;
    d.mode = bilinear ? YRZ_LINEAR : YRZ_NEAREST;
    d.ctm = YRZCTM_HALF;
    d.nm = YRZNM_RPF;
    d.aa = 0;
    d.eo = 0;
    d.ca = -0.75f;
    d.roi = NULL;
    return yop_resize_ex(x, y, &d);
}

/* ================= MatMul ================= */

YStatus yop_matmul(const YTensor* a, const YTensor* b, YTensor* y)
{
    if (!a || !b || !y || !y->data) return YERR_INVALID_ARG;

    if (a->ndim == 2 && b->ndim == 2) {
        const int M = a->dims[0], K = a->dims[1], Nb = b->dims[1];
        if (b->dims[0] != K) {
            yerr_set("MatMul 维度不匹配：[%d,%d] x [%d,%d]",
                     a->dims[0], a->dims[1], b->dims[0], b->dims[1]);
            return YERR_INVALID_ARG;
        }
        {
            MMctx mc;
            mc.M = M; mc.N = Nb; mc.K = K;
            mc.A = (const float*)a->data;
            mc.B = (const float*)b->data;
            mc.C = (float*)y->data;

            /*
             * 按 M 行并行（grain=4：每任务 4 行，减少调度次数）。
             * 行数够多才并行，小矩阵走串行避免调度开销反超收益。
             */
            if (M >= 32 && ypool_cpu_count() > 1)
                yparallel_for(M, 4, matmul_task, &mc);
            else
                matmul_task(&mc, 0, M);
        }
        return YOK;
    }

    if (a->ndim >= 3 && b->ndim >= 3) {
        const int M = a->dims[a->ndim - 2];
        const int K = a->dims[a->ndim - 1];
        const int Nb = b->dims[b->ndim - 1];
        if (b->dims[b->ndim - 2] != K) {
            yerr_set("MatMul 批次维度不匹配");
            return YERR_INVALID_ARG;
        }

        const int abatch = a->numel / (M * K);
        const int bbatch = b->numel / (K * Nb);
        const int batch = (abatch > bbatch) ? abatch : bbatch;

        const float* pa = (const float*)a->data;
        const float* pb = (const float*)b->data;
        float* py = (float*)y->data;

        /*
         * 注意：YOLO 的 attention MatMul 是 4 维 [1,2,400,400] x [1,2,400,32]，
         * 会走到这个 batch 分支，而不是上面的 2D 分支。
         * 所以这里也必须并行 —— 只改 2D 分支的话，实际一次都用不上
         * （实测 MatMul 7.14ms 纹丝不动就是走了这里）。
         */
        MMctx mc;
        mc.M = M; mc.N = Nb; mc.K = K;
        mc.A = NULL; mc.B = NULL; mc.C = NULL;

        for (int i = 0; i < batch; i++) {
            mc.A = pa + (long long)((abatch == 1) ? 0 : i) * M * K;
            mc.B = pb + (long long)((bbatch == 1) ? 0 : i) * K * Nb;
            mc.C = py + (long long)i * M * Nb;

            if (M >= 32 && ypool_cpu_count() > 1)
                yparallel_for(M, 4, matmul_task, &mc);
            else
                matmul_task(&mc, 0, M);
        }
        return YOK;
    }

    /*
     * E1b：[B, M, K] x [K, N] —— Transformer 里最常见的一档。
     *
     * nn.Linear 在 Transformer 上导出就是
     *     a = [batch, 序列长, 入特征]   b = [入特征, 出特征]
     * 权重永远是 2 维，上面两个分支（2x2 与 >=3 x >=3）都不覆盖，
     * 于是 Depth-Anything 的 qkv 投影（节点 #47）抛
     * "MatMul 不支持该维度组合"。ONNX MatMul 明确支持这种广播。
     */
    if (a->ndim >= 3 && b->ndim == 2) {
        const int M  = a->dims[a->ndim - 2];
        const int K  = a->dims[a->ndim - 1];
        const int Nb = b->dims[1];
        if (b->dims[0] != K) {
            yerr_set("MatMul 维度不匹配：尾维 %d vs 权重行 %d", K, b->dims[0]);
            return YERR_INVALID_ARG;
        }
        int nbatch = 1;
        for (int i = 0; i < a->ndim - 2; i++) nbatch *= a->dims[i];

        const float* pa = (const float*)a->data;
        const float* pb = (const float*)b->data;
        float* py = (float*)y->data;

        MMctx mc;
        mc.M = M; mc.N = Nb; mc.K = K;
        mc.B = pb;

        for (int i = 0; i < nbatch; i++) {
            mc.A = pa + (long long)i * M * K;
            mc.C = py + (long long)i * M * Nb;
            if (M >= 32 && ypool_cpu_count() > 1)
                yparallel_for(M, 4, matmul_task, &mc);
            else
                matmul_task(&mc, 0, M);
        }
        return YOK;
    }

    /* 对称的一档：[M, K] x [B, K, N] */
    if (a->ndim == 2 && b->ndim >= 3) {
        const int M  = a->dims[0];
        const int K  = a->dims[1];
        const int Nb = b->dims[b->ndim - 1];
        if (b->dims[b->ndim - 2] != K) {
            yerr_set("MatMul 维度不匹配：尾二维 %d vs 权重列 %d",
                     b->dims[b->ndim - 2], K);
            return YERR_INVALID_ARG;
        }
        int nbatch = 1;
        for (int i = 0; i < b->ndim - 2; i++) nbatch *= b->dims[i];

        const float* pa = (const float*)a->data;
        const float* pb = (const float*)b->data;
        float* py = (float*)y->data;

        MMctx mc;
        mc.M = M; mc.N = Nb; mc.K = K;
        mc.A = pa;

        for (int i = 0; i < nbatch; i++) {
            mc.B = pb + (long long)i * K * Nb;
            mc.C = py + (long long)i * M * Nb;
            if (M >= 32 && ypool_cpu_count() > 1)
                yparallel_for(M, 4, matmul_task, &mc);
            else
                matmul_task(&mc, 0, M);
        }
        return YOK;
    }

    yerr_set("MatMul 不支持该维度组合");
    return YERR_UNSUPPORTED;
}

/* ================= 算子名映射 ================= */

const char* k_op_names[] = {
    "Conv", "Mul", "Sigmoid", "Concat", "Add", "Sub", "Div", "Mod",
    "MatMul", "MaxPool", "Softmax", "Resize", "Slice", "Split", "Reshape",
    "Transpose", "Unsqueeze", "Flatten", "Gather", "GatherElements",
    "Shape", "Range", "Expand", "Tile", "Cast", "ConstantOfShape",
    "TopK", "ReduceMax", "Relu", "LeakyRelu", "Clip",
    "Silu",          /* 图优化产物：Sigmoid + Mul 融合，不是 ONNX 原生算子 */
    NULL
};

int yop_lookup(const char* name)
{
    if (!name) return -1;
    for (int i = 0; k_op_names[i]; i++)
        if (strcmp(k_op_names[i], name) == 0) return i;
    return -1;
}

/* ================= ConvTranspose（实验C：实现回来但仅桩场景） ================= */
typedef struct DeconvCtx {
    const float* px; const float* wsrc; const float* bsrc; float* py;
    int N, C, H, W, CO, OH, OW;
    int cin_g, cout_g, kh, kw;
    int sh, sw, ph0, pw0, dh, dw;
} DeconvCtx;

static void deconv_task(void* arg, int a, int b)
{
    DeconvCtx* c = (DeconvCtx*)arg;
    const int HW = c->H * c->W, OHW = c->OH * c->OW;
    for (int co = a; co < b; co++) {
        const int g   = (int)(co / c->cout_g);
        const int cog = (int)(co % c->cout_g);
        for (int n = 0; n < c->N; n++) {
            float* yo = c->py + ((long long)n * c->CO + co) * OHW;
            for (int cig = 0; cig < c->cin_g; cig++) {
                const int ci = g * c->cin_g + cig;
                const float* xi = c->px + ((long long)n * c->C + ci) * HW;
                const float* wk = c->wsrc
                    + ((long long)ci * c->cout_g + cog) * c->kh * c->kw;
                for (int h = 0; h < c->H; h++) {
                    const int oh0 = h * c->sh - c->ph0;
                    for (int x = 0; x < c->W; x++) {
                        const float v = xi[(long long)h * c->W + x];
                        if (v == 0.0f) continue;
                        const int ow0 = x * c->sw - c->pw0;
                        for (int u = 0; u < c->kh; u++) {
                            const int oh = oh0 + u * c->dh;
                            if (oh < 0 || oh >= c->OH) continue;
                            float* orow  = yo + (long long)oh * c->OW;
                            const float* wrow = wk + u * c->kw;
                            for (int t = 0; t < c->kw; t++) {
                                const int ow = ow0 + t * c->dw;
                                if (ow < 0 || ow >= c->OW) continue;
                                orow[ow] += v * wrow[t];
                            }
                        }
                    }
                }
            }
        }
    }
}

YStatus yop_conv_transpose(const YTensor* x, const YTensor* w, const YTensor* b,
                           YTensor* y, int group,
                           int ph0, int pw0, int ph1, int pw1,
                           int sh, int sw, int dh, int dw)
{
    if (!x || !w || !y || !y->data) return YERR_INVALID_ARG;
    if (x->ndim != 4 || w->ndim != 4 || y->ndim != 4) {
        yerr_set("ConvTranspose 仅支持 4 维张量");
        return YERR_UNSUPPORTED;
    }
    if (getenv("YDECV_DBG")) {
        printf("[deconv] x=[%d,%d,%d,%d] w=[%d,%d,%d,%d] y=[%d,%d,%d,%d] g=%d wnumel=%d expect=%d pads=%d,%d,%d,%d stride=%d,%d dil=%d,%d"
               ", x=%p w=%p y=%p\n",
               x->dims[0],x->dims[1],x->dims[2],x->dims[3],
               w->dims[0],w->dims[1],w->dims[2],w->dims[3],
               y->dims[0],y->dims[1],y->dims[2],y->dims[3],
               group, (int)w->numel, (x->dims[1]/group)*y->dims[1]*w->dims[2]*w->dims[3],
               ph0,pw0,ph1,pw1, sh,sw, dh,dw,
               (void*)x->data,(void*)w->data,(void*)y->data);
        (void)0;
    }
    if (group <= 0) group = 1;
    const int N = x->dims[0], C = x->dims[1], H = x->dims[2], W = x->dims[3];
    const int cin_g = w->dims[0], cout_g = w->dims[1];
    const int kh = w->dims[2], kw = w->dims[3];
    const int CO = y->dims[1], OH = y->dims[2], OW = y->dims[3];
    if (C != cin_g * group || CO != cout_g * group) {
        yerr_set("ConvTranspose 通道不匹配 in=%d g=%d w[0]=%d y[1]=%d",
                 C, group, cin_g, CO);
        return YERR_INVALID_ARG;
    }
    (void)ph1; (void)pw1;
    float* py = (float*)y->data;
    memset(py, 0, sizeof(float) * (size_t)N * CO * OH * OW);
    DeconvCtx base; memset(&base, 0, sizeof(base));
    base.px = (const float*)x->data; base.wsrc = (const float*)w->data;
    base.bsrc = b ? (const float*)b->data : NULL;
    base.py = py;
    base.N = N; base.C = C; base.H = H; base.W = W;
    base.CO = CO; base.OH = OH; base.OW = OW;
    base.cin_g = cin_g; base.cout_g = cout_g; base.kh = kh; base.kw = kw;
    base.sh = sh; base.sw = sw; base.ph0 = ph0; base.pw0 = pw0;
    base.dh = dh; base.dw = dw;
    const int ncpu = ypool_cpu_count();
    const int nthreads = (ncpu > 1) ? ncpu : 1;
    if (nthreads > 1 && CO >= nthreads * 2)
        yparallel_for(CO, 2, deconv_task, &base);
    else
        deconv_task(&base, 0, CO);
    if (base.bsrc) {
        const long long OHW = (long long)OH * OW;
        for (int n = 0; n < N; n++)
            for (int co = 0; co < CO; co++) {
                float* yo = py + ((long long)n * CO + co) * OHW;
                const float bv = base.bsrc[co];
                for (long long q = 0; q < OHW; q++) yo[q] += bv;
            }
    }
    return YOK;
}

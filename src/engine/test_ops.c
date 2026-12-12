/*
 * test_ops.c -- 算子正确性测试
 *
 * 全部用手算可验证的小例子，不依赖模型推理：
 *   1. 快速数学函数精度（对照标准值）
 *   2. GEMM / GEMM_NT
 *   3. Conv 三条路径（1x1 / 3x3 / depthwise）
 *   4. 广播逐元素
 *   5. Softmax 归一性
 *   6. 形状算子（transpose/concat/slice/split/gather）
 */
#include "yops.h"
#include "yfastmath.h"
#include "ymem.h"

#include <stdio.h>
#include <string.h>
#include <math.h>

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; printf("  [FAIL] %s\n", msg); } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    double _a = (double)(a), _b = (double)(b); \
    if (fabs(_a - _b) <= (tol)) { g_pass++; } \
    else { g_fail++; printf("  [FAIL] %s  实际=%.6f 期望=%.6f 差=%.2e\n", \
           msg, _a, _b, fabs(_a - _b)); } \
} while (0)

/* ================= 数学函数 ================= */

static void test_math(void)
{
    printf("[1] 快速数学函数\n");

    /* exp 精度：相对误差应 < 1e-5 */
    struct { float x, want; } ex[] = {
        { 0.0f,   1.0f },
        { 1.0f,   2.718281828f },
        { -1.0f,  0.367879441f },
        { 2.0f,   7.389056099f },
        { -2.0f,  0.135335283f },
        { 5.0f,   148.4131591f },
        { -5.0f,  0.006737947f },
        { 0.5f,   1.648721271f },
        { -0.5f,  0.606530660f },
    };
    for (int i = 0; i < (int)(sizeof(ex)/sizeof(ex[0])); i++) {
        float got = yf_exp(ex[i].x);
        double rel = fabs((double)got - ex[i].want) / (ex[i].want != 0 ? ex[i].want : 1);
        char buf[80];
        _snprintf_s(buf, sizeof(buf), _TRUNCATE, "exp(%.1f) 相对误差应<1e-5", ex[i].x);
        CHECK(rel < 1e-5, buf);
    }

    /* sigmoid 标准值 */
    struct { float x, want; } sg[] = {
        { 0.0f,  0.5f },
        { 1.0f,  0.731058579f },
        { -1.0f, 0.268941421f },
        { 2.0f,  0.880797078f },
        { -2.0f, 0.119202922f },
        { 10.0f, 0.999954600f },
        { -10.0f, 0.000045400f },
    };
    for (int i = 0; i < (int)(sizeof(sg)/sizeof(sg[0])); i++) {
        float got = yf_sigmoid(sg[i].x);
        char buf[80];
        _snprintf_s(buf, sizeof(buf), _TRUNCATE, "sigmoid(%.1f) 误差应<1e-5", sg[i].x);
        CHECK_NEAR(got, sg[i].want, 1e-5, buf);
    }

    /* 极端输入不得产生 NaN/Inf（上游曾在此炸掉全图） */
    float extremes[] = { -100.0f, -88.0f, -87.9f, 88.0f, 100.0f, 1e6f, -1e6f };
    int all_finite = 1;
    for (int i = 0; i < 7; i++) {
        float s = yf_sigmoid(extremes[i]);
        float e = yf_exp(extremes[i]);
        if (!(s == s) || !(e == e)) all_finite = 0;                   /* NaN 检查 */
        if (s > 1.000001f || s < -0.000001f) all_finite = 0;
    }
    CHECK(all_finite, "极端输入下 sigmoid/exp 不得出现 NaN 或越界");

    /* silu */
    CHECK_NEAR(yf_silu(0.0f), 0.0f, 1e-6, "silu(0)=0");
    CHECK_NEAR(yf_silu(1.0f), 0.731058579f, 1e-5, "silu(1)=0.731059");
}

/* ================= 三角函数与 OBB 几何（H1） =================
 *
 * OBB 解码依赖两件新东西，都必须有人造张量单测：
 *   1) yf_sin/yf_cos  自写多项式，不引 libm（VC98 静态链路的硬约束）
 *   2) yobb_corners_to_wh  旋转矩形的「两角点 → 中心/宽高」反解
 * 第 2 条不需要模型就能验证：按 ultralytics 的正变换造两个角点，
 * 再调库里那个反解函数还原，往返一致即证明公式与实现都对。
 */
static void test_trig_obb(void)
{
    printf("[10] 三角函数与 OBB 几何\n");

    /* 1) 标准值：手算可验证，不依赖 libm */
    struct { float x, s, c; } tc[] = {
        {  0.0f,        0.0f,        1.0f },
        {  1.57079633f, 1.0f,        0.0f },
        {  3.14159265f, 0.0f,       -1.0f },
        { -1.57079633f,-1.0f,        0.0f },
        {  0.78539816f, 0.70710678f, 0.70710678f },
        { -0.78539816f,-0.70710678f, 0.70710678f },
    };
    for (int i = 0; i < (int)(sizeof(tc)/sizeof(tc[0])); i++) {
        float s = 0, c = 0;
        yf_sincos(tc[i].x, &s, &c);
        char buf[96];
        _snprintf_s(buf, sizeof(buf), _TRUNCATE, "sin(%.4f) 误差应<1e-5", tc[i].x);
        CHECK_NEAR(s, tc[i].s, 1e-5, buf);
        _snprintf_s(buf, sizeof(buf), _TRUNCATE, "cos(%.4f) 误差应<1e-5", tc[i].x);
        CHECK_NEAR(c, tc[i].c, 1e-5, buf);
    }

    /* 2) 恒等式 sin^2+cos^2=1，按 0.5 度步长扫满 OBB 的实际值域 */
    int ident_ok = 1;
    for (int k = -180; k <= 180; k += 1) {
        float x = (float)k * 3.14159265f / 180.0f;
        float s = 0, c = 0;
        yf_sincos(x, &s, &c);
        if (fabs((double)s * s + (double)c * c - 1.0) > 1e-5) ident_ok = 0;
    }
    CHECK(ident_ok, "sin^2+cos^2 应恒为 1（-180~180 度，1 度步长）");

    /* 3) 极端角度不得出 NaN：角度来自模型输出，可能越界 */
    float ex[] = { 0.0f, 100.0f, -100.0f, 1e6f, -1e6f, 1e9f, -1e9f };
    int finite_ok = 1;
    for (int i = 0; i < (int)(sizeof(ex)/sizeof(ex[0])); i++) {
        float s = 0, c = 0;
        yf_sincos(ex[i], &s, &c);
        if (!(s == s) || !(c == c)) finite_ok = 0;
        if (s > 1.000001f || s < -1.000001f) finite_ok = 0;
        if (c > 1.000001f || c < -1.000001f) finite_ok = 0;
    }
    CHECK(finite_ok, "极端角度下 sin/cos 不得出现 NaN 或越界");

    /* 4) 张量级 yop_cos/yop_sin：逐元素对照 yf_cos/yf_sin，形状不变 */
    {
        YTensor a, o;
        yt_init(&a); yt_init(&o);
        const int ad[1] = { 12 };
        CHECK(yt_alloc(&a, ad, 1, YT_F32) == YOK, "yop_cos/sin 输入张量分配");
        CHECK(yt_alloc(&o, ad, 1, YT_F32) == YOK, "yop_cos/sin 输出张量分配");
        for (int i = 0; i < 12; i++) ((float*)a.data)[i] = (float)(i - 6) * 0.25f;

        int ok = (yop_cos(&a, &o) == YOK);
        for (int i = 0; i < 12 && ok; i++)
            if (fabs((double)((float*)o.data)[i] - yf_cos(((float*)a.data)[i])) > 1e-6)
                ok = 0;
        CHECK(ok, "yop_cos 应与 yf_cos 逐元素一致");

        ok = (yop_sin(&a, &o) == YOK);
        for (int i = 0; i < 12 && ok; i++)
            if (fabs((double)((float*)o.data)[i] - yf_sin(((float*)a.data)[i])) > 1e-6)
                ok = 0;
        CHECK(ok, "yop_sin 应与 yf_sin 逐元素一致");

        yt_free(&a); yt_free(&o);
    }

    /* 5) OBB 往返：正变换造角点 → 调库里的反解 → 应还原 w/h/cx/cy */
    struct { float w, h, ang; } box[] = {
        { 100.0f,  50.0f,  0.0f },
        { 100.0f,  50.0f,  0.78539816f },
        {  32.0f,  64.0f, -1.04719755f },
        { 200.0f,  10.0f,  1.57079633f },
        {  10.0f, 200.0f, -1.57079633f },
        {  77.0f,  23.0f,  0.3f },
    };
    int rt_ok = 1;
    double worst_w = 0, worst_h = 0;
    for (int i = 0; i < (int)(sizeof(box)/sizeof(box[0])); i++) {
        float w = box[i].w, h = box[i].h, ang = box[i].ang;
        float cxp = 123.0f, cyp = 45.0f;
        float sa = 0, ca = 0;
        yf_sincos(ang, &sa, &ca);
        /* 正变换（ultralytics 语义）：中心 +/- 旋转后的半宽高 */
        float hx = (w * 0.5f) * ca - (h * 0.5f) * sa;
        float hy = (w * 0.5f) * sa + (h * 0.5f) * ca;
        float x1 = cxp + hx, y1 = cyp + hy;
        float x2 = cxp - hx, y2 = cyp - hy;
        /* 反解：库里那个函数 */
        float gcx = 0, gcy = 0, gw = 0, gh = 0;
        yobb_corners_to_wh(x1, y1, x2, y2, ang, &gcx, &gcy, &gw, &gh);
        double dw = fabs((double)gw - w), dh = fabs((double)gh - h);
        double dc = fabs((double)gcx - cxp) + fabs((double)gcy - cyp);
        if (dw > 1e-3 || dh > 1e-3 || dc > 1e-3) rt_ok = 0;
        if (dw > worst_w) worst_w = dw;
        if (dh > worst_h) worst_h = dh;
    }
    CHECK(rt_ok, "OBB 两角点往返应还原宽高与中心（误差<1e-3）");

    /* 6) 角度不影响尺寸：同一个框转任意角度，还原出来的 w/h 必须不变 */
    int inv_ok = 1;
    for (int k = -90; k <= 90; k += 5) {
        float ang = (float)k * 3.14159265f / 180.0f;
        float w = 120.0f, h = 40.0f;
        float sa = 0, ca = 0;
        yf_sincos(ang, &sa, &ca);
        float hx = (w * 0.5f) * ca - (h * 0.5f) * sa;
        float hy = (w * 0.5f) * sa + (h * 0.5f) * ca;
        float gw = 0, gh = 0;
        yobb_corners_to_wh(10.0f + hx, 20.0f + hy, 10.0f - hx, 20.0f - hy,
                           ang, NULL, NULL, &gw, &gh);
        if (fabs((double)gw - w) > 1e-3 || fabs((double)gh - h) > 1e-3) inv_ok = 0;
    }
    CHECK(inv_ok, "旋转不变性：任意角度还原出的宽高应与角度无关");
}

/* ================= GEMM ================= */

static void test_gemm(void)
{
    printf("[2] GEMM\n");

    /* A = [2,3], B = [3,2] → C = [2,2]
       A = [[1,2,3],
            [4,5,6]]
       B = [[1,2],
            [3,4],
            [5,6]]
       C = [[1*1+2*3+3*5, 1*2+2*4+3*6], = [22, 28]
            [4*1+5*3+6*5, 4*2+5*4+6*6]]   [49, 64]
    */
    float A[6] = { 1,2,3, 4,5,6 };
    float B[6] = { 1,2, 3,4, 5,6 };
    float C[4] = { 0 };

    ygemm(2, 2, 3, A, B, C);
    CHECK_NEAR(C[0], 22, 1e-6, "GEMM C[0][0]=22");
    CHECK_NEAR(C[1], 28, 1e-6, "GEMM C[0][1]=28");
    CHECK_NEAR(C[2], 49, 1e-6, "GEMM C[1][0]=49");
    CHECK_NEAR(C[3], 64, 1e-6, "GEMM C[1][1]=64");

    /* GEMM_NT：B 为 [N,K]，这里 Bt = B 的转置 = [[1,3,5],[2,4,6]]
       C = A * Bt^T 与上面结果相同 */
    float Bt[6] = { 1,3,5, 2,4,6 };
    float C2[4] = { 0 };
    ygemm_nt(2, 2, 3, A, Bt, C2);
    CHECK_NEAR(C2[0], 22, 1e-6, "GEMM_NT C[0][0]=22");
    CHECK_NEAR(C2[3], 64, 1e-6, "GEMM_NT C[1][1]=64");

    /* 较大规模自检：A全1 [64,64] × B全1 [64,64] = 全64 */
    enum { N = 64 };
    float* pa = (float*)yalloc(sizeof(float) * N * N);
    float* pb = (float*)yalloc(sizeof(float) * N * N);
    float* pc = (float*)yalloc(sizeof(float) * N * N);
    if (pa && pb && pc) {
        for (int i = 0; i < N*N; i++) { pa[i] = 1.0f; pb[i] = 1.0f; }
        ygemm(N, N, N, pa, pb, pc);
        int ok = 1;
        for (int i = 0; i < N*N; i++) if (fabs(pc[i] - 64.0f) > 1e-4f) { ok = 0; break; }
        CHECK(ok, "64x64 全1矩阵乘应得全64");
    }
    if (pa) yfree(pa, sizeof(float)*N*N);
    if (pb) yfree(pb, sizeof(float)*N*N);
    if (pc) yfree(pc, sizeof(float)*N*N);
}

/* ================= Conv ================= */

static void test_conv(void)
{
    printf("[3] Conv\n");

    /* --- 1x1 卷积（快路径）：输入 1x1x2x2 = [1,2,3,4]，权重 [1,1,1,1]=2 → 输出 [2,4,6,8] --- */
    {
        YTensor x, w, y;
        yt_init(&x); yt_init(&w); yt_init(&y);
        const int xd[4] = {1,1,2,2};
        const int wd[4] = {1,1,1,1};
        const int yd[4] = {1,1,2,2};
        yt_alloc(&x, xd, 4, YT_F32);
        yt_alloc(&w, wd, 4, YT_F32);
        yt_alloc(&y, yd, 4, YT_F32);

        float* xp = (float*)x.data; xp[0]=1; xp[1]=2; xp[2]=3; xp[3]=4;
        ((float*)w.data)[0] = 2.0f;

        CHECK(yop_conv(&x, &w, NULL, &y, 1, 0,0, 1,1, 1,1) == YOK, "1x1 conv 执行成功");
        float* yp = (float*)y.data;
        CHECK_NEAR(yp[0], 2, 1e-6, "1x1 conv 输出[0]=2");
        CHECK_NEAR(yp[1], 4, 1e-6, "1x1 conv 输出[1]=4");
        CHECK_NEAR(yp[2], 6, 1e-6, "1x1 conv 输出[2]=6");
        CHECK_NEAR(yp[3], 8, 1e-6, "1x1 conv 输出[3]=8");

        yt_free(&x); yt_free(&w); yt_free(&y);
    }

    /* --- depthwise 3x3：输入 1x1x3x3 全1，权重全1 → 中心输出=9 --- */
    {
        YTensor x, w, y;
        yt_init(&x); yt_init(&w); yt_init(&y);
        const int xd[4] = {1,1,3,3};
        const int wd[4] = {1,1,3,3};
        const int yd[4] = {1,1,1,1};
        yt_alloc(&x, xd, 4, YT_F32);
        yt_alloc(&w, wd, 4, YT_F32);
        yt_alloc(&y, yd, 4, YT_F32);

        for (int i = 0; i < 9; i++) ((float*)x.data)[i] = 1.0f;
        for (int i = 0; i < 9; i++) ((float*)w.data)[i] = 1.0f;

        CHECK(yop_conv(&x, &w, NULL, &y, 1, 0,0, 1,1, 1,1) == YOK, "depthwise 执行成功");
        CHECK_NEAR(((float*)y.data)[0], 9, 1e-6, "3x3 全1卷积中心=9");

        yt_free(&x); yt_free(&w); yt_free(&y);
    }

    /* --- 带 pad 的 3x3：输入 1x1x2x2 全1，pad=1，输出 2x2，角落=4 --- */
    {
        YTensor x, w, y;
        yt_init(&x); yt_init(&w); yt_init(&y);
        const int xd[4] = {1,1,2,2};
        const int wd[4] = {1,1,3,3};
        const int yd[4] = {1,1,2,2};
        yt_alloc(&x, xd, 4, YT_F32);
        yt_alloc(&w, wd, 4, YT_F32);
        yt_alloc(&y, yd, 4, YT_F32);

        for (int i = 0; i < 4; i++) ((float*)x.data)[i] = 1.0f;
        for (int i = 0; i < 9; i++) ((float*)w.data)[i] = 1.0f;

        CHECK(yop_conv(&x, &w, NULL, &y, 1, 1,1, 1,1, 1,1) == YOK, "pad 卷积执行成功");
        CHECK_NEAR(((float*)y.data)[0], 4, 1e-6, "pad=1 时左上角覆盖4个输入");

        yt_free(&x); yt_free(&w); yt_free(&y);
    }

    /* --- 多通道 + bias（im2col 路径）：2 通道输入全1，权重全1 → 输出=18+5=23 --- */
    {
        YTensor x, w, b, y;
        yt_init(&x); yt_init(&w); yt_init(&b); yt_init(&y);
        const int xd[4] = {1,2,3,3};
        const int wd[4] = {1,2,3,3};
        const int yd[4] = {1,1,1,1};
        const int bd[1] = {1};
        yt_alloc(&x, xd, 4, YT_F32);
        yt_alloc(&w, wd, 4, YT_F32);
        yt_alloc(&y, yd, 4, YT_F32);
        yt_alloc(&b, bd, 1, YT_F32);

        for (int i = 0; i < 18; i++) ((float*)x.data)[i] = 1.0f;
        for (int i = 0; i < 18; i++) ((float*)w.data)[i] = 1.0f;
        ((float*)b.data)[0] = 5.0f;

        CHECK(yop_conv(&x, &w, &b, &y, 1, 0,0, 1,1, 1,1) == YOK, "多通道卷积执行成功");
        CHECK_NEAR(((float*)y.data)[0], 23, 1e-6, "2通道3x3全1 + bias5 = 23");

        yt_free(&x); yt_free(&w); yt_free(&b); yt_free(&y);
    }
}

/* ================= 广播元素级 ================= */

static void test_ew(void)
{
    printf("[4] 广播元素级\n");

    YTensor a, b, y;
    yt_init(&a); yt_init(&b); yt_init(&y);

    /* a = [1,2,3,4] (1x1x2x2)，b 为标量 10 → y = [11,12,13,14] */
    {
        const int d[4] = {1,1,2,2};
        yt_alloc(&a, d, 4, YT_F32);
        yt_alloc(&b, d, 4, YT_F32);
        yt_alloc(&y, d, 4, YT_F32);
        for (int i = 0; i < 4; i++) ((float*)a.data)[i] = (float)(i+1);
        for (int i = 0; i < 4; i++) ((float*)b.data)[i] = 10.0f;

        CHECK(yop_add(&a, &b, &y) == YOK, "add 执行成功");
        CHECK_NEAR(((float*)y.data)[0], 11, 1e-6, "1+10=11");
        CHECK_NEAR(((float*)y.data)[3], 14, 1e-6, "4+10=14");

        /* mul 同形 */
        CHECK(yop_mul(&a, &b, &y) == YOK, "mul 执行成功");
        CHECK_NEAR(((float*)y.data)[0], 10, 1e-6, "1*10=10");
        CHECK_NEAR(((float*)y.data)[3], 40, 1e-6, "4*10=40");
    }

    /* 广播：[1,2,1,1] 与 [1,1,2,2] 相加 */
    {
        YTensor c, d2, o;
        yt_init(&c); yt_init(&d2); yt_init(&o);
        const int cd[4] = {1,2,1,1};
        const int dd[4] = {1,1,2,2};
        const int od[4] = {1,2,2,2};
        yt_alloc(&c, cd, 4, YT_F32);
        yt_alloc(&d2, dd, 4, YT_F32);
        yt_alloc(&o, od, 4, YT_F32);

        ((float*)c.data)[0] = 100.0f;   /* 通道0 偏置 */
        ((float*)c.data)[1] = 200.0f;   /* 通道1 偏置 */
        for (int i = 0; i < 4; i++) ((float*)d2.data)[i] = 1.0f;

        CHECK(yop_add(&c, &d2, &o) == YOK, "广播 add 执行成功");
        float* op = (float*)o.data;
        /* 布局 [1,2,2,2]：通道0 前4个=101，通道1 后4个=201 */
        CHECK_NEAR(op[0], 101, 1e-6, "广播: 通道0 = 1+100");
        CHECK_NEAR(op[3], 101, 1e-6, "广播: 通道0 末 = 1+100");
        CHECK_NEAR(op[4], 201, 1e-6, "广播: 通道1 = 1+200");
        CHECK_NEAR(op[7], 201, 1e-6, "广播: 通道1 末 = 1+200");

        yt_free(&c); yt_free(&d2); yt_free(&o);
    }

    yt_free(&a); yt_free(&b); yt_free(&y);
}

/* ================= Softmax ================= */

static void test_softmax(void)
{
    printf("[5] Softmax\n");

    YTensor x, y;
    yt_init(&x); yt_init(&y);
    const int d[2] = {2, 4};          /* 2 行，每行 4 个 */
    yt_alloc(&x, d, 2, YT_F32);
    yt_alloc(&y, d, 2, YT_F32);

    float* xp = (float*)x.data;
    for (int i = 0; i < 8; i++) xp[i] = (float)i * 0.5f;

    CHECK(yop_softmax(&x, &y, 1) == YOK, "softmax 执行成功");

    float* yp = (float*)y.data;
    for (int r = 0; r < 2; r++) {
        double sum = 0;
        for (int c = 0; c < 4; c++) sum += yp[r*4+c];
        char buf[64];
        _snprintf_s(buf, sizeof(buf), _TRUNCATE, "第%d行 softmax 求和应为1", r);
        CHECK_NEAR(sum, 1.0, 1e-5, buf);
    }
    /* 单调性：输入递增，输出也应递增 */
    CHECK(yp[0] < yp[1] && yp[1] < yp[2] && yp[2] < yp[3], "softmax 应保持单调");

    yt_free(&x); yt_free(&y);
}

/* ================= 形状算子 ================= */

static void test_shape_ops(void)
{
    printf("[6] 形状算子\n");

    /* --- Transpose [2,3] → [3,2] --- */
    {
        YTensor x, y;
        yt_init(&x); yt_init(&y);
        const int xd[2] = {2,3};
        const int yd[2] = {3,2};
        yt_alloc(&x, xd, 2, YT_F32);
        yt_alloc(&y, yd, 2, YT_F32);

        /* x = [[1,2,3],[4,5,6]] */
        for (int i = 0; i < 6; i++) ((float*)x.data)[i] = (float)(i+1);

        const int perm[2] = {1,0};
        CHECK(yop_transpose(&x, &y, perm, 2) == YOK, "transpose 执行成功");
        float* yp = (float*)y.data;
        /* 期望 [[1,4],[2,5],[3,6]] */
        CHECK_NEAR(yp[0], 1, 1e-6, "转置[0][0]=1");
        CHECK_NEAR(yp[1], 4, 1e-6, "转置[0][1]=4");
        CHECK_NEAR(yp[2], 2, 1e-6, "转置[1][0]=2");
        CHECK_NEAR(yp[5], 6, 1e-6, "转置[2][1]=6");

        yt_free(&x); yt_free(&y);
    }

    /* --- Concat 沿末维：[1,2] + [1,3] → [1,5] --- */
    {
        YTensor a, b, y;
        yt_init(&a); yt_init(&b); yt_init(&y);
        const int ad[2] = {1,2};
        const int bd[2] = {1,3};
        const int yd[2] = {1,5};
        yt_alloc(&a, ad, 2, YT_F32);
        yt_alloc(&b, bd, 2, YT_F32);
        yt_alloc(&y, yd, 2, YT_F32);

        ((float*)a.data)[0] = 1; ((float*)a.data)[1] = 2;
        ((float*)b.data)[0] = 3; ((float*)b.data)[1] = 4; ((float*)b.data)[2] = 5;

        const YTensor* xs[2] = { &a, &b };
        CHECK(yop_concat(xs, 2, &y, 1) == YOK, "concat 执行成功");
        float* yp = (float*)y.data;
        CHECK_NEAR(yp[0], 1, 1e-6, "concat[0]=1");
        CHECK_NEAR(yp[1], 2, 1e-6, "concat[1]=2");
        CHECK_NEAR(yp[2], 3, 1e-6, "concat[2]=3");
        CHECK_NEAR(yp[4], 5, 1e-6, "concat[4]=5");

        yt_free(&a); yt_free(&b); yt_free(&y);
    }

    /* --- F3：Concat 外侧维广播 [1,1,2] + [3,4,2] → [3,5,2] --- */
    {
        YTensor a, b, y;
        yt_init(&a); yt_init(&b); yt_init(&y);
        const int ad[3] = {1,1,2};
        const int bd[3] = {3,4,2};
        const int yd[3] = {3,5,2};
        yt_alloc(&a, ad, 3, YT_F32);
        yt_alloc(&b, bd, 3, YT_F32);
        yt_alloc(&y, yd, 3, YT_F32);

        /* 常量分量用互不相同的哨兵，正好对应 CLS token 合批的场景 */
        ((float*)a.data)[0] = 91; ((float*)a.data)[1] = 92;
        float* bp = (float*)b.data;
        for (int i = 0; i < 24; i++) bp[i] = (float)(i + 1);

        const YTensor* xs[2] = { &a, &b };
        CHECK(yop_concat(xs, 2, &y, 1) == YOK, "concat 广播执行成功");
        float* yp = (float*)y.data;

        /* 广播分量：每一批的第 0 个位置都必须是常量本身 */
        for (int n = 0; n < 3; n++) {
            CHECK_NEAR(yp[((n*5)+0)*2+0], 91, 1e-6, "concat 广播 [n][0][0]=91");
            CHECK_NEAR(yp[((n*5)+0)*2+1], 92, 1e-6, "concat 广播 [n][0][1]=92");
        }
        /* 非广播分量：逐位照搬 */
        int allok = 1;
        for (int n = 0; n < 3; n++)
            for (int k = 0; k < 4; k++)
                for (int c = 0; c < 2; c++)
                    if (yp[((n*5)+1+k)*2+c] != bp[(n*4+k)*2+c]) allok = 0;
        CHECK(allok, "concat 广播：激活分量逐位照搬");

        yt_free(&a); yt_free(&b); yt_free(&y);
    }

    /* --- F3：ReduceMean 归约末维 + keepdims=1 时，输出步长映射 --- */
    {
        YTensor x, y;
        yt_init(&x); yt_init(&y);
        const int xd[3] = {2,3,4};
        const int yd[3] = {2,3,1};
        yt_alloc(&x, xd, 3, YT_F32);
        yt_alloc(&y, yd, 3, YT_F32);

        float* xp = (float*)x.data;
        /* 两批喂完全一样的输入 —— 合批不该改变任何一批的结果 */
        for (int n = 0; n < 2; n++)
            for (int j = 0; j < 12; j++) xp[n*12+j] = (float)(j + 1);

        int64_t ax[1] = {2};
        CHECK(yop_reduce_mean(&x, &y, ax, 1, 1) == YOK, "reduce_mean 执行成功");
        float* yp = (float*)y.data;
        /* 手算：(4k+1 + 4k+2 + 4k+3 + 4k+4) / 4 */
        const float want[3] = { 2.5f, 6.5f, 10.5f };
        for (int n = 0; n < 2; n++)
            for (int j = 0; j < 3; j++)
                CHECK_NEAR(yp[n*3+j], want[j], 1e-5, "reduce_mean 批次独立");

        yt_free(&x); yt_free(&y);
    }

    /* --- Slice [0:3] of [5] --- */
    {
        YTensor x, y;
        yt_init(&x); yt_init(&y);
        const int xd[1] = {5};
        const int yd[1] = {3};
        yt_alloc(&x, xd, 1, YT_F32);
        yt_alloc(&y, yd, 1, YT_F32);
        for (int i = 0; i < 5; i++) ((float*)x.data)[i] = (float)(i+1);

        int64_t st[1] = {1}, en[1] = {4}, ax[1] = {0}, sp[1] = {1};
        CHECK(yop_slice(&x, &y, st, en, ax, sp, 1) == YOK, "slice 执行成功");
        float* yp = (float*)y.data;
        CHECK_NEAR(yp[0], 2, 1e-6, "slice[0]=2");
        CHECK_NEAR(yp[2], 4, 1e-6, "slice[2]=4");

        yt_free(&x); yt_free(&y);
    }

    /* --- Split [6] → 2 份 [3] --- */
    {
        YTensor x, y0, y1;
        yt_init(&x); yt_init(&y0); yt_init(&y1);
        const int xd[1] = {6};
        const int yd[1] = {3};
        yt_alloc(&x, xd, 1, YT_F32);
        yt_alloc(&y0, yd, 1, YT_F32);
        yt_alloc(&y1, yd, 1, YT_F32);
        for (int i = 0; i < 6; i++) ((float*)x.data)[i] = (float)(i+1);

        YTensor* outs[2] = { &y0, &y1 };
        CHECK(yop_split(&x, outs, 2, 0) == YOK, "split 执行成功");
        CHECK_NEAR(((float*)y0.data)[0], 1, 1e-6, "split 前半首=1");
        CHECK_NEAR(((float*)y1.data)[0], 4, 1e-6, "split 后半首=4");

        yt_free(&x); yt_free(&y0); yt_free(&y1);
    }

    /* --- Gather --- */
    {
        YTensor x, idx, y;
        yt_init(&x); yt_init(&idx); yt_init(&y);
        const int xd[1] = {4};
        const int id[1] = {2};
        const int yd[1] = {2};
        yt_alloc(&x, xd, 1, YT_F32);
        yt_alloc(&idx, id, 1, YT_I64);
        yt_alloc(&y, yd, 1, YT_F32);
        for (int i = 0; i < 4; i++) ((float*)x.data)[i] = (float)(i*10);
        ((int64_t*)idx.data)[0] = 0;
        ((int64_t*)idx.data)[1] = 3;

        CHECK(yop_gather(&x, &idx, &y, 0) == YOK, "gather 执行成功");
        CHECK_NEAR(((float*)y.data)[0], 0, 1e-6, "gather[0]=x[0]=0");
        CHECK_NEAR(((float*)y.data)[1], 30, 1e-6, "gather[1]=x[3]=30");

        yt_free(&x); yt_free(&idx); yt_free(&y);
    }
}

/* ================= 池化与缩放 ================= */

static void test_pool_resize(void)
{
    printf("[7] 池化与缩放\n");

    /* MaxPool 2x2 stride2：4x4 → 2x2 */
    {
        YTensor x, y;
        yt_init(&x); yt_init(&y);
        const int xd[4] = {1,1,4,4};
        const int yd[4] = {1,1,2,2};
        yt_alloc(&x, xd, 4, YT_F32);
        yt_alloc(&y, yd, 4, YT_F32);

        float* xp = (float*)x.data;
        for (int i = 0; i < 16; i++) xp[i] = (float)i;   /* 0..15 */

        CHECK(yop_maxpool(&x, &y, 2,2, 2,2, 0,0) == YOK, "maxpool 执行成功");
        float* yp = (float*)y.data;
        CHECK_NEAR(yp[0], 5,  1e-6, "maxpool 左上块最大=5");
        CHECK_NEAR(yp[1], 7,  1e-6, "maxpool 右上块最大=7");
        CHECK_NEAR(yp[2], 13, 1e-6, "maxpool 左下块最大=13");
        CHECK_NEAR(yp[3], 15, 1e-6, "maxpool 右下块最大=15");

        yt_free(&x); yt_free(&y);
    }

    /* Resize 最近邻 2x 放大：2x2 → 4x4，每值重复 4 次 */
    {
        YTensor x, y;
        yt_init(&x); yt_init(&y);
        const int xd[4] = {1,1,2,2};
        const int yd[4] = {1,1,4,4};
        yt_alloc(&x, xd, 4, YT_F32);
        yt_alloc(&y, yd, 4, YT_F32);

        float* xp = (float*)x.data;
        xp[0]=1; xp[1]=2; xp[2]=3; xp[3]=4;

        CHECK(yop_resize(&x, &y, 0) == YOK, "resize 执行成功");
        float* yp = (float*)y.data;
        CHECK_NEAR(yp[0], 1, 1e-6, "resize[0][0]=1");
        CHECK_NEAR(yp[1], 1, 1e-6, "resize[0][1]=1 (2x放大)");
        CHECK_NEAR(yp[2], 2, 1e-6, "resize[0][2]=2");
        CHECK_NEAR(yp[15], 4, 1e-6, "resize[3][3]=4");

        yt_free(&x); yt_free(&y);
    }
}

/* ================= 张量基础 ================= */

static void test_tensor(void)
{
    printf("[8] 张量基础\n");

    YTensor t;
    yt_init(&t);
    const int d[4] = {2,3,4,5};
    CHECK(yt_alloc(&t, d, 4, YT_F32) == YOK, "张量分配应成功");
    CHECK(t.numel == 120, "元素数应为 2*3*4*5=120");
    CHECK(t.strides[0] == 60 && t.strides[1] == 20 && t.strides[2] == 5 && t.strides[3] == 1,
          "步长应为 [60,20,5,1]");

    /* reshape 到 [120] 与 [2,60] 应都成功 */
    const int r1[1] = {120};
    CHECK(yt_reshape(&t, r1, 1) == YOK, "reshape [120] 应成功");
    const int r2[2] = {2,60};
    CHECK(yt_reshape(&t, r2, 2) == YOK, "reshape [2,60] 应成功");
    /* -1 推断 */
    const int r3[2] = {-1, 40};
    CHECK(yt_reshape(&t, r3, 2) == YOK && t.dims[0] == 3, "reshape [-1,40] 应推断出 3");
    /* 不匹配应失败 */
    const int r4[2] = {7, 7};
    CHECK(yt_reshape(&t, r4, 2) != YOK, "元素数不匹配的 reshape 应失败");

    /* 复用：同形状再分配不应改变指针 */
    void* p1 = t.data;
    const int r5[2] = {3, 40};
    yt_alloc(&t, r5, 2, YT_F32);
    CHECK(t.data == p1, "同形状重复分配应复用缓冲");

    yt_free(&t);
    CHECK(t.data == NULL && t.numel == 0, "释放后应清零");
}

int main(void)
{
    printf("========================================\n");
    printf(" 算子正确性测试\n");
    printf(" SIMD: %s\n", ysimd_name());
    printf("========================================\n\n");

    test_math();
    test_gemm();
    test_conv();
    test_ew();
    test_softmax();
    test_shape_ops();
    test_pool_resize();
    test_tensor();
    test_trig_obb();

    /*
     * 卷积的 im2col 工作区是模块级常驻缓冲（按需增长、永不缩小），
     * 属于性能设计的一部分，不是泄漏。测试结束前显式释放，
     * 才能让下面的「零残留」断言只检验真正的临时分配。
     */
    yconv_release_workspace();

    printf("\n========================================\n");
    printf(" 内存: live=%u  peak=%.2f MB\n",
           (unsigned)ymem_live_bytes(), ymem_peak_bytes() / 1048576.0);
    printf(" 通过 %d / 失败 %d\n", g_pass, g_fail);
    CHECK(ymem_live_bytes() == 0, "测试结束应无残留内存");
    printf("========================================\n");

    return g_fail == 0 ? 0 : 1;
}

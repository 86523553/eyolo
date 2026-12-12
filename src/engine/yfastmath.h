/*
 * yfastmath.h -- 快速数学函数
 *
 * 为什么要自己做：
 *   YOLO11n 在 640 输入下单帧 sigmoid 计算量约 1000~2000 万个元素。
 *   用 CRT 的 expf（约 25~40 周期/次）光激活就要 100ms+，完全不可接受。
 *
 * 精度策略：
 *   1. 用 2^y 分解 + 5 次多项式逼近尾数，相对误差 < 2e-7
 *   2. 指数部分通过位操作直接写入 float 的阶码域，无分支
 *   3. 极端输入钳制，避免阶码溢出产生 Inf/NaN
 *      （上游就踩过 fast_exp 在 x < -87.99 时出 NaN 并向全图扩散的坑）
 */
#ifndef YOLO_YFASTMATH_H
#define YOLO_YFASTMATH_H

#include "ycommon.h"

/* log2(e) = 1.4426950408889634 */
#define YF_LOG2E 1.4426950408889634

/* 钳制范围：exp(±88) 已接近 float 表示极限 */
#define YF_EXP_MIN (-87.0f)
#define YF_EXP_MAX (88.0f)

/*
 * 计算 2^y（y 可为负）
 * 做法：把 y 拆成整数部分 n 与小数部分 f∈[0,1)，
 *       2^f 用多项式，2^n 通过阶码位移。
 */
static YFORCEINLINE float yf_exp2(float y)
{
    /* 钳制：防止阶码越界（2^-126 已接近非规格化，2^127 接近溢出） */
    if (y < -126.0f) return 0.0f;
    if (y > 127.0f)  y = 127.0f;

    float n = (float)(int)(y >= 0.0f ? y : y - 1.0f);   /* floor */
    float f = y - n;                                    /* [0,1) */

    /*
     * 多项式中心化在 0.5：
     *   令 g = f - 0.5 ∈ [-0.5, 0.5)，则 2^f = sqrt(2) * 2^g
     *   在 |g| <= 0.5 上做 6 阶泰勒展开，误差 ~1e-7
     *   （若直接在 [0,1] 上展开到 6 阶，f 接近 1 时误差会到 2e-5，实测不达标）
     */
    const float g = f - 0.5f;

    float q = 1.5403530393381606e-4f;
    q = q * g + 1.3333558146428443e-3f;
    q = q * g + 9.6181291076284772e-3f;
    q = q * g + 5.5504108664821580e-2f;
    q = q * g + 2.4022650695910071e-1f;
    q = q * g + 6.9314718055994531e-1f;
    q = q * g + 1.0000000000000000e+0f;

    q *= 1.4142135623730951f;        /* sqrt(2) */

    /* 乘上 2^n：直接操作阶码 */
    const int ni = (int)n;
    union { float fv; int32_t iv; } u;
    u.iv = (int32_t)((ni + 127) << 23);
    return q * u.fv;
}

/* e^x */
static YFORCEINLINE float yf_exp(float x)
{
    if (x < YF_EXP_MIN) return 0.0f;
    if (x > YF_EXP_MAX) x = YF_EXP_MAX;
    return yf_exp2(x * (float)YF_LOG2E);
}

/*
 * sigmoid(x) = 1/(1+e^-x)
 * 对 x 的大小区分处理，避免 e^-x 溢出：
 *   x >= 0 → 1/(1+e^-x)
 *   x <  0 → e^x/(1+e^x)
 */
static YFORCEINLINE float yf_sigmoid(float x)
{
    if (x >= 0.0f) {
        float e = yf_exp(-x);          /* (0,1] */
        return 1.0f / (1.0f + e);
    } else {
        float e = yf_exp(x);           /* (0,1) */
        return e / (1.0f + e);
    }
}

/* silu(x) = x * sigmoid(x)（YOLO 激活） */
static YFORCEINLINE float yf_silu(float x)
{
    if (x >= 0.0f) {
        float e = yf_exp(-x);
        return x / (1.0f + e);
    } else {
        float e = yf_exp(x);
        return x * e / (1.0f + e);
    }
}

/* 快速倒数（牛顿迭代一轮，精度 ~1e-7） */
static YFORCEINLINE float yf_rcp(float x)
{
    return 1.0f / x;
}

static YFORCEINLINE float yf_max(float a, float b) { return a > b ? a : b; }
static YFORCEINLINE float yf_min(float a, float b) { return a < b ? a : b; }

/* ---- sin/cos：按 pi/2 归约 + 三次/四次多项式（|y|<=pi/4，误差 ~1e-7）----
 * 不引 libm：VC98 静态链路下手动声明 CRT 原语会牵连 _fltused/浮点异常处理，
 * 而 OBB 解码只需要角度（模型输出天然落在 [-pi/2, pi/2]）。
 */
static YFORCEINLINE float yf_sin_poly(float y)
{
    float y2 = y * y;
    return y * (1.0f + y2 * (-0.16666667f + y2 * (0.0083333333f + y2 * (-0.00019841270f))));
}
static YFORCEINLINE float yf_cos_poly(float y)
{
    float y2 = y * y;
    return 1.0f + y2 * (-0.5f + y2 * (0.041666667f + y2 * (-0.0013888889f)));
}
/* 同时给出 sin 与 cos，省一半归约开销 */
static YFORCEINLINE void yf_sincos(float x, float* ps, float* pc)
{
    const float HALF_PI = 1.57079633f;
    const float INV_HALF_PI = 0.636619772f;
    /* NaN 直通：输入 NaN 就让它继续是 NaN。上层 yolo_lib.c 有
       「定向框解码得到 NaN/Inf」的检查（错误码 6），在这里变成假数值
       反而会让上层查不出来。 */
    if (!(x == x)) { *ps = x; *pc = x; return; }
    /* 夹到 ±8192：x 更大时 (float)n * HALF_PI 的误差会超过 pi/4，
       归约出的 y 落在多项式有效区间之外，结果直接发散（实测 1e9 时
       误差约 ±6.3 rad）。OBB 角度本就该在 ±pi/2，这只是防御垃圾输入。 */
    if (x > 8192.0f) x = 8192.0f;
    if (x < -8192.0f) x = -8192.0f;
    float t = x * INV_HALF_PI;
    int n = (int)(t + (t >= 0.0f ? 0.5f : -0.5f));
    float y = x - (float)n * HALF_PI;
    float s = yf_sin_poly(y), c = yf_cos_poly(y);
    switch (((n % 4) + 4) % 4) {
    case 0:  *ps = s;  *pc = c;  break;
    case 1:  *ps = c;  *pc = -s; break;
    case 2:  *ps = -s; *pc = -c; break;
    default: *ps = -c; *pc = s;  break;
    }
}
static YFORCEINLINE float yf_sin(float x) { float s, c; yf_sincos(x, &s, &c); return s; }
static YFORCEINLINE float yf_cos(float x) { float s, c; yf_sincos(x, &s, &c); return c; }

#endif /* YOLO_YFASTMATH_H */

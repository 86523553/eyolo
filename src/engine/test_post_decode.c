/*
 * test_post_decode.c -- ypost_decode_chw_ex 的单元测试（F1a）
 *
 * 为什么必须写这个测试：
 *   分割/姿态/OBB 的检测头是 [4 + nc + extra, N]。
 *   原 ypost_decode_chw 的类别 argmax 循环上界是 nc，而 nc 曾被取成 ch-4，
 *   于是把尾部 extra（掩码系数/关键点/角度）也拉进类别竞争 ——
 *   实测 yolo11n-seg 解出 50 个"检出"：cls 全是 94（落在掩码系数区）、
 *   置信度 1.7~2.0（>1，非法）。
 *
 *   光看最终检出结果不足以证明修对了（可能只是阈值恰好没露馅）。
 *   本测试用【人造张量】直接验证三件事：
 *     1) 类别分数绝不越过 nc 区间（掩码系数再大也不能当类别）
 *     2) extra 系数被正确搬运，且排序/NMS 后仍与 dets 一一对应
 *     3) 纯检测布局（extra_dims=0）与原实现行为完全一致
 *
 * 用法：test_post_decode.exe
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include "ypost.h"

static int g_fail = 0;
static int g_total = 0;

static void check(const char* name, int ok, const char* detail)
{
    g_total++;
    if (!ok) g_fail++;
    printf("  %-46s %s%s%s\n", name, ok ? "OK" : "**FAIL**",
           detail && detail[0] ? "  " : "", detail ? detail : "");
}

static void checkf(const char* name, double got, double want, double tol)
{
    char buf[128];
    double d = got - want;
    if (d < 0) d = -d;
    snprintf(buf, sizeof(buf), "got=%.6f want=%.6f", got, want);
    check(name, d <= tol, buf);
}

/* 造一个 [channels, anchors] 的张量：channels = 4 + nc + extra */
static void fill(float* t, int channels, int anchors)
{
    memset(t, 0, (size_t)channels * anchors * sizeof(float));
}

int main(void)
{
    printf("=== test_post_decode (ypost_decode_chw_ex) ===\n");
    setvbuf(stdout, NULL, _IONBF, 0);

    const int NC = 4;      /* 用小类别数便于构造 */
    const int NM = 3;      /* 附加维数（模拟掩码系数） */
    const int CH = 4 + NC + NM;
    const int NA = 5;      /* 锚点数 */

    /* ------------------------------------------------------------------ *
     * 用例 1：掩码系数远大于类别分数时，类别绝不能被它污染
     * ------------------------------------------------------------------ */
    {
        float* t = (float*)malloc((size_t)CH * NA * sizeof(float));
        if (!t) { printf("[FAIL] 内存分配失败\n"); return 1; }
        fill(t, CH, NA);

        /* 锚点 0：类别 2 的分数 0.60，附加系数全 0.99（远大于类别分数） */
        t[(size_t)(4 + 2) * NA + 0] = 0.60f;
        for (int k = 0; k < NM; k++) t[(size_t)(4 + NC + k) * NA + 0] = 0.99f;
        /* 锚点 1：类别 0 的分数 0.80，附加系数全 0.95 */
        t[(size_t)(4 + 0) * NA + 1] = 0.80f;
        for (int k = 0; k < NM; k++) t[(size_t)(4 + NC + k) * NA + 1] = 0.95f;
        /* 锚点 2：全部很低（应被阈值滤掉） */
        t[(size_t)(4 + 1) * NA + 2] = 0.10f;

        YDet dets[8];
        float extra[8 * 8];
        int n = ypost_decode_chw_ex(t, CH, NA, NC, NM, 0.25f, 0.45f, 8, dets, extra);

        check("用例1 返回 2 个检出", n == 2, "");
        if (n == 2) {
            /* 按分数降序：锚点1(0.80) 在前，锚点0(0.60) 在后 */
            checkf("用例1 最高分=0.80（不是掩码系数 0.99）", dets[0].score, 0.80, 1e-6);
            check("用例1 最高分类=0", dets[0].cls == 0, "");
            checkf("用例1 次高分=0.60", dets[1].score, 0.60, 1e-6);
            check("用例1 次高分类=2", dets[1].cls == 2, "");
            check("用例1 分类都在 [0,nc) 内",
                  dets[0].cls < NC && dets[1].cls < NC, "");
        }

        /* 对照：按老做法 nc=ch-4（=NC+NM），掩码系数就会赢得 argmax。
           F1B2_ASSERT_FIXED: 真正的不变量是【类别索引逃逸出 [0,nc)】
           而不是"分数 > 1"—— 本合成张量的 extra 只有 0.99，达不到 1.0，
           用分数当判据会误判为"老解码没问题"。
           真实 yolo11n-seg 上的对应现象：cls=94（越界）、置信度 1.7~2.0。 */
        {
            YDet bad[8];
            int nb = ypost_decode_chw(t, CH, NA, CH - 4, 0.25f, 0.45f, 8, bad);
            check("用例1 对照：老解码类别索引逃逸出 [0,nc)",
                  nb > 0 && bad[0].cls >= NC, "");
            if (nb > 0) {
                char b[96];
                snprintf(b, sizeof(b), "老解码最高分=%.4f cls=%d (nc=%d)",
                         bad[0].score, bad[0].cls, NC);
                check("  （对照值，仅作说明）", 1, b);
            }
        }

        free(t);
    }

    /* ------------------------------------------------------------------ *
     * 用例 2：extra 系数随排序/NMS 正确搬运
     * ------------------------------------------------------------------ */
    {
        float* t = (float*)malloc((size_t)CH * NA * sizeof(float));
        if (!t) { printf("[FAIL] 内存分配失败\n"); return 1; }
        fill(t, CH, NA);

        /* 锚点 0：类别0 分数 0.50，extra = (1.0, 2.0, 3.0)
           锚点 1：类别0 分数 0.90，extra = (4.0, 5.0, 6.0)
           两者同类且框不重叠 -> 都应保留，排序后 锚点1 在前 */
        t[(size_t)(4 + 0) * NA + 0] = 0.50f;
        t[(size_t)(4 + 0) * NA + 1] = 0.90f;
        for (int k = 0; k < NM; k++) {
            t[(size_t)(4 + NC + k) * NA + 0] = 1.0f + (float)k;
            t[(size_t)(4 + NC + k) * NA + 1] = 4.0f + (float)k;
        }

        YDet dets[8];
        float extra[8 * 8];
        int n = ypost_decode_chw_ex(t, CH, NA, NC, NM, 0.25f, 0.45f, 8, dets, extra);
        check("用例2 返回 2 个检出", n == 2, "");
        if (n == 2) {
            checkf("用例2 排序后首位分数=0.90", dets[0].score, 0.90, 1e-6);
            checkf("用例2 首位 extra[0]=4", extra[0], 4.0, 1e-6);
            checkf("用例2 首位 extra[1]=5", extra[1], 5.0, 1e-6);
            checkf("用例2 首位 extra[2]=6", extra[2], 6.0, 1e-6);
            checkf("用例2 次位 extra[0]=1", extra[NM + 0], 1.0, 1e-6);
            checkf("用例2 次位 extra[2]=3", extra[NM + 2], 3.0, 1e-6);
        }
        free(t);
    }

    /* ------------------------------------------------------------------ *
     * 用例 3：NMS 之后 extra 仍与 dets 对应
     * ------------------------------------------------------------------ */
    {
        float* t = (float*)malloc((size_t)CH * NA * sizeof(float));
        if (!t) { printf("[FAIL] 内存分配失败\n"); return 1; }
        fill(t, CH, NA);

        /* 锚点 0 与 锚点 1 同类、框几乎完全重叠 -> NMS 只留分数高的 */
        t[(size_t)(4 + 0) * NA + 0] = 0.90f;
        t[(size_t)(4 + 0) * NA + 1] = 0.70f;
        t[0 * NA + 0] = 100.0f; t[1 * NA + 0] = 100.0f;   /* cx */
        t[2 * NA + 0] = 40.0f;  t[3 * NA + 0] = 40.0f;    /* w,h */
        t[0 * NA + 1] = 102.0f; t[1 * NA + 1] = 100.0f;
        t[2 * NA + 1] = 40.0f;  t[3 * NA + 1] = 40.0f;
        for (int k = 0; k < NM; k++) {
            t[(size_t)(4 + NC + k) * NA + 0] = 7.0f + (float)k;
            t[(size_t)(4 + NC + k) * NA + 1] = 8.0f + (float)k;
        }

        YDet dets[8];
        float extra[8 * 8];
        int n = ypost_decode_chw_ex(t, CH, NA, NC, NM, 0.25f, 0.45f, 8, dets, extra);
        check("用例3 NMS 后只剩 1 个", n == 1, "");
        if (n == 1) {
            checkf("用例3 保留的是高分那个 extra[0]=7", extra[0], 7.0, 1e-6);
            checkf("用例3 保留的是高分那个 extra[2]=9", extra[2], 9.0, 1e-6);
        }
        free(t);
    }

    /* ------------------------------------------------------------------ *
     * 用例 4：纯检测布局（extra_dims=0）行为必须与原实现一致
     * ------------------------------------------------------------------ */
    {
        const int CH2 = 4 + NC;
        float* t = (float*)malloc((size_t)CH2 * NA * sizeof(float));
        if (!t) { printf("[FAIL] 内存分配失败\n"); return 1; }
        fill(t, CH2, NA);
        t[(size_t)(4 + 1) * NA + 0] = 0.70f;
        t[(size_t)(4 + 2) * NA + 1] = 0.60f;

        YDet a[8], b[8];
        int na = ypost_decode_chw(t, CH2, NA, NC, 0.25f, 0.45f, 8, a);
        int nb = ypost_decode_chw_ex(t, CH2, NA, NC, 0, 0.25f, 0.45f, 8, b, NULL);
        check("用例4 两种入口检出数一致", na == nb, "");
        int same = 1;
        for (int i = 0; i < na && i < nb; i++) {
            if (a[i].cls != b[i].cls) same = 0;
            if (fabs(a[i].score - b[i].score) > 1e-6f) same = 0;
            if (fabs(a[i].x1 - b[i].x1) > 1e-6f) same = 0;
        }
        check("用例4 两种入口检出内容一致", same, "");
        free(t);
    }

    /* ------------------------------------------------------------------ *
     * 用例 5：参数非法时必须返回 -1（而不是静默出结果）
     * ------------------------------------------------------------------ */
    {
        float t[64];
        YDet dets[8];
        memset(t, 0, sizeof(t));
        check("用例5 通道数不匹配返回 -1",
              ypost_decode_chw_ex(t, CH, NA, NC + 1, NM, 0.25f, 0.45f, 8, dets, NULL) == -1, "");
        check("用例5 extra_dims 为负返回 -1",
              ypost_decode_chw_ex(t, CH, NA, NC, -1, 0.25f, 0.45f, 8, dets, NULL) == -1, "");
        check("用例5 类别数为 0 返回 -1",
              ypost_decode_chw_ex(t, CH, NA, 0, NM, 0.25f, 0.45f, 8, dets, NULL) == -1, "");
    }

    printf("\n[RESULT] total=%d fail=%d -> %s\n",
           g_total, g_fail, g_fail ? "**FAILED**" : "ALL PASS");
    return g_fail ? 1 : 0;
}

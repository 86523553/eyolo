/*
 * test_detect.c -- 真实图片端到端检测测试
 *
 * 流程：载入模型 → 载入图片 → letterbox → 推理 → 解码/NMS → 还原坐标 → 打印
 * 用法：test_detect <model.onnx> <image> [类别数]
 */
#include "ymodel.h"
#include "ytensor.h"
#include "yimage.h"
#include "ypost.h"
#include "ycommon.h"
#include "ymem.h"
#include "ythread.h"    /* ypool_threads / ypool_cpu_count / ypool_set_threads */
#include "yavx2.h"      /* yavx2_ok —— 打印「AVX2 内核是否启用」 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_DET 300

int main(int argc, char** argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);

    if (argc < 3) {
        printf("用法: test_detect <model.onnx> <image> [类别数]\n");
        return 1;
    }

    /*
     * 先打印指令集判定结果。
     * 现场部署时这是第一手诊断信息：如果这里显示 SSE2，
     * 就说明 CPUID 判定没通过（或被 YOLO_NO_AVX2 关掉了），
     * 不用再怀疑"AVX2 优化没生效"。
     */
    printf(" CPU: %s\n", ysimd_name());
    printf(" AVX2 内核: %s（FMA3 %s）\n",
           yavx2_ok() ? "启用" : "未启用",
           ysimd_has_fma() ? "有" : "无");

    /* 线程数可用环境变量覆盖，便于 A/B 对拍 */
    {
        const char* th = getenv("YOLO_THREADS");
        if (th && th[0]) ypool_set_threads(atoi(th));
    }

    const char* model_path = argv[1];
    const char* img_path   = argv[2];
    int num_classes = (argc >= 4) ? atoi(argv[3]) : 80;
    const char* size_arg = (argc >= 5) ? argv[4] : NULL;   /* 形如 480x640 */

    printf("========================================\n");
    printf(" 真实图片检测测试\n");
    printf(" 模型: %s\n", model_path);
    printf(" 图片: %s\n", img_path);
    printf("========================================\n");

    /* ---------- 1. 载入模型 ---------- */
    YGraph* g = (YGraph*)yalloc(sizeof(YGraph));
    if (!g) { printf("图结构分配失败\n"); return 1; }

    YInt64 t0 = yqpc_ticks();
    YStatus st = ym_load(model_path, g);
    if (st != YOK && size_arg) {
        /* 动态导出的 attn reshape 常量按导出示例尺寸硬编码：
         * 换用指定输入尺寸重建（如 480x640）再试一次 */
        int rw = 0, rh = 0;
        if (sscanf(size_arg, "%dx%d", &rw, &rh) == 2 && rw > 0 && rh > 0) {
            st = ym_set_input_size(g, rw, rh);
            if (st != YOK) { printf("按 %dx%d 重建仍失败: %s\n", rw, rh, ylast_error()); return 1; }
            printf(" 按 %dx%d 重建成功\n", rw, rh);
        }
    }
    if (st != YOK) {
        printf("加载模型失败: %s\n", ylast_error());
        return 1;
    }
    printf(" 模型加载耗时: %.1f ms\n", (double)yqpc_us_since(t0) / 1000.0);
    ym_print_info(g);
    /* 线程池此时已由 ym_load 建好，这里打印才是真实值 */
    printf(" 推理线程数 = %d（逻辑核心 %d）\n", ypool_threads(), ypool_cpu_count());

    const int in_w = 640;
    const int in_h = 640;

    /* ---------- 2. 载入图片并预处理 ---------- */
    YImage img;
    st = yimg_load_file(img_path, &img);
    if (st != YOK) {
        printf("载入图片失败: %s\n", ylast_error());
        return 1;
    }
    printf("\n 原图尺寸: %d x %d\n", img.w, img.h);

    float* chw = (float*)yalloc((size_t)in_w * in_h * 3 * sizeof(float));
    if (!chw) { printf("预处理缓冲分配失败\n"); return 1; }

    YLetterbox lb;
    t0 = yqpc_ticks();
    st = yimg_to_chw(&img, in_w, in_h, chw, &lb);
    if (st != YOK) {
        printf("预处理失败: %s\n", ylast_error());
        return 1;
    }
    const double pre_ms = (double)yqpc_us_since(t0) / 1000.0;
    printf(" 预处理耗时: %.2f ms（缩放 %.4f，填充 %d,%d）\n",
           pre_ms, (double)lb.scale, lb.pad_x, lb.pad_y);

    /* ---------- 3. 推理 ---------- */
    YTensor out;
    yt_init(&out);

    t0 = yqpc_ticks();
    st = ym_forward(g, chw, &out);
    if (st != YOK) {
        printf("推理失败: %s\n", ylast_error());
        return 1;
    }
    const double infer_ms = (double)yqpc_us_since(t0) / 1000.0;
    yt_print_shape(&out, " 输出");
    printf(" 推理耗时: %.2f ms（含引擎内部分段 %.2f ms）\n",
           infer_ms, (double)ym_stage_us(g, 1) / 1000.0);

    /* 可选：把原始输出张量落盘，用于逐位对比改动前后的数值 */
    {
        const char* dp = getenv("YOLO_DUMP");
        if (dp && dp[0]) {
            FILE* f = fopen(dp, "wb");
            if (f) {
                fwrite(&out.numel, sizeof(int), 1, f);
                fwrite(out.data, sizeof(float), (size_t)out.numel, f);
                fclose(f);
                printf(" 输出已落盘: %s（%d 个 float）\n", dp, out.numel);
            }
        }
    }

    /* ---------- 4. 解码 + NMS ---------- */
    YDet* dets = (YDet*)yalloc(sizeof(YDet) * MAX_DET);
    if (!dets) { printf("结果缓冲分配失败\n"); return 1; }

    t0 = yqpc_ticks();
    int n = 0;

    if (out.ndim == 3 && out.dims[2] == 6) {
        /* v26 端到端：[1, 300, 6] */
        n = ypost_decode_e2e((const float*)out.data, out.dims[1], 0.25f, MAX_DET, dets);
        printf(" 格式: 端到端 NMS-free（%d 行 x 6 列）\n", out.dims[1]);
    } else if (out.ndim == 3) {
        /* v8/v11：[1, 4+类别数, 锚点] */
        const int ch = out.dims[1];
        const int na = out.dims[2];
        int nc = (num_classes > 0 && 4 + num_classes == ch) ? num_classes : (ch - 4);
        n = ypost_decode_chw((const float*)out.data, ch, na, nc, 0.25f, 0.45f, MAX_DET, dets);
        printf(" 格式: 需 NMS（%d 通道 = 4 框 + %d 类，%d 锚点）\n", ch, nc, na);
    } else {
        printf(" 未知输出形状\n");
        return 1;
    }

    const double post_ms = (double)yqpc_us_since(t0) / 1000.0;
    printf(" 后处理耗时: %.2f ms\n", post_ms);

    if (n < 0) { printf("解码失败: %s\n", ylast_error()); return 1; }

    /* ---------- 5. 还原坐标并打印 ---------- */
    for (int i = 0; i < n; i++) {
        float box[4] = { dets[i].x1, dets[i].y1, dets[i].x2, dets[i].y2 };
        yimg_unletterbox(box, 1, &lb);
        dets[i].x1 = box[0]; dets[i].y1 = box[1];
        dets[i].x2 = box[2]; dets[i].y2 = box[3];
    }

    printf("\n=== 检测结果（阈值 0.25，共 %d 个）===\n", n);
    const int show = (n < 20) ? n : 20;
    for (int i = 0; i < show; i++) {
        const YDet* d = &dets[i];
        printf("  #%-2d %-14s 置信度 %.4f  框 [%.1f, %.1f, %.1f, %.1f]  尺寸 %.1f x %.1f\n",
               i + 1, ypost_coco_name(d->cls), d->score,
               d->x1, d->y1, d->x2, d->y2,
               d->x2 - d->x1, d->y2 - d->y1);
    }

    printf("\n总耗时: 预处理 %.2f + 推理 %.2f + 后处理 %.2f = %.2f ms\n",
           pre_ms, infer_ms, post_ms, pre_ms + infer_ms + post_ms);
    printf("内存: live=%.2f MB peak=%.2f MB\n",
           (double)ymem_live_bytes() / 1048576.0, (double)ymem_peak_bytes() / 1048576.0);

    ym_print_profile();

    yfree(dets, sizeof(YDet) * MAX_DET);
    yfree(chw, (size_t)in_w * in_h * 3 * sizeof(float));
    yt_free(&out);
    yimg_free(&img);
    ym_free(g);
    yfree(g, sizeof(YGraph));

    printf("\n结果: %s\n", (n > 0) ? "通过（检出目标）" : "通过（无目标，需换图验证）");
    return 0;
}

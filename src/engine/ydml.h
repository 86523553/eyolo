/*
 * ydml.h -- DirectML 推理后端（阶段 2 第三批）
 *
 * 职责：把建图后的 YGraph（CPU 侧 ONNX 解析 + 常量折叠 + 形状传播的结果）
 *       编译成 DirectML 算子序列，推理时全图在 GPU 上执行。
 *
 * 策略：
 *   - load 阶段仍走 ym_load（解析/折叠/形状传播都在 CPU 完成，权重零拷贝）；
 *   - ydml_create() 遍历活动节点逐个编译 DML 算子、上传权重常驻显存；
 *   - 任何算子超出白名单 / 编译失败 => ydml_create 返回 NULL，调用方静默回退 CPU；
 *   - 推理一次提交：上传输入 -> 逐算子 dispatch（全局 UAV 屏障）-> 读回输出。
 *
 * 依赖：ygpu（持有所属 D3D12/IDML 设备）；不直接链接 directml.lib（加载期零依赖）。
 */
#ifndef YOLO_YDML_H
#define YOLO_YDML_H

#ifdef __cplusplus
extern "C" {
#endif

#include "ymodel.h"

/* 编译图的 DML 执行上下文；失败返回 NULL（原因经 ydml_last_error 查询） */
void*  ydml_create(YGraph* g);
void   ydml_destroy(void* ctx);

/* 推理：返回 YOK 成功；失败时调用方应回退 CPU 路径 */
YStatus ydml_forward(void* ctx, YGraph* g, const float* input_chw, YTensor* out);

/* 输入尺寸变化后使 ctx 失效（下次 forward 前需重建；返回 1=已失效） */
int    ydml_invalidate(void* ctx, YGraph* g, int w, int h);

/* 最近一次错误文本（GBK，线程局部，只读） */
const char* ydml_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* YOLO_YDML_H */

/*
 * ybackend.h -- 推理后端抽象（阶段 2 第一步：文档 §12）
 *
 * 设计：
 *   - yolo_lib.c 只调用 yb_* 包装函数，不直接触碰 ym_*；
 *   - 后端实现（CPU / 将来的 DirectML）通过 yb_backend 结构注册，
 *     yb_set_backend() 切换；CPU 后端直接包装 ym_*（行为与抽象前完全一致）；
 *   - DML 后端挂接点已留好：实现 yb_backend_dml() 并调用 yb_set_backend() 即可，
 *     接口签名与 YGraph 元数据兼容（DML 后端需在其内部维护算子图与 GPU 资源）。
 */
#ifndef YOLO_YBACKEND_H
#define YOLO_YBACKEND_H

#include "ymodel.h"

typedef struct YbBackend {
    const char* name;                 /* "cpu" / "dml" */
    /* 生命周期 */
    YStatus (*load_model)(const char* path, YGraph* g);
    YStatus (*load_model_memory)(const void* data, size_t size, YGraph* g);
    void     (*free_model)(YGraph* g);
    YStatus (*set_input_size)(YGraph* g, int w, int h);
    /* 推理 */
    YStatus (*forward)(YGraph* g, const float* input_chw, YTensor* out);
    int      (*node_count)(const YGraph* g);
    /*
     * 多输出推理（可选能力，2026-10-22 新增）。
     * 为 NULL 表示该后端只能产单输出；此时 yb_forward_multi 会在
     * max_outs>1 的情况下自动落到 CPU 后端，而不是静默只拷第 0 个。
     * 之所以写成可选指针：DML 后端的显存池与回读是按单输出写死的，
     * 硬塞多输出要么漏拷要么崩，不如显式声明"不支持"再安全降级。
     */
    YStatus (*forward_multi)(YGraph* g, const float* input_chw,
                             YTensor* outs, int max_outs, int* n_out);
} YbBackend;

/* ---------- 面向接口层的包装（按当前激活后端分派） ---------- */
void        yb_init(void);                                  /* 默认 CPU；幂等 */
const char* yb_name(void);
YAPI int yb_is_gpu(void);
void        yb_set_backend(const YbBackend* b);             /* 切换后端（切换前由调用方释放旧模型） */
const YbBackend* yb_cpu_backend(void);
const YbBackend* yb_dml_backend(void);   /* 实验性 DirectML 后端（失败自动回退 CPU）*/

YStatus yb_load_model(const char* path, YGraph* g);
YStatus yb_load_model_memory(const void* data, size_t size, YGraph* g);
void    yb_free_model(YGraph* g);
YStatus yb_set_input_size(YGraph* g, int w, int h);
/* F3 批量推理：设定输入尺寸与批量 N；n<=1 等价于 yb_set_input_size */
YStatus yb_set_input_size_n(YGraph* g, int w, int h, int n);
/* 该模型能否以 N>1 建图（N 维须是动态导出） */
int     yb_batch_capable(const YGraph* g);
YStatus yb_forward(YGraph* g, const float* input_chw, YTensor* out);
int     yb_node_count(const YGraph* g);

/*
 * 多输出前向。按 out_idx 顺序拷前 max_outs 个输出到 outs[]。
 * 当前后端不支持多输出时会落到 CPU 后端执行（结果正确、无 GPU 加速），
 * 且通过 *n_out 让调用方知道真实拿到了几个输出 —— 不允许静默丢弃。
 */
YStatus yb_forward_multi(YGraph* g, const float* input_chw,
                         YTensor* outs, int max_outs, int* n_out);

#endif /* YOLO_YBACKEND_H */

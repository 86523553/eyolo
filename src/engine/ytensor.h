/*
 * ytensor.h -- 张量（NCHW，float32 为主）
 *
 * 移植自 tiny-yolo-cpp 的 tensor.h（MIT），改造点：
 *   - std::vector<int> shape/strides → 固定数组 dims[8]/strides[8]
 *     理由：张量在推理时每层都要创建，YVec 会产生大量小分配；
 *           固定数组让 YTensor 成为可直接 memcpy 的 POD，且零分配
 *   - malloc/free → ymem
 *   - 抛异常 → 返回 YStatus
 *
 * 坐标约定：dims 从外到内，如 NCHW = dims[0]=N, dims[1]=C, dims[2]=H, dims[3]=W
 */
#ifndef YOLO_YTENSOR_H
#define YOLO_YTENSOR_H

#include "ycommon.h"

#define YT_MAX_DIMS 8

/* 数据类型（与 ONNX TensorProto 对齐） */
#define YT_F32   1
#define YT_I64   7
#define YT_I32   6
#define YT_U8    2

typedef struct YTensor {
    int   dims[YT_MAX_DIMS];      /* 各维长度 */
    int   strides[YT_MAX_DIMS];   /* 各维步长（元素数） */
    int   ndim;
    int   numel;                  /* 元素总数 */
    int   dtype;                  /* YT_F32 / YT_I64 / ... */
    int   own_data;               /* 1=拥有 data 可释放；0=引用外部（如模型权重） */
    void* data;                   /* 数据起始地址 */
} YTensor;

/* ---------- 生命周期 ---------- */
/* 置为空张量（不分配） */
YAPI void yt_init(YTensor* t);

/* 按形状分配内存；形状与容量均未变时复用旧内存（关键：避免每帧反复分配） */
YAPI YStatus yt_alloc(YTensor* t, const int* dims, int ndim, int dtype);

/* 引用外部内存（不拥有，不释放）—— 用于模型权重，零拷贝 */
YAPI void yt_reference(YTensor* t, const int* dims, int ndim, int dtype, void* ptr);

/* 仅改形状，要求 numel 不变（Reshape）；-1 表示自动推断 */
YAPI YStatus yt_reshape(YTensor* t, const int* dims, int ndim);

/*
 * 只登记形状，不分配数据。
 * 用于「先传播形状、后分配缓冲」两段式建图：第一遍把 dims/numel 记下来，
 * 常量折叠与形状计算就能读到正确维度，不必等到分配阶段。
 */
YAPI void yt_set_shape(YTensor* t, const int* dims, int ndim, int dtype);

/* 释放内存并清零 */
YAPI void yt_free(YTensor* t);

/* ---------- 访问 ---------- */
/* 4 维索引（NCHW）；越界返回 0 且置错误 */
YAPI float  yt_at4(const YTensor* t, int n, int c, int h, int w);
YAPI float* yt_at4p(YTensor* t, int n, int c, int h, int w);

/* 线性索引 */
YAPI float  yt_at(const YTensor* t, int i);
YAPI float* yt_atp(YTensor* t, int i);

/* 填充常量 */
YAPI void yt_fill(YTensor* t, float v);
/* 清零 */
YAPI void yt_zero(YTensor* t);

/* ---------- 工具 ---------- */
/* 单个元素的字节数（YT_F32=4，YT_I64=8）。所有按元素搬运的地方都必须用它，
   写死 4 会让 int64 张量串位——形状参数类张量大多是 int64。 */
YAPI int  yt_esize(int dtype);

YAPI int  yt_numel_of(const int* dims, int ndim);
YAPI void yt_compute_strides(YTensor* t);
YAPI const char* yt_dtype_name(int dtype);

/* 打印形状（诊断用） */
YAPI void yt_print_shape(const YTensor* t, const char* label);

#endif /* YOLO_YTENSOR_H */

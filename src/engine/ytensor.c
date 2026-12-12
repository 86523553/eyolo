/*
 * ytensor.c -- 张量实现
 *
 * 关键性能点：
 *   alloc 在「形状不变且容量够用」时直接复用旧缓冲。
 *   推理时同一层每帧都会 alloc，若每次 VirtualAlloc 会产生大量系统调用。
 */
#include "ytensor.h"
#include "ymem.h"

#include <stdio.h>
#include <string.h>

/* 元素字节数 */
static int elem_size(int dtype)
{
    switch (dtype) {
        case YT_F32: return 4;
        case YT_I64: return 8;
        case YT_I32: return 4;
        case YT_U8:  return 1;
        default:     return 4;
    }
}

void yt_init(YTensor* t)
{
    if (!t) return;
    memset(t, 0, sizeof(*t));
    t->dtype = YT_F32;
}

int yt_esize(int dtype)
{
    return elem_size(dtype);
}

int yt_numel_of(const int* dims, int ndim)
{
    if (!dims || ndim <= 0 || ndim > YT_MAX_DIMS) return 0;
    /* 用 64 位累加再检查，防止 32 位连乘回绕成小正数导致越界写 */
    long long n = 1;
    for (int i = 0; i < ndim; i++) {
        int d = dims[i];
        if (d <= 0) return 0;
        n *= (long long)d;
        if (n > 0x7FFFFFFFLL) return 0;      /* 超过 int 上限 */
    }
    return (int)n;
}

void yt_compute_strides(YTensor* t)
{
    if (!t || t->ndim <= 0) return;
    int s = 1;
    for (int i = t->ndim - 1; i >= 0; i--) {
        t->strides[i] = s;
        s *= t->dims[i];
    }
}

YStatus yt_alloc(YTensor* t, const int* dims, int ndim, int dtype)
{
    if (!t || !dims || ndim <= 0 || ndim > YT_MAX_DIMS) {
        yerr_set("张量分配失败：维度非法（ndim=%d）", ndim);
        return YERR_INVALID_ARG;
    }

    int n = yt_numel_of(dims, ndim);
    if (n <= 0) {
        yerr_set("张量分配失败：元素数为 0（形状含 0 或负数）");
        return YERR_INVALID_ARG;
    }

    int need = n * elem_size(dtype);

    /* 复用：形状完全一致且已拥有足够内存 */
    if (t->own_data && t->data && t->numel == n && t->dtype == dtype) {
        memcpy(t->dims, dims, sizeof(int) * ndim);
        t->ndim = ndim;
        yt_compute_strides(t);
        return YOK;
    }

    /* 释放旧的 */
    if (t->own_data && t->data) {
        yfree(t->data, t->numel * elem_size(t->dtype));
    }
    t->data     = NULL;
    t->own_data = 0;

    void* p = yalloc((size_t)need);
    if (!p) {
        /* yalloc 已写错误信息；这里清空状态避免悬空 */
        t->numel = 0;
        t->ndim  = 0;
        return YERR_OUT_OF_MEMORY;
    }

    /*
     * 必须清零：宿主进程（易语言静态 exe）的堆是复用的，未清零时
     * 未完全写满的输出缓冲里是上一次分配的垃圾，读到它会让形状常量
     * 传播算出 0（控制台程序堆是新的 0 页，所以一直看不出问题）。
     */
    memset(p, 0, (size_t)need);
    memcpy(t->dims, dims, sizeof(int) * ndim);
    t->ndim     = ndim;
    t->numel    = n;
    t->dtype    = dtype;
    t->data     = p;
    t->own_data = 1;
    yt_compute_strides(t);
    return YOK;
}

void yt_set_shape(YTensor* t, const int* dims, int ndim, int dtype)
{
    if (!t || !dims || ndim <= 0 || ndim > YT_MAX_DIMS) return;
    memcpy(t->dims, dims, sizeof(int) * (size_t)ndim);
    t->ndim  = ndim;
    t->dtype = dtype;
    t->numel = yt_numel_of(dims, ndim);
    yt_compute_strides(t);
}

void yt_reference(YTensor* t, const int* dims, int ndim, int dtype, void* ptr)
{
    if (!t) return;

    if (t->own_data && t->data) {
        yfree(t->data, t->numel * elem_size(t->dtype));
    }
    t->data     = NULL;
    t->own_data = 0;
    t->numel    = 0;
    t->ndim     = 0;

    if (!dims || ndim <= 0 || ndim > YT_MAX_DIMS) return;

    memcpy(t->dims, dims, sizeof(int) * ndim);
    t->ndim  = ndim;
    t->numel = yt_numel_of(dims, ndim);
    t->dtype = dtype;
    t->data  = ptr;
    yt_compute_strides(t);
}

YStatus yt_reshape(YTensor* t, const int* dims, int ndim)
{
    if (!t || !dims || ndim <= 0 || ndim > YT_MAX_DIMS) return YERR_INVALID_ARG;

    /* 计算目标元素数，处理 -1 */
    long long known = 1;
    int neg = -1;
    for (int i = 0; i < ndim; i++) {
        if (dims[i] == -1) {
            if (neg >= 0) { yerr_set("Reshape 失败：多个 -1"); return YERR_INVALID_ARG; }
            neg = i;
        } else if (dims[i] > 0) {
            known *= dims[i];
        }
    }

    int target;
    if (neg >= 0) {
        if (known == 0 || (t->numel % known) != 0) {
            yerr_set("Reshape 失败：%d 个元素无法按该形状重排", t->numel);
            return YERR_INVALID_ARG;
        }
        target = t->numel;
        memcpy(t->dims, dims, sizeof(int) * ndim);
        t->dims[neg] = (int)(t->numel / known);
    } else {
        target = (int)known;
        if (target != t->numel) {
            yerr_set("Reshape 失败：原 %d 个元素，目标 %d 个（必须相等）",
                     t->numel, target);
            return YERR_INVALID_ARG;
        }
        memcpy(t->dims, dims, sizeof(int) * ndim);
    }

    t->ndim = ndim;
    yt_compute_strides(t);
    return YOK;
}

void yt_free(YTensor* t)
{
    if (!t) return;
    if (t->own_data && t->data) {
        yfree(t->data, t->numel * elem_size(t->dtype));
    }
    t->data     = NULL;
    t->own_data = 0;
    t->numel    = 0;
    t->ndim     = 0;
}

/* ---------- 访问 ---------- */

float yt_at4(const YTensor* t, int n, int c, int h, int w)
{
    if (!t || !t->data || t->ndim != 4) return 0.0f;
    if (n < 0 || n >= t->dims[0] || c < 0 || c >= t->dims[1] ||
        h < 0 || h >= t->dims[2] || w < 0 || w >= t->dims[3]) return 0.0f;
    return ((const float*)t->data)[n * t->strides[0] + c * t->strides[1] +
                                   h * t->strides[2] + w * t->strides[3]];
}

float* yt_at4p(YTensor* t, int n, int c, int h, int w)
{
    if (!t || !t->data || t->ndim != 4) return NULL;
    if (n < 0 || n >= t->dims[0] || c < 0 || c >= t->dims[1] ||
        h < 0 || h >= t->dims[2] || w < 0 || w >= t->dims[3]) return NULL;
    return &((float*)t->data)[n * t->strides[0] + c * t->strides[1] +
                              h * t->strides[2] + w * t->strides[3]];
}

float yt_at(const YTensor* t, int i)
{
    if (!t || !t->data || i < 0 || i >= t->numel) return 0.0f;
    return ((const float*)t->data)[i];
}

float* yt_atp(YTensor* t, int i)
{
    if (!t || !t->data || i < 0 || i >= t->numel) return NULL;
    return &((float*)t->data)[i];
}

void yt_fill(YTensor* t, float v)
{
    if (!t || !t->data) return;
    float* p = (float*)t->data;
    int n = t->numel;
    for (int i = 0; i < n; i++) p[i] = v;
}

void yt_zero(YTensor* t)
{
    if (!t || !t->data) return;
    /* 用全 0 语义（float 0.0 的位模式全 0） */
    memset(t->data, 0, (size_t)t->numel * elem_size(t->dtype));
}

const char* yt_dtype_name(int dtype)
{
    switch (dtype) {
        case YT_F32: return "float32";
        case YT_I64: return "int64";
        case YT_I32: return "int32";
        case YT_U8:  return "uint8";
        default:     return "?";
    }
}

void yt_print_shape(const YTensor* t, const char* label)
{
    if (!t) { printf("%s: (null)\n", label ? label : "?"); return; }
    printf("%s: [", label ? label : "?");
    for (int i = 0; i < t->ndim; i++)
        printf("%d%s", t->dims[i], (i + 1 < t->ndim) ? "," : "");
    printf("] numel=%d dtype=%s%s\n", t->numel, yt_dtype_name(t->dtype),
           t->own_data ? "" : " (ref)");
}

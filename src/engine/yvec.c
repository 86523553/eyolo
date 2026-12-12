/*
 * yvec.c -- 动态数组实现
 *
 * 内存走 ymem（VirtualAlloc），不使用 malloc/free。
 * 扩容策略：1.5 倍（与 MSVC std::vector 一致）。
 */
#include "yvec.h"
#include "ymem.h"
#include <string.h>

#define YVEC_MIN_CAP 8

static YStatus yvec_grow_to(YVec* v, size_t want)
{
    if (want <= v->cap) return YOK;

    /* 1.5 倍增长，至少满足 want */
    size_t newcap = v->cap ? v->cap + (v->cap >> 1) : YVEC_MIN_CAP;
    if (newcap < want) newcap = want;
    if (newcap < YVEC_MIN_CAP) newcap = YVEC_MIN_CAP;

    /* 溢出检查：newcap * elem_size 不得回绕 */
    if (v->elem_size != 0 && newcap > ((size_t)-1) / v->elem_size) {
        yerr_set("动态数组容量溢出：%u 个元素 × %u 字节",
                 (unsigned)newcap, (unsigned)v->elem_size);
        return YERR_OUT_OF_MEMORY;
    }

    size_t bytes = newcap * v->elem_size;
    void* p = yalloc(bytes);
    if (!p) return YERR_OUT_OF_MEMORY;   /* yalloc 已设错误信息 */

    if (v->data && v->count) {
        memcpy(p, v->data, v->count * v->elem_size);
    }
    if (v->data) {
        yfree(v->data, v->cap * v->elem_size);
    }
    v->data = p;
    v->cap  = newcap;
    return YOK;
}

YStatus yvec_init(YVec* v, size_t elem_size, size_t initial_cap)
{
    if (!v || elem_size == 0) return YERR_INVALID_ARG;

    v->data      = NULL;
    v->elem_size = elem_size;
    v->count     = 0;
    v->cap       = 0;

    if (initial_cap) {
        return yvec_reserve(v, initial_cap);
    }
    return YOK;
}

YStatus yvec_reserve(YVec* v, size_t want)
{
    if (!v) return YERR_INVALID_ARG;
    return yvec_grow_to(v, want);
}

void* yvec_push(YVec* v)
{
    if (!v) return NULL;
    if (yvec_grow_to(v, v->count + 1) != YOK) return NULL;

    void* p = (char*)v->data + v->count * v->elem_size;
    v->count++;
    return p;
}

void* yvec_push_n(YVec* v, size_t n)
{
    if (!v || n == 0) return NULL;
    if (v->count + n < v->count) return NULL;   /* 溢出 */
    if (yvec_grow_to(v, v->count + n) != YOK) return NULL;

    void* p = (char*)v->data + v->count * v->elem_size;
    v->count += n;
    return p;
}

YStatus yvec_append(YVec* v, const void* src, size_t n)
{
    if (!v || (!src && n)) return YERR_INVALID_ARG;

    void* dst = yvec_push_n(v, n);
    if (!dst) return YERR_OUT_OF_MEMORY;

    if (n) memcpy(dst, src, n * v->elem_size);
    return YOK;
}

void* yvec_at(const YVec* v, size_t i)
{
    if (!v || !v->data || i >= v->count) return NULL;
    return (char*)v->data + i * v->elem_size;
}

void* yvec_data(const YVec* v)
{
    return v ? v->data : NULL;
}

size_t yvec_size(const YVec* v)
{
    return v ? v->count : 0;
}

void yvec_clear(YVec* v)
{
    if (!v) return;
    v->count = 0;   /* 保留容量，便于复用 */
}

void yvec_free(YVec* v)
{
    if (!v) return;
    if (v->data) {
        yfree(v->data, v->cap * v->elem_size);
        v->data = NULL;
    }
    v->count = 0;
    v->cap   = 0;
}

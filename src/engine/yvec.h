/*
 * yvec.h -- 动态数组（替代 std::vector）
 *
 * 为什么自建：
 *   std::vector 依赖 C++ 异常（resize 失败抛 bad_alloc）与 CRTP 模板，
 *   而本引擎编译开关是 /EHs-c- /GR-，且要求零 C++ 运行时代价。
 *
 * 设计：
 *   - 纯 C 结构体 + 函数，宏做类型无关访问
 *   - 分配失败返回错误码，不抛异常
 *   - 增长因子 1.5x（与 MSVC vector 一致，避免过度膨胀）
 *   - 内存走 ymem（VirtualAlloc），不走 malloc
 *
 * 用法：
 *   YVec v;
 *   yvec_init(&v, sizeof(MyType), 16);
 *   MyType* p = (MyType*)yvec_push(&v);   // 返回新元素地址，失败返回 NULL
 *   if (p) *p = ...;
 *   yvec_at(&v, i);                        // 取第 i 个元素地址
 *   yvec_free(&v);
 */
#ifndef YOLO_YVEC_H
#define YOLO_YVEC_H

#include "ycommon.h"

typedef struct YVec {
    void*  data;        /* 元素数组 */
    size_t elem_size;   /* 单元素字节数 */
    size_t count;       /* 已用元素数 */
    size_t cap;         /* 容量（元素数） */
} YVec;

/* 初始化：elem_size 为单元素字节数，initial_cap 建议 >= 8 */
YAPI YStatus yvec_init(YVec* v, size_t elem_size, size_t initial_cap);

/* 预留容量（不改变 count）。成功返回 YOK */
YAPI YStatus yvec_reserve(YVec* v, size_t want);

/* 追加一个未初始化元素，返回其地址；失败返回 NULL */
YAPI void* yvec_push(YVec* v);

/* 追加 n 个未初始化元素，返回首地址；失败返回 NULL */
YAPI void* yvec_push_n(YVec* v, size_t n);

/* 追加一段数据（拷贝） */
YAPI YStatus yvec_append(YVec* v, const void* src, size_t n);

/* 取第 i 个元素地址（越界返回 NULL） */
YAPI void* yvec_at(const YVec* v, size_t i);

/* 取数据起始地址 */
YAPI void* yvec_data(const YVec* v);

/* 当前元素数 */
YAPI size_t yvec_size(const YVec* v);

/* 清空（保留容量） */
YAPI void yvec_clear(YVec* v);

/* 释放全部内存并归零 */
YAPI void yvec_free(YVec* v);

/* 便捷宏：带类型的取址 */
#define YVEC_AT(type, v, i)   ((type*)yvec_at((v), (i)))
#define YVEC_PUSH(type, v)    ((type*)yvec_push((v)))

#endif /* YOLO_YVEC_H */

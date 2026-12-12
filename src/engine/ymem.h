/*
 * ymem.h -- 引擎内存层（替代 malloc / new）
 *
 * 为什么不用 malloc：
 *   1. Winograd F(4,3) 大层单次申请可达 ~70MB，32 位地址空间下必须严格预算
 *   2. VirtualAlloc 天然页对齐（64KB），利于 SIMD loadu/load对齐访问
 *   3. 分配失败要能可靠判空（上游正是在未判空处崩溃）
 *
 * 分层铁律：
 *   - 引擎内部缓冲 → 本模块（ymem）
 *   - 要交给易语言的数据 → MMalloc/MFree（薄壳层）
 *   两者永不混用。
 */
#ifndef YOLO_YMEM_H
#define YOLO_YMEM_H

#include "ycommon.h"

/* ---------- 大块分配（张量 / 权重） ---------- */
/* 返回 NULL 表示失败，调用方必须判空 */
YAPI void* yalloc(size_t bytes);

/*
 * 重新分配。旧块大小未知时传 0：此时只做「新分配 + 复制 min(旧,新) + 释放旧」，
 * 复制长度取新大小（旧块只会更大或相等，调用方保证）。
 * stb_image 的 STBI_REALLOC 就走这里。
 */
YAPI void* yrealloc(void* p, size_t bytes);
YAPI void  yfree(void* p, size_t bytes);

/* ---------- 对齐分配（SIMD 需要） ---------- */
YAPI void* yalloc_aligned(size_t bytes, size_t align);
YAPI void  yfree_aligned(void* p, size_t bytes, size_t align);

/* ---------- Arena：批量预留 + 逐出，摊销分配开销 ---------- */
/*
 * 用法：
 *   YArena a; yarena_init(&a, 64*1024*1024);
 *   float* w = (float*)yarena_alloc(&a, n*4);
 *   ...
 *   yarena_free(&a);              // 一次性释放全部
 */
typedef struct YArena YArena;

YAPI YStatus yarena_create(size_t reserve_bytes, YArena** out);  /* 失败时 *out=NULL */
YAPI YStatus yarena_init(YArena* a, size_t reserve_bytes);
YAPI size_t  yarena_blocks(const YArena* a);
YAPI void*   yarena_alloc(YArena* a, size_t bytes);   /* 失败返回 NULL */
YAPI void*   yarena_alloc_aligned(YArena* a, size_t bytes, size_t align);
YAPI void    yarena_free(YArena* a);
YAPI size_t  yarena_used(const YArena* a);

/* ---------- 统计（调试/性能分析用） ---------- */
YAPI size_t ymem_live_bytes(void);      /* 当前存活字节数 */
YAPI size_t ymem_peak_bytes(void);      /* 历史峰值 */
YAPI size_t ymem_pool_bytes(void);      /* 复用池当前占用（C1） */
YAPI void   ymem_pool_drain(void);      /* 释放整池（C1） */
YAPI size_t ymem_alloc_count(void);     /* 累计分配次数 */

#endif /* YOLO_YMEM_H */

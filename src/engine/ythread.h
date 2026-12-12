/*
 * ythread.h -- 事件驱动线程池（替代 std::thread）
 *
 * 为什么不用 std::thread：
 *   1. 依赖 C++ 运行时与 vcruntime 的 thread 支持
 *   2. /EHs-c- 下无法传播线程启动异常
 *   3. 每次推理创建/销毁线程开销大（上游实测多核并行是 110ms 的关键）
 *
 * 为什么不用 _beginthreadex：
 *   需要 msvcrt 的 per-thread 数据支持，与"零依赖"冲突；
 *   CreateThread 足够（线程函数不调用 CRT 的线程局部 API）。
 *
 * 设计：
 *   - 常驻线程池，进程内单例，首次使用时创建
 *   - 事件驱动：主线程 SetEvent 唤醒，worker 完成后 SetEvent 回收
 *   - parallel_for 语义：把 [0, n) 切成块，每 worker 取一块执行
 *   - 默认线程数 = 逻辑核心数 - 1（上游实测 15W U 系列 4~12 线程无差异，
 *     故不默认开满，避免超订）
 */
#ifndef YOLO_YTHREAD_H
#define YOLO_YTHREAD_H

#include "ycommon.h"

#define YTHREAD_MAX 64

/* 并行任务函数：处理 [begin, end) 区间 */
typedef void (*YParallelFn)(void* ctx, int begin, int end);

/* 初始化/销毁线程池（可选；不调用则首次 parallel_for 时惰性创建） */
YAPI YStatus ypool_init(int thread_count);   /* 0 = 自动 */
YAPI void    ypool_shutdown(void);

/* 当前实际线程数 */
YAPI int     ypool_threads(void);

/* 设置线程数（0=自动，上限 32）。会重建线程池 */
YAPI YStatus ypool_set_threads(int n);

/* 逻辑核心数（考虑处理器组） */
YAPI int     ypool_cpu_count(void);
YAPI int     ypool_physical_cores(void);   /* 物理核数（不含超线程） */

/*
 * 并行执行 fn(ctx, begin, end)，把 [0, total) 切成若干块。
 * grain：每块最小元素数（太小时并行开销反而大于收益），建议 1~16。
 * 若 total < grain*2 或线程池不可用，退化为单线程串行执行。
 */
YAPI void    yparallel_for(int total, int grain, YParallelFn fn, void* ctx);

/* 单线程回退（供内部使用/调试） */
YAPI void    yparallel_run_serial(int total, YParallelFn fn, void* ctx);

/* 调度统计：YOLO_PSTAT=1 时 yparallel_for 会累计耗时/次数 */
YAPI void    ypool_stat_reset(void);
YAPI void    ypool_stat_dump(void);

#endif /* YOLO_YTHREAD_H */

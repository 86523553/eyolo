/*
 * ythread.c -- 常驻线程池实现（无锁自旋派发）
 *
 * 为什么不是「事件 / 信号量驱动」：
 *   旧实现每派发一次任务要走 2N 次系统调用（N 次 ReleaseSemaphore 唤醒、
 *   N 次 WaitForSingleObject 回收），worker 侧还要 N 次等待 + N 次释放。
 *   bench_parallel 实测 10 线程 12.6 微秒/次。而前向里的算子平均只有几十微秒，
 *   调度开销把并行收益吃光了（实测整体 1->10 线程只有 4.97 倍扩展）。
 *
 * 现在的模型：
 *   - 派发：主线程写好参数后 InterlockedIncrement(&gen) 发布任务。
 *     x86 是 TSO，store-store 不重排；worker 一看到新 gen 就必然看到新参数。
 *   - 分块：沿用动态 claim（每块一次 lock xadd）。试过改成静态均分
 *     （每线程固定领取 i % nrun 的块），10 线程反而从 50.46 掉到 53.13 毫秒：
 *     卷积各块耗时差异大，静态分块抹不掉尾差。省下的同步开销只在派发环节，
 *     块分配必须保留自适应。
 *   - 等待：worker 先纯用户态自旋 YSPIN_HOT 拍，再退到内核等待。
 *     内核等待用 manual-reset 事件，不会丢唤醒；进入前二次检查 gen，
 *     堵住「主线程读到 sleeping==0 因而不 SetEvent」的漏唤醒窗口。
 *   - 收敛：主线程自旋等 done==count，中途 SwitchToThread 让出；
 *     每 IDLE_RETRY 次再无条件 SetEvent 一次作为兜底，杜绝死锁。
 */
#include "ythread.h"

#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#define YTHREAD_STACK   (512 * 1024)   /* 512KB，卷积累加不需要太深的栈 */

/*
 * 自旋拍数：worker 空闲多久后才肯进内核等待。
 * 前向里的算子间隙通常在几十微秒量级，取大一点可以让整条前向全程留在用户态；
 * 代价只是「推理结束后的几十~几百微秒内线程还在空转」，随后自动入睡。
 */
#define YSPIN_HOT       20000

/*
 * 主线程收敛的兜底：自旋这么多次还没集齐，就无条件再广播一次。
 * 正常路径根本走不到；放在这里只是为了把「漏唤醒导致挂死」彻底排除。
 */
#define IDLE_RETRY      200000

typedef struct YWorker {
    HANDLE        thread;
    DWORD         tid;
    int           index;
    volatile LONG alive;
} YWorker;

typedef struct YPool {
    YWorker       workers[YTHREAD_MAX];
    int           count;            /* worker 数（不含主线程） */

    HANDLE        evWake;           /* manual-reset：有任务 / 要停止 */
    HANDLE        evStop;           /* manual-reset：停止（保留，供显式等待） */

    /* 每轮任务的参数，主线程在抬 gen 之前写好 */
    YParallelFn   fn;
    void*         ctx;
    int           total;
    int           grain;
    volatile LONG next_index;       /* 下一个待领取的块号（动态 claim） */

    volatile LONG gen;              /* 任务代数，递增即发布 */
    volatile LONG done;             /* 已完成 worker 计数 */
    volatile LONG sleeping;         /* 已进入内核等待的 worker 数 */
    volatile LONG stop_now;         /* 停止标志（自旋里廉价检查，不走内核） */

    CRITICAL_SECTION cs;            /* 保证同一时刻只有一个发起者 */
    int           inited;

    /* YOLO_PSTAT=1 时的调度统计 */
    int           stat_on;
    LARGE_INTEGER freq;
    LARGE_INTEGER acc;
    long long     n_calls;
    long long     n_serial;
    long long     n_chunks_sum;
} YPool;

static YPool g_pool;
static volatile LONG g_pool_state = 0;   /* 0=未初始化 2=就绪 3=已关闭 */

/*
 * 自旋拍数（可用 YOLO_SPIN 覆盖，便于现场调参 / 对照实验）。
 * 注意这里**保留动态 claim**：试过静态分块（每线程固定拿 i%nrun 的块），
 * 10 线程反而从 50.46 掉到 53.13 毫秒 —— 卷积各块耗时差异大，
 * 静态分块抹不掉尾差，丢掉负载均衡省下的那点原子操作根本不值。
 */
static int g_spin_hot = 50000;   /* YOLO_SPIN 扫描：0=61.35 / 2000=59.78 / 20000=50.76 / 100000=50.42 ms */

/* ===== 逻辑核心数：既有实现，原样保留 ===== */

/* ================= 核心数 ================= */

int ypool_cpu_count(void)
{
    /*
     * GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) 可跨处理器组统计。
     * 目标系统 Win10+（DirectML 也需 1903+），故直接调用；
     * 为兼容极老系统保留 GetSystemInfo 回退。
     */
    DWORD n = 0;

    HMODULE k = GetModuleHandleA("kernel32.dll");
    if (k) {
        typedef DWORD (WINAPI *PFN_GAPC)(WORD);
        PFN_GAPC fn = (PFN_GAPC)(void*)GetProcAddress(k, "GetActiveProcessorCount");
        if (fn) n = fn((WORD)0xFFFF);   /* ALL_PROCESSOR_GROUPS */
    }
    if (n == 0) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        n = si.dwNumberOfProcessors;
    }
    if (n == 0) n = 1;
    if (n > YTHREAD_MAX) n = YTHREAD_MAX;
    return (int)n;
}

int ypool_physical_cores(void)
{
    /*
     * 物理核数（不含超线程）。默认线程数用它而不是逻辑核：
     * 同步开销随线程数线性增长（20 线程 30.6 微秒/次，10 线程 13.3），
     * 而卷积这类访存密集活超线程收益趋零，线程越少越快。
     * GetLogicalProcessorInformation 从 XP SP3 就有，兼容老系统。
     */
    typedef BOOL (WINAPI *PFN_GLPI)(void*, void*);
    static int cached = 0;
    static int ncores = 0;
    if (cached) return ncores;

    HMODULE k = GetModuleHandleA("kernel32.dll");
    if (k) {
        PFN_GLPI fn = (PFN_GLPI)(void*)GetProcAddress(k, "GetLogicalProcessorInformation");
        if (fn) {
            DWORD len = 0;
            fn(NULL, &len);
            if (len > 0) {
                PSYSTEM_LOGICAL_PROCESSOR_INFORMATION buf =
                    (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION)
                    VirtualAlloc(NULL, len, MEM_COMMIT, PAGE_READWRITE);
                if (buf) {
                    if (fn(buf, &len)) {
                        DWORD cnt = len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
                        for (DWORD i = 0; i < cnt; i++)
                            if (buf[i].Relationship == RelationProcessorCore)
                                ncores++;
                    }
                    VirtualFree(buf, 0, MEM_RELEASE);
                }
            }
        }
    }
    if (ncores <= 0) ncores = ypool_cpu_count();
    cached = 1;
    return ncores;
}




/* =====================================================================
   worker 线程

   块分配沿用动态 claim（每块一次 lock xadd）：卷积各块耗时差异大，
   静态均分抹不掉尾差。实测静态分块 10 线程 53.13 毫秒，
   动态 claim 50.46 毫秒 —— 这里省下的同步开销只在「派发」环节，
   块分配仍要保留自适应。
   ===================================================================== */

/*
 * 动态领取 [0,total) 里按 grain 切好的下一块。
 * 与旧实现完全同构：块边界始终落在 grain 的整数倍上，
 * 不破坏算子对对齐的假设。
 */
static int claim_block(int* begin, int* end)
{
    LONG idx = InterlockedIncrement(&g_pool.next_index) - 1;
    int b = (int)idx * g_pool.grain;
    if (b >= g_pool.total) return 0;
    int e = b + g_pool.grain;
    if (e > g_pool.total) e = g_pool.total;
    *begin = b;
    *end   = e;
    return 1;
}

static void run_blocks(void)
{
    int b, e;
    while (claim_block(&b, &e)) {
        g_pool.fn(g_pool.ctx, b, e);
    }
}

static DWORD WINAPI worker_main(LPVOID param)
{
    YWorker* w = (YWorker*)param;
    LONG mygen = *(volatile LONG*)&g_pool.gen;
    unsigned long spins = 0;

    for (;;) {
        LONG g = *(volatile LONG*)&g_pool.gen;

        if (g != mygen) {                    /* 有新任务 */
            mygen = g;
            spins = 0;
            run_blocks();
            InterlockedIncrement(&g_pool.done);
            continue;                        /* 立刻回查：热路径零系统调用 */
        }

        if (*(volatile LONG*)&g_pool.stop_now) break;

        if (spins < (unsigned long)g_spin_hot) {
            YieldProcessor();                /* pause：省电且不占内存带宽 */
            spins++;
            continue;
        }

        /*
         * 真的闲下来了，转内核等待。
         * 必须先登记 sleeping 再二次检查 gen：
         * 否则主线程可能刚好读到 sleeping==0 而不 SetEvent，唤醒就丢了。
         */
        InterlockedIncrement(&g_pool.sleeping);
        if (g_pool.gen != mygen || g_pool.stop_now) {
            InterlockedDecrement(&g_pool.sleeping);
            spins = 0;
            continue;
        }
        WaitForSingleObject(g_pool.evWake, INFINITE);
        InterlockedDecrement(&g_pool.sleeping);
        spins = 0;
    }

    InterlockedExchange(&w->alive, 0);
    return 0;
}


static YStatus pool_create(int workers)
{
    if (workers < 0) workers = 0;
    if (workers > YTHREAD_MAX - 1) workers = YTHREAD_MAX - 1;

    g_pool.count = 0;
    g_pool.gen = 0;
    g_pool.done = 0;
    g_pool.sleeping = 0;
    g_pool.stop_now = 0;
    g_pool.stat_on = (GetEnvironmentVariableA("YOLO_PSTAT", NULL, 0) > 0) ? 1 : 0;
    {
        /* YOLO_SPIN：自旋拍数覆盖，0 = 完全不用自旋（退回纯内核等待，用于对照） */
        char sb[32];
        DWORD sn = GetEnvironmentVariableA("YOLO_SPIN", sb, (DWORD)sizeof(sb));
        if (sn > 0 && sn < (DWORD)sizeof(sb)) {
            int v = atoi(sb);
            if (v >= 0) g_spin_hot = v;
        }
    }
    g_pool.n_calls = 0;
    g_pool.n_serial = 0;
    g_pool.n_chunks_sum = 0;
    g_pool.acc.QuadPart = 0;
    if (g_pool.stat_on) QueryPerformanceFrequency(&g_pool.freq);

    g_pool.evWake = CreateEventA(NULL, TRUE, FALSE, NULL);   /* 手动复位：广播唤醒 */
    g_pool.evStop = CreateEventA(NULL, TRUE, FALSE, NULL);

    if (!g_pool.evWake || !g_pool.evStop) {
        if (g_pool.evWake) CloseHandle(g_pool.evWake);
        if (g_pool.evStop) CloseHandle(g_pool.evStop);
        g_pool.evWake = g_pool.evStop = NULL;
        yerr_set("线程池同步对象创建失败");
        return YERR_OUT_OF_MEMORY;
    }

    /* 初始化 CS 必须在 worker 启动之前，worker 不用它，但主线程等集齐时会用到状态 */
    InitializeCriticalSection(&g_pool.cs);

    /* 创建失败就降级为更少的线程，可用性优先 */
    for (int i = 0; i < workers; i++) {
        YWorker* w = &g_pool.workers[i];
        w->index = i;
        w->alive = 1;
        w->thread = CreateThread(NULL, YTHREAD_STACK, worker_main, w,
                                 CREATE_SUSPENDED, &w->tid);
        if (!w->thread) { w->alive = 0; break; }
        ResumeThread(w->thread);
        g_pool.count++;
    }

    g_pool.inited = 1;
    return YOK;
}

static void pool_destroy(void)
{
    if (!g_pool.inited) return;

    InterlockedExchange(&g_pool.stop_now, 1);
    SetEvent(g_pool.evStop);
    SetEvent(g_pool.evWake);          /* 把睡着的 worker 叫起来退出 */

    for (int i = 0; i < g_pool.count; i++) {
        if (g_pool.workers[i].thread) {
            WaitForSingleObject(g_pool.workers[i].thread, 2000);
            CloseHandle(g_pool.workers[i].thread);
            g_pool.workers[i].thread = NULL;
        }
    }
    g_pool.count = 0;

    if (g_pool.evWake) { CloseHandle(g_pool.evWake); g_pool.evWake = NULL; }
    if (g_pool.evStop) { CloseHandle(g_pool.evStop); g_pool.evStop = NULL; }

    DeleteCriticalSection(&g_pool.cs);
    g_pool.inited = 0;
}


YStatus ypool_init(int thread_count)
{
    if (g_pool_state == 2) return YOK;

    int workers;
    if (thread_count <= 0) {
        workers = ypool_physical_cores() - 1;      /* 主线程也下场，所以 -1 */
        if (workers < 1) workers = 1;
    } else {
        workers = thread_count - 1;
        if (workers < 0) workers = 0;
    }

    YStatus st = pool_create(workers);
    InterlockedExchange(&g_pool_state, (st == YOK) ? 2 : 0);
    return st;
}

void ypool_shutdown(void)
{
    if (g_pool_state != 2) return;
    pool_destroy();
    InterlockedExchange(&g_pool_state, 3);
}

int ypool_threads(void)
{
    return g_pool.inited ? (g_pool.count + 1) : 1;
}

YStatus ypool_set_threads(int n)
{
    if (n < 0) return YERR_INVALID_ARG;
    if (n > 32) n = 32;
    if (n == 0) n = ypool_physical_cores();
    if (n < 1)  n = 1;

    if (g_pool_state == 2) {
        pool_destroy();
        InterlockedExchange(&g_pool_state, 0);
    }
    return ypool_init(n);
}

/* ================= 并行执行 ================= */

void yparallel_run_serial(int total, YParallelFn fn, void* ctx)
{
    if (!fn || total <= 0) return;
    fn(ctx, 0, total);
}

void yparallel_for(int total, int grain, YParallelFn fn, void* ctx)
{
    if (!fn || total <= 0) return;
    if (grain <= 0) grain = 1;

    /* 惰性初始化 */
    if (g_pool_state != 2) {
        if (ypool_init(0) != YOK || g_pool_state != 2) {
            yparallel_run_serial(total, fn, ctx);
            return;
        }
    }

    const int nblk = (total + grain - 1) / grain;
    if (nblk <= 1 || g_pool.count == 0) {
        if (g_pool.stat_on) g_pool.n_serial++;
        yparallel_run_serial(total, fn, ctx);
        return;
    }

    LARGE_INTEGER t0;
    if (g_pool.stat_on) QueryPerformanceCounter(&t0);

    EnterCriticalSection(&g_pool.cs);

    g_pool.fn      = fn;
    g_pool.ctx     = ctx;
    g_pool.total   = total;
    g_pool.grain   = grain;
    InterlockedExchange(&g_pool.next_index, 0);
    InterlockedExchange(&g_pool.done, 0);

    /* 发布：x86 store-store 不重排，worker 看到新 gen 就看到新参数 */
    InterlockedIncrement(&g_pool.gen);

    if (*(volatile LONG*)&g_pool.sleeping > 0)
        SetEvent(g_pool.evWake);

    /* 主线程也下场干活，和 worker 一起动态领取 */
    run_blocks();

    /* 收敛：自旋 + 让出；每 IDLE_RETRY 次再无条件广播一次兜底 */
    unsigned long idle = 0;
    while (*(volatile LONG*)&g_pool.done < g_pool.count) {
        if (++idle < IDLE_RETRY) {
            if ((idle & 63) == 0) SwitchToThread();
            else                  YieldProcessor();
        } else {
            SetEvent(g_pool.evWake);      /* 兜底：正常路径永远走不到这里 */
            idle = 0;
        }
    }

    ResetEvent(g_pool.evWake);

    if (g_pool.stat_on) {
        LARGE_INTEGER t1;
        QueryPerformanceCounter(&t1);
        g_pool.acc.QuadPart += t1.QuadPart - t0.QuadPart;
        g_pool.n_calls++;
        g_pool.n_chunks_sum += nblk;
    }

    LeaveCriticalSection(&g_pool.cs);
}

/* ================= 调度统计（YOLO_PSTAT=1） ================= */

void ypool_stat_reset(void)
{
    g_pool.acc.QuadPart = 0;
    g_pool.n_calls = 0;
    g_pool.n_serial = 0;
    g_pool.n_chunks_sum = 0;
}

void ypool_stat_dump(void)
{
    if (!g_pool.stat_on) return;
    if (g_pool.freq.QuadPart <= 0) return;
    if (g_pool.n_calls <= 0 && g_pool.n_serial <= 0) return;

    double total = (double)g_pool.acc.QuadPart * 1000.0 / (double)g_pool.freq.QuadPart;
    double per   = (g_pool.n_calls > 0) ? (total / (double)g_pool.n_calls) : 0.0;
    double ch    = (g_pool.n_calls > 0)
                 ? ((double)g_pool.n_chunks_sum / (double)g_pool.n_calls) : 0.0;

    printf("[PSTAT] yparallel_for  并行 %lld 次 / 串行回退 %lld 次\\n",
           g_pool.n_calls, g_pool.n_serial);
    printf("[PSTAT] 调度总耗时 %.3f ms，平均 %.4f 微秒/次，平均 chunk 数 %.1f\\n",
           total, per * 1000.0, ch);
    fflush(stdout);
}


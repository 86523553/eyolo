/*
 * ymem.c -- 引擎内存层实现
 *
 * 编译：cl /MT /GS- /EHs-c- /GR-
 * 注意：本文件不得使用任何 C++ 运行时（new/malloc/异常）
 */
#include "ymem.h"

#include <string.h>

/* ---------- 全局统计（仅用于调试/性能分析） ---------- */
static size_t g_live  = 0;
static size_t g_peak  = 0;
static size_t g_count = 0;

#define MEM_MAGIC 0x594D454Du /* 'YMEM' */

typedef struct YArenaHdr {
    uint32_t magic;
    uint32_t pad;
    size_t   bytes;
    size_t   align;
    void*    base;      /* VirtualAlloc 返回的基址（用于释放） */
} YArenaHdr;

static size_t round_up(size_t n, size_t a)
{
    if (a == 0) a = 1;
    return (n + a - 1) / a * a;
}

static int is_pow2(size_t v) { return v != 0 && (v & (v - 1)) == 0; }

static void note_alloc(size_t bytes)
{
    g_live += bytes;
    g_count++;
    if (g_live > g_peak) g_peak = g_live;
}

static void note_free(size_t bytes)
{
    g_live = (g_live >= bytes) ? (g_live - bytes) : 0;
}

/* ================= 大块分配 ================= */

/* ================= 大块复用池（C1） =================
 * 中间张量每帧都要 alloc/free，直接走 VirtualAlloc/VirtualFree 的话，
 * 每次都是系统调用 + 首次触碰缺页。这里把 >= 64KB 的块留在池里跨帧复用。
 * 取块时 memset 清零：VirtualAlloc 新页本来就是全零，保持语义完全一致，
 * 避免"只写一部分输出"的算子拿到脏数据静默算错。
 */
#define YPOOL_MIN_BYTES   (64u * 1024u)
#define YPOOL_MAX_TOTAL   (128u * 1024u * 1024u)
#define YPOOL_SLOTS       26          /* 2^16 .. 2^41 */

typedef struct YPoolBlk {
    struct YPoolBlk* next;
    size_t cap;                        /* VirtualAlloc 实际给的区域大小 */
} YPoolBlk;

static YPoolBlk* g_pool[YPOOL_SLOTS];
static int       g_pool_zero = 0;   /* 1 = memset on take (YOLO_MEM_ZERO=1) */
static size_t    g_pool_bytes = 0;
static int       g_pool_off = 0;       /* 1 = YOLO_MEM_POOL=0，禁用池 */
static CRITICAL_SECTION g_pool_cs;
static LONG      g_pool_inited = 0;

static void pool_init(void)
{
    if (g_pool_inited == 2) return;
    if (InterlockedCompareExchange(&g_pool_inited, 1, 0) == 0) {
        InitializeCriticalSection(&g_pool_cs);
        { const char* e = getenv("YOLO_MEM_POOL"); g_pool_off = (e && e[0] == '0') ? 1 : 0; }
        { const char* e = getenv("YOLO_MEM_ZERO"); g_pool_zero = (e && e[0] == '1') ? 1 : 0; }
        InterlockedExchange(&g_pool_inited, 2);
    } else {
        while (g_pool_inited != 2) Sleep(0);
    }
}

static int pool_slot(size_t n)
{
    int s = 0;
    while (((size_t)1 << s) < n && s < YPOOL_SLOTS - 1) s++;
    return s;
}

static void* pool_take(size_t bytes)
{
    int s;
    if (g_pool_off || bytes < YPOOL_MIN_BYTES) return NULL;
    pool_init();
    if (g_pool_off) return NULL;

    EnterCriticalSection(&g_pool_cs);
    for (s = pool_slot(bytes); s < YPOOL_SLOTS; s++) {
        /* 同档里可能有 cap 不够的块，逐个找第一块够大的 */
        YPoolBlk** pp = &g_pool[s];
        while (*pp) {
            YPoolBlk* b = *pp;
            if (b->cap >= bytes) {
                *pp = b->next;
                g_pool_bytes -= b->cap;
                LeaveCriticalSection(&g_pool_cs);
                { void* p = (void*)b; if (g_pool_zero) memset(p, 0, bytes); return p; }
            }
            pp = &b->next;
        }
    }
    LeaveCriticalSection(&g_pool_cs);
    return NULL;
}

/* 归还：p 必须是 VirtualAlloc 返回的原始基址 */
static int pool_put(void* base, size_t cap)
{
    int s;
    if (g_pool_off || !base || cap < YPOOL_MIN_BYTES) return 0;
    pool_init();
    if (g_pool_off) return 0;

    s = pool_slot(cap);
    EnterCriticalSection(&g_pool_cs);
    if (g_pool_bytes + cap <= YPOOL_MAX_TOTAL) {
        YPoolBlk* b = (YPoolBlk*)base;   /* 块首部直接存链表指针，不额外分配 */
        b->cap  = cap;
        b->next = g_pool[s];
        g_pool[s] = b;
        g_pool_bytes += cap;
        LeaveCriticalSection(&g_pool_cs);
        return 1;
    }
    LeaveCriticalSection(&g_pool_cs);
    return 0;
}

void ymem_pool_drain(void)
{
    int s;
    if (!g_pool_inited || g_pool_inited != 2) return;
    EnterCriticalSection(&g_pool_cs);
    for (s = 0; s < YPOOL_SLOTS; s++) {
        YPoolBlk* b = g_pool[s];
        while (b) {
            YPoolBlk* nx = b->next;
            VirtualFree((void*)b, 0, MEM_RELEASE);
            b = nx;
        }
        g_pool[s] = NULL;
    }
    g_pool_bytes = 0;
    LeaveCriticalSection(&g_pool_cs);
}

size_t ymem_pool_bytes(void) { return g_pool_bytes; }

void* yalloc(size_t bytes)
{
    if (bytes == 0) return NULL;

    /* [SKEW] YOLO_SKEW=n: start each buffer at base + n*64 bytes,
     * breaking the 4K-stride alignment shared by all buffers
     * (diagnose L1 set conflicts / physical page color effects). */
    static int g_skew = -1;
    if (g_skew < 0) { const char* e = getenv("YOLO_SKEW"); g_skew = (e && e[0]) ? atoi(e) * 64 : 0; }
    if (g_skew > 0) {
        uint8_t* b = (uint8_t*)VirtualAlloc(NULL, bytes + (size_t)g_skew,
                                            MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!b) { yerr_set("Insufficient memory: need %u bytes", (unsigned)bytes); return NULL; }
        note_alloc(bytes);
        return b + g_skew;
    }

    {
        /* C1：大块优先从复用池取（取出的块已清零，与 VirtualAlloc 新页语义一致） */
        void* p = pool_take(bytes);
        if (p) { note_alloc(bytes); return p; }
    }

    void* base = VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!base) {
        /* ★ 分配失败必须让调用方判空 —— 上游正是在漏判此处的 70MB 申请时崩溃 */
        yerr_set("内存不足：需要 %u 字节", (unsigned)bytes);
        return NULL;
    }
    note_alloc(bytes);
    return base;
}

void* yrealloc(void* p, size_t bytes)
{
    if (!p) return yalloc(bytes);
    if (bytes == 0) { yfree(p, 0); return NULL; }

    /*
     * 旧块大小用 VirtualQuery 取：yalloc 每次都是一整块 VirtualAlloc 区域，
     * 所以 RegionSize 就是当初申请的字节数，不需要额外存头部。
     */
    size_t old = 0;
    MEMORY_BASIC_INFORMATION mbi;
    if (VirtualQuery(p, &mbi, sizeof(mbi)) == sizeof(mbi))
        old = (size_t)mbi.RegionSize;

    void* np = yalloc(bytes);
    if (!np) return NULL;

    if (old > bytes) old = bytes;
    if (old) memcpy(np, p, old);
    yfree(p, 0);
    return np;
}

void yfree(void* p, size_t bytes)
{
    if (!p) return;
    /* Resolve the allocation base via VirtualQuery: the pointer may be an
     * offset base (YOLO_SKEW), and MEM_RELEASE requires the original base address. */
    MEMORY_BASIC_INFORMATION mbi;
    void* base = p;
    size_t cap = 0;
    if (VirtualQuery(p, &mbi, sizeof(mbi)) == sizeof(mbi) && mbi.AllocationBase) {
        base = mbi.AllocationBase;
        cap  = (size_t)mbi.RegionSize;
    }
    /* C1：够大的块先留在池里跨帧复用，池满了才真还给系统 */
    if (cap && pool_put(base, cap)) { note_free(bytes); return; }
    VirtualFree(base, 0, MEM_RELEASE);
    note_free(bytes);
}

/* ================= 对齐分配 ================= */
/*
 * VirtualAlloc 天然 64KB 页对齐，因此：
 *   - align <= 4096  → 直接 yalloc 即可满足
 *   - align >  4096  → 额外分配 header + 余量再手工对齐
 */

void* yalloc_aligned(size_t bytes, size_t align)
{
    if (bytes == 0) return NULL;
    if (align == 0) align = 16;
    if (!is_pow2(align)) {
        yerr_set("对齐值必须是 2 的幂：%u", (unsigned)align);
        return NULL;
    }

    if (align <= 4096) {
        return yalloc(round_up(bytes, align));
    }

    /* 大对齐场景：分配 [header][对齐余量][用户数据] */
    const size_t hdr = sizeof(YArenaHdr);
    const size_t total = hdr + align + bytes;

    YArenaHdr* h = (YArenaHdr*)yalloc(total);
    if (!h) return NULL;

    uintptr_t raw      = (uintptr_t)(h + 1);
    uintptr_t aligned  = (raw + align - 1) / align * align;

    h->magic = MEM_MAGIC;
    h->pad   = 0;
    h->bytes = bytes;
    h->align = align;
    h->base  = h;
    return (void*)aligned;
}

void yfree_aligned(void* p, size_t bytes, size_t align)
{
    if (!p) return;

    if (align <= 4096) { yfree(p, bytes); return; }

    /*
     * 大对齐：用 magic 反查 header。
     * header 位于用户指针下方不超过 align 字节处，因此按 4 字节步长向下扫描
     * （32 位下 4 字节步长可覆盖所有指针对齐）。
     */
    uintptr_t aligned = (uintptr_t)p;
    uintptr_t q = aligned;
    YArenaHdr* found = NULL;

    /* 最多回溯 align + sizeof(hdr) 字节 */
    uintptr_t limit = (aligned >= (align + sizeof(YArenaHdr))) ? aligned - (align + sizeof(YArenaHdr)) : 0;
    q = aligned - 4;
    while (q >= limit) {
        YArenaHdr* cand = (YArenaHdr*)q;
        if (cand->magic == MEM_MAGIC && cand->align == align) { found = cand; break; }
        q -= 4;
    }

    if (found) {
        size_t total = sizeof(YArenaHdr) + found->align + found->bytes;
        yfree(found->base, total);
    } else {
        /* 未找到 header（理论上不该发生），保守按原大小释放 */
        yfree((void*)p, bytes);
    }
}

/* ================= Arena ================= */
/*
 * 设计：块链式（block chain）
 *   Arena 持有一串等大块，逐出连接；已分配的指针在其所属块释放前始终有效。
 *   这样既摊销了分配开销，又不会像"双缓冲"那样让旧指针悬空。
 */

typedef struct YABlock {
    struct YABlock* next;
    uint8_t*        data;
    size_t          cap;
    size_t          used;
} YABlock;

struct YArena {
    YABlock* blocks;      /* 链表头（整体释放用） */
    YABlock* current;     /* 当前分配块 */
    size_t   block_size;
    size_t   total_used;
};

YStatus yarena_create(size_t reserve_bytes, YArena** out)
{
    if (!out) return YERR_INVALID_ARG;
    *out = NULL;
    YArena* a = (YArena*)yalloc(sizeof(YArena));
    if (!a) return YERR_OUT_OF_MEMORY;
    YStatus st = yarena_init(a, reserve_bytes);
    if (st != YOK) { yfree(a, sizeof(YArena)); return st; }
    *out = a;
    return YOK;
}

size_t yarena_blocks(const YArena* a)
{
    if (!a) return 0;
    size_t n = 0;
    const YABlock* b = a->blocks;
    while (b) { n++; b = b->next; }
    return n;
}

YStatus yarena_init(YArena* a, size_t reserve_bytes)
{
    if (!a) return YERR_INVALID_ARG;
    a->blocks     = NULL;
    a->current    = NULL;
    a->block_size = reserve_bytes ? reserve_bytes : (size_t)(1u << 20); /* 默认至少 1MB */
    a->total_used = 0;

    YABlock* b = (YABlock*)yalloc(sizeof(YABlock));
    if (!b) return YERR_OUT_OF_MEMORY;

    b->data = (uint8_t*)VirtualAlloc(NULL, a->block_size,
                                     MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!b->data) {
        yfree(b, sizeof(YABlock));
        yerr_set("内存池初始化失败：预留 %u 字节", (unsigned)a->block_size);
        return YERR_OUT_OF_MEMORY;
    }
    b->next = NULL;
    b->cap  = a->block_size;
    b->used = 0;

    a->blocks  = b;
    a->current = b;
    return YOK;
}

void* yarena_alloc_aligned(YArena* a, size_t bytes, size_t align)
{
    if (!a || !a->blocks || bytes == 0) return NULL;
    if (align == 0) align = 16;
    if (!is_pow2(align)) return NULL;

    const size_t need = round_up(bytes, 16);

    YABlock* b = a->current ? a->current : a->blocks;
    size_t off = (b->used + align - 1) / align * align;

    if (off + need > b->cap) {
        /* 当前块剩余不足 → 逐出新块 */
        size_t nb_size = a->block_size;
        if (nb_size < need) nb_size = need;   /* 大请求单独给足 */

        YABlock* nb = (YABlock*)yalloc(sizeof(YABlock));
        if (!nb) return NULL;

        nb->data = (uint8_t*)VirtualAlloc(NULL, nb_size,
                                         MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!nb->data) {
            yfree(nb, sizeof(YABlock));
            yerr_set("内存池扩容失败：需要 %u 字节", (unsigned)nb_size);
            return NULL;
        }
        nb->cap = nb_size;
        nb->used = 0;
        nb->next = NULL;

        /* 接到链尾（通常只有一两块，直接遍历足够） */
        YABlock* tail = a->blocks;
        while (tail->next) tail = tail->next;
        tail->next = nb;

        b = nb;
        off = 0;
        a->block_size = nb_size;
        a->current = nb;
    }

    uint8_t* p = b->data + off;
    b->used     = off + need;
    a->total_used += need;
    note_alloc(need);
    return p;
}

void* yarena_alloc(YArena* a, size_t bytes)
{
    return yarena_alloc_aligned(a, bytes, 16);
}

void yarena_free(YArena* a)
{
    if (!a || !a->blocks) return;

    YABlock* b = a->blocks;
    while (b) {
        YABlock* next = b->next;
        if (b->data) {
            VirtualFree(b->data, 0, MEM_RELEASE);
            note_free(b->cap);
        }
        yfree(b, sizeof(YABlock));
        b = next;
    }
    a->blocks     = NULL;
    a->current    = NULL;
    a->total_used = 0;
}

size_t yarena_used(const YArena* a)
{
    return a ? a->total_used : 0;
}

/* ================= 统计 ================= */
size_t ymem_live_bytes(void)  { return g_live; }
size_t ymem_peak_bytes(void)  { return g_peak; }
size_t ymem_alloc_count(void) { return g_count; }

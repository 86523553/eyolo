/*
 * yops_shape.c -- 形状类与索引类算子
 *
 * 这一组算子的特点是「不改变数值，只重排/搬运」，所以大量可以用 memcpy。
 * 但必须按**元素尺寸**搬运：Shape/Gather/TopK(indices)/Cast 都会产出 int64，
 * 若一律按 4 字节处理，int64 张量会串位，形状参数直接变成垃圾值
 * （yolo11 的 attention 就是这样崩的：Shape→Gather→Concat→Reshape 链
 *   拿到的目标形状全是错的）。
 */
#include "yops.h"
#include "ymem.h"
#include "ythread.h"

#include <stdlib.h>
#include <string.h>

/* 元素字节数（本文件内统一入口，避免各处写死 4） */
#define YES(t) yt_esize((t)->dtype)

/* ================= Reshape（纯拷贝） ================= */
YStatus yop_reshape(const YTensor* x, YTensor* y, const int* dims, int nd)
{
    if (!x || !y || !dims) return YERR_INVALID_ARG;
    if (y->data != x->data) {
        /* 典型场景：独立输出缓冲，直接复制后改形状 */
        if (y->numel < x->numel) {
            yerr_set("Reshape 输出空间不足");
            return YERR_INVALID_ARG;
        }
        memcpy(y->data, x->data, (size_t)x->numel * YES(x));
    }
    return yt_reshape(y, dims, nd);
}

/* ================= Transpose ================= */
/* ================= Transpose（并行） ================= */

typedef struct TrCtx {
    const unsigned char* px;
    unsigned char*       py;
    int in_stride_by_out[YT_MAX_DIMS];
    int out_dims[YT_MAX_DIMS];
    int nd;
    int es;
} TrCtx;

static void transpose_task(void* vctx, int b, int e)
{
    TrCtx* c = (TrCtx*)vctx;
    int idx[YT_MAX_DIMS];
    int d;

    /* 从起点 b 反解出各维索引 */
    long long r = b;
    for (d = c->nd - 1; d >= 0; d--) {
        idx[d] = (int)(r % c->out_dims[d]);
        r /= c->out_dims[d];
    }

    /* 由索引算输入起始偏移 */
    long long off = 0;
    for (d = 0; d < c->nd; d++)
        off += (long long)idx[d] * c->in_stride_by_out[d];

    if (c->es == 4) {
        const float* ps = (const float*)c->px;
        float* pd = (float*)c->py;
        for (int i = b; i < e; i++) {
            pd[i] = ps[off];
            for (d = c->nd - 1; d >= 0; d--) {
                if (++idx[d] < c->out_dims[d]) { off += c->in_stride_by_out[d]; break; }
                off -= (long long)c->in_stride_by_out[d] * (c->out_dims[d] - 1);
                idx[d] = 0;
            }
        }
    } else {
        for (int i = b; i < e; i++) {
            memcpy(c->py + (long long)i * c->es, c->px + off * c->es, (size_t)c->es);
            for (d = c->nd - 1; d >= 0; d--) {
                if (++idx[d] < c->out_dims[d]) { off += c->in_stride_by_out[d]; break; }
                off -= (long long)c->in_stride_by_out[d] * (c->out_dims[d] - 1);
                idx[d] = 0;
            }
        }
    }
}

YStatus yop_transpose(const YTensor* x, YTensor* y, const int* perm, int nd)
{
    if (!x || !y || !y->data || !perm) return YERR_INVALID_ARG;
    if (nd != x->ndim) {
        yerr_set("Transpose 维度不匹配：输入 %d 维，perm %d 个", x->ndim, nd);
        return YERR_INVALID_ARG;
    }

    /* 校验 perm 是合法排列 */
    int seen[YT_MAX_DIMS];
    memset(seen, 0, sizeof(seen));
    for (int i = 0; i < nd; i++) {
        if (perm[i] < 0 || perm[i] >= nd || seen[perm[i]]) {
            yerr_set("Transpose perm 非法");
            return YERR_INVALID_ARG;
        }
        seen[perm[i]] = 1;
    }

    /* 输出的第 i 维对应输入的第 perm[i] 维 */
    int in_stride_by_out[YT_MAX_DIMS];
    for (int i = 0; i < nd; i++) in_stride_by_out[i] = x->strides[perm[i]];

    const int n = y->numel;
    if (n <= 0) return YOK;

    TrCtx tc;
    tc.px = (const unsigned char*)x->data;
    tc.py = (unsigned char*)y->data;
    tc.nd = nd;
    tc.es = YES(x);
    for (int i = 0; i < nd; i++) {
        tc.in_stride_by_out[i] = in_stride_by_out[i];
        tc.out_dims[i] = y->dims[i];
    }

    /*
     * 按输出线性索引并行：每个任务从起点反解出各维索引与输入偏移，
     * 之后继续用 odometer 递推，各任务区间互不重叠，无需同步。
     *
     * 原实现完全串行，且每个元素一次 memcpy(.., .., 4)——
     * 4 字节 memcpy 会被编译成一串长度判断，是明显的实现缺陷。
     */
    if (n >= 4096 && ypool_cpu_count() > 1)
        yparallel_for(n, 2048, transpose_task, &tc);
    else
        transpose_task(&tc, 0, n);

    return YOK;
}

/* ================= Unsqueeze（纯拷贝，只改形状） ================= */
YStatus yop_unsqueeze(const YTensor* x, YTensor* y, int axis)
{
    if (!x || !y) return YERR_INVALID_ARG;
    int nd = x->ndim + 1;
    if (axis < 0) axis += nd;
    if (axis < 0 || axis >= nd) {
        yerr_set("Unsqueeze 轴非法：%d", axis);
        return YERR_INVALID_ARG;
    }

    int d[YT_MAX_DIMS];
    int k = 0;
    for (int i = 0; i < nd; i++) {
        if (i == axis) d[i] = 1;
        else           d[i] = x->dims[k++];
    }
    return yt_reshape(y, d, nd);
}

/* ================= Flatten ================= */
YStatus yop_flatten(const YTensor* x, YTensor* y, int axis)
{
    if (!x || !y) return YERR_INVALID_ARG;
    int nd = x->ndim;
    if (axis < 0) axis += nd;
    if (axis < 0 || axis > nd) {
        yerr_set("Flatten 轴非法：%d", axis);
        return YERR_INVALID_ARG;
    }

    long long outer = 1, inner = 1;
    for (int i = 0; i < axis; i++)  outer *= x->dims[i];
    for (int i = axis; i < nd; i++) inner *= x->dims[i];

    int d[2] = { (int)outer, (int)inner };
    return yt_reshape(y, d, 2);
}

/* ================= Concat ================= */
/* ================= Concat（并行） ================= */

#define CAT_MAX_IN 16

/* H3：块拷贝快路按输出字节并行时的每块最小字节 / 过订阅倍数 */
#define CAT_PAR_MIN       (256 * 1024)   /* 总量小于这个值就不值得并行 */
#define CAT_PAR_MINBLK    (64 * 1024)    /* 单个块不小于这个值 */
#define CAT_PAR_OVERSUB   4              /* 块数 = 线程数 × 4，抹平尾差 */

/* 按输出字节切块搬运的上下文 */
typedef struct CatBCtx {
    const unsigned char* px[CAT_MAX_IN];   /* 各输入源指针（空输入为 NULL） */
    int                  alen[CAT_MAX_IN]; /* 各输入 axis 维长度 */
    int                  off[CAT_MAX_IN];  /* 各输入在输出 axis 上的起始偏移 */
    int                  cnt;
    unsigned char*       py;               /* 输出首址 */
    size_t               chunk;            /* inner * es，一个 axis 位置的字节数 */
    int                  axis_len;         /* 输出 axis 总长 */
    int                  outer_n;          /* axis 左侧的块数 */
    size_t               total;            /* 输出总字节 */
    size_t               bpb;              /* 每个并行块的字节数 */
} CatBCtx;

static int  g_cat_par = 1;   /* 实测开启更优：51.48 -> 49.21 ms */
static int  g_cat_par_inited = 0;

static int cat_par_on(void)
{
    if (!g_cat_par_inited) {
        const char* v = getenv("YOLO_CATPAR");
        g_cat_par = (v && *v && *v == '0') ? 0 : 1;
        g_cat_par_inited = 1;
    }
    return g_cat_par;
}

/*
 * 搬运输出的字节区间 [bi*bpb, ei*bpb)。
 * 与每个 (o,t) 拷贝段求交，交集非空才 memcpy。
 * 写端不重叠、读端也不重叠，所以不需要任何同步。
 */
static void concat_bytes_task(void* vctx, int bi, int ei)
{
    CatBCtx* c = (CatBCtx*)vctx;
    size_t B0 = (size_t)bi * c->bpb;
    size_t B1 = (size_t)ei * c->bpb;
    if (B1 > c->total) B1 = c->total;
    if (B0 >= B1) return;

    const size_t chunk = c->chunk;
    for (int o = 0; o < c->outer_n; o++) {
        const size_t obase = (size_t)o * (size_t)c->axis_len * chunk;
        for (int t = 0; t < c->cnt; t++) {
            if (!c->px[t] || c->alen[t] <= 0) continue;
            const size_t seg  = (size_t)c->alen[t] * chunk;
            const size_t dst0 = obase + (size_t)c->off[t] * chunk;
            const size_t src0 = (size_t)o * seg;
            size_t lo = (dst0 > B0) ? dst0 : B0;
            size_t hi = (dst0 + seg < B1) ? (dst0 + seg) : B1;
            if (lo < hi)
                memcpy(c->py + lo, c->px[t] + src0 + (lo - dst0), hi - lo);
        }
    }
}

typedef struct CatCtx {
    const YTensor** xs;
    int cnt;
    YTensor*      y;
    int axis;
    int inner;        /* 轴右侧元素数（一块连续内存的大小） */
    int axis_len;     /* 输出在 axis 上的总长度 */
    int es;
    unsigned char* py;
    int off[CAT_MAX_IN];   /* 各输入在 axis 上的起始偏移 */
    /* F3：外侧（axis 左边）各维的步长，单位 = inner 块数 */
    int yflat[YT_MAX_DIMS];                 /* 解码 o 用的扁平步长 */
    int x_os[CAT_MAX_IN][YT_MAX_DIMS];      /* 各输入外侧步长，广播维=0 */
    int x_alen[CAT_MAX_IN];                 /* 各输入 axis 维长度 */
    int bcast_any;                          /* 有输入需要广播外侧维 */
} CatCtx;

static void concat_task(void* vctx, int b, int e)
{
    CatCtx* c = (CatCtx*)vctx;

    /* 任务号 = o * axis_len + a，即「输出第 o 个外层块的第 a 个轴位置」 */
    for (int i = b; i < e; i++) {
        const int o = i / c->axis_len;
        const int a = i - o * c->axis_len;

        int t = 0;
        while (t + 1 < c->cnt && a >= c->off[t + 1]) t++;

        const YTensor* x = c->xs[t];
        if (!x || !x->data) continue;

        const int local_a = a - c->off[t];
        const long long chunk = (long long)c->inner * c->es;

        /*
         * F3：外侧（axis 左边）各维必须按广播算源偏移。
         *   老代码直接用 o * x->dims[axis]，等于假设每个输入的外侧维都和输出一样。
         *   单张时外侧维全是 1，永远成立；合批就出事：
         *   CLS token 常量 [1,1,384] 与激活 [N,2025,384] 沿 axis=1 拼，
         *   o>=1 时从一个只有 384 个元素的常量里按 o*384 去读 —— 越界。
         *   广播维（输入该维为 1）步长取 0，就自然复用同一份常量。
         *   无广播时退化成老公式，热路径不额外开销。
         */
        long long so = 0;
        if (c->bcast_any) {
            int tmp = o;
            for (int d = c->axis - 1; d >= 0; d--) {
                const int cd = tmp / c->yflat[d];
                tmp -= cd * c->yflat[d];
                so += (long long)cd * c->x_os[t][d];
            }
        } else {
            so = (long long)o * c->x_alen[t];
        }

        const long long src = (so + local_a) * chunk;
        const long long dst = ((long long)o * c->axis_len + a) * chunk;

        memcpy(c->py + dst, (const unsigned char*)x->data + src, (size_t)chunk);
    }
}

YStatus yop_concat(const YTensor** xs, int cnt, YTensor* y, int axis)
{
    if (!xs || cnt <= 0 || !y || !y->data) return YERR_INVALID_ARG;
    if (axis < 0) axis += y->ndim;
    if (axis < 0 || axis >= y->ndim) {
        yerr_set("Concat 轴非法：%d", axis);
        return YERR_INVALID_ARG;
    }

    int inner = 1;
    for (int i = axis + 1; i < y->ndim; i++) inner *= y->dims[i];
    int outer_n = 1;
    for (int i = 0; i < axis; i++) outer_n *= y->dims[i];

    const int es = YES(y);
    unsigned char* py = (unsigned char*)y->data;
    const int axis_len = y->dims[axis];

    if (cnt > CAT_MAX_IN) {
        /* 输入太多时退回串行（罕见，且并行收益本就有限） */
        for (int o = 0; o < outer_n; o++) {
            int axis_off = 0;
            for (int t = 0; t < cnt; t++) {
                const YTensor* x = xs[t];
                if (!x || !x->data) continue;
                const int xa = x->dims[axis];
                /* F3：外侧维为 1 的输入按广播取步长（与 concat_task 同款） */
                long long so = 0;
                {
                    int tmp = o;
                    for (int d = axis - 1; d >= 0; d--) {
                        int fl = 1;
                        for (int k = d + 1; k < axis; k++) fl *= y->dims[k];
                        if (fl <= 0) fl = 1;
                        const int cd = tmp / fl;
                        tmp -= cd * fl;
                        if (x->dims[d] != 1) {
                            int st_ = xa;
                            for (int k = d + 1; k < axis; k++) st_ *= x->dims[k];
                            so += (long long)cd * st_;
                        }
                    }
                }
                for (int a = 0; a < xa; a++) {
                    const long long src = (so + a) * inner * es;
                    const long long dst = ((long long)o * axis_len + axis_off + a) * inner * es;
                    memcpy(py + dst, (const unsigned char*)x->data + src, (size_t)inner * es);
                }
                axis_off += xa;
            }
        }
        return YOK;
    }

    CatCtx cc;
    memset(&cc, 0, sizeof(cc));
    cc.xs       = xs;
    cc.cnt      = cnt;
    cc.y        = y;
    cc.axis     = axis;
    cc.inner    = inner;
    cc.axis_len = axis_len;
    cc.es       = es;
    cc.py       = py;

    /* 各输入在轴上的起始偏移（累积） */
    cc.off[0] = 0;
    for (int t = 1; t < cnt; t++) {
        const YTensor* p = xs[t - 1];
        cc.off[t] = cc.off[t - 1] + ((p && p->data) ? p->dims[axis] : 0);
    }

    /*
     * F3：外侧各维步长表 + 合法性校验。
     *
     * 以前输入外侧维小于输出时是越界读 —— 不崩、不报错、只是结果错，
     * 只有逐节点对形状 + 逐位对数据才抓得到。这里改成：
     *   合法（相等，或该维为 1 可广播）-> 正常算
     *   非法                        -> 明确中文报错，绝不静默读越界内存
     */
    for (int d = 0; d < axis; d++) {
        int s = 1;
        for (int k = d + 1; k < axis; k++) s *= y->dims[k];
        cc.yflat[d] = (s > 0) ? s : 1;
    }
    for (int t = 0; t < cnt; t++) {
        const YTensor* x = xs[t];
        if (!x || !x->data) { cc.x_alen[t] = 0; continue; }

        /*
         * F3：把输入的秩对齐到输出（不足左侧补 1，超出右侧对齐）。
         *   常量折叠时形状链上的张量常常是 1 维标量，秩天然不齐，
         *   一律要求同秩会把正常的折叠判成错误（F3f 踩过，yolo11n-seg
         *   在 N=1 就挂了）。ONNX 的广播规则本来就是右对齐 + 左补 1。
         */
        int xd[YT_MAX_DIMS];
        if (x->ndim <= y->ndim) {
            const int pad = y->ndim - x->ndim;
            for (int d = 0; d < y->ndim; d++)
                xd[d] = (d < pad) ? 1 : x->dims[d - pad];
        } else {
            const int off = x->ndim - y->ndim;
            for (int d = 0; d < y->ndim; d++) xd[d] = x->dims[d + off];
        }

        cc.x_alen[t] = xd[axis];
        for (int d = axis - 1; d >= 0; d--) {
            int s = xd[axis];
            for (int k = d + 1; k < axis; k++) s *= xd[k];
            /* 该维为 1 -> 广播，步长取 0；否则用输入自己的步长 */
            cc.x_os[t][d] = (xd[d] == 1) ? 0 : s;
            if (xd[d] != y->dims[d]) cc.bcast_any = 1;
            /*
             * 输入该维 >1 却小于输出该维 -> 外层坐标会超出输入范围，
             * 那正是本轮修掉的越界读。这是真错误，明确报出来，
             * 绝不再静默读越界内存。
             */
            if (xd[d] != 1 && xd[d] < y->dims[d]) {
                yerr_set("Concat 第 %d 个输入第 %d 维是 %d，小于输出的 %d，无法广播",
                         t, d, xd[d], y->dims[d]);
                return YERR_INVALID_ARG;
            }
        }
    }

    /*
     * H3 快路：无广播时，输入 t 在外层块 o 内的整段 [0, x_alen[t])
     * 在源端与目的端**都是连续的**：
     *   源端 flat 区间   [o*x_alen[t]*inner, (o+1)*x_alen[t]*inner)
     *   目的端         [(o*axis_len+off[t])*inner, (…+x_alen[t])*inner)
     * 所以每个 (o, t) 一次 memcpy 就能搬完。
     *
     * 原来的 (o, a) 粒度：调用次数 = outer_n * axis_len。
     * 深层特征图上 inner 只有 20~80 个 float，
     * 单次 memcpy 只有 80~320 字节 —— 函数调用与
     * 短拷贝开销占了绝大部分。实测 Concat 占
     * 全前向 10.3%，且 1→10 线程完全没有加速。
     *
     * 有广播时源偏移要按 x_os 逐维解码，
     * 不连续，继续走下面的 concat_task。
     */
    if (!cc.bcast_any && cc.inner > 0 && cc.es > 0) {
        const size_t chunk = (size_t)cc.inner * (size_t)cc.es;
        const size_t total_bytes = (size_t)outer_n * (size_t)cc.axis_len * chunk;

        /*
         * H3（下半场）：块拷贝快路再按「输出字节」并行。
         *
         * 输出本身连续，任意字节区间 [B0,B1) 都能唯一映射回若干个 (o,t) 拷贝段，
         * 所以直接拿字节当并行粒度，写端天然不重叠、读端也不重叠，无需加锁。
         *
         * 旧注释里「并行反而更慢 9.6->12.0 毫秒」的结论不适用这里：
         * 那是对 (o,a) 粒度的小 memcpy 测的（单次只搬 80~320 字节，
         * 瓶颈在函数开销上）。改成每 (o,t) 一次大块 memcpy 之后，
         * 瓶颈回到带宽，并行才重新有意义。YOLO_CATPAR=1 就是留给这次 A/B 的。
         */
        CatBCtx bc;
        bc.cnt      = cnt;
        bc.py       = cc.py;
        bc.chunk    = chunk;
        bc.axis_len = cc.axis_len;
        bc.outer_n  = outer_n;
        bc.total    = total_bytes;
        for (int t = 0; t < cnt; t++) {
            const YTensor* x = cc.xs[t];
            bc.px[t]   = (x && x->data) ? (const unsigned char*)x->data : NULL;
            bc.alen[t] = cc.x_alen[t];
            bc.off[t]  = cc.off[t];
        }

        size_t bpb = total_bytes;
        const int nthreads = ypool_threads();
        if (cat_par_on() && nthreads > 1 && total_bytes >= (size_t)CAT_PAR_MIN) {
            bpb = total_bytes / (size_t)(nthreads * CAT_PAR_OVERSUB);
            if (bpb < (size_t)CAT_PAR_MINBLK) bpb = (size_t)CAT_PAR_MINBLK;
        }
        bc.bpb = bpb;

        const int nblk = (int)((total_bytes + bpb - 1) / bpb);
        if (nblk > 1)
            yparallel_for(nblk, 1, concat_bytes_task, &bc);
        else
            concat_bytes_task(&bc, 0, nblk);

        return YOK;
    }

    /*
     * 实测结论：并行化反而更慢（9.6ms -> 12.0ms），所以默认串行。
     *
     * 原因：Concat 是纯 memcpy，单线程已经跑到约 30GB/s，接近这台机器的
     * 双通道内存带宽上限（i9-10900K 理论 46.9GB/s）。20 个线程同时搬，
     * 拿不到更多带宽，只叠加了调度与争用开销。
     *
     * 并行实现保留在 concat_task 里：将来如果换到带宽更宽的机器
     * （或多路服务器），把下面的 concat_parallel 改成 1 即可启用。
     */
    const int total = outer_n * axis_len;
    const int concat_parallel = 0;

    if (concat_parallel && total >= 64 && ypool_cpu_count() > 1)
        yparallel_for(total, 4, concat_task, &cc);
    else
        concat_task(&cc, 0, total);

    return YOK;
}

/* ================= Slice ================= */
YStatus yop_slice(const YTensor* x, YTensor* y,
                  const int64_t* starts, const int64_t* ends,
                  const int64_t* axes, const int64_t* steps, int n)
{
    if (!x || !y || !y->data || !starts || !ends) return YERR_INVALID_ARG;

    /* 逐维算出起点/步长/取几个 */
    int st[YT_MAX_DIMS], sp[YT_MAX_DIMS], cnt[YT_MAX_DIMS];
    for (int d = 0; d < x->ndim; d++) { st[d] = 0; sp[d] = 1; cnt[d] = x->dims[d]; }

    for (int i = 0; i < n; i++) {
        int d = (axes ? (int)axes[i] : i);
        if (d < 0) d += x->ndim;
        if (d < 0 || d >= x->ndim) continue;

        const int dim = x->dims[d];
        int step = (steps ? (int)steps[i] : 1);
        if (step == 0) step = 1;

        /* E1b：end 常写 INT64_MAX（切到末尾），先按 int64 clamp 再收窄，
           直接 (int) 会截断成 -1，切片长度算少两个。 */
        int64_t s = starts[i];
        int64_t e = ends[i];
        const int64_t dim64 = (int64_t)dim;

        if (s < 0) s += dim64;
        if (e < 0) e += dim64;

        if (step > 0) {
            if (s < 0) s = 0;
            if (s > dim64) s = dim64;
            if (e < 0) e = 0;
            if (e > dim64) e = dim64;
            if (e < s) e = s;
        } else {
            /* 负步长在 YOLO 里不出现，退化为全维避免静默错位 */
            s = 0; e = dim64; step = 1;
        }

        st[d]  = (int)s;
        sp[d]  = step;
        cnt[d] = (int)((e - s + step - 1) / step);
    }

    const int es = YES(x);
    const unsigned char* px = (const unsigned char*)x->data;
    unsigned char* py = (unsigned char*)y->data;

    int idx[YT_MAX_DIMS];
    memset(idx, 0, sizeof(idx));

    /* 初始偏移必须叠加各维起点，否则 start>0 时结果整体前移 */
    long long off = 0;
    for (int d = 0; d < x->ndim; d++)
        off += (long long)st[d] * x->strides[d];

    const int total = y->numel;

    for (int i = 0; i < total; i++) {
        memcpy(py + (long long)i * es, px + off * es, (size_t)es);
        for (int d = x->ndim - 1; d >= 0; d--) {
            if (++idx[d] < cnt[d]) { off += (long long)sp[d] * x->strides[d]; break; }
            off -= (long long)(cnt[d] - 1) * sp[d] * x->strides[d];
            idx[d] = 0;
        }
    }
    return YOK;
}

/* ================= Split ================= */

YStatus yop_split_sizes(const YTensor* x, YTensor** outs, const int* sizes,
                        int n, int axis)
{
    if (!x || !outs || n <= 0) return YERR_INVALID_ARG;
    if (axis < 0) axis += x->ndim;
    if (axis < 0 || axis >= x->ndim) return YERR_INVALID_ARG;

    int inner = 1;
    for (int i = axis + 1; i < x->ndim; i++) inner *= x->dims[i];
    int outer = 1;
    for (int i = 0; i < axis; i++) outer *= x->dims[i];

    const int axis_len = x->dims[axis];
    const int es = YES(x);
    const unsigned char* px = (const unsigned char*)x->data;

    int offset = 0;
    for (int t = 0; t < n; t++) {
        YTensor* y = outs[t];
        if (!y || !y->data) continue;

        /* 有显式尺寸就用，否则等分 */
        int per = sizes ? sizes[t] : (axis_len / n);
        if (per <= 0) continue;

        const int y_axis = y->dims[axis];
        if (y_axis != per) {
            yerr_set("Split 第 %d 份尺寸不符：预期 %d，实际缓冲 %d", t, per, y_axis);
            return YERR_INVALID_ARG;
        }

        unsigned char* py = (unsigned char*)y->data;
        for (int o = 0; o < outer; o++) {
            const long long src = ((long long)o * axis_len + offset) * inner * es;
            const long long dst = (long long)o * per * inner * es;
            memcpy(py + dst, px + src, (size_t)per * inner * es);
        }
        offset += per;
    }
    return YOK;
}

YStatus yop_split(const YTensor* x, YTensor** outs, int n, int axis)
{
    return yop_split_sizes(x, outs, NULL, n, axis);
}

/* ================= Gather ================= */
YStatus yop_gather(const YTensor* x, const YTensor* idx, YTensor* y, int axis)
{
    if (!x || !idx || !y || !y->data) return YERR_INVALID_ARG;
    if (axis < 0) axis += x->ndim;
    if (axis < 0 || axis >= x->ndim) return YERR_INVALID_ARG;

    int inner = 1;
    for (int i = axis + 1; i < x->ndim; i++) inner *= x->dims[i];
    int outer = 1;
    for (int i = 0; i < axis; i++) outer *= x->dims[i];

    const int dim = x->dims[axis];
    const int nin = idx->numel;
    const int es = YES(x);
    const unsigned char* px = (const unsigned char*)x->data;
    unsigned char* py = (unsigned char*)y->data;

    /* 索引允许 int64 或 float */
    for (int o = 0; o < outer; o++) {
        for (int k = 0; k < nin; k++) {
            int gi;
            if (idx->dtype == YT_I64) gi = (int)((const int64_t*)idx->data)[k];
            else                       gi = (int)((const float*)idx->data)[k];
            if (gi < 0) gi += dim;
            if (gi < 0) gi = 0;
            if (gi >= dim) gi = dim - 1;

            const long long src = ((long long)o * dim + gi) * inner * es;
            const long long dst = ((long long)o * nin + k) * inner * es;
            memcpy(py + dst, px + src, (size_t)inner * es);
        }
    }
    return YOK;
}

/* ================= GatherElements ================= */
YStatus yop_gather_elements(const YTensor* x, const YTensor* idx, YTensor* y, int axis)
{
    if (!x || !idx || !y || !y->data) return YERR_INVALID_ARG;
    if (axis < 0) axis += x->ndim;
    if (axis < 0 || axis >= x->ndim) return YERR_INVALID_ARG;

    int inner = 1;
    for (int i = axis + 1; i < x->ndim; i++) inner *= x->dims[i];
    const int dim = x->dims[axis];
    const int axis_len_y = y->dims[axis];
    int outer = 1;
    for (int i = 0; i < axis; i++) outer *= y->dims[i];

    const int es = YES(x);
    const unsigned char* px = (const unsigned char*)x->data;
    unsigned char* py = (unsigned char*)y->data;

    for (int o = 0; o < outer; o++) {
        for (int a = 0; a < axis_len_y; a++) {
            for (int in = 0; in < inner; in++) {
                const long long pos = ((long long)o * axis_len_y + a) * inner + in;
                int gi;
                if (idx->dtype == YT_I64) gi = (int)((const int64_t*)idx->data)[pos];
                else                       gi = (int)((const float*)idx->data)[pos];
                if (gi < 0) gi += dim;
                if (gi < 0) gi = 0;
                if (gi >= dim) gi = dim - 1;

                const long long src = (((long long)o * dim + gi) * inner + in) * es;
                memcpy(py + pos * es, px + src, (size_t)es);
            }
        }
    }
    return YOK;
}

/* ================= Shape ================= */
YStatus yop_shape(const YTensor* x, YTensor* y)
{
    if (!x || !y || !y->data) return YERR_INVALID_ARG;
    if (y->dtype != YT_I64 || y->numel < x->ndim) {
        yerr_set("Shape 输出必须为 int64 且长度 >= 维度数");
        return YERR_INVALID_ARG;
    }
    int64_t* p = (int64_t*)y->data;
    for (int i = 0; i < x->ndim; i++) p[i] = (int64_t)x->dims[i];
    return YOK;
}

/* ================= Range ================= */
YStatus yop_range(double start, double limit, double delta, YTensor* y)
{
    if (!y || !y->data) return YERR_INVALID_ARG;
    if (delta == 0.0) {
        yerr_set("Range 步长不能为 0");
        return YERR_INVALID_ARG;
    }

    int64_t* p = (int64_t*)y->data;
    const int n = y->numel;
    double v = start;
    for (int i = 0; i < n; i++) {
        p[i] = (int64_t)v;
        v += delta;
    }
    return YOK;
}

/* ================= Expand（广播复制） ================= */
YStatus yop_expand(const YTensor* x, YTensor* y, const int* target, int nd)
{
    if (!x || !y || !y->data || !target) return YERR_INVALID_ARG;

    int esa[YT_MAX_DIMS];

    /* 计算输入各维在输出坐标系下的有效步长（广播维为 0） */
    int off = nd - x->ndim;
    for (int i = 0; i < nd; i++) {
        int xi = i - off;
        esa[i] = (xi < 0) ? 0 : ((x->dims[xi] == 1) ? 0 : x->strides[xi]);
    }

    const int es = YES(x);
    const unsigned char* px = (const unsigned char*)x->data;
    unsigned char* py = (unsigned char*)y->data;

    int idx[YT_MAX_DIMS];
    memset(idx, 0, sizeof(idx));
    long long src = 0;
    const int total = y->numel;

    for (int i = 0; i < total; i++) {
        memcpy(py + (long long)i * es, px + src * es, (size_t)es);
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[d] < y->dims[d]) { src += esa[d]; break; }
            src -= (long long)esa[d] * (y->dims[d] - 1);
            idx[d] = 0;
        }
    }
    return YOK;
}

/* ================= Tile ================= */
/*
 * 通用实现：输出每个维按 reps 平铺，源索引 = 输出索引 % 源该维长度。
 * 之前用的是「按最后一行整块复制」的快捷算法，只在 reps 仅放大末维时成立，
 * 一旦中间维也放大就会取错源行（yolo26 的 Tile [1,1,300] x [1,1,80] 就踩到）。
 */
YStatus yop_tile(const YTensor* x, YTensor* y, const int64_t* reps, int n)
{
    if (!x || !y || !y->data || !reps) return YERR_INVALID_ARG;
    if (n < y->ndim) return YERR_INVALID_ARG;

    const int es = YES(x);
    const unsigned char* px = (const unsigned char*)x->data;
    unsigned char* py = (unsigned char*)y->data;

    const int nd = y->ndim;
    const int off = nd - x->ndim;      /* 输入按右对齐补 1 */

    int od[YT_MAX_DIMS];
    memset(od, 0, sizeof(od));

    const int total = y->numel;
    for (int i = 0; i < total; i++) {
        long long src = 0;
        for (int d = 0; d < nd; d++) {
            int xi = d - off;
            if (xi < 0) continue;
            int xd = x->dims[xi];
            if (xd <= 0) xd = 1;
            src += (long long)(od[d] % xd) * x->strides[xi];
        }
        memcpy(py + (long long)i * es, px + src * es, (size_t)es);

        for (int d = nd - 1; d >= 0; d--) {
            if (++od[d] < y->dims[d]) break;
            od[d] = 0;
        }
    }
    return YOK;
}

/* ================= ConstantOfShape ================= */
YStatus yop_constant_of_shape(YTensor* y, float value)
{
    if (!y || !y->data) return YERR_INVALID_ARG;
    yt_fill(y, value);
    return YOK;
}

/* ================= ReduceMax ================= */
YStatus yop_reduce_max(const YTensor* x, YTensor* y,
                       const int64_t* axes, int naxes, int keepdims)
{
    if (!x || !y || !y->data) return YERR_INVALID_ARG;
    (void)keepdims;

    /* 标记哪些维要被归约 */
    int red[YT_MAX_DIMS];
    memset(red, 0, sizeof(red));

    if (!axes || naxes <= 0) {
        for (int d = 0; d < x->ndim; d++) red[d] = 1;   /* 全归约 */
    } else {
        for (int i = 0; i < naxes; i++) {
            int d = (int)axes[i];
            if (d < 0) d += x->ndim;
            if (d >= 0 && d < x->ndim) red[d] = 1;
        }
    }

    /*
     * 输出索引 = Σ(非归约维的 idx × y 对应维的 stride)。
     * 逐元素累加即可，不必构造中间张量。
     */
    const int nd = x->ndim;
    int ystride_of_dim[YT_MAX_DIMS];
    memset(ystride_of_dim, 0, sizeof(ystride_of_dim));
    /*
     * F3：x 的非归约维按「从左到右」依次对应 y 的第 0,1,2... 维。
     *   老代码从右往左配（k 从 y->ndim-1 递减），等于假设归约维都在最前面。
     *   归约末维 + keepdims=1 时（LayerNorm 就是这种）会把 x 第 0 维
     *   配到步长 1，而正确值是 y->strides[0]。
     *   单张时第 0 维长度为 1，错误步长一次都用不上 —— N=1 完全正常，
     *   合批后批次 1 的累加就写到批次 0 的位置上去了。
     */
    {
        int k = 0;
        for (int d = 0; d < nd; d++) {
            if (!red[d]) {
                ystride_of_dim[d] = (k < y->ndim) ? y->strides[k] : 0;
                k++;
            }
        }
    }

    float* py = (float*)y->data;
    const int on = y->numel;
    for (int i = 0; i < on; i++) py[i] = -3.4e38f;

    const float* px = (const float*)x->data;

    int idx[YT_MAX_DIMS];
    memset(idx, 0, sizeof(idx));
    long long odi = 0;

    for (int i = 0; i < x->numel; i++) {
        if (px[i] > py[odi]) py[odi] = px[i];
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[d] < x->dims[d]) { odi += ystride_of_dim[d]; break; }
            odi -= (long long)ystride_of_dim[d] * (x->dims[d] - 1);
            idx[d] = 0;
        }
    }
    return YOK;
}

/* ================= ReduceMean ================= */
YStatus yop_reduce_mean(const YTensor* x, YTensor* y,
                        const int64_t* axes, int naxes, int keepdims)
{
    if (!x || !y || !y->data) return YERR_INVALID_ARG;
    (void)keepdims;

    int red[YT_MAX_DIMS];
    memset(red, 0, sizeof(red));
    if (!axes || naxes <= 0) {
        for (int d = 0; d < x->ndim; d++) red[d] = 1;
    } else {
        for (int i = 0; i < naxes; i++) {
            int d = (int)axes[i];
            if (d < 0) d += x->ndim;
            if (d >= 0 && d < x->ndim) red[d] = 1;
        }
    }

    const int nd = x->ndim;
    int ystride_of_dim[YT_MAX_DIMS];
    memset(ystride_of_dim, 0, sizeof(ystride_of_dim));
    /*
     * F3：x 的非归约维按「从左到右」依次对应 y 的第 0,1,2... 维。
     *   老代码从右往左配（k 从 y->ndim-1 递减），等于假设归约维都在最前面。
     *   归约末维 + keepdims=1 时（LayerNorm 就是这种）会把 x 第 0 维
     *   配到步长 1，而正确值是 y->strides[0]。
     *   单张时第 0 维长度为 1，错误步长一次都用不上 —— N=1 完全正常，
     *   合批后批次 1 的累加就写到批次 0 的位置上去了。
     */
    {
        int k = 0;
        for (int d = 0; d < nd; d++) {
            if (!red[d]) {
                ystride_of_dim[d] = (k < y->ndim) ? y->strides[k] : 0;
                k++;
            }
        }
    }

    float* py = (float*)y->data;
    const int on = y->numel;
    for (int i = 0; i < on; i++) py[i] = 0.0f;

    const float* px = (const float*)x->data;
    int idx[YT_MAX_DIMS];
    memset(idx, 0, sizeof(idx));
    long long odi = 0;

    for (int i = 0; i < x->numel; i++) {
        py[odi] += px[i];
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[d] < x->dims[d]) { odi += ystride_of_dim[d]; break; }
            odi -= (long long)ystride_of_dim[d] * (x->dims[d] - 1);
            idx[d] = 0;
        }
    }

    long long cnt = 1;
    for (int d = 0; d < nd; d++) if (red[d]) cnt *= x->dims[d];
    if (cnt > 1)
        for (int i = 0; i < on; i++) py[i] /= (float)cnt;
    return YOK;
}

/* ================= Squeeze（内存布局不变，直接拷贝） ================= */
YStatus yop_squeeze(const YTensor* x, YTensor* y)
{
    if (!x || !y || !x->data || !y->data) return YERR_INVALID_ARG;
    if (x->numel != y->numel) return YERR_INVALID_ARG;
    memcpy(y->data, x->data, (size_t)x->numel * YES(x));
    return YOK;
}

/* ================= TopK ================= */
YStatus yop_topk(const YTensor* x, YTensor* values, YTensor* indices, int k)
{
    if (!x || !values || !values->data) return YERR_INVALID_ARG;

    const int nd = x->ndim;
    const int dim = x->dims[nd - 1];
    if (k <= 0 || k > dim) {
        yerr_set("TopK 的 K 非法：%d（末维长度 %d）", k, dim);
        return YERR_INVALID_ARG;
    }

    const int outer = x->numel / dim;
    const float* px = (const float*)x->data;
    float* pv = (float*)values->data;
    int64_t* pi = (indices && indices->data) ? (int64_t*)indices->data : NULL;

    /*
     * 分块预扫式前 K（取代旧的选择式位图 O(k*dim)，8400 选 300 时
     * 250 万次带分支的比较约 5ms；分块后只有约 7 万次标量操作）。
     *
     * 做法：把一行切成 64 元素的块，预处理每块的最大值/下标；
     * 每轮只在 ~132 个块最大值里找全局最大（132 次），取出后在该块内
     * 重扫 64 个元素求新的块最大。总代价 O(dim + k*(nblk+BLK))。
     * 平局规则与 ONNX 一致：同值取下标靠前者（严格大于才替换）。
     */
    const int BLK = 64;
    const int nblk = (dim + BLK - 1) / BLK;
    /* 已选位图 + 块表一起分配；块内重扫必须排除所有已选元素，
     * 否则早先选中的元素会重新成为块最大值被重复选出 */
    float* bmax = (float*)yalloc((size_t)nblk * sizeof(float)
                                 + (size_t)nblk * sizeof(int)
                                 + (size_t)dim);
    if (!bmax) {
        yerr_set("TopK 临时缓冲分配失败");
        return YERR_OUT_OF_MEMORY;
    }
    int* bidx = (int*)(bmax + nblk);
    unsigned char* used = (unsigned char*)(bidx + nblk);

    for (int o = 0; o < outer; o++) {
        const float* row = px + (long long)o * dim;
        float* vrow = pv + (long long)o * k;
        int64_t* irow = pi ? (pi + (long long)o * k) : NULL;

        memset(used, 0, (size_t)dim);

        /* 预处理：每块求 (max, argmax)，块内同值取最小下标 */
        for (int b = 0; b < nblk; b++) {
            const int s = b * BLK;
            const int e = (s + BLK <= dim) ? (s + BLK) : dim;
            float best = row[s];
            int bi = s;
            for (int t = s + 1; t < e; t++) {
                if (row[t] > best) { best = row[t]; bi = t; }
            }
            bmax[b] = best;
            bidx[b] = bi;
        }

        for (int j = 0; j < k; j++) {
            /* 全局最大：扫块表，严格大于 => 平局取靠前的块 */
            float best = bmax[0];
            int bb = 0;
            for (int b = 1; b < nblk; b++) {
                if (bmax[b] > best) { best = bmax[b]; bb = b; }
            }
            const int bi = bidx[bb];
            vrow[j] = best;
            if (irow) irow[j] = bi;
            used[bi] = 1;

            /* 块内重扫：排除所有已选下标，求该块新的 (max, argmax) */
            const int s = bb * BLK;
            const int e = (s + BLK <= dim) ? (s + BLK) : dim;
            float nb = -3.4e38f;
            int nbi = -1;
            for (int t = s; t < e; t++) {
                if (used[t]) continue;
                if (nbi < 0 || row[t] > nb) { nb = row[t]; nbi = t; }
            }
            bmax[bb] = nb;
            bidx[bb] = nbi;
        }
    }

    yfree(bmax, (size_t)nblk * sizeof(float)
                + (size_t)nblk * sizeof(int) + (size_t)dim);
    return YOK;
}

/* ================= int64 元素级二元运算 ================= */
/*
 * 形状算术（Shape → Gather → Mul/Div/Mod → Concat → Reshape）全程是 int64。
 * 若走 float 版本，从 int64 缓冲按 float 解读会得到完全无意义的值。
 */
YStatus yop_i64_binop(char op, const YTensor* a, const YTensor* b, YTensor* y)
{
    if (!a || !b || !y || !y->data) return YERR_INVALID_ARG;
    if (y->dtype != YT_I64) {
        yerr_set("int64 二元运算的输出必须是 int64");
        return YERR_INVALID_ARG;
    }

    /* 两个操作数各自按 dtype 读取：形状链都是 int64，但常量可能是 float */
    const int ai64 = (a->dtype == YT_I64);
    const int bi64 = (b->dtype == YT_I64);

#define AREAD(i) (ai64 ? ((const int64_t*)a->data)[i] : (int64_t)((const float*)a->data)[i])
#define BREAD(i) (bi64 ? ((const int64_t*)b->data)[i] : (int64_t)((const float*)b->data)[i])

    int64_t* py = (int64_t*)y->data;
    const int n = y->numel;
    const int nd = y->ndim;

    /*
     * 广播步长：把两个操作数的索引映射到输出的维度空间。
     * 必须支持真广播（如 [1,4,8400] × [1,1,8400]），
     * 否则 yolo11 的「框 × stride」会在运行期直接报错。
     */
    int esa[YT_MAX_DIMS], esb[YT_MAX_DIMS];
    {
        int offa = nd - a->ndim;
        for (int i2 = 0; i2 < nd; i2++) {
            int ia = i2 - offa;
            esa[i2] = (ia < 0) ? 0 : ((a->dims[ia] == 1) ? 0 : a->strides[ia]);
        }
        int offb = nd - b->ndim;
        for (int i2 = 0; i2 < nd; i2++) {
            int ib = i2 - offb;
            esb[i2] = (ib < 0) ? 0 : ((b->dims[ib] == 1) ? 0 : b->strides[ib]);
        }
    }

    int idx[YT_MAX_DIMS];
    memset(idx, 0, sizeof(idx));
    long long oa = 0, ob = 0;

    for (int i2 = 0; i2 < n; i2++) {
        const int64_t av = AREAD(oa);
        const int64_t bv = BREAD(ob);
        switch (op) {
        case 'a': py[i2] = av + bv; break;
        case 's': py[i2] = av - bv; break;
        case 'm': py[i2] = av * bv; break;
        case 'd': py[i2] = bv ? (av / bv) : 0; break;
        case 'o': py[i2] = bv ? (av % bv) : 0; break;
        default:  py[i2] = av; break;
        }
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[d] < y->dims[d]) { oa += esa[d]; ob += esb[d]; break; }
            oa -= (long long)esa[d] * (y->dims[d] - 1);
            ob -= (long long)esb[d] * (y->dims[d] - 1);
            idx[d] = 0;
        }
    }

#undef AREAD
#undef BREAD
    return YOK;
}

/* ================= 混合 dtype 的二元运算 ================= */
/*
 * 输出 float，两个操作数各自按 dtype 读取。
 * 只覆盖形状算术里会出现的组合（int64 与 float 混用），
 * 张量规模很小，用 odometer 广播即可。
 */
YStatus yop_mixed_binop(char op, const YTensor* a, const YTensor* b, YTensor* y)
{
    if (!a || !b || !y || !y->data) return YERR_INVALID_ARG;

    const int ai64 = (a->dtype == YT_I64);
    const int bi64 = (b->dtype == YT_I64);

#define AREAD(i) (ai64 ? (float)((const int64_t*)a->data)[i] : ((const float*)a->data)[i])
#define BREAD(i) (bi64 ? (float)((const int64_t*)b->data)[i] : ((const float*)b->data)[i])

    float* py = (float*)y->data;
    const int n = y->numel;
    const int nd = y->ndim;

    int esa[YT_MAX_DIMS], esb[YT_MAX_DIMS];
    {
        int offa = nd - a->ndim;
        for (int i2 = 0; i2 < nd; i2++) {
            int ia = i2 - offa;
            esa[i2] = (ia < 0) ? 0 : ((a->dims[ia] == 1) ? 0 : a->strides[ia]);
        }
        int offb = nd - b->ndim;
        for (int i2 = 0; i2 < nd; i2++) {
            int ib = i2 - offb;
            esb[i2] = (ib < 0) ? 0 : ((b->dims[ib] == 1) ? 0 : b->strides[ib]);
        }
    }

    int idx[YT_MAX_DIMS];
    memset(idx, 0, sizeof(idx));
    long long oa = 0, ob = 0;

    for (int i2 = 0; i2 < n; i2++) {
        const float av = AREAD(oa);
        const float bv = BREAD(ob);
        switch (op) {
        case 'a': py[i2] = av + bv; break;
        case 's': py[i2] = av - bv; break;
        case 'm': py[i2] = av * bv; break;
        case 'd': py[i2] = (bv != 0.0f) ? (av / bv) : 0.0f; break;
        case 'o': py[i2] = (bv != 0.0f) ? (float)((int64_t)av % (int64_t)bv) : 0.0f; break;
        default:  py[i2] = av; break;
        }
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[d] < y->dims[d]) { oa += esa[d]; ob += esb[d]; break; }
            oa -= (long long)esa[d] * (y->dims[d] - 1);
            ob -= (long long)esb[d] * (y->dims[d] - 1);
            idx[d] = 0;
        }
    }

#undef AREAD
#undef BREAD
    return YOK;
}

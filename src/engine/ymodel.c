/*
 * ymodel.c -- 计算图执行引擎
 *
 * 加载流程：
 *   1. yonnx_parse_file 解析模型
 *   2. 建值表：initializer → 常量张量（零拷贝引用）
 *   3. 建节点表：把 ONNX 节点的属性复制进 YMNode（之后不再依赖 ONNX 结构）
 *   4. 常量折叠：反复扫描「所有输入均为常量」的节点，直接算掉
 *   5. 形状推断：为剩余节点的输出分配张量
 *   6. 执行：逐节点调用算子
 *
 * 动态输入尺寸：
 *   yolo11n 这类 dynamic=True 导出的模型 H/W 是符号维。
 *   本引擎在建图前就固定具体尺寸（默认 640），因此 Shape/Reshape 等
 *   依赖输入形状的节点在折叠期即可算出确定值。
 *   调用 ym_set_input_size 改尺寸会触发整图重建。
 */
#include "ymodel.h"
#include "ythread.h"

static int pick_out_dtype(const YGraph* g, const YMNode* nd, int k);
#include "yops.h"
#include "ymem.h"
#include "yfastmath.h"

#include <stdio.h>
#include <string.h>

/* 属性轴存储上限（perm/axes 共用） */
#define YM_MAX_AXES 8

/* ================= 值表 ================= */

static int val_find(const YGraph* g, const char* name)
{
    for (int i = 0; i < g->n_values; i++)
        if (strcmp(g->values[i].name, name) == 0) return i;
    return -1;
}

static int val_add(YGraph* g, const char* name)
{
    if (g->n_values >= YM_MAX_VALUES) {
        yerr_set("值表溢出（上限 %d）", YM_MAX_VALUES);
        return -1;
    }
    int i = g->n_values++;
    YMValue* v = &g->values[i];
    memset(v, 0, sizeof(*v));
    { size_t _n = strlen(name); if (_n > YM_NAME_MAX - 1) _n = YM_NAME_MAX - 1; \
    memcpy(v->name, name, _n); v->name[_n] = 0; }
    v->name[YM_NAME_MAX - 1] = '\0';
    yt_init(&v->t);
    v->last_use  = -1;
    return i;
}

static int val_get_or_add(YGraph* g, const char* name)
{
    int i = val_find(g, name);
    return (i >= 0) ? i : val_add(g, name);
}

/* ================= 属性读取（从 ONNX 节点） ================= */

static const YOnnxAttr* find_attr(const YOnnxNode* n, const char* name)
{
    size_t cnt = yvec_size(&n->attributes);
    for (size_t i = 0; i < cnt; i++) {
        const YOnnxAttr* a = (const YOnnxAttr*)yvec_at(&n->attributes, i);
        if (a && ystr_eq_cstr(&a->name, name)) return a;
    }
    return NULL;
}

static int attr_int(const YOnnxNode* n, const char* name, int def)
{
    const YOnnxAttr* a = find_attr(n, name);
    if (!a || yvec_size(&a->ints) == 0) return def;
    return (int)*(const int64_t*)yvec_at(&a->ints, 0);
}

static int attr_ints(const YOnnxNode* n, const char* name, int* out, int maxn)
{
    const YOnnxAttr* a = find_attr(n, name);
    if (!a) return 0;
    int cnt = (int)yvec_size(&a->ints);
    if (cnt > maxn) cnt = maxn;
    for (int i = 0; i < cnt; i++)
        out[i] = (int)*(const int64_t*)yvec_at(&a->ints, i);
    return cnt;
}

/*
 * 读 int 属性到 int64_t 数组。
 * 不能直接用 attr_ints 强转指针：那会按 4 字节步长写入 int64 槽位，
 * 后续按 8 字节读取时就会串位（实测 Transpose 的 perm 被读成 [0,3,0,0]）。
 */
static int attr_i64s(const YOnnxNode* n, const char* name, int64_t* out, int maxn)
{
    const YOnnxAttr* a = find_attr(n, name);
    if (!a) return 0;
    int cnt = (int)yvec_size(&a->ints);
    if (cnt > maxn) cnt = maxn;
    for (int i = 0; i < cnt; i++)
        out[i] = *(const int64_t*)yvec_at(&a->ints, i);
    return cnt;
}

/* 读常量张量成 int 数组（Reshape/Expand/Tile/Slice 的参数） */
/* ================= 形状张量常量传播 =================
 * 动态形状模型（ultralytics 导出常见）用 Shape→Gather→Concat→Reshape 计算
 * 锚点数量。这些张量的数值在推断期就能算出（只依赖已知维度），
 * 不补这一步会退化成 1，导致下游 Concat/Reshape 全错。
 */
/* ============ 诊断落盘：走 Win32 API，避免宿主 CRT stdio 不可用 ============ */
/* 调试开关的唯一判定（B10）：YOLO_DEBUG 必须等于 "1" 才算开。
   以前这里只判"变量存在"，YOLO_DEBUG=0 也会真的打开调试文件写盘。 */
static int ydbg_want(void)
{
    static int checked = 0, enabled = 0;
    if (!checked) {
        char v[16] = {0};
        DWORD n = GetEnvironmentVariableA("YOLO_DEBUG", v, (DWORD)sizeof(v));
        enabled = (n > 0 && v[0] == '1') ? 1 : 0;
        checked = 1;
    }
    return enabled;
}
static HANDLE g_dbg_h = INVALID_HANDLE_VALUE;
static void ydbg_init(const char* name)
{
    /* 只有显式设置 YOLO_DEBUG=1 才落盘：正式运行不该在程序目录里生成 yolo_shapes.txt */
    if (!ydbg_want()) return;
    if (g_dbg_h != INVALID_HANDLE_VALUE) return;
    g_dbg_h = CreateFileA(name, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                          NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
}
static void ydbg_w(const char* s, int n)
{
    DWORD wr = 0;
    if (g_dbg_h != INVALID_HANDLE_VALUE && n > 0) WriteFile(g_dbg_h, s, (DWORD)n, &wr, NULL);
}
static void ydbg_close(void)
{
    if (g_dbg_h != INVALID_HANDLE_VALUE) { CloseHandle(g_dbg_h); g_dbg_h = INVALID_HANDLE_VALUE; }
}

#define IK_MAXN   64
#define IK_DEPTH  12

static int g_ik_on = 0;
#define IK_NVMAX  4096
static unsigned char g_ik_known[IK_NVMAX];
static int64_t g_ik_val[IK_NVMAX * IK_MAXN];

static void ik_begin(YGraph* g)
{
    /* 用静态缓冲，避免在宿主（易语言静态 exe）里依赖堆分配；
       值数量超上限就直接关闭传播，退回原行为。 */
    if (g->n_values <= 0 || g->n_values > IK_NVMAX) { g_ik_on = 0; return; }
    memset(g_ik_known, 0, (size_t)g->n_values);
    g_ik_on = 1;
}

static void ik_end(void)
{
    g_ik_on = 0;
}

static int ik_from_tensor(const YTensor* t, int64_t* out, int maxn)
{
    if (!t->data) return 0;
    int n = t->numel;
    if (n <= 0 || n > maxn) return 0;
    if (t->dtype == YT_I64) {
        const int64_t* p = (const int64_t*)t->data;
        for (int i = 0; i < n; i++) out[i] = p[i];
        return n;
    }
    if (t->dtype == YT_I32) {
        const int32_t* p = (const int32_t*)t->data;
        for (int i = 0; i < n; i++) out[i] = (int64_t)p[i];
        return n;
    }
    if (t->dtype == YT_F32) {
        const float* p = (const float*)t->data;
        for (int i = 0; i < n; i++) out[i] = (int64_t)p[i];
        return n;
    }
    return 0;
}

static int ik_dbg(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("IK_TRACE"); on = (e && e[0] && e[0] != '0') ? 1 : 0; }
    return on;
}

static int ik_get2(const YGraph* g, int val_idx, int64_t* out, int maxn, int depth);

static const YMNode* ik_producer(const YGraph* g, int idx)
{
    for (int i = 0; i < g->n_nodes; i++) {
        const YMNode* nd = &g->nodes[i];
        if (!nd->op[0]) continue;
        for (int k = 0; k < nd->n_out; k++)
            if (nd->out_idx[k] == idx) return nd;
    }
    return NULL;
}

static int ik_get2(const YGraph* g, int val_idx, int64_t* out, int maxn, int depth)
{
    if (val_idx < 0 || val_idx >= g->n_values) return 0;
    if (maxn > IK_MAXN) maxn = IK_MAXN;
    if (depth > IK_DEPTH) return 0;

    {
        /*
         * 只有「已知常量」（initializer / Constant 节点 / 已折叠节点的输出）才能读内存。
         * 未折叠节点的输出缓冲在推断期已经分配但还没算，读出来是 0 或上一次的残留：
         *   清零堆 -> 常量链全变 0（Range 变空、锚点被压成 0）
         *   命中残留 -> 偶发正确（所以同一个 exe 一会儿成功一会儿失败）
         * 必须落到下面的 ik 递归求值，按生产者节点算。
         */
        const YMValue* v0 = &g->values[val_idx];
        if (v0->is_const) {
            int n0 = ik_from_tensor(&v0->t, out, maxn);
            if (n0 > 0) return n0;
        }
    }
    if (!g_ik_on) return 0;
    if (g_ik_known[val_idx]) {
        int n1 = (int)g_ik_val[val_idx * IK_MAXN];
        if (n1 > maxn) n1 = maxn;
        for (int i = 0; i < n1; i++) out[i] = g_ik_val[val_idx * IK_MAXN + i];
        return n1;
    }

    const YMNode* nd = ik_producer(g, val_idx);
    if (!nd || nd->n_in < 1 || nd->in_idx[0] < 0) return 0;

    const char* op = nd->op;
    int64_t a[IK_MAXN], b[IK_MAXN], c[IK_MAXN];
    int64_t ax[IK_MAXN], sp[IK_MAXN];
    int na = 0, nb = 0;
    int n = 0;

    if (!strcmp(op, "Shape")) {
        const YTensor* t0 = &g->values[nd->in_idx[0]].t;
        if (t0->ndim <= 0 || t0->ndim > maxn) return 0;
        for (int i = 0; i < t0->ndim; i++) out[i] = (int64_t)t0->dims[i];
        n = t0->ndim;
    }
    else if (!strcmp(op, "Unsqueeze") || !strcmp(op, "Squeeze") ||
             !strcmp(op, "Cast") || !strcmp(op, "Identity")) {
        n = ik_get2(g, nd->in_idx[0], out, maxn, depth + 1);
    }
    else if (!strcmp(op, "Concat")) {
        /*
         * 按 axis 拼，不能只认 axis=0。
         * ultralytics 的分类头把若干 [1,1] 标量沿 axis=1 拼成 Reshape 的目标形状，
         * 老代码 `if (nd->axis <= 0)` 直接跳过 → n=0 → 上层判「目标形状不是常量」。
         * 做法：取出各输入真实 shape，算出 outer/inner，沿 axis 逐块行进摆放。
         */
        int cr = g->values[nd->in_idx[0]].t.ndim;
        int cax = nd->axis;
        int coff[16], clen[16];
        int outer = 1, inner = 1, tot = 0, ok = 1;
        if (cax < 0) cax += cr;
        if (cax < 0 || cax >= cr || cr <= 0) ok = 0;
        if (ok) {
            for (int d = 0; d < cax; d++) outer *= g->values[nd->in_idx[0]].t.dims[d];
            for (int d = cax + 1; d < cr; d++) inner *= g->values[nd->in_idx[0]].t.dims[d];
            for (int k = 0; ok && k < nd->n_in && k < 16; k++) {
                const YTensor* tk = &g->values[nd->in_idx[k]].t;
                if (tk->ndim != cr) { ok = 0; break; }
                for (int d = 0; d < cr; d++)
                    if (d != cax && tk->dims[d] != g->values[nd->in_idx[0]].t.dims[d]) { ok = 0; break; }
                if (!ok) break;
                coff[k] = tot;
                clen[k] = tk->dims[cax] * inner;
                tot += tk->dims[cax];
            }
            if (ok && (long long)outer * tot * inner > maxn) ok = 0;
        }
        if (!ok) {
            if (ik_dbg()) {
                printf("    [ik Concat] unsupported axis=%d rank=%d n_in=%d:", nd->axis, cr, nd->n_in);
                for (int k = 0; k < nd->n_in; k++) {
                    const YTensor* tk = &g->values[nd->in_idx[k]].t;
                    printf(" seq");
                    for (int d = 0; d < tk->ndim; d++) printf("%s%d", d ? "x" : "", tk->dims[d]);
                }
                printf("\n");
            }
            return 0;
        }
        for (int k = 0; k < nd->n_in && n >= 0; k++) {
            int m = ik_get2(g, nd->in_idx[k], a, IK_MAXN, depth + 1);
            if (m != clen[k]) { n = 0; break; }
            for (int o = 0; o < outer; o++)
                for (int i = 0; i < clen[k]; i++)
                    out[((long long)o * tot + coff[k]) * inner + i] = a[i];
            n = 0;  /* n 由 outer*tot*inner 决定，下面统一赋值 */
        }
        n = outer * tot * inner;
        if (ik_dbg()) {
            printf("    [ik Concat] axis=%d n=%d:", nd->axis, n);
            for (int q = 0; q < n; q++) printf(" %lld", out[q]);
            printf("\n");
        }
    }
    else if (!strcmp(op, "Gather")) {
        na = ik_get2(g, nd->in_idx[0], a, IK_MAXN, depth + 1);
        if (na <= 0) return 0;
        nb = (nd->n_in > 1) ? ik_get2(g, nd->in_idx[1], b, IK_MAXN, depth + 1) : 0;
        if (nb <= 0) return 0;
        if (nd->axis != 0 && nd->axis != -1) return 0;
        for (int k = 0; k < nb && n < maxn; k++) {
            int ix = (int)b[k];
            if (ix < 0) ix += na;
            if (ix < 0 || ix >= na) return 0;
            out[n++] = a[ix];
        }
        if (ik_dbg()) {
            printf("    [ik Gather] src=["); for (int q = 0; q < na; q++) printf("%s%lld", q?",":"", a[q]);
            printf("] idx=["); for (int q = 0; q < nb; q++) printf("%s%lld", q?",":"", b[q]);
            printf("] -> n=%d:", n); for (int q = 0; q < n; q++) printf(" %lld", out[q]);
            printf("\n");
        }
    }
    else if (!strcmp(op, "Slice")) {
        na = ik_get2(g, nd->in_idx[0], a, IK_MAXN, depth + 1);
        if (na <= 0) return 0;
        int ns = (nd->n_in > 1) ? ik_get2(g, nd->in_idx[1], b, IK_MAXN, depth + 1) : 0;
        int ne = (nd->n_in > 2) ? ik_get2(g, nd->in_idx[2], c, IK_MAXN, depth + 1) : 0;
        int nax = (nd->n_in > 3) ? ik_get2(g, nd->in_idx[3], ax, IK_MAXN, depth + 1) : 0;
        int nsp = (nd->n_in > 4) ? ik_get2(g, nd->in_idx[4], sp, IK_MAXN, depth + 1) : 0;
        if (nax != 1 || ax[0] != 0) return 0;          /* 只处理沿第 0 维切 */
        int s0 = (ns > 0) ? (int)b[0] : 0;
        int e0 = (ne > 0) ? (int)c[0] : na;
        int p0 = (nsp > 0 && sp[0]) ? (int)sp[0] : 1;
        if (s0 < 0) s0 += na;
        if (e0 < 0) e0 += na;
        if (s0 < 0) s0 = 0;
        if (e0 > na) e0 = na;
        for (int i = s0; i < e0 && n < maxn; i += p0) out[n++] = a[i];
    }
    else if (!strcmp(op, "Add") || !strcmp(op, "Sub") || !strcmp(op, "Mul") || !strcmp(op, "Div")) {
        na = ik_get2(g, nd->in_idx[0], a, IK_MAXN, depth + 1);
        nb = ik_get2(g, nd->in_idx[1], b, IK_MAXN, depth + 1);
        if (na <= 0 || nb <= 0) return 0;
        n = (na > nb) ? na : nb;
        if (n > maxn) n = maxn;
        for (int i = 0; i < n; i++) {
            int64_t x = a[(na == 1) ? 0 : i];
            int64_t y = b[(nb == 1) ? 0 : i];
            if (!strcmp(op, "Add")) out[i] = x + y;
            else if (!strcmp(op, "Sub")) out[i] = x - y;
            else if (!strcmp(op, "Mul")) out[i] = x * y;
            else out[i] = y ? (x / y) : 0;
        }
        if (ik_dbg()) {
            printf("    [ik %s] na=%d nb=%d -> n=%d:", op, na, nb, n);
            for (int q = 0; q < n; q++) printf(" %lld", out[q]);
            printf("\n");
        }
    }
    else if (!strcmp(op, "Range")) {
        if (nd->n_in < 3) return 0;
        if (ik_get2(g, nd->in_idx[0], a, 1, depth + 1) <= 0) return 0;
        if (ik_get2(g, nd->in_idx[1], b, 1, depth + 1) <= 0) return 0;
        if (ik_get2(g, nd->in_idx[2], c, 1, depth + 1) <= 0) return 0;
        if (c[0] == 0) return 0;
        for (int64_t v = a[0]; (c[0] > 0) ? (v < b[0]) : (v > b[0]); v += c[0]) {
            if (n >= maxn) return 0;
            out[n++] = v;
        }
    }
    else if (!strcmp(op, "ReduceProd")) {
        na = ik_get2(g, nd->in_idx[0], a, IK_MAXN, depth + 1);
        if (na <= 0) return 0;
        int64_t r = 1;
        for (int i = 0; i < na; i++) r *= a[i];
        out[0] = r; n = 1;
    }
    else {
        return 0;
    }

    if (n <= 0) return 0;
    if (n > maxn) n = maxn;
    g_ik_known[val_idx] = 1;
    g_ik_val[val_idx * IK_MAXN] = (int64_t)n;
    for (int i = 0; i < n; i++) g_ik_val[val_idx * IK_MAXN + i] = out[i];
    return n;
}

static int const_ints_ex(const YGraph* g, int val_idx, int* out, int maxn)
{
    int64_t buf[IK_MAXN];
    int lim = (maxn < IK_MAXN) ? maxn : IK_MAXN;
    int n = ik_get2(g, val_idx, buf, lim, 0);
    if (n <= 0) return 0;
    for (int i = 0; i < n; i++) out[i] = (int)buf[i];
    return n;
}

static int const_ints(const YGraph* g, int val_idx, int* out, int maxn)
{
    if (val_idx < 0 || val_idx >= g->n_values) return 0;
    {
        const YTensor* t = &g->values[val_idx].t;
        if (t->data) {
            int m = t->numel;
            if (m > maxn) m = maxn;
            if (t->dtype == YT_I64) {
                const int64_t* p = (const int64_t*)t->data;
                for (int i = 0; i < m; i++) out[i] = (int)p[i];
                return m;
            }
            if (t->dtype == YT_I32) {
                const int32_t* p = (const int32_t*)t->data;
                for (int i = 0; i < m; i++) out[i] = (int)p[i];
                return m;
            }
            if (t->dtype == YT_F32) {
                const float* p = (const float*)t->data;
                for (int i = 0; i < m; i++) out[i] = (int)p[i];
                return m;
            }
            return 0;
        }
    }
    return const_ints_ex(g, val_idx, out, maxn);
}

/*
 * E1b：同 const_ints，但原样返回 int64。
 *
 * Slice 的 end 经常写 INT64_MAX（表示「切到最后一维」），
 * (int) 截断会变成 -1 —— Depth-Anything 的 [1,2026,384]
 * 就是这么被切成 [1,2024,384]（正确值 2025）。
 */
static int const_ints64(const YGraph* g, int val_idx, int64_t* out, int maxn)
{
    if (val_idx < 0 || val_idx >= g->n_values) return 0;
    const YTensor* t = &g->values[val_idx].t;
    if (!t->data) return 0;
    int m = t->numel;
    if (m > maxn) m = maxn;
    if (m <= 0) return 0;
    if (t->dtype == YT_I64) {
        const int64_t* q = (const int64_t*)t->data;
        for (int i = 0; i < m; i++) out[i] = q[i];
        return m;
    }
    if (t->dtype == YT_I32) {
        const int32_t* q = (const int32_t*)t->data;
        for (int i = 0; i < m; i++) out[i] = (int64_t)q[i];
        return m;
    }
    if (t->dtype == YT_F32) {
        const float* q = (const float*)t->data;
        for (int i = 0; i < m; i++) out[i] = (int64_t)q[i];
        return m;
    }
    return 0;
}

/* ================= 形状推断 ================= */

static int conv_out_dim(int in, int k, int s, int p0, int p1, int d)
{
    int eff = d * (k - 1) + 1;
    int o = (in + p0 + p1 - eff) / s + 1;
    return (o > 0) ? o : 0;
}

static int deconv_out_dim(int in, int k, int s, int p0, int p1, int d)
{
    int o = (in - 1) * s - p0 - p1 + d * (k - 1) + 1;
    return (o > 0) ? o : 0;
}

/* ================= E1b：逻辑秩（ONNX rank-0 标量） =================
 *
 * 背景：ONNX 有 rank-0 张量（标量）。本引擎的 YTensor 不支持 ndim=0，
 *       统一用形状 [1] 表示。标量 [1] 与「长度为 1 的一维向量」[1]
 *       内存布局完全一样，光看 ndim 分不出来。
 *
 * 危害（实测）：Depth-Anything-v2 的
 *        Shape -> Gather(标量索引) -> Div -> Add -> Unsqueeze -> Concat
 *   这条链按 ONNX 语义全程是标量，Unsqueeze(axes=[0]) 之后应当是 [1]；
 *   但引擎把标量当秩 1，顶成了 [1,1]，Concat 得到 [2,1]，一路污染到
 *   Equal/Where/Expand，最终 #55 Reshape 的输入变成
 *        [1,2026,1,1,1,1,2026,1152]  （8 维，元素数相乘溢出成 0）
 *   → "Reshape 元素数不守恒"，模型加载失败。
 *
 * 修法：在建图阶段按 ONNX 语义标出「哪些值是逻辑标量」（只标，不改表示），
 *       Unsqueeze 按逻辑秩算输出秩。因为布局一致，算子内核一个都不用改。
 */
static int ym_lrank(const YGraph* g, int vi)
{
    if (vi < 0 || vi >= g->n_values) return -1;
    if (g->values[vi].is_scalar) return 0;
    return (g->values[vi].t.ndim > 0) ? (int)g->values[vi].t.ndim : -1;
}

/* 逐元素算子：所有输入都是标量时，输出也是标量 */
static int ym_op_is_elementwise(const char* op)
{
    static const char* tbl[] = {
        "Add", "Sub", "Mul", "Div", "Mod", "Pow", "Equal", "Where",
        "Erf", "Sqrt", "Silu", "Relu", "LeakyRelu", "Clip", "Sigmoid",
        "Abs", "Neg", "Exp", "Log", "Tanh", "Cos", "Sin", NULL
    };
    for (int i = 0; tbl[i]; i++)
        if (strcmp(tbl[i], op) == 0) return 1;
    return 0;
}

/* Unsqueeze 往里插了几根新轴 */
static int ym_unsqueeze_nadd(const YGraph* g, const YMNode* nd)
{
    int n_add = (nd->n_axes > 0) ? nd->n_axes : 1;
    if (nd->n_axes <= 0 && nd->n_in > 1 && nd->in_idx[1] >= 0) {
        const YTensor* at = &g->values[nd->in_idx[1]].t;
        if (at->data && at->numel > 0) n_add = at->numel;
    }
    return n_add;
}

/* Squeeze 丢掉几根轴；算不出来返回 -1（此时不标记，保守） */
static int ym_squeeze_n(const YGraph* g, const YMNode* nd, int rank)
{
    if (rank <= 0) return -1;
    int axes[YM_MAX_AXES];
    int na = 0;
    if (nd->n_axes > 0) {
        for (int i = 0; i < nd->n_axes && i < YM_MAX_AXES; i++)
            axes[na++] = (int)nd->axes[i];
    } else if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
        na = const_ints(g, nd->in_idx[1], axes, YM_MAX_AXES);
    }
    if (na <= 0) {
        /* 没给 axes：按 ONNX 语义丢掉所有长度为 1 的轴 */
        int n = 0;
        const YTensor* t = &g->values[nd->in_idx[0]].t;
        for (int i = 0; i < rank; i++) if (t->dims[i] == 1) n++;
        return n;
    }
    int n = 0;
    for (int i = 0; i < na; i++) {
        int a = axes[i];
        if (a < 0) a += rank;
        if (a >= 0 && a < rank) n++;
    }
    return n;
}

/*
 * 为节点推断输出形状。仅依赖 YMNode 内已解析好的属性。
 * 成功返回 1；不支持返回 0。
 */
static int g_trace = -1;   /* -1=未探测，0=关，1=开 */
static int g_rtrace = -1;  /* YM_RTRACE=1：运行期逐节点打印（独立于 YM_TRACE） */
static int g_bcmp = -1;    /* YM_BCMP=1：逐节点切片一致性自检（F3 合批） */
static int g_range = -1;    /* YM_RANGE=1：逐节点打印输出的最大绝对值，用来定位数值炸点 */
static int g_range_lo = 0;  /* YM_RANGE_LO：从第几个节点开始打印 */

static int infer_shape(YGraph* g, YMNode* nd, int* out_dims, int* out_nd)
{
    const char* op = nd->op;
    const YTensor* in0 = (nd->in_idx[0] >= 0) ? &g->values[nd->in_idx[0]].t : NULL;

    /*
     * 形状推断只依赖 dims，不要求输入已经分配数据。
     * 否则「先传播形状、后分配缓冲」的两段式无法成立。
     */
    if (!in0 || in0->ndim <= 0) {
        yerr_set("节点 %s 的首个输入形状未知", op);
        return 0;
    }

#define SAME_AS_INPUT() do {                                              \
        *out_nd = in0->ndim;                                              \
        for (int _i = 0; _i < in0->ndim; _i++) out_dims[_i] = in0->dims[_i]; \
    } while (0)

    /* ---- 同形 ---- */
    /* Silu 是图优化产物（Sigmoid+Mul 融合），形状与输入完全一致 */
    if (!strcmp(op, "Sigmoid") || !strcmp(op, "Silu") ||
        !strcmp(op, "Relu") ||
        !strcmp(op, "LeakyRelu") || !strcmp(op, "Clip") ||
        !strcmp(op, "Softmax") || !strcmp(op, "Cast")) {
        SAME_AS_INPUT();
        return 1;
    }

    /* ---- ConstantOfShape：输出形状取自输入的数值 ---- */
    if (!strcmp(op, "ConstantOfShape")) {
        int tgt[YM_MAX_AXES];
        int n = (nd->in_idx[0] >= 0) ? const_ints(g, nd->in_idx[0], tgt, YM_MAX_AXES) : 0;
        if (n <= 0) {
            yerr_set("ConstantOfShape 的形状参数必须是常量");
            return 0;
        }
        for (int i = 0; i < n; i++) {
            if (tgt[i] <= 0) {
                yerr_set("ConstantOfShape 形状含非法维 %d", tgt[i]);
                return 0;
            }
            out_dims[i] = tgt[i];
        }
        *out_nd = n;
        return 1;
    }

    /* ---- 广播二元 ---- */
    if (!strcmp(op, "Add") || !strcmp(op, "Sub") || !strcmp(op, "Mul") ||
        !strcmp(op, "Div") || !strcmp(op, "Mod") ||
        !strcmp(op, "Pow") || !strcmp(op, "Equal")) {
        const YTensor* in1 = (nd->in_idx[1] >= 0) ? &g->values[nd->in_idx[1]].t : NULL;
        if (!in1 || in1->ndim <= 0) return 0;
        if (yop_broadcast_shape(in0->dims, in0->ndim, in1->dims, in1->ndim,
                                out_dims, out_nd) != 0) {
            char sa[160], sb[160]; int pa = 0, pb = 0;
            sa[0] = sb[0] = 0;
            for (int _i = 0; _i < in0->ndim && pa < 150; _i++)
                pa += sprintf(sa + pa, "%s%d", _i ? "," : "", in0->dims[_i]);
            for (int _i = 0; _i < in1->ndim && pb < 150; _i++)
                pb += sprintf(sb + pb, "%s%d", _i ? "," : "", in1->dims[_i]);
            /* 追加最近 3 个节点的算子与输出形状，用于定位上游先算错的那一步 */
            char tr[300]; int tp = 0; tr[0] = 0;
            int ni = (int)(nd - g->nodes);
            for (int _k = (ni > 3 ? ni - 3 : 0); _k < ni && tp < 230; _k++) {
                YMNode* pn = &g->nodes[_k];
                tp += sprintf(tr + tp, "#%d:%s(", _k, pn->op);
                if (pn->n_out > 0 && pn->out_idx[0] >= 0) {
                    const YTensor* ot = &g->values[pn->out_idx[0]].t;
                    for (int _j = 0; _j < ot->ndim && tp < 250; _j++)
                        tp += sprintf(tr + tp, "%s%d", _j ? "," : "", ot->dims[_j]);
                }
                tp += sprintf(tr + tp, ") ");
            }
            if (g_trace) printf("    [bc fail] %s in0=[%s] in1=[%s]\n", op, sa, sb);
            yerr_set("%s 广播形状不兼容 in0=[%s] in1=[%s] 上游:%s", op, sa, sb, tr);
            return 0;
        }
        return 1;
    }

    /* ---- Sqrt / Erf：逐元素一元，形状不变 ---- */
    if (!strcmp(op, "Sqrt") || !strcmp(op, "Erf") ||
        !strcmp(op, "Cos")  || !strcmp(op, "Sin")) {
        SAME_AS_INPUT();
        return 1;
    }

    /* ---- Where：输出 = broadcast(in1, in2)，cond 需可广播 ---- */
    if (!strcmp(op, "Where")) {
        const YTensor* xt = (nd->in_idx[1] >= 0) ? &g->values[nd->in_idx[1]].t : NULL;
        const YTensor* yt = (nd->in_idx[2] >= 0) ? &g->values[nd->in_idx[2]].t : NULL;
        int tmp[YM_MAX_AXES], tn = 0;
        if (!xt || !yt) return 0;
        if (yop_broadcast_shape(xt->dims, xt->ndim, yt->dims, yt->ndim,
                                tmp, &tn) != 0) return 0;
        for (int i = 0; i < tn; i++) out_dims[i] = tmp[i];
        *out_nd = tn;
        return 1;
    }

    /* ---- ReduceMean：与 ReduceMax 同构（axes 属性/输入双来源） ---- */
    if (!strcmp(op, "ReduceMean")) {
        int axes[YM_MAX_AXES];
        int na = 0;
        if (nd->n_axes > 0) {
            for (int i = 0; i < nd->n_axes && i < YM_MAX_AXES; i++)
                axes[na++] = (int)nd->axes[i];
        } else if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
            na = const_ints(g, nd->in_idx[1], axes, YM_MAX_AXES);
        }
        int red[YM_MAX_AXES];
        memset(red, 0, sizeof(red));
        if (na > 0) {
            for (int i = 0; i < na; i++) {
                int d = axes[i];
                if (d < 0) d += in0->ndim;
                if (d >= 0 && d < in0->ndim) red[d] = 1;
            }
        } else {
            for (int d = 0; d < in0->ndim; d++) red[d] = 1;
        }
        int k = 0;
        for (int d = 0; d < in0->ndim; d++) {
            if (red[d]) {
                if (nd->keepdims) out_dims[k++] = 1;
            } else {
                out_dims[k++] = in0->dims[d];
            }
        }
        if (k == 0) { out_dims[0] = 1; k = 1; }
        *out_nd = k;
        return 1;
    }

    /* ---- Squeeze：axes 属性/输入双来源；无 axes 时去所有 1 维 ---- */
    if (!strcmp(op, "Squeeze")) {
        int axes[YM_MAX_AXES];
        int na = 0;
        if (nd->n_axes > 0) {
            for (int i = 0; i < nd->n_axes && i < YM_MAX_AXES; i++)
                axes[na++] = (int)nd->axes[i];
        } else if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
            na = const_ints(g, nd->in_idx[1], axes, YM_MAX_AXES);
        }
        int k = 0;
        for (int d = 0; d < in0->ndim; d++) {
            int drop = 0;
            if (na > 0) {
                for (int i = 0; i < na; i++) {
                    int dd = axes[i];
                    if (dd < 0) dd += in0->ndim;
                    if (dd == d) drop = 1;
                }
            } else {
                drop = (in0->dims[d] == 1);
            }
            if (!drop) out_dims[k++] = in0->dims[d];
        }
        if (k == 0) { out_dims[0] = 1; k = 1; }
        *out_nd = k;
        return 1;
    }

    /* ---- Conv ---- */
    if (!strcmp(op, "Conv")) {
        const YTensor* w = (nd->in_idx[1] >= 0) ? &g->values[nd->in_idx[1]].t : NULL;
        if (!w || w->ndim != 4 || in0->ndim != 4) return 0;
        out_dims[0] = in0->dims[0];
        out_dims[1] = w->dims[0];
        out_dims[2] = conv_out_dim(in0->dims[2], w->dims[2], nd->stride[0],
                                   nd->pads[0], nd->pads[2], nd->dil[0]);
        out_dims[3] = conv_out_dim(in0->dims[3], w->dims[3], nd->stride[1],
                                   nd->pads[1], nd->pads[3], nd->dil[1]);
        *out_nd = 4;
        if (out_dims[2] <= 0 || out_dims[3] <= 0) {
            yerr_set("Conv 输出尺寸非法");
            return 0;
        }
        return 1;
    }

    /* ---- MaxPool ---- */
    if (!strcmp(op, "MaxPool")) {
        out_dims[0] = in0->dims[0];
        out_dims[1] = in0->dims[1];
        out_dims[2] = conv_out_dim(in0->dims[2], nd->kernel[0], nd->stride[0],
                                   nd->pads[0], nd->pads[2], 1);
        out_dims[3] = conv_out_dim(in0->dims[3], nd->kernel[1], nd->stride[1],
                                   nd->pads[1], nd->pads[3], 1);
        *out_nd = 4;
        if (out_dims[2] <= 0 || out_dims[3] <= 0) return 0;
        return 1;
    }

    /* ---- Resize ---- */
    if (!strcmp(op, "Resize")) {
        SAME_AS_INPUT();
        /* inputs: X, roi, scales, sizes */
        if (nd->n_in >= 4 && nd->in_idx[3] >= 0) {
            int sz[YM_MAX_AXES];
            int n = const_ints(g, nd->in_idx[3], sz, YM_MAX_AXES);
            if (n == in0->ndim) {
                for (int i = 0; i < n; i++) out_dims[i] = sz[i];
                return 1;
            }
        }
        if (nd->n_in >= 3 && nd->in_idx[2] >= 0) {
            const YTensor* sc = &g->values[nd->in_idx[2]].t;
            if (sc->data && sc->numel == in0->ndim && sc->dtype == YT_F32) {
                const float* p = (const float*)sc->data;
                for (int i = 0; i < in0->ndim; i++)
                    out_dims[i] = (int)(in0->dims[i] * p[i]);
            }
        }
        return 1;
    }

    /* ---- Reshape ---- */
    if (!strcmp(op, "Reshape")) {
        int tgt[YM_MAX_AXES];
        int n = (nd->in_idx[1] >= 0) ? const_ints(g, nd->in_idx[1], tgt, YM_MAX_AXES) : 0;
        if (n <= 0) {
            yerr_set("Reshape 目标形状不是常量（无法折叠）");
            return 0;
        }
        long long known = 1;
        int n_infer = 0;
        for (int i = 0; i < n; i++) {
            if (tgt[i] == 0 && i < in0->ndim) tgt[i] = in0->dims[i];
            if (tgt[i] > 0) known *= tgt[i];
            else if (tgt[i] == -1) n_infer++;
        }
        for (int i = 0; i < n; i++) {
            if (tgt[i] == -1) tgt[i] = (known > 0) ? (int)(in0->numel / known) : 0;
            out_dims[i] = tgt[i];
        }
        *out_nd = n;

        /*
         * 元素数守恒校验（Reshape 的定义要求）。
         * 一旦不等，说明上游某个节点的形状已经算错，这里必须立刻报错，
         * 否则错误会顺着链条传播，最后在无关的节点上以「广播不兼容」的形式爆掉，
         * 极难定位（上一轮 attention 块的失败就是这样被级联掩盖的）。
         */
        {
            long long out_num = 1;
            for (int i = 0; i < n; i++) out_num *= out_dims[i];
            if (out_num != (long long)in0->numel) {
                if (g_trace) { printf("    [Reshape tgt] n=%d:", n); for (int q = 0; q < n && q < 12; q++) printf(" %d", tgt[q]); printf("  | in.numel=%lld\n", (long long)in0->numel); }
                /* 拼出输入形状，方便直接看出是哪一维不对 */
                char shp[96];
                int p = 0;
                shp[0] = 0;
                for (int i = 0; i < in0->ndim; i++) {
                    int w = snprintf(shp + p, sizeof(shp) - (size_t)p, "%s%d",
                                     (i == 0) ? "" : ",", in0->dims[i]);
                    if (w <= 0 || (size_t)(p + w) >= sizeof(shp)) break;
                    p += w;
                }
                {
                    char tgs[96];
                    int tp = 0; tgs[0] = 0;
                    for (int i = 0; i < n; i++) {
                        int w = snprintf(tgs + tp, sizeof(tgs) - (size_t)tp, "%s%d",
                                         (i == 0) ? "" : ",", out_dims[i]);
                        if (w <= 0 || (size_t)(tp + w) >= sizeof(tgs)) break;
                        tp += w;
                    }
                    yerr_set("Reshape 元素数不守恒：输入 [%s]=%d 元素，目标 [%s]=%lld 元素",
                             shp, in0->numel, tgs, out_num);
                }
                if (g_trace) printf("    [Reshape 不守恒] 输入形状 [%s]\n", shp);
                return 0;
            }
        }
        return 1;
    }

    /* ---- Transpose（perm 已存入 nd->axes） ---- */
    if (!strcmp(op, "Transpose")) {
        int perm[YM_MAX_AXES];
        if (nd->n_axes == in0->ndim) {
            for (int i = 0; i < nd->n_axes; i++) perm[i] = (int)nd->axes[i];
        } else {
            for (int i = 0; i < in0->ndim; i++) perm[i] = in0->ndim - 1 - i;
        }
        *out_nd = in0->ndim;
        for (int i = 0; i < in0->ndim; i++) {
            if (perm[i] < 0 || perm[i] >= in0->ndim) return 0;
            out_dims[i] = in0->dims[perm[i]];
        }
        return 1;
    }

    /* ---- Concat ---- */
    if (!strcmp(op, "Concat")) {
        int axis = (nd->axis < 0) ? in0->ndim + nd->axis : nd->axis;
        if (axis < 0 || axis >= in0->ndim) return 0;
        *out_nd = in0->ndim;
        for (int i = 0; i < in0->ndim; i++) out_dims[i] = in0->dims[i];
        int total = 0;
        for (int k = 0; k < nd->n_in; k++) {
            if (nd->in_idx[k] < 0) continue;
            const YTensor* t = &g->values[nd->in_idx[k]].t;
            /* 只要求形状已知，不要求已分配数据（形状传播阶段 data 还是空的） */
            if (t->ndim > 0) total += t->dims[axis];
            /*
             * F3：非拼接轴按广播语义取各输入的最大值。
             *   老代码只照抄 in0 的第 0 维，单张时不显，合批就出事：
             *   depth-anything 的 CLS token 常量是 [1,1,384]，
             *   与图像激活 [N,2025,384] 沿 axis=1 拼，
             *   老代码得到 [1,2026,384] —— batch 维被吞，后面全按单张算。
             *   不崩、不报 NaN、只是结果错，只有逐节点对形状才抓得到。
             *   逐元素算子（Add/Mul）走 yop_broadcast_shape 本来就是对的，
             *   这里补上 Concat，两条路径行为一致。
             */
            if (t->ndim == in0->ndim) {
                for (int d = 0; d < in0->ndim; d++)
                    if (d != axis && t->dims[d] > out_dims[d]) out_dims[d] = t->dims[d];
            }
        }
        out_dims[axis] = total;
        return 1;
    }

    /* ---- Split ---- */
    if (!strcmp(op, "Split")) {
        int axis = (nd->axis < 0) ? in0->ndim + nd->axis : nd->axis;
        if (axis < 0 || axis >= in0->ndim) return 0;
        *out_nd = in0->ndim;
        for (int i = 0; i < in0->ndim; i++) out_dims[i] = in0->dims[i];

        /*
         * 优先用 input[1] 的显式切分尺寸。
         * YOLO 注意力块的 qkv 是「不等分」的，按等分算会得到 128/3=42
         * 这种错误尺寸，整条链随后崩掉。这里先给出第 0 个输出的尺寸，
         * 其余输出在分配阶段按各自 sizes 覆盖。
         */
        if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
            int sz[YM_MAX_AXES];
            int nsz = const_ints(g, nd->in_idx[1], sz, YM_MAX_AXES);
            if (nsz > 0) {
                out_dims[axis] = sz[0];
                return 1;
            }
        }
        if (nd->n_split > 0) {
            out_dims[axis] = (int)nd->split_vals[0];
            return 1;
        }
        {
            int parts = nd->n_out > 0 ? nd->n_out : 2;
            out_dims[axis] = in0->dims[axis] / parts;
        }
        return 1;
    }

    /* ---- Slice ---- */
    if (!strcmp(op, "Slice")) {
        /*
         * E1b：start/end/step 一律按 int64 读。
         * end 写 INT64_MAX 表示「切到末尾」，用 const_ints 取 int
         * 会截断成 -1 —— Depth-Anything 的 [1,2026,384] 被切成
         * [1,2024,384]（正确 2025）就是这么错的。
         */
        int64_t st[YM_MAX_AXES], en[YM_MAX_AXES], ax[YM_MAX_AXES], sp[YM_MAX_AXES];
        int ns = (nd->n_in > 1 && nd->in_idx[1] >= 0) ? const_ints64(g, nd->in_idx[1], st, YM_MAX_AXES) : 0;
        int ne = (nd->n_in > 2 && nd->in_idx[2] >= 0) ? const_ints64(g, nd->in_idx[2], en, YM_MAX_AXES) : 0;
        int na = (nd->n_in > 3 && nd->in_idx[3] >= 0) ? const_ints64(g, nd->in_idx[3], ax, YM_MAX_AXES) : 0;
        int np = (nd->n_in > 4 && nd->in_idx[4] >= 0) ? const_ints64(g, nd->in_idx[4], sp, YM_MAX_AXES) : 0;
        if (ns <= 0 || ne <= 0) {
            yerr_set("Slice 参数不是常量");
            return 0;
        }
        *out_nd = in0->ndim;
        for (int i = 0; i < in0->ndim; i++) out_dims[i] = in0->dims[i];

        for (int i = 0; i < ns; i++) {
            int d = (int)((na > i) ? ax[i] : i);
            if (d < 0) d += in0->ndim;
            if (d < 0 || d >= in0->ndim) continue;
            const int64_t dim = (int64_t)in0->dims[d];
            int64_t s = st[i], e = (ne > i) ? en[i] : dim;
            int64_t step = (np > i) ? sp[i] : 1;
            if (s < 0) s += dim;
            if (e < 0) e += dim;
            if (s < 0) s = 0;
            if (s > dim) s = dim;
            if (e < 0) e = 0;
            if (e > dim) e = dim;
            if (step <= 0) { s = 0; e = dim; step = 1; }
            out_dims[d] = (int)((e > s) ? (e - s + step - 1) / step : 0);
        }
        return 1;
    }

    /* ---- Unsqueeze（axes 已存入 nd->axes） ---- */
    if (!strcmp(op, "Unsqueeze")) {
        int n_add = (nd->n_axes > 0) ? nd->n_axes : 1;
        if (nd->n_axes <= 0 && nd->n_in > 1 && nd->in_idx[1] >= 0) {
            const YTensor* at = &g->values[nd->in_idx[1]].t;
            if (at->data && at->numel > 0) n_add = at->numel;
        }
        /* E1b：输入可能是逻辑标量（rank-0，物理上存成 [1]），
           按物理 ndim 算会多顶一维，必须走 ym_lrank。 */
        int r_in = ym_lrank(g, nd->in_idx[0]);
        if (r_in < 0) return 0;
        int nd_out = r_in + n_add;
        if (nd_out > YM_MAX_AXES) return 0;

        int dims[YM_MAX_AXES];
        int src = 0;
        for (int i = 0; i < nd_out; i++) dims[i] = -1;   /* -1 占位待填 1 */

        /*
         * axes 有两个来源：
         *   1. 属性 axes（opset < 13）
         *   2. 第二个输入张量（opset 13+，yolo11/v26 都用这种）
         * 只认属性的话 n_axes=0，会退化成「在 0 维插入」，
         * 把 [1,300] 扩成 [1,1,300] 而不是 [1,300,1]。
         */
        int axv[YM_MAX_AXES];
        int na = 0;
        if (nd->n_axes > 0) {
            for (int i = 0; i < nd->n_axes && i < YM_MAX_AXES; i++)
                axv[na++] = (int)nd->axes[i];
        } else if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
            na = const_ints(g, nd->in_idx[1], axv, YM_MAX_AXES);
        }
        if (na <= 0) { axv[0] = 0; na = 1; }

        /* 把 axes 位置按升序标记为 1 */
        int pos[YM_MAX_AXES];
        for (int i = 0; i < na; i++) {
            int a = axv[i];
            if (a < 0) a += nd_out;
            pos[i] = a;
        }
        for (int i = 0; i < na; i++)
            for (int j = i + 1; j < na; j++)
                if (pos[j] < pos[i]) { int t = pos[i]; pos[i] = pos[j]; pos[j] = t; }

        int k = 0;
        for (int i = 0; i < nd_out; i++) {
            int is_new = 0;
            for (int q = 0; q < na; q++) if (pos[q] == i) is_new = 1;
            if (is_new) dims[i] = 1;
            else        dims[i] = in0->dims[src++];
        }
        *out_nd = nd_out;
        for (int i = 0; i < nd_out; i++) out_dims[i] = dims[i];
        return 1;
    }

    /* ---- Gather ---- */
    if (!strcmp(op, "Gather")) {
        const YTensor* idx = (nd->in_idx[1] >= 0) ? &g->values[nd->in_idx[1]].t : NULL;
        if (!idx || idx->ndim <= 0) return 0;
        int axis = (nd->axis < 0) ? in0->ndim + nd->axis : nd->axis;
        if (axis < 0 || axis >= in0->ndim) return 0;
        int k = 0;
        for (int i = 0; i < axis; i++) out_dims[k++] = in0->dims[i];
        /*
         * E1b：索引是 rank-0 标量时，ONNX 规定
         *        rank(out) = rank(data) - 1 + rank(indices)
         *      这里 rank(indices)=0，必须整维吃掉，不能补 [1] 占位。
         *      否则 Depth-Anything 的注意力 Gather 会多出一维
         *      （[1,1,6,2026,64] 而非 [1,6,2026,64]），
         *      后面 perm 只有 4 个值的 Transpose 就会被当成「没给 perm」
         *      而退化成整体反序，注意力矩阵形状彻底崩掉。
         */
        if (ym_lrank(g, nd->in_idx[1]) != 0)
            for (int i = 0; i < idx->ndim; i++) out_dims[k++] = idx->dims[i];
        for (int i = axis + 1; i < in0->ndim; i++) out_dims[k++] = in0->dims[i];
        if (k > YM_MAX_AXES) return 0;
        if (k == 0) { out_dims[0] = 1; k = 1; }   /* 全被吃掉：退化成标量 */
        *out_nd = k;
        return 1;
    }

    /* ---- GatherElements ---- */
    if (!strcmp(op, "GatherElements")) {
        const YTensor* idx = (nd->in_idx[1] >= 0) ? &g->values[nd->in_idx[1]].t : NULL;
        if (!idx || idx->ndim <= 0) return 0;
        *out_nd = idx->ndim;
        for (int i = 0; i < idx->ndim; i++) out_dims[i] = idx->dims[i];
        return 1;
    }

    /* ---- Shape ---- */
    if (!strcmp(op, "Shape")) {
        out_dims[0] = in0->ndim;
        *out_nd = 1;
        return 1;
    }

    /* ---- Range ---- */
    if (!strcmp(op, "Range")) {
        if (nd->n_in < 3) return 0;
        int v[3];
        for (int i = 0; i < 3; i++) {
            if (nd->in_idx[i] < 0) return 0;
            /*
             * 不能直接读张量内存：推断期这些上游节点可能还没执行（没折叠时尤其如此），
             * 内存里是 0/垃圾，会把 Range 算成空张量，顺着 Reshape/Concat 把锚点链压成 1。
             * 走常量传播 const_ints：常量直接读，计算型节点递归求值。
             */
            int one = 0;
            if (const_ints(g, nd->in_idx[i], &one, 1) != 1) return 0;
            v[i] = one;
        }
        if (v[2] == 0) return 0;
        int n = (v[1] - v[0]) / v[2];
        if ((v[1] - v[0]) % v[2] != 0) n++;
        if (n < 0) n = 0;
        out_dims[0] = n;
        *out_nd = 1;
        return 1;
    }

    /* ---- Expand ---- */
    if (!strcmp(op, "Expand")) {
        int tgt[YM_MAX_AXES];
        int n = (nd->in_idx[1] >= 0) ? const_ints(g, nd->in_idx[1], tgt, YM_MAX_AXES) : 0;
        if (n <= 0) return 0;
        int nd2 = (n > in0->ndim) ? n : in0->ndim;
        if (nd2 > YM_MAX_AXES) return 0;
        for (int i = 0; i < nd2; i++) {
            int ia = i - (nd2 - in0->ndim);
            int ib = i - (nd2 - n);
            int da = (ia >= 0) ? in0->dims[ia] : 1;
            int db = (ib >= 0) ? tgt[ib] : 1;
            if (db == -1) db = da;
            out_dims[i] = (da > db) ? da : db;
        }
        *out_nd = nd2;
        return 1;
    }

    /* ---- Tile ---- */
    if (!strcmp(op, "Tile")) {
        int reps[YM_MAX_AXES];
        int n = (nd->in_idx[1] >= 0) ? const_ints(g, nd->in_idx[1], reps, YM_MAX_AXES) : 0;
        if (n <= 0 || n != in0->ndim) return 0;
        *out_nd = in0->ndim;
        for (int i = 0; i < n; i++) out_dims[i] = in0->dims[i] * reps[i];
        return 1;
    }

    /* ---- ReduceMax ---- */
    if (!strcmp(op, "ReduceMax")) {
        /*
         * axes 有两个来源：
         *   1. 属性 axes（opset < 18）
         *   2. 第二个输入张量（opset 18+）
         * 必须都支持，否则会把「只归约指定维」误当成「全归约」。
         */
        int axes[YM_MAX_AXES];
        int na = 0;
        if (nd->n_axes > 0) {
            for (int i = 0; i < nd->n_axes && i < YM_MAX_AXES; i++)
                axes[na++] = (int)nd->axes[i];
        } else if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
            na = const_ints(g, nd->in_idx[1], axes, YM_MAX_AXES);
        }

        int red[YM_MAX_AXES];
        memset(red, 0, sizeof(red));
        if (na > 0) {
            for (int i = 0; i < na; i++) {
                int d = axes[i];
                if (d < 0) d += in0->ndim;
                if (d >= 0 && d < in0->ndim) red[d] = 1;
            }
        } else {
            for (int d = 0; d < in0->ndim; d++) red[d] = 1;   /* 全归约 */
        }

        int k = 0;
        for (int d = 0; d < in0->ndim; d++) {
            if (red[d]) {
                if (nd->keepdims) out_dims[k++] = 1;
            } else {
                out_dims[k++] = in0->dims[d];
            }
        }

        /* 全归约且 keepdims=0 时维度为 0，退化成 1 维 1 元素（标量） */
        if (k == 0) {
            out_dims[0] = 1;
            k = 1;
        }
        *out_nd = k;
        return 1;
    }

        /* ---- TopK ---- */
    if (!strcmp(op, "TopK")) {
        int kv[1];
        int n = (nd->in_idx[1] >= 0) ? const_ints(g, nd->in_idx[1], kv, 1) : 0;
        if (n <= 0) return 0;
        *out_nd = in0->ndim;
        for (int i = 0; i < in0->ndim; i++) out_dims[i] = in0->dims[i];
        out_dims[in0->ndim - 1] = kv[0];
        return 1;
    }

    /* ---- Flatten ---- */
    if (!strcmp(op, "Flatten")) {
        int axis = (nd->axis < 0) ? in0->ndim + nd->axis : nd->axis;
        if (axis < 0 || axis > in0->ndim) return 0;
        long long a = 1, b = 1;
        for (int i = 0; i < axis; i++) a *= in0->dims[i];
        for (int i = axis; i < in0->ndim; i++) b *= in0->dims[i];
        out_dims[0] = (int)a;
        out_dims[1] = (int)b;
        *out_nd = 2;
        return 1;
    }

    /* ---- MatMul ---- */
    if (!strcmp(op, "MatMul")) {
        const YTensor* b = (nd->in_idx[1] >= 0) ? &g->values[nd->in_idx[1]].t : NULL;
        if (!b || b->ndim <= 0) return 0;
        if (in0->ndim == 2 && b->ndim == 2) {
            out_dims[0] = in0->dims[0];
            out_dims[1] = b->dims[1];
            *out_nd = 2;
            return 1;
        }
        *out_nd = in0->ndim;
        for (int i = 0; i < in0->ndim - 1; i++) out_dims[i] = in0->dims[i];
        out_dims[in0->ndim - 1] = b->dims[b->ndim - 1];
        return 1;
    }

    /* ---- ConvTranspose（二分A：形状分支） ---- */
    /* ---- GlobalAveragePool ---- */
    if (!strcmp(op, "GlobalAveragePool")) {
        if (in0->ndim != 4) return 0;
        SAME_AS_INPUT();
        out_dims[2] = 1;
        out_dims[3] = 1;
        return 1;
    }

    /* ---- Gemm ---- */
    if (!strcmp(op, "Gemm")) {
        const YTensor* bt = (nd->in_idx[1] >= 0) ? &g->values[nd->in_idx[1]].t : NULL;
        if (!bt || bt->ndim != 2 || in0->ndim != 2) return 0;
        const int m_a = nd->trans_a ? in0->dims[1] : in0->dims[0];
        const int k_a = nd->trans_a ? in0->dims[0] : in0->dims[1];
        const int k_b = nd->trans_b ? bt->dims[1] : bt->dims[0];
        const int n_b = nd->trans_b ? bt->dims[0] : bt->dims[1];
        if (k_a != k_b || m_a <= 0 || n_b <= 0) return 0;
        out_dims[0] = m_a;
        out_dims[1] = n_b;
        *out_nd = 2;
        return 1;
    }

    if (!strcmp(op, "ConvTranspose")) {
        const YTensor* w = (nd->in_idx[1] >= 0) ? &g->values[nd->in_idx[1]].t : NULL;
        if (!w || w->ndim != 4 || in0->ndim != 4) return 0;
        out_dims[0] = in0->dims[0];
        out_dims[1] = w->dims[1] * (nd->group > 0 ? nd->group : 1);
        out_dims[2] = deconv_out_dim(in0->dims[2], w->dims[2], nd->stride[0],
                                     nd->pads[0], nd->pads[2], nd->dil[0]);
        out_dims[3] = deconv_out_dim(in0->dims[3], w->dims[3], nd->stride[1],
                                     nd->pads[1], nd->pads[3], nd->dil[1]);
        *out_nd = 4;
        return (out_dims[2] > 0 && out_dims[3] > 0) ? 1 : 0;
    }

#undef SAME_AS_INPUT

    yerr_set("不支持的算子：%s", op);
    return 0;
}
/* ================= 从 ONNX 张量建运行期张量 ================= */

/*
 * ONNX 的权重可能放在 float_data（已解析）或 raw_data（原始字节）。
 * 这里统一映射成 YTensor，并尽量零拷贝引用（不复制 20MB 权重）。
 */
static int build_tensor_from_onnx(const YOnnxTensor* t, YTensor* out, int own)
{
    int nd = (int)yvec_size(&t->dims);
    if (nd <= 0 || nd > YM_MAX_AXES) {
        /* 标量：当作 1 元素 1 维 */
        nd = 1;
    }
    int dims[YM_MAX_AXES];
    if (yvec_size(&t->dims) > 0) {
        for (int i = 0; i < (int)yvec_size(&t->dims) && i < YM_MAX_AXES; i++)
            dims[i] = (int)*(const int64_t*)yvec_at(&t->dims, i);
        nd = (int)yvec_size(&t->dims);
        if (nd > YM_MAX_AXES) nd = YM_MAX_AXES;
    } else {
        dims[0] = 1;
    }

    /*
     * int64 权重（shape 常量）。
     * 注意：ONNX 允许把 int64 存进 raw_data（更紧凑），
     *       解析器只做了 float 的 raw_data 转换，所以这里必须两种都处理。
     *       （之前只认 int64_data，导致 attn 的 shape 常量整个丢失）
     */
    if (t->data_type == YTENSOR_INT64) {
        size_t n = yvec_size(&t->int64_data);
        yt_init(out);
        if (n > 0) {
            if (yt_alloc(out, dims, nd, YT_I64) != YOK) return 0;
            memcpy(out->data, yvec_data(&t->int64_data), n * 8);
            return 1;
        }
        n = yvec_size(&t->raw_data) / 8;
        if (n == 0) return 0;
        if (yt_alloc(out, dims, nd, YT_I64) != YOK) return 0;
        memcpy(out->data, yvec_data(&t->raw_data), n * 8);
        return 1;
    }
    /* int32 权重 */
    if (t->data_type == YTENSOR_INT32) {
        size_t n = yvec_size(&t->raw_data) / 4;
        if (n == 0) {
            /* 有时以 int64_data 存放 */
            n = yvec_size(&t->int64_data);
            if (n == 0) return 0;
            yt_init(out);
            if (yt_alloc(out, dims, nd, YT_I32) != YOK) return 0;
            int32_t* dst = (int32_t*)out->data;
            const int64_t* src = (const int64_t*)yvec_data(&t->int64_data);
            for (size_t i = 0; i < n; i++) dst[i] = (int32_t)src[i];
            return 1;
        }
        yt_init(out);
        if (yt_alloc(out, dims, nd, YT_I32) != YOK) return 0;
        memcpy(out->data, yvec_data(&t->raw_data), n * 4);
        return 1;
    }

    /* float 权重 */
    size_t n = yvec_size(&t->float_data);
    const void* src = yvec_data(&t->float_data);
    if (n == 0) {
        n = yvec_size(&t->raw_data) / 4;
        src = yvec_data(&t->raw_data);
        if (n == 0) return 0;
    }

    yt_init(out);
    if (own) {
        if (yt_alloc(out, dims, nd, YT_F32) != YOK) return 0;
        memcpy(out->data, src, n * 4);
    } else {
        /* 零拷贝：直接引用 ONNX 解析结果里的 float_data */
        yt_reference(out, dims, nd, YT_F32, (void*)src);
    }
    return 1;
}

/* ================= Constant 算子 ================= */

/*
 * ONNX 的 Constant 节点直接产出一个张量（常用于 Reshape 的目标形状）。
 * 建图期就地转成常量值，不进入执行流程 —— 这样后续节点的常量折叠才成立。
 *
 * 属性可能是：value(TensorProto) / value_int / value_ints / value_float / value_floats
 */
static int make_constant(const YOnnxNode* src, YMValue* out)
{
    const YOnnxAttr* a = find_attr(src, "value");
    if (a && a->has_t) {
        return build_tensor_from_onnx(&a->t, &out->t, 1);
    }

    a = find_attr(src, "value_ints");
    if (a && yvec_size(&a->ints) > 0) {
        int n = (int)yvec_size(&a->ints);
        int dims[1] = { n };
        yt_init(&out->t);
        if (yt_alloc(&out->t, dims, 1, YT_I64) != YOK) return 0;
        int64_t* p = (int64_t*)out->t.data;
        for (int i = 0; i < n; i++) p[i] = *(const int64_t*)yvec_at(&a->ints, i);
        return 1;
    }

    a = find_attr(src, "value_int");
    if (a && yvec_size(&a->ints) > 0) {
        int dims[1] = { 1 };
        yt_init(&out->t);
        if (yt_alloc(&out->t, dims, 1, YT_I64) != YOK) return 0;
        *(int64_t*)out->t.data = *(const int64_t*)yvec_at(&a->ints, 0);
        return 1;
    }

    a = find_attr(src, "value_floats");
    if (a && yvec_size(&a->floats) > 0) {
        int n = (int)yvec_size(&a->floats);
        int dims[1] = { n };
        yt_init(&out->t);
        if (yt_alloc(&out->t, dims, 1, YT_F32) != YOK) return 0;
        float* p = (float*)out->t.data;
        for (int i = 0; i < n; i++) p[i] = *(const float*)yvec_at(&a->floats, i);
        return 1;
    }

    a = find_attr(src, "value_float");
    if (a && yvec_size(&a->floats) > 0) {
        int dims[1] = { 1 };
        yt_init(&out->t);
        if (yt_alloc(&out->t, dims, 1, YT_F32) != YOK) return 0;
        *(float*)out->t.data = *(const float*)yvec_at(&a->floats, 0);
        return 1;
    }

    yerr_set("Constant 节点缺少可识别的 value 属性");
    return 0;
}

/* ================= 节点属性解析 ================= */

static void node_from_onnx(const YOnnxNode* src, YMNode* dst)
{
    memset(dst, 0, sizeof(*dst));

    { const char* _s = ystr_cstr(&src->op_type); size_t _n = strlen(_s); \
      if (_n > sizeof(dst->op) - 1) _n = sizeof(dst->op) - 1; \
      memcpy(dst->op, _s, _n); dst->op[_n] = 0; }
    dst->op_code = yop_lookup(dst->op);

    /* 默认属性 */
    dst->axis      = 0;
    dst->keepdims  = 1;
    dst->group     = 1;
    dst->kernel[0] = dst->kernel[1] = 1;
    dst->stride[0] = dst->stride[1] = 1;
    dst->dil[0]    = dst->dil[1] = 1;
    dst->bilinear  = 0;
    dst->resize_mode = YRZ_NEAREST;
    dst->resize_ctm  = YRZCTM_HALF;
    dst->resize_nm   = YRZNM_RPF;
    dst->resize_aa   = 0;
    dst->resize_eo   = 0;
    dst->resize_ca   = -0.75f;
    dst->have_roi    = 0;
    dst->cast_to   = YT_F32;

    /* Conv / MaxPool 共有 */
    attr_ints(src, "kernel_shape", dst->kernel, 2);
    attr_ints(src, "strides", dst->stride, 2);
    attr_ints(src, "pads", dst->pads, 4);
    attr_ints(src, "dilations", dst->dil, 2);
    dst->group = attr_int(src, "group", 1);
    dst->trans_a = attr_int(src, "transA", 0);
    dst->trans_b = attr_int(src, "transB", 0);
    {   /* attr_ints 按 int 步进写，split_vals 是 int64_t——必须经临时数组中转 */
        int tmpsp[8];
        dst->n_split = attr_ints(src, "split", tmpsp, 8);
        for (int q = 0; q < dst->n_split && q < 8; q++) dst->split_vals[q] = tmpsp[q];
    }

    dst->axis = attr_int(src, "axis", 0);

    if (!strcmp(dst->op, "Softmax") || !strcmp(dst->op, "Concat") ||
        !strcmp(dst->op, "Split") || !strcmp(dst->op, "Gather") ||
        !strcmp(dst->op, "GatherElements") || !strcmp(dst->op, "TopK") ||
        !strcmp(dst->op, "Flatten")) {
        dst->axis = attr_int(src, "axis",
                             (!strcmp(dst->op, "Softmax")) ? -1 : 0);
    }

    dst->keepdims = attr_int(src, "keepdims", 1);
    dst->cast_to  = attr_int(src, "to", YT_F32);

    /* Transpose perm / Unsqueeze axes / ReduceMax axes → 统一存 axes[] */
    if (!strcmp(dst->op, "Transpose")) {
        dst->n_axes = attr_i64s(src, "perm", dst->axes, 8);
    } else if (!strcmp(dst->op, "Unsqueeze")) {
        dst->n_axes = attr_i64s(src, "axes", dst->axes, 8);
    } else if (!strcmp(dst->op, "ReduceMax") ||
               !strcmp(dst->op, "ReduceMean") ||
               !strcmp(dst->op, "ReduceProd") ||
               !strcmp(dst->op, "ReduceSum") ||
               !strcmp(dst->op, "ReduceMin")) {
        /*
         * E1b：axes 属性不是 ReduceMax 的专利。
         * Depth-Anything 的 LayerNorm 就是 ReduceMean(axes=[-1], keepdims=1)
         * 且只有一个输入（axes 在属性里），漏掉 ReduceMean 会让它退化成
         * 「全维归约」：[1,2026,384] 直接被压成 [1,1,1]，
         * 归一化从「逐 token」变成「整张量求一个均值」，结果全错。
         */
        dst->n_axes = attr_i64s(src, "axes", dst->axes, 8);
    }

    /* Resize 全套属性 */
    if (!strcmp(dst->op, "Resize")) {
        const char* v_mode = NULL, *v_ctm = NULL, *v_nm = NULL;
        size_t cnt = yvec_size(&src->attributes);
        for (size_t i = 0; i < cnt; i++) {
            const YOnnxAttr* a = (const YOnnxAttr*)yvec_at(&src->attributes, i);
            if (!a) continue;
            if (ystr_eq_cstr(&a->name, "mode"))                          v_mode = ystr_cstr(&a->s);
            else if (ystr_eq_cstr(&a->name, "coordinate_transformation_mode")) v_ctm = ystr_cstr(&a->s);
            else if (ystr_eq_cstr(&a->name, "nearest_mode"))             v_nm   = ystr_cstr(&a->s);
        }
        /* mode：cubic 必须单独认 —— 以前靠 "linear" 子串判断，
           cubic 落进 else 被当成 nearest，depth-anything 那一个就是这么错的。 */
        dst->resize_mode = YRZ_NEAREST;
        if (v_mode) {
            if (!strcmp(v_mode, "linear"))       dst->resize_mode = YRZ_LINEAR;
            else if (!strcmp(v_mode, "cubic"))   dst->resize_mode = YRZ_CUBIC;
            else if (!strcmp(v_mode, "nearest")) dst->resize_mode = YRZ_NEAREST;
        }
        dst->bilinear = (dst->resize_mode == YRZ_LINEAR) ? 1 : 0;

        dst->resize_ctm = YRZCTM_HALF;
        if (v_ctm) {
            if (!strcmp(v_ctm, "pytorch_half_pixel"))   dst->resize_ctm = YRZCTM_PYTORCH;
            else if (!strcmp(v_ctm, "align_corners"))   dst->resize_ctm = YRZCTM_ALIGN;
            else if (!strcmp(v_ctm, "asymmetric"))      dst->resize_ctm = YRZCTM_ASYM;
            else if (!strcmp(v_ctm, "tf_crop_and_resize")) dst->resize_ctm = YRZCTM_TFCR;
            else                                        dst->resize_ctm = YRZCTM_HALF;
        }
        /* 规范：mode=nearest 时只有 asymmetric / align_corners / tf_crop_and_resize 有效，
           其余按 asymmetric 处理（onnxruntime 也是这么归一化的）。 */
        if (dst->resize_mode == YRZ_NEAREST &&
            dst->resize_ctm != YRZCTM_ALIGN && dst->resize_ctm != YRZCTM_TFCR)
            dst->resize_ctm = YRZCTM_ASYM;

        dst->resize_nm = YRZNM_RPF;
        if (v_nm) {
            if (!strcmp(v_nm, "round_prefer_ceil")) dst->resize_nm = YRZNM_RPC;
            else if (!strcmp(v_nm, "floor"))        dst->resize_nm = YRZNM_FLOOR;
            else if (!strcmp(v_nm, "ceil"))         dst->resize_nm = YRZNM_CEIL;
            else                                    dst->resize_nm = YRZNM_RPF;
        }
        dst->resize_aa = (attr_int(src, "antialias", 0) != 0) ? 1 : 0;
        dst->resize_eo = (attr_int(src, "exclude_outside", 0) != 0) ? 1 : 0;
        {
            /* cubic_coeff_a 是 float，attr_int 拿不到，单独取 */
            const YOnnxAttr* a = find_attr(src, "cubic_coeff_a");
            dst->resize_ca = -0.75f;
            if (a && yvec_size(&a->floats) > 0)
                dst->resize_ca = *(const float*)yvec_at(&a->floats, 0);
        }
        /*
         * roi（第 2 个输入）**不在这里读** —— 本函数没有 YGraph*，
         * 而且此刻 nd->in_idx 还没填。真正的读取放在 exec_node 的 Resize 分支，
         * 那里 g 与 nd 都在作用域内、roi 张量也已分配。
         */
        dst->have_roi = 0;
    }
}
/* ================= 执行单个节点 ================= */

/*
 * 所有输出张量在建图期已分配好形状，这里只负责调用算子填充数据。
 * 返回 YOK 表示成功。
 */
static YStatus exec_node(YGraph* g, YMNode* nd)
{
    const YTensor* in0 = (nd->in_idx[0] >= 0) ? &g->values[nd->in_idx[0]].t : NULL;
    YTensor* out0 = (nd->out_idx[0] >= 0) ? &g->values[nd->out_idx[0]].t : NULL;

    if (!out0 || !out0->data) {
        yerr_set("节点 %s 的输出张量未分配", nd->op);
        return YERR_NOT_INIT;
    }
    if (!in0 || !in0->data) {
        yerr_set("节点 %s 的输入张量无数据", nd->op);
        return YERR_NOT_INIT;
    }

#define YN_IN(k) ((nd->in_idx[k] >= 0) ? &g->values[nd->in_idx[k]].t : NULL)
#define YN_OUT(k) ((nd->out_idx[k] >= 0) ? &g->values[nd->out_idx[k]].t : NULL)

    if (!strcmp(nd->op, "Conv")) {
        const YTensor* w = YN_IN(1);
        const YTensor* b = YN_IN(2);
        if (!w) return YERR_INVALID_ARG;
        YStatus stcv = yop_conv_ex(in0, w, b, out0, nd->group,
                           nd->pads[0], nd->pads[1], nd->stride[0], nd->stride[1],
                           nd->dil[0], nd->dil[1], nd->epi, nd->in_act);
        {
            const char* onm = (nd->out_idx[0] >= 0) ? g->values[nd->out_idx[0]].name : "";
            if (strstr(onm, "cv3.0.0.0") && out0 && out0->data) {
                static int dbgcv3 = -1;
                if (dbgcv3 < 0) { const char* e = getenv("YOLO_EPI_DBG"); dbgcv3 = (e && e[0] && e[0] != '0') ? 1 : 0; }
                if (dbgcv3) {
                    const float* p = (const float*)out0->data;
                    printf("  [cv3.0.0.0] epi=%d out=%p 首3: %.4f %.4f %.4f\n",
                           nd->epi, (void*)out0->data, p[0], p[1], p[2]);
                }
            }
            /* [CHECK] YOLO_CHECK=<名字子串>：每节点执行后打印该输出张量统计 */
            {
                static int chk_on = -1; static char chk_name[64];
                if (chk_on < 0) {
                    const char* e = getenv("YOLO_CHECK");
                    if (e && e[0]) { strncpy(chk_name, e, 63); chk_name[63] = 0; chk_on = 1; }
                    else chk_on = 0;
                }
                if (chk_on && onm[0] && strstr(onm, chk_name) && out0 && out0->data) {
                    const float* p = (const float*)out0->data;
                    double mn = 1e30, mx = -1e30, sum = 0.0;
                    for (int q = 0; q < out0->numel; q++) {
                        if (p[q] < mn) mn = p[q];
                        if (p[q] > mx) mx = p[q];
                        sum += p[q];
                    }
                    printf("  [CHECK] %s: min=%.4f max=%.4f mean=%.4f\n",
                           onm, mn, mx, sum / out0->numel);
                }
            }
        }
        return stcv;
    }
    /*
     * 元素级二元运算：int64 走专用路径。
     * 形状算术（Shape→Gather→Mul/Div/Mod→Concat）全程 int64，
     * 若按 float 解读 int64 缓冲，得到的会是完全无意义的数，
     * Reshape 的目标形状随之报废。
     */
    {
        char iop = 0;
        if      (!strcmp(nd->op, "Add")) iop = 'a';
        else if (!strcmp(nd->op, "Sub")) iop = 's';
        else if (!strcmp(nd->op, "Mul")) iop = 'm';
        else if (!strcmp(nd->op, "Div")) iop = 'd';
        else if (!strcmp(nd->op, "Mod")) iop = 'o';
        if (iop) {
            const YTensor* b = YN_IN(1);
            if (!b) return YERR_INVALID_ARG;

            if (out0->dtype == YT_I64)
                return yop_i64_binop(iop, in0, b, out0);

            /* 输出 float 但有 int64 操作数：必须按各自 dtype 读取 */
            if (in0->dtype != YT_F32 || b->dtype != YT_F32)
                return yop_mixed_binop(iop, in0, b, out0);
            if (iop == 'a') return yop_add(in0, YN_IN(1), out0);
            if (iop == 's') return yop_sub(in0, YN_IN(1), out0);
            if (iop == 'm') return yop_mul(in0, YN_IN(1), out0);
            if (iop == 'd') return yop_div(in0, YN_IN(1), out0);
            return yop_mod(in0, YN_IN(1), out0);
        }
    }
    if (!strcmp(nd->op, "Pow")) return yop_pow(in0, YN_IN(1), out0);
    if (!strcmp(nd->op, "Equal")) return yop_equal(in0, YN_IN(1), out0);
    if (!strcmp(nd->op, "Sqrt"))  return yop_sqrt(in0, out0);
    if (!strcmp(nd->op, "Erf"))   return yop_erf(in0, out0);
    if (!strcmp(nd->op, "Cos"))   return yop_cos(in0, out0);
    if (!strcmp(nd->op, "Sin"))   return yop_sin(in0, out0);
    if (!strcmp(nd->op, "Where")) return yop_where(in0, YN_IN(1), YN_IN(2), out0);
    if (!strcmp(nd->op, "Squeeze")) return yop_squeeze(in0, out0);
    if (!strcmp(nd->op, "ReduceMean")) {
        int64_t axes64[YM_MAX_AXES];
        int na = 0;
        if (nd->n_axes > 0) {
            for (int q = 0; q < nd->n_axes && q < YM_MAX_AXES; q++)
                axes64[na++] = nd->axes[q];
        } else if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
            int tmpA[YM_MAX_AXES];
            int n2 = const_ints(g, nd->in_idx[1], tmpA, YM_MAX_AXES);
            for (int q = 0; q < n2; q++) axes64[na++] = tmpA[q];
        }
        return yop_reduce_mean(in0, out0, axes64, na, nd->keepdims);
    }

    if (!strcmp(nd->op, "Sigmoid")) return yop_sigmoid(in0, out0);
    if (!strcmp(nd->op, "Silu"))    return yop_silu(in0, out0);
    if (!strcmp(nd->op, "Relu")) return yop_relu(in0, out0);
    if (!strcmp(nd->op, "LeakyRelu")) {
        const YOnnxAttr* dummy = NULL;
        (void)dummy;
        return yop_leaky_relu(in0, out0, 0.01f);
    }
    if (!strcmp(nd->op, "Clip")) {
        /* opset 11+：min/max 是可选输入张量（标量 float），不是属性 */
        float lo = -3.4e38f, hi = 3.4e38f;
        if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
            const YTensor* t = YN_IN(1);
            if (t && t->data && t->numel >= 1) lo = ((const float*)t->data)[0];
        }
        if (nd->n_in > 2 && nd->in_idx[2] >= 0) {
            const YTensor* t = YN_IN(2);
            if (t && t->data && t->numel >= 1) hi = ((const float*)t->data)[0];
        }
        return yop_clip(in0, out0, lo, hi);
    }
    if (!strcmp(nd->op, "Softmax")) return yop_softmax(in0, out0, nd->axis);
    if (!strcmp(nd->op, "MaxPool")) {
        return yop_maxpool(in0, out0, nd->kernel[0], nd->kernel[1],
                           nd->stride[0], nd->stride[1], nd->pads[0], nd->pads[1]);
    }
    if (!strcmp(nd->op, "Resize")) {
        YResizeCfg rcfg;
        float roibuf[8];
        rcfg.mode = nd->resize_mode;
        rcfg.ctm  = nd->resize_ctm;
        rcfg.nm   = nd->resize_nm;
        rcfg.aa   = nd->resize_aa;
        rcfg.eo   = nd->resize_eo;
        rcfg.ca   = nd->resize_ca;
        /*
         * roi 只影响 tf_crop_and_resize，且必须是运行时可读的常量张量。
         * 读不到就按 NULL（= 全图 [0,1]）处理 —— 这是绝大多数模型的情形，
         * 且只有 tf_crop_and_resize 会用到它，错了会立刻暴露在对拍里。
         */
        rcfg.roi = NULL;
        {
            int ri = (nd->n_in >= 2) ? nd->in_idx[1] : -1;
            if (ri >= 0 && ri < YM_MAX_VALUES) {
                const YTensor* rt = &g->values[ri].t;
                if (rt && rt->data && rt->dtype == YT_F32 &&
                    rt->numel >= 2 && rt->numel <= 8) {
                    const float* rp = (const float*)rt->data;
                    int q;
                    for (q = 0; q < (int)rt->numel && q < 8; q++) roibuf[q] = rp[q];
                    rcfg.roi = roibuf;
                }
            }
        }
        return yop_resize_ex(in0, out0, &rcfg);
    }
    if (!strcmp(nd->op, "MatMul")) {
        if (g_trace) {
            const YTensor* bt = YN_IN(1);
            printf("    [MatMul] a=["); for (int q = 0; q < in0->ndim; q++) printf("%s%d", q?",":"", in0->dims[q]);
            printf("] b=["); if (bt) for (int q = 0; q < bt->ndim; q++) printf("%s%d", q?",":"", bt->dims[q]);
            printf("] y=["); for (int q = 0; q < out0->ndim; q++) printf("%s%d", q?",":"", out0->dims[q]);
            printf("]\n");
        }
        YStatus _stmm = yop_matmul(in0, YN_IN(1), out0);
        if (_stmm != YOK && g_trace) printf("    [MatMul FAIL] st=%d\n", (int)_stmm);
        return _stmm;
    }

    if (!strcmp(nd->op, "Concat")) {
        const YTensor* xs[8];
        int n = 0;
        for (int k = 0; k < nd->n_in && n < 8; k++) {
            const YTensor* t = YN_IN(k);
            if (t && t->data) xs[n++] = t;
        }
        return yop_concat(xs, n, out0, nd->axis);
    }

    if (!strcmp(nd->op, "Split")) {
        YTensor* outs[4];
        for (int k = 0; k < nd->n_out; k++) outs[k] = YN_OUT(k);

        /* qkv 等场景有显式尺寸（不等分），必须传下去 */
        int sizes[4] = { 0, 0, 0, 0 };
        int use_sizes = 0;
        if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
            int tmpLen[YM_MAX_AXES];
            int nsz = const_ints(g, nd->in_idx[1], tmpLen, YM_MAX_AXES);
            for (int q = 0; q < nsz && q < 4; q++) { sizes[q] = tmpLen[q]; use_sizes = 1; }
        }
        if (!use_sizes && nd->n_split > 0) {
            for (int q = 0; q < nd->n_split && q < 4; q++) { sizes[q] = (int)nd->split_vals[q]; use_sizes = 1; }
        }
        return yop_split_sizes(in0, outs, use_sizes ? sizes : NULL, nd->n_out, nd->axis);
    }

    if (!strcmp(nd->op, "Slice")) {
        /* E1b：同上，必须按 int64 取，否则 end=INT64_MAX 会被截断成 -1 */
        int64_t st64[YM_MAX_AXES], en64[YM_MAX_AXES], ax64[YM_MAX_AXES], sp64[YM_MAX_AXES];
        int ns = const_ints64(g, nd->in_idx[1], st64, YM_MAX_AXES);
        int ne = const_ints64(g, nd->in_idx[2], en64, YM_MAX_AXES);
        int na = (nd->n_in > 3 && nd->in_idx[3] >= 0) ? const_ints64(g, nd->in_idx[3], ax64, YM_MAX_AXES) : 0;
        int np = (nd->n_in > 4 && nd->in_idx[4] >= 0) ? const_ints64(g, nd->in_idx[4], sp64, YM_MAX_AXES) : 0;
        if (ns <= 0 || ne <= 0) return YERR_INVALID_ARG;
        for (int i = 0; i < ns; i++) {
            if (i >= ne) en64[i] = (int64_t)in0->dims[i];
            if (i >= na) ax64[i] = (int64_t)i;
            if (i >= np) sp64[i] = 1;
        }
        return yop_slice(in0, out0, st64, en64,
                         na > 0 ? ax64 : NULL, np > 0 ? sp64 : NULL, ns);
    }

    /* 形状类：输出缓冲独立，需复制数据 */
    if (!strcmp(nd->op, "Reshape") || !strcmp(nd->op, "Flatten") ||
        !strcmp(nd->op, "Unsqueeze")) {
        if (out0->numel != in0->numel) {
            yerr_set("%s 元素数不匹配：%d → %d", nd->op, in0->numel, out0->numel);
            return YERR_INVALID_ARG;
        }
        /* 按元素尺寸拷贝：这些算子可能作用在 int64 形状张量上 */
        memcpy(out0->data, in0->data, (size_t)in0->numel * yt_esize(in0->dtype));
        return YOK;
    }

    if (!strcmp(nd->op, "Transpose")) {
        int perm[YM_MAX_AXES];
        if (nd->n_axes == in0->ndim) {
            for (int i = 0; i < nd->n_axes; i++) perm[i] = (int)nd->axes[i];
        } else {
            for (int i = 0; i < in0->ndim; i++) perm[i] = in0->ndim - 1 - i;
        }
        return yop_transpose(in0, out0, perm, in0->ndim);
    }

    if (!strcmp(nd->op, "Gather")) return yop_gather(in0, YN_IN(1), out0, nd->axis);
    if (!strcmp(nd->op, "GatherElements"))
        return yop_gather_elements(in0, YN_IN(1), out0, nd->axis);

    if (!strcmp(nd->op, "Shape")) return yop_shape(in0, out0);

    if (!strcmp(nd->op, "Range")) {
        const YTensor* a = YN_IN(0);
        const YTensor* b = YN_IN(1);
        const YTensor* c = YN_IN(2);
        if (!a || !b || !c) return YERR_INVALID_ARG;
        double s, l, d;
        if (a->dtype == YT_I64) s = (double)((int64_t*)a->data)[0];
        else                    s = (double)((float*)a->data)[0];
        if (b->dtype == YT_I64) l = (double)((int64_t*)b->data)[0];
        else                    l = (double)((float*)b->data)[0];
        if (c->dtype == YT_I64) d = (double)((int64_t*)c->data)[0];
        else                    d = (double)((float*)c->data)[0];
        return yop_range(s, l, d, out0);
    }

    if (!strcmp(nd->op, "Expand")) {
        return yop_expand(in0, out0, out0->dims, out0->ndim);
    }

    if (!strcmp(nd->op, "Tile")) {
        int reps[YM_MAX_AXES];
        int n = const_ints(g, nd->in_idx[1], reps, YM_MAX_AXES);
        if (n <= 0) return YERR_INVALID_ARG;
        int64_t r64[YM_MAX_AXES];
        for (int i = 0; i < n; i++) r64[i] = reps[i];
        return yop_tile(in0, out0, r64, n);
    }

    if (!strcmp(nd->op, "ConstantOfShape")) {
        return yop_constant_of_shape(out0, 0.0f);
    }

    if (!strcmp(nd->op, "ReduceMax")) {
        int64_t axes64[YM_MAX_AXES];
        int na = 0;
        if (nd->n_axes > 0) {
            for (int q = 0; q < nd->n_axes && q < YM_MAX_AXES; q++)
                axes64[na++] = nd->axes[q];
        } else if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
            int tmpA[YM_MAX_AXES];
            int n2 = const_ints(g, nd->in_idx[1], tmpA, YM_MAX_AXES);
            for (int q = 0; q < n2; q++) axes64[na++] = tmpA[q];
        }
        return yop_reduce_max(in0, out0, axes64, na, nd->keepdims);
    }

    if (!strcmp(nd->op, "TopK")) {
        int kv[1];
        int n = const_ints(g, nd->in_idx[1], kv, 1);
        if (n <= 0) return YERR_INVALID_ARG;
        YTensor* idx_out = (nd->n_out > 1) ? YN_OUT(1) : NULL;
        return yop_topk(in0, out0, idx_out, kv[0]);
    }

    if (!strcmp(nd->op, "Cast")) {
        return yop_cast(in0, out0, nd->cast_to);
    }

    /* ---- GlobalAveragePool：[N,C,H,W] -> [N,C,1,1] ---- */
    if (!strcmp(nd->op, "GlobalAveragePool")) {
        if (in0->ndim != 4) { yerr_set("GAP 输入需 4 维，实际 %d", in0->ndim); return YERR_INVALID_ARG; }
        {
            const int N = in0->dims[0], C = in0->dims[1];
            const int HW = in0->dims[2] * in0->dims[3];
            const float* px = (const float*)in0->data;
            float* po = (float*)out0->data;
            for (int n = 0; n < N; n++)
                for (int c = 0; c < C; c++) {
                    const float* p = px + ((size_t)n * C + c) * HW;
                    float s = 0.0f;
                    for (int q = 0; q < HW; q++) s += p[q];
                    po[(size_t)n * C + c] = (HW > 0) ? s / (float)HW : 0.0f;
                }
        }
        return YOK;
    }

    /* ---- Gemm：Y = A*B (+bias)，按 transA/transB 解释 ---- */
    if (!strcmp(nd->op, "Gemm")) {
        const YTensor* bt = YN_IN(1);
        const YTensor* ct = YN_IN(2);
        if (!bt || bt->ndim != 2 || in0->ndim != 2) { yerr_set("Gemm 输入需 2 维"); return YERR_INVALID_ARG; }
        {
            const int M  = nd->trans_a ? in0->dims[1] : in0->dims[0];
            const int K  = nd->trans_a ? in0->dims[0] : in0->dims[1];
            const int NN = nd->trans_b ? bt->dims[0] : bt->dims[1];
            const int Kb = nd->trans_b ? bt->dims[1] : bt->dims[0];
            if (K != Kb) { yerr_set("Gemm K 不匹配 %d vs %d", K, Kb); return YERR_INVALID_ARG; }
            const float* pa = (const float*)in0->data;
            const float* pb = (const float*)bt->data;
            const float* pc = ct ? (const float*)ct->data : NULL;
            float* po = (float*)out0->data;
            for (int m = 0; m < M; m++)
                for (int n = 0; n < NN; n++) {
                    float s = 0.0f;
                    for (int k = 0; k < K; k++) {
                        const float av = nd->trans_a ? pa[(size_t)k * M + m]
                                                     : pa[(size_t)m * K + k];
                        const float bv = nd->trans_b ? pb[(size_t)n * K + k]
                                                     : pb[(size_t)k * NN + n];
                        s += av * bv;
                    }
                    if (pc) s += (ct->ndim == 1) ? pc[n] : pc[(size_t)m * NN + n];
                    po[(size_t)m * NN + n] = s;
                }
        }
        return YOK;
    }

    if (!strcmp(nd->op, "ConvTranspose")) {
        const YTensor* w = YN_IN(1);
        const YTensor* b = YN_IN(2);
        if (!w) return YERR_INVALID_ARG;
        return yop_conv_transpose(in0, w, b, out0, nd->group,
                                  nd->pads[0], nd->pads[1], nd->pads[2], nd->pads[3],
                                  nd->stride[0], nd->stride[1], nd->dil[0], nd->dil[1]);
    }

    yerr_set("执行时不支持的算子：%s", nd->op);
    return YERR_UNSUPPORTED;

#undef YN_IN
#undef YN_OUT
}

/* ================= 建图 ================= */

static void graph_reset(YGraph* g)
{
    for (int i = 0; i < g->n_values; i++) yt_free(&g->values[i].t);
    g->n_values = 0;
    g->n_nodes  = 0;
    g->n_inputs = 0;
    g->n_outputs = 0;
    g->built = 0;
}

/*
 * 为图输入建立具体尺寸。
 * 动态模型（has_dynamic_dim）用调用方给的 w/h 替换符号维。
 */
static YStatus build_input(YGraph* g, const YOnnxValueInfo* vi, int w, int h)
{
    int nd = (int)yvec_size(&vi->dims);
    int dims[YM_MAX_AXES];
    int k = 0;

    if (vi->has_dynamic_dim || nd < 4) {
        /* 动态形状：N 用当前批量（F3），C=3，H/W 用调用值 */
        dims[0] = (g->n_batch > 0) ? g->n_batch : 1;
        dims[1] = 3;
        dims[2] = h;
        dims[3] = w;
        nd = 4;
    } else {
        for (int i = 0; i < nd && i < YM_MAX_AXES; i++)
            dims[i] = (int)*(const int64_t*)yvec_at(&vi->dims, i);
        /* F3：模型把 N 维写死时，只有 N 恰好相符才能建图，否则明确报错。
           不能悄悄按 1 建完再按 N 喂数据——那会读越界。 */
        if (nd == 4 && dims[0] != ((g->n_batch > 0) ? g->n_batch : 1)) {
            yerr_set("该模型的批量维被导出为固定 %d，不支持 batch=%d；"
                     "需重新导出模型并指定动态 batch 轴"
                     "（如 yolo export 的 dynamic=True）",
                     dims[0], (g->n_batch > 0) ? g->n_batch : 1);
            return YERR_UNSUPPORTED;
        }
        if (nd == 4) {
            /* 固定尺寸：以模型声明为准，但允许调用方覆盖 */
            if (w > 0 && h > 0 && (dims[2] != h || dims[3] != w)) {
                dims[2] = h;
                dims[3] = w;
            } else {
                w = dims[3];
                h = dims[2];
            }
        }
        k = nd;
    }
    (void)k;

    int idx = val_get_or_add(g, ystr_cstr(&vi->name));
    if (idx < 0) return YERR_OUT_OF_MEMORY;

    YMValue* v = &g->values[idx];
    v->is_const = 0;
    v->is_output = 0;
    if (yt_alloc(&v->t, dims, nd, YT_F32) != YOK) return YERR_OUT_OF_MEMORY;

    if (g->n_inputs < 4) g->in_idx[g->n_inputs++] = idx;
    return YOK;
}

/* 常量折叠：反复扫描，直到没有可折叠节点 */
/*
 * ===== SiLU 融合：Sigmoid + Mul -> Silu =====
 *
 * 实测背景（yolo11n @640）：
 *     Sigmoid   9.87 ms   78 次
 *     Mul      10.14 ms   79 次
 *     合计     20.01 ms   占整帧 22.5%
 *
 * 这两个节点是同一个 SiLU：ONNX 把 silu(x) 导出成 sigmoid(x) * x。
 * 分成两个节点意味着走两趟全量内存：
 *     Sigmoid: 读 x, 写 tmp
 *     Mul:     读 tmp, 读 x, 写 y
 * 合计约 5 遍数据流量。融合成一个节点后只需读 x、写 y（2 遍）。
 *
 * 匹配条件（从严，宁可不融也不能融错）：
 *   1. Sigmoid 的输入 x 存在，输出 tmp 存在
 *   2. tmp 的消费者**恰好一个**，且该节点是 Mul
 *   3. Mul 的另一个输入必须**就是 x 本身**（同一下标）
 *   4. Mul 的节点索引 > Sigmoid 的节点索引（保证拓扑序）
 *
 * 融合动作：
 *   Sigmoid 的 op 改成 "Silu"，输出下标改成 Mul 的输出
 *   Mul 标记失效（op[0] = 0），执行时跳过
 */
static int fuse_silu(YGraph* g)
{
    int fused = 0;

    for (int i = 0; i < g->n_nodes; i++) {
        YMNode* s = &g->nodes[i];
        if (s->op[0] == 0) continue;
        if (strcmp(s->op, "Sigmoid") != 0) continue;
        if (s->n_in < 1 || s->n_out < 1) continue;

        const int x_idx = s->in_idx[0];
        const int tmp   = s->out_idx[0];
        if (x_idx < 0 || tmp < 0) continue;

        /* ---- 找 tmp 的消费者，必须恰好一个 ---- */
        int consumer = -1, ncons = 0;
        for (int j = 0; j < g->n_nodes; j++) {
            YMNode* m = &g->nodes[j];
            if (m->op[0] == 0) continue;
            for (int k = 0; k < m->n_in; k++) {
                if (m->in_idx[k] == tmp) {
                    consumer = j;
                    ncons++;
                }
            }
        }
        if (ncons != 1 || consumer <= i) continue;

        YMNode* m = &g->nodes[consumer];
        if (strcmp(m->op, "Mul") != 0) continue;
        if (m->n_in != 2 || m->n_out < 1) continue;

        /* ---- Mul 的另一个输入必须就是 x ---- */
        const int other = (m->in_idx[0] == tmp) ? m->in_idx[1] : m->in_idx[0];
        if (other != x_idx) continue;

        /* ---- 融合 ---- */
        strcpy(s->op, "Silu");
        /* op_code 也要一起改，否则剖析统计会把它记在 Sigmoid 槽里 */
        s->op_code = yop_lookup("Silu");
        s->out_idx[0] = m->out_idx[0];
        s->n_out = 1;
        m->op[0] = 0;              /* 执行时跳过 */
        fused++;
    }

    return fused;
}

/*
 * ===== Conv + SiLU epilogue 融合 =====
 *
 * 前提：fuse_silu() 已把 Sigmoid+Mul 合成 Silu 节点。
 * 本函数再把「Conv -> Silu」合成一个节点：Conv 输出的唯一消费者是 Silu 时，
 * Conv 加 epi=1（kernel 写出时直接激活），输出下标改成 Silu 的输出，Silu 失效。
 *
 * 收益：独立 Silu 节点 8.93ms / 77 次的整趟读写归零。
 */
static int fuse_conv_silu(YGraph* g)
{
    int fused = 0;
    /* [A/B] YOLO_FUSE_N 限制融合数量，用于同条件性能对照 */
    static int fuse_n = -1;
    if (fuse_n < 0) { const char* e = getenv("YOLO_FUSE_N"); fuse_n = (e && e[0]) ? atoi(e) : 999; }

    for (int i = 0; i < g->n_nodes; i++) {
        YMNode* cv = &g->nodes[i];
        if (cv->op[0] == 0) continue;
        if (strcmp(cv->op, "Conv") != 0) continue;
        if (cv->n_out < 1) continue;
        const int y1 = cv->out_idx[0];
        if (y1 < 0) continue;

        /* 输出的唯一消费者必须是 Silu */
        int cons = -1, ncons = 0;
        for (int j = 0; j < g->n_nodes; j++) {
            YMNode* m = &g->nodes[j];
            if (m->op[0] == 0) continue;
            for (int k = 0; k < m->n_in; k++) {
                if (m->in_idx[k] == y1) { cons = j; ncons++; }
            }
        }
        if (ncons != 1 || cons <= i) continue;

        YMNode* s = &g->nodes[cons];
        if (strcmp(s->op, "Silu") != 0) continue;
        if (s->n_out < 1 || s->out_idx[0] < 0) continue;

        if (fused >= fuse_n) break;
        cv->epi = 1;
        cv->out_idx[0] = s->out_idx[0];
        s->op[0] = 0;
        fused++;
    }
    return fused;
}

/*
 * Silu -> Conv 输入侧融合：Silu 的唯一消费者是 3x3 Conv 时，
 * 删掉 Silu，让该 Conv 在 im2col 读取输入时顺带做 SiLU。
 *
 * 为什么不用输出侧 epilogue（fuse_conv_silu）：
 *   x86-32 只有 8 个 ymm，AVX2 GEMM 内核已用满，塞进 sigmoid 多项式
 *   必然溢出到栈（实测反汇编每个 8 元素溢出 4 个 ymm），Conv 反而
 *   变慢 7ms，融合收益归零。im2col 是标量拷贝循环，寄存器空闲，
 *   加激活零成本，且 Silu 的整趟读+写（约 160MB/帧）直接归零。
 *
 * YOLO_FUSE_IN_N 可打开（A/B 对照用）。
 *
 * [实测结论 2026-10-19] 输入侧融合同样证伪：im2col 内层是标量拷贝
 * （每行仅 kw=3 个元素，无法向量化），标量 yf_silu 每元素约 30 周期，
 * 18 处融合反而慢 14ms。独立 Silu 8.9ms 是纯带宽限制（读+写 163MB），
 * 已接近内存带宽上限，保持独立节点是最优解。
 */
static int fuse_silu_in_conv(YGraph* g)
{
    int fused = 0;
    static int fuse_n = -1;
    if (fuse_n < 0) { const char* e = getenv("YOLO_FUSE_IN_N"); fuse_n = (e && e[0]) ? atoi(e) : 0; }

    for (int i = 0; i < g->n_nodes; i++) {
        YMNode* s = &g->nodes[i];
        if (s->op[0] == 0) continue;
        if (strcmp(s->op, "Silu") != 0) continue;
        if (s->n_out < 1 || s->out_idx[0] < 0) continue;
        const int vs = s->out_idx[0];

        /* 唯一消费者必须是 Conv，且以该值为主输入（slot 0） */
        int cons = -1, slot = -1, ncons = 0;
        for (int j = 0; j < g->n_nodes; j++) {
            YMNode* m = &g->nodes[j];
            if (m->op[0] == 0) continue;
            for (int k = 0; k < m->n_in; k++) {
                if (m->in_idx[k] == vs) { cons = j; slot = k; ncons++; }
            }
        }
        if (ncons != 1 || cons < 0) continue;

        YMNode* cv = &g->nodes[cons];
        if (strcmp(cv->op, "Conv") != 0) continue;
        if (slot != 0) continue;                                  /* 只融合数据流入口 */
        if (cv->kernel[0] != 3 || cv->kernel[1] != 3) continue;   /* 1x1 走直接读核不融合 */
        if (cv->group != 1) continue;                             /* depthwise 不走 im2col */
        if (cv->epi) continue;                                    /* 不与输出侧融合叠加 */

        cv->in_idx[0] = s->in_idx[0];   /* Conv 直接吃 Silu 的输入 */
        cv->in_act = 1;
        s->op[0] = 0;
        fused++;
        if (g_trace > 0)
            printf("    [融合IN] Silu#%d -> Conv#%d (%s)\n", i, cons, cv->op);
        if (fused >= fuse_n) break;
    }
    return fused;
}

static YStatus fold_constants(YGraph* g)
{
    int changed = 1;
    int pass = 0;

    while (changed && pass < 64) {
        changed = 0;
        pass++;

        for (int i = 0; i < g->n_nodes; i++) {
            YMNode* nd = &g->nodes[i];
            if (!nd->op[0]) continue;               /* 已折叠 */

            /* 检查全部输入是否都是常量 */
            int all_const = 1;
            for (int k = 0; k < nd->n_in; k++) {
                if (nd->in_idx[k] < 0) continue;
                if (!g->values[nd->in_idx[k]].is_const) { all_const = 0; break; }
            }
            if (!all_const) continue;

            /*
             * Shape 的折叠依赖输入张量的维度已经推断完成。维度里还有 0（动态维/尚未推断）
             * 时折出来的整数是错的，会顺着 Range/Reshape 把整条锚点链压成 1。
             * 宁可不折，留给运行期按真实维度算。
             */
            if (!strcmp(nd->op, "Shape") && nd->in_idx[0] >= 0) {
                const YTensor* st0 = &g->values[nd->in_idx[0]].t;
                int good = (st0->ndim > 0);
                for (int q = 0; q < st0->ndim; q++) if (st0->dims[q] <= 0) good = 0;
                if (!good) continue;
            }

            /* 推断输出形状并分配 */
            int dims[YM_MAX_AXES]; int ndd = 0;
            if (!infer_shape(g, nd, dims, &ndd)) continue;

            int ok = 1;
            for (int k = 0; k < nd->n_out; k++) {
                if (nd->out_idx[k] < 0) continue;
                YMValue* ov = &g->values[nd->out_idx[k]];
                int dtype = pick_out_dtype(g, nd, k);
                if (yt_alloc(&ov->t, dims, ndd, dtype) != YOK) { ok = 0; break; }
            }
            if (!ok) continue;

            if (exec_node(g, nd) != YOK) continue;

            /* 标记输出为常量，节点清空 */
            for (int k = 0; k < nd->n_out; k++) {
                if (nd->out_idx[k] >= 0) g->values[nd->out_idx[k]].is_const = 1;
            }
            nd->op[0] = '\0';
            changed = 1;
        }
    }
    return YOK;
}

/* 为未折叠节点分配输出张量 */
/* ================= 形状传播与缓冲分配 ================= */

/*
 * 单个节点输出的 dtype 规则。
 * 注意 int64 传播：形状算术（Shape/Gather/Mul/Concat 链）必须在 int64 上做，
 * 否则数值会被当 float 解释成无意义的东西。
 */
static int pick_out_dtype(const YGraph* g, const YMNode* nd, int k)
{
    /* 产出固定类型的算子 */
    if (!strcmp(nd->op, "Shape") || !strcmp(nd->op, "Range")) return YT_I64;
    if (!strcmp(nd->op, "Cast")) return nd->cast_to;
    if (!strcmp(nd->op, "TopK") && k == 1) return YT_I64;
    if (!strcmp(nd->op, "ConstantOfShape")) return YT_F32;

    int dt0 = (nd->in_idx[0] >= 0) ? g->values[nd->in_idx[0]].t.dtype : YT_F32;

    /*
     * 算术：只有「两个操作数都是 int64」才输出 int64。
     *   - 形状算术（int64 x int64）       -> int64
     *   - dbox / 2（float / int64）       -> float，否则框坐标小数被截断
     *   - arange + 0.5（int64 + float）   -> float，否则锚点全是整数
     * 既不能「任一 int64 就 int64」，也不能无脑跟 in0，
     * 只有「全是 int64」这一条同时满足两个方向的正确性。
     */
    if (!strcmp(nd->op, "Add") || !strcmp(nd->op, "Sub") || !strcmp(nd->op, "Mul") ||
        !strcmp(nd->op, "Div") || !strcmp(nd->op, "Mod")) {
        int dt1 = (nd->in_idx[1] >= 0) ? g->values[nd->in_idx[1]].t.dtype : dt0;
        return (dt0 == YT_I64 && dt1 == YT_I64) ? YT_I64 : YT_F32;
    }

    /*
     * 以下算子「不改数值类型」，必须跟随首个输入：
     * Unsqueeze/Flatten/Reshape/Transpose/Slice/Split/Concat/Gather/
     * GatherElements/Tile/Expand/MaxPool/Resize
     * 否则 Shape→Gather→Unsqueeze→Concat 链会在中途被改成 float。
     */
    if (!strcmp(nd->op, "Unsqueeze") || !strcmp(nd->op, "Flatten") ||
        !strcmp(nd->op, "Reshape") || !strcmp(nd->op, "Transpose") ||
        !strcmp(nd->op, "Slice") || !strcmp(nd->op, "Split") ||
        !strcmp(nd->op, "Concat") || !strcmp(nd->op, "Gather") ||
        !strcmp(nd->op, "GatherElements") || !strcmp(nd->op, "Tile") ||
        !strcmp(nd->op, "Expand") || !strcmp(nd->op, "MaxPool") ||
        !strcmp(nd->op, "Resize") || !strcmp(nd->op, "ReduceMax")) {
        return dt0;
    }

    return YT_F32;
}

/*
 * 形状传播 / 缓冲分配。
 *   alloc_data = 0：只把 dims 写到输出张量（不分配数据），供后续常量折叠使用
 *   alloc_data = 1：按已算好的 dims 分配数据缓冲
 *
 * 无论哪种模式，遇到 Shape 都直接物化为 int64 常量——它只查形状，
 * 结果在建图期就已确定，没必要留到运行期。
 */
static YStatus infer_outputs_impl(YGraph* g, int alloc_data);

static YStatus infer_outputs(YGraph* g, int alloc_data)
{
    YStatus st;
    ik_begin(g);
    st = infer_outputs_impl(g, alloc_data);
    ik_end();
    ydbg_close();
    return st;
}

static YStatus infer_outputs_impl(YGraph* g, int alloc_data)
{
    /* 追踪开关：设 YM_TRACE=1 时逐节点打印形状流转 */
    if (g_trace < 0) {
        const char* e = getenv("YM_TRACE");
        g_trace = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    if (g_range < 0) {
        const char* e = getenv("YM_RANGE");
        g_range = (e && e[0] && e[0] != '0') ? 1 : 0;
        const char* lo = getenv("YM_RANGE_LO");
        g_range_lo = lo ? atoi(lo) : 0;
    }

    for (int i = 0; i < g->n_nodes; i++) {
        YMNode* nd = &g->nodes[i];
        if (!nd->op[0]) continue;

        /* ---- Shape：直接物化成常量 ---- */
        if (!strcmp(nd->op, "Shape")) {
            const YTensor* in0 = (nd->in_idx[0] >= 0) ? &g->values[nd->in_idx[0]].t : NULL;
            if (!in0 || in0->ndim <= 0) {
                yerr_set("节点 #%d（Shape）输入形状未知", i);
                return YERR_UNSUPPORTED;
            }
            if (nd->out_idx[0] < 0) continue;

            YMValue* ov = &g->values[nd->out_idx[0]];
            if (!ov->is_const) {
                int od[1] = { in0->ndim };
                if (yt_alloc(&ov->t, od, 1, YT_I64) != YOK) {
                    yerr_set("节点 #%d（Shape）输出分配失败", i);
                    return YERR_OUT_OF_MEMORY;
                }
                if (yop_shape(in0, &ov->t) != YOK) {
                    yerr_set("节点 #%d（Shape）取值失败", i);
                    return YERR_UNSUPPORTED;
                }
                ov->is_const = 1;
                nd->op[0] = '\0';         /* 已折叠，运行期不再执行 */
            }
            continue;
        }

        int dims[YM_MAX_AXES];
        int ndd = 0;
        int ok_shape = infer_shape(g, nd, dims, &ndd);
        if (ok_shape) {
            char lb[1024]; int lp = 0;
            ydbg_init("yolo_shapes.txt");
            lp += sprintf(lb + lp, "#%d %-14s [", i, nd->op);
            for (int q = 0; q < ndd && lp < 700; q++)
                lp += sprintf(lb + lp, "%d%s", dims[q], (q + 1 < ndd) ? "," : "");
            lp += sprintf(lb + lp, "]");
            for (int k = 0; k < nd->n_in && k < 3 && lp < 800; k++) {
                if (nd->in_idx[k] < 0) continue;
                const YTensor* iv = &g->values[nd->in_idx[k]].t;
                lp += sprintf(lb + lp, "  in%d=[", k);
                for (int q = 0; q < iv->ndim && lp < 900; q++)
                    lp += sprintf(lb + lp, "%d%s", iv->dims[q], (q + 1 < iv->ndim) ? "," : "");
                lp += sprintf(lb + lp, "]");
            }
            lp += sprintf(lb + lp, "\n");
            for (int kk = 0; kk < nd->n_in && kk < 3 && lp < 700; kk++) {
                int iv2[8];
                int nv2 = (nd->in_idx[kk] >= 0) ? const_ints_ex(g, nd->in_idx[kk], iv2, 8) : 0;
                if (nv2 > 0) {
                    lp += sprintf(lb + lp, " v%d=[", kk);
                    for (int q = 0; q < nv2 && lp < 760; q++)
                        lp += sprintf(lb + lp, "%d%s", iv2[q], (q + 1 < nv2) ? "," : "");
                    lp += sprintf(lb + lp, "]");
                }
            }
            if ((!strcmp(nd->op, "Range") || !strcmp(nd->op, "Shape")) && lp < 820) {
                lp += sprintf(lb + lp, " idx=[");
                for (int kk = 0; kk < nd->n_in && kk < 3; kk++)
                    lp += sprintf(lb + lp, "%d,", nd->in_idx[kk]);
                lp += sprintf(lb + lp, "]");
                lp += sprintf(lb + lp, " names=[");
                for (int kk = 0; kk < nd->n_in && kk < 3 && lp < 900; kk++)
                    if (nd->in_idx[kk] >= 0)
                        lp += sprintf(lb + lp, "%s|", g->values[nd->in_idx[kk]].name);
                lp += sprintf(lb + lp, "]");
            }
            ydbg_w(lb, lp);
        }
        if (!ok_shape) {
            {   /* 诊断：形状推断失败时把前 8 个节点与本次输入落盘（GUI 程序 printf 无效） */
                FILE* fp = ydbg_want() ? fopen("yolo_shape_trace.txt", "a") : NULL;
                if (fp) {
                    fprintf(fp, "=== 形状推断失败 节点 #%d 算子=%s ===\n", i, nd->op);
                    for (int k = 0; k < nd->n_in; k++) {
                        if (nd->in_idx[k] < 0) { fprintf(fp, "  输入%d: (无)\n", k); continue; }
                        YMValue* v = &g->values[nd->in_idx[k]];
                        fprintf(fp, "  输入%d: \"%s\" const=%d numel=%d shape=[", k, v->name, v->is_const, v->t.numel);
                        for (int q = 0; q < v->t.ndim; q++)
                            fprintf(fp, "%d%s", v->t.dims[q], (q + 1 < v->t.ndim) ? "," : "");
                        fprintf(fp, "]\n");
                    }
                    int k0 = (i > 8) ? i - 8 : 0;
                    for (int k = k0; k < i; k++) {
                        YMNode* pn = &g->nodes[k];
                        if (!pn->op[0]) continue;
                        fprintf(fp, "#%d %-14s out=[", k, pn->op);
                        if (pn->n_out > 0 && pn->out_idx[0] >= 0) {
                            YMValue* ov = &g->values[pn->out_idx[0]];
                            for (int q = 0; q < ov->t.ndim; q++)
                                fprintf(fp, "%d%s", ov->t.dims[q], (q + 1 < ov->t.ndim) ? "," : "");
                        }
                        fprintf(fp, "]  in:");
                        for (int kk = 0; kk < pn->n_in && kk < 3; kk++) {
                            if (pn->in_idx[kk] < 0) continue;
                            YMValue* iv = &g->values[pn->in_idx[kk]];
                            fprintf(fp, " \"%s\"[", iv->name);
                            for (int q = 0; q < iv->t.ndim; q++)
                                fprintf(fp, "%d%s", iv->t.dims[q], (q + 1 < iv->t.ndim) ? "," : "");
                            fprintf(fp, "]");
                        }
                        fprintf(fp, "\n");
                    }
                    fclose(fp);
                }
            }
            if (g_trace > 0) {
                printf("  [形状推断失败] 节点 #%d  算子=%s\n", i, nd->op);
                for (int k = 0; k < nd->n_in; k++) {
                    if (nd->in_idx[k] < 0) { printf("    输入%d: (无)\n", k); continue; }
                    YMValue* v = &g->values[nd->in_idx[k]];
                    printf("    输入%d: \"%s\" const=%d numel=%d shape=[", k, v->name,
                           v->is_const, v->t.numel);
                    for (int q = 0; q < v->t.ndim; q++)
                        printf("%d%s", v->t.dims[q], (q + 1 < v->t.ndim) ? "," : "");
                    printf("]\n");
                }
            }
            /*
             * yerr_set 写的就是 ylast_error() 读的同一块 TLS 缓冲，
             * 直接把 ylast_error() 当 %s 传进去会边写边读、把自己的尾串冲掉，
             * 实测症状是报错里出现两遍前缀、内层原因被截成「800 元素」「00 元素」。
             * 先拷出来再拼。
             */
            {
                char yprev[256];
                const char* pe = ylast_error();
                if (pe && pe[0]) { lstrcpynA(yprev, pe, (int)sizeof(yprev)); }
                else yprev[0] = 0;
                yerr_set("节点 #%d（%s）形状推断失败[ik=%d nv=%d]：%s", i, nd->op, g_ik_on, g->n_values, yprev);
            }
            return YERR_UNSUPPORTED;
        }

        /* Split 的各输出尺寸可能不同（qkv 不等分），逐个按 sizes 覆盖 */
        int split_sizes[4] = { 0, 0, 0, 0 };
        if (!strcmp(nd->op, "Split") && nd->n_in > 1 && nd->in_idx[1] >= 0) {
            int tmpLen[YM_MAX_AXES];
            int nsz = const_ints(g, nd->in_idx[1], tmpLen, YM_MAX_AXES);
            for (int q = 0; q < nsz && q < 4; q++) split_sizes[q] = tmpLen[q];
        }
        if (!strcmp(nd->op, "Split") && nd->n_split > 0) {
            for (int q = 0; q < nd->n_split && q < 4; q++)
                split_sizes[q] = (int)nd->split_vals[q];
        }

        if (g_trace > 0) {
            printf("  %s #%-4d %-14s [", alloc_data ? "S1" : "S0", i, nd->op);
            for (int q = 0; q < ndd; q++) printf("%d%s", dims[q], (q + 1 < ndd) ? "," : "");
            printf("]  <- ");
            for (int k = 0; k < nd->n_in; k++) {
                if (nd->in_idx[k] < 0) { printf("(-) "); continue; }
                const YTensor* it = &g->values[nd->in_idx[k]].t;
                printf("[");
                for (int q = 0; q < it->ndim; q++)
                    printf("%d%s", it->dims[q], (q + 1 < it->ndim) ? "," : "");
                printf("] ");
            }
            if (nd->n_out > 0 && nd->out_idx[0] >= 0)
                printf("%s\n", g->values[nd->out_idx[0]].name);
            else
                printf("(无输出)\n");
        }

        for (int k = 0; k < nd->n_out; k++) {
            if (nd->out_idx[k] < 0) continue;
            YMValue* ov = &g->values[nd->out_idx[k]];
            if (ov->is_const) continue;

            if (!strcmp(nd->op, "Split") && split_sizes[k] > 0) {
                int ax2 = (nd->axis < 0) ? ndd + nd->axis : nd->axis;
                if (ax2 >= 0 && ax2 < ndd) dims[ax2] = split_sizes[k];
            }

            int dtype = pick_out_dtype(g, nd, k);

            if (alloc_data) {
                if (yt_alloc(&ov->t, dims, ndd, dtype) != YOK) {
                    yerr_set("节点 #%d（%s）输出分配失败", i, nd->op);
                    return YERR_OUT_OF_MEMORY;
                }
            } else {
                yt_set_shape(&ov->t, dims, ndd, dtype);
            }
        }


        /*
         * E1b：给本节点的输出打「逻辑标量」标记。
         * 只有 lm >= 0（也就是本算子属于我们能判定的那几类）时才改写，
         * 判不出来就不动——保持改动面最小。
         */
        {
            const char* o = nd->op;
            int lm = -1;                       /* 输出逻辑秩；-1=不判定 */
            if      (!strcmp(o, "Gather")) {
                int rd = ym_lrank(g, nd->in_idx[0]);
                int ri = (nd->n_in > 1) ? ym_lrank(g, nd->in_idx[1]) : 0;
                if (rd >= 0 && ri >= 0) lm = rd - 1 + ri;   /* rank_out = rank_data - 1 + rank_idx */
            }
            else if (!strcmp(o, "GatherElements")) {
                lm = ym_lrank(g, nd->in_idx[1]);
            }
            else if (!strcmp(o, "Unsqueeze")) {
                int ri = ym_lrank(g, nd->in_idx[0]);
                if (ri >= 0) lm = ri + ym_unsqueeze_nadd(g, nd);
            }
            else if (!strcmp(o, "Squeeze")) {
                int ri = ym_lrank(g, nd->in_idx[0]);
                int ns = (ri >= 0) ? ym_squeeze_n(g, nd, ri) : -1;
                if (ri >= 0 && ns >= 0) lm = ri - ns;
            }
            else if (!strcmp(o, "ReduceMean") || !strcmp(o, "ReduceMax") ||
                     !strcmp(o, "ReduceProd") || !strcmp(o, "ReduceSum")) {
                int ri = ym_lrank(g, nd->in_idx[0]);
                int na = nd->n_axes;
                if (na <= 0 && nd->n_in > 1 && nd->in_idx[1] >= 0) {
                    int ax[YM_MAX_AXES];
                    na = const_ints(g, nd->in_idx[1], ax, YM_MAX_AXES);
                }
                /* keepdims=0 且把所有轴都归约掉 → 标量 */
                if (ri > 0 && !nd->keepdims && (na <= 0 || na >= ri)) lm = 0;
            }
            else if (!strcmp(o, "Cast") || !strcmp(o, "Identity") ||
                     !strcmp(o, "Transpose")) {
                lm = ym_lrank(g, nd->in_idx[0]);
            }
            else if (ym_op_is_elementwise(o)) {
                int any = 0, all = 1;
                for (int k2 = 0; k2 < nd->n_in; k2++) {
                    if (nd->in_idx[k2] < 0) continue;
                    if (!g->values[nd->in_idx[k2]].is_scalar) all = 0;
                    any = 1;
                }
                if (any && all) lm = 0;        /* 全是标量 → 结果还是标量 */
            }

            if (lm >= 0) {
                for (int k2 = 0; k2 < nd->n_out; k2++) {
                    if (nd->out_idx[k2] < 0) continue;
                    g->values[nd->out_idx[k2]].is_scalar = (lm == 0) ? 1 : 0;
                }
            }
        }

        /*
         * 形状传播阶段：只要本节点的输入全是常量，就立刻执行折叠。
         * 这样 Shape → Gather → Unsqueeze → Concat 链在同一个有序遍历里
         * 逐级变成常量，后面的 Reshape 才能读到正确的目标形状。
         */
        if (!alloc_data) {
            int all_const = 1;
            for (int k = 0; k < nd->n_in; k++) {
                if (nd->in_idx[k] < 0) continue;
                if (!g->values[nd->in_idx[k]].is_const) { all_const = 0; break; }
            }
            if (!all_const) continue;

            int alloc_ok = 1;
            for (int k = 0; k < nd->n_out; k++) {
                if (nd->out_idx[k] < 0) continue;
                YMValue* ov = &g->values[nd->out_idx[k]];
                if (ov->is_const) continue;
                int d2[YM_MAX_AXES];
                for (int q = 0; q < ndd; q++) d2[q] = ov->t.dims[q];
                if (yt_alloc(&ov->t, d2, ndd, ov->t.dtype) != YOK) { alloc_ok = 0; break; }
            }
            if (!alloc_ok) continue;

            if (exec_node(g, nd) != YOK) continue;    /* 折叠失败：留到运行期执行 */

            for (int k = 0; k < nd->n_out; k++) {
                if (nd->out_idx[k] >= 0) g->values[nd->out_idx[k]].is_const = 1;
            }
            nd->op[0] = '\0';
        }
    }
    return YOK;
}

/* ================= 公共入口 ================= */

/* C1：算出「每个节点执行完后可以释放哪些值」，编成 CSR 表。
 * last_use = 最后一个把它当输入的节点下标；节点执行完就是它最后一次被读。 */
static void build_release_plan(YGraph* g)
{
    int i, k;
    int cur[YM_MAX_NODES + 1];

    g->n_rel = 0;
    memset(g->rel_off, 0, sizeof(g->rel_off));
    for (i = 0; i < g->n_values; i++) g->values[i].last_use = -1;

    for (i = 0; i < g->n_nodes; i++) {
        YMNode* nd = &g->nodes[i];
        for (k = 0; k < nd->n_in; k++) {
            const int vi = nd->in_idx[k];
            if (vi < 0 || vi >= g->n_values) continue;
            if (i > g->values[vi].last_use) g->values[vi].last_use = i;
        }
    }

    /* 第一遍：统计每个节点后面要还几个（暂存在 rel_off[i+1]） */
    for (i = 0; i < g->n_values; i++) {
        const YMValue* v = &g->values[i];
        if (v->is_const || v->is_output) continue;      /* 权重/输出永不还 */
        if (i == g->in_idx[0]) continue;                /* 图输入永不还 */
        if (v->last_use < 0 || v->last_use >= g->n_nodes) continue;
        g->rel_off[v->last_use + 1]++;
    }
    /* 前缀和 -> 区间起点 */
    for (i = 1; i <= g->n_nodes; i++) g->rel_off[i] += g->rel_off[i - 1];
    g->n_rel = g->rel_off[g->n_nodes];

    for (i = 0; i <= g->n_nodes; i++) cur[i] = g->rel_off[i];

    /* 第二遍：按下标填进对应区间 */
    for (i = 0; i < g->n_values; i++) {
        const YMValue* v = &g->values[i];
        if (v->is_const || v->is_output) continue;
        if (i == g->in_idx[0]) continue;
        if (v->last_use < 0 || v->last_use >= g->n_nodes) continue;
        if (cur[v->last_use] < YM_MAX_VALUES) g->rel_val[cur[v->last_use]++] = i;
    }
}

/* C1 兜底：把还没分配数据的中间张量全部补上（等价于旧的"建图即全量分配"）。
 * GPU 路径（DML 自己的显存/主机镜像模型）看不见 data==NULL，所以它进来前先调这个。 */
YStatus ym_ensure_all_alloc(YGraph* g)
{
    int i;
    if (!g) return YERR_INVALID_ARG;
    for (i = 0; i < g->n_values; i++) {
        YMValue* v = &g->values[i];
        if (v->is_const) continue;
        if (v->t.data) continue;
        if (v->t.ndim <= 0 || v->t.dtype == 0) continue;
        if (yt_alloc(&v->t, v->t.dims, v->t.ndim, v->t.dtype) != YOK) {
            yerr_set("内存不足：无法为张量 \"%s\" 分配 %d 个元素", v->name, v->t.numel);
            return YERR_OUT_OF_MEMORY;
        }
    }
    return YOK;
}

static YStatus graph_build_inner(YGraph* g, int w, int h)
{
    if (w <= 0 || h <= 0) { w = 640; h = 640; }
    if (g->n_batch <= 0) g->n_batch = 1;   /* F3：未被显式设定时就是单张 */
    g->input_w = w;
    g->input_h = h;

    graph_reset(g);

    /* ---- 1. 把 initializer 变成常量值 ---- */
    size_t ninit = yvec_size(&g->onnx.initializers);
    int ninit_ok = 0, ninit_bad = 0;
    for (size_t i = 0; i < ninit; i++) {
        const YOnnxTensor* t = (const YOnnxTensor*)yvec_at(&g->onnx.initializers, i);
        if (!t) continue;
        int idx = val_get_or_add(g, ystr_cstr(&t->name));
        if (idx < 0) return YERR_OUT_OF_MEMORY;

        YMValue* v = &g->values[idx];
        if (!build_tensor_from_onnx(t, &v->t, 0)) {
            ninit_bad++;
            printf("  [警告] 权重 \"%s\" 无法解析（dtype=%d dims=%u），已跳过\n",
                   ystr_cstr(&t->name), t->data_type,
                   (unsigned)yvec_size(&t->dims));
            continue;
        }
        v->is_const = 1;
        /* E1b：ONNX 里 dims 为空就是 rank-0 标量。这里只记标记，
           张量本身仍然按 [1] 存（YTensor 不支持 ndim=0）。 */
        v->is_scalar = (yvec_size(&t->dims) == 0) ? 1 : 0;
        ninit_ok++;
    }
    printf("  [权重] 成功 %d 个，失败 %d 个\n", ninit_ok, ninit_bad);

    /* ---- 2. 图输入 ---- */
    size_t nin = yvec_size(&g->onnx.inputs);
    for (size_t i = 0; i < nin; i++) {
        const YOnnxValueInfo* vi = (const YOnnxValueInfo*)yvec_at(&g->onnx.inputs, i);
        if (!vi) continue;
        /* 若同名已在 initializer 里（老模型会把权重也列为 input），跳过 */
        int exist = val_find(g, ystr_cstr(&vi->name));
        if (exist >= 0 && g->values[exist].is_const) continue;

        YStatus st = build_input(g, vi, w, h);
        if (st != YOK) return st;
    }

    /* ---- 3. 建节点 ---- */
    size_t nn = yvec_size(&g->onnx.nodes);
    if (nn > YM_MAX_NODES) {
        yerr_set("节点数超上限（%u > %d）", (unsigned)nn, YM_MAX_NODES);
        return YERR_UNSUPPORTED;
    }

    for (size_t i = 0; i < nn; i++) {
        const YOnnxNode* src = (const YOnnxNode*)yvec_at(&g->onnx.nodes, i);
        if (!src) continue;

        YMNode* nd = &g->nodes[g->n_nodes];
        node_from_onnx(src, nd);


        /* Constant 直接产出常量，不进入节点表 */
        if (!strcmp(nd->op, "Constant")) {
            size_t noc0 = yvec_size(&src->outputs);
            if (noc0 >= 1) {
                const YStr* os = (const YStr*)yvec_at(&src->outputs, 0);
                int oi = val_get_or_add(g, ystr_cstr(os));
                int mk = (oi >= 0) ? make_constant(src, &g->values[oi]) : 0;
                if (mk) {
                    g->values[oi].is_const = 1;
                } else {
                    /* 诊断：列出该 Constant 节点的全部属性 */
                    printf("  [Constant 失败] %s  属性数=%u\n",
                           ystr_cstr(os), (unsigned)yvec_size(&src->attributes));
                    for (size_t q = 0; q < yvec_size(&src->attributes); q++) {
                        const YOnnxAttr* aa = (const YOnnxAttr*)yvec_at(&src->attributes, q);
                        printf("     属性 \"%s\" type=%d has_t=%d ints=%u floats=%u s_len=%u\n",
                               ystr_cstr(&aa->name), aa->type, aa->has_t,
                               (unsigned)yvec_size(&aa->ints),
                               (unsigned)yvec_size(&aa->floats),
                               (unsigned)ystr_len(&aa->s));
                        if (aa->has_t) {
                            printf("       t.dims=%u t.dtype=%d t.float=%u t.int64=%u t.raw=%u\n",
                                   (unsigned)yvec_size(&aa->t.dims), aa->t.data_type,
                                   (unsigned)yvec_size(&aa->t.float_data),
                                   (unsigned)yvec_size(&aa->t.int64_data),
                                   (unsigned)yvec_size(&aa->t.raw_data));
                        }
                    }
                }
            }
            continue;
        }

        /*
         * 关键：所有可选输入位置先置 -1。
         * memset 只把结构体清零，in_idx[] 会残留 0，
         * 而 0 是「值表第 0 项」——可选输入缺失时会被误当成真实输入，
         * 读到完全不相干的张量（实测导致 Slice 的 steps 读成 8 元素张量，
         * 负步长又触发退化分支，最终通道数没被切）。
         */
        for (int k = 0; k < 6; k++) nd->in_idx[k] = -1;
        for (int k = 0; k < 4; k++) nd->out_idx[k] = -1;
        nd->epi = 0;

        /* 输入 */
        nd->n_in = 0;
        size_t nic = yvec_size(&src->inputs);
        for (size_t k = 0; k < nic && nd->n_in < 6; k++) {
            const YStr* s = (const YStr*)yvec_at(&src->inputs, k);
            const char* nm = ystr_cstr(s);
            if (!nm || !nm[0]) { nd->in_idx[nd->n_in++] = -1; continue; }
            int vi2 = val_find(g, nm);
            nd->in_idx[nd->n_in++] = vi2;      /* 允许 -1：可能是可选输入缺失 */
        }

        /* 输出 */
        nd->n_out = 0;
        size_t noc = yvec_size(&src->outputs);
        for (size_t k = 0; k < noc && nd->n_out < 4; k++) {
            const YStr* s = (const YStr*)yvec_at(&src->outputs, k);
            const char* nm = ystr_cstr(s);
            if (!nm || !nm[0]) continue;
            nd->out_idx[nd->n_out++] = val_get_or_add(g, nm);
        }

        g->n_nodes++;
    }

    /* 调试：建图完成后立刻记录 Constant_14/15 的下标与首个值，用于和 #240 处对照 */
    {
        char lb[512]; int lp = 0;
        ydbg_init("yolo_shapes.txt");
        for (int vi = 0; vi < g->n_values; vi++) {
            const char* nm = g->values[vi].name;
            if (strstr(nm, "Constant_14") || strstr(nm, "Constant_15")) {
                int v0 = 0;
                int got = const_ints(g, vi, &v0, 1);
                lp += sprintf(lb + lp, "BUILD idx=%d name=%s const=%d v=%d numel=%d\n",
                              vi, nm, g->values[vi].is_const, got ? v0 : -999, g->values[vi].t.numel);
                ydbg_w(lb, lp); lp = 0;
            }
        }
    }

    /* ---- 4. 形状传播（不分配数据，顺带把 Shape 折成常量） ---- */
    YStatus st = infer_outputs(g, 0);
    if (st != YOK) {
        /* 动态形状模型：首遍推断时 Shape 子图还没折叠，可能推不动。
           先折叠一轮，再重推一次；仍失败才算真失败。 */
        printf("  [加载] 首遍形状传播未完成（%s），折叠后重试\n", ylast_error());
        st = fold_constants(g);
        if (st == YOK) st = infer_outputs(g, 0);
        if (st != YOK) return st;
    }

    /* ---- 5. 常量折叠（此时 Shape/Gather/Mul/Concat 链已可整体折叠） ---- */
    /* 诊断开关：YM_NOFOLD=1 跳过折叠，用来在控制台复现"宿主里折叠失败"的路径 */
    {
        const char* nf = getenv("YM_NOFOLD");
        st = (nf && nf[0] == '1') ? YOK : fold_constants(g);
    }
    if (st != YOK) return st;

    /*
     * ---- 5.5 算子融合：Sigmoid + Mul -> Silu ----
     * 必须在分配缓冲之前做完：融合会改变节点的输出下标，
     * 放在后面会导致 tmp 的缓冲白分配、且输出指针指向错误的值。
     */
    {
        const int nfused = fuse_silu(g);
        if (nfused > 0)
            printf("  [图优化] SiLU 融合 %d 处（Sigmoid+Mul -> Silu）\n", nfused);
    }

    /*
     * ---- 5.5 算子融合：Conv -> Silu 收进 Conv 的 epilogue ----
     * 必须在分配缓冲之前（融合会改变节点的输出下标）。
     */
    {
        const int nconv = 0;  /* 输出侧 epilogue 在 x86-32 下令 gemm 内核寄存器溢出（反汇编证实），保持关闭 */  /* Conv+SiLU epilogue 融合暂禁用：检测头区域 16 层输出未激活的 bug 未定位，见记忆 */
        (void)fuse_conv_silu;
        if (nconv > 0)
            printf("  [图优化] Conv+SiLU epilogue 融合 %d 处\n", nconv);
    }

    /*
     * ---- 5.6 输入侧融合：Silu -> Conv 的 im2col 读点 ----
     * 必须在分配缓冲之前（会改变节点的输入/输出下标）。
     */
    {
        const int nin = fuse_silu_in_conv(g);
        if (nin > 0)
            printf("  [图优化] Silu->Conv 输入侧融合 %d 处（im2col 边读边激活）\n", nin);
    }

    /* ---- 6. 分配运行期缓冲 ---- */
    /* C1：原来这里是 infer_outputs(g, 1)，会给每个中间张量立刻分配一块内存且永不回收，
       11m 实测光这一步就铺开 725 MB。改成只算形状，数据在节点执行前按需分配。 */
    st = infer_outputs(g, 0);
    if (st != YOK) return st;

    /* ---- 6. 图输出标记 ---- */
    size_t nout = yvec_size(&g->onnx.outputs);
    for (size_t i = 0; i < nout && g->n_outputs < 8; i++) {
        const YOnnxValueInfo* vi = (const YOnnxValueInfo*)yvec_at(&g->onnx.outputs, i);
        if (!vi) continue;
        int idx = val_find(g, ystr_cstr(&vi->name));
        if (idx < 0) continue;
        g->out_idx[g->n_outputs++] = idx;
        g->values[idx].is_output = 1;
    }
    if (g->n_outputs == 0) {
        yerr_set("模型没有可用的输出");
        return YERR_PARSE_FAILED;
    }

    /* ---- 7. 编「用完即还」表 + 打开按需分配（C1）---- */
    build_release_plan(g);
    {
        /* YOLO_MEM_LAZY=0 可退回旧行为（建图即全量分配），用于对比排查 */
        const char* ml = getenv("YOLO_MEM_LAZY");
        g->lazy_alloc = (ml && ml[0] == '0') ? 0 : 1;
        if (!g->lazy_alloc) {
            YStatus st2 = ym_ensure_all_alloc(g);
            if (st2 != YOK) return st2;
        }
    }
    printf("  [内存] 可回收中间值 %d 个（按需分配=%d）\n", g->n_rel, g->lazy_alloc);

    g->built = 1;
    return YOK;
}
/*
 * C2 统一出口：建图失败必须自己把半成品收干净。
 *
 * graph_build_inner 内部有 8 处以上 early-return（形状推断失败、常量折叠失败、
 * 内存不足…），每一处 return 之前都已经分配过一批张量数据。原来谁都不收，
 * 调用方（封装层）失败后只把 g_loaded 置 0、下一次加载再 memset 掉整个 YGraph，
 * 指针一丢就永久泄漏。
 *
 * 实测：depth-anything-v2-small 每次加载失败泄漏 112.90 MB，连续两次 225.80 MB，
 *       第三次直接段错误。
 */
static YStatus graph_build(YGraph* g, int gw, int gh)
{
    YStatus st = graph_build_inner(g, gw, gh);
    if (st != YOK) graph_reset(g);     /* 半成品值全部回收（含池内块） */
    return st;
}


/* 线程池只建一次；建好后 ypool_threads() 才会返回真实线程数 */
static void ensure_pool(void)
{
    static int s_done = 0;
    if (s_done) return;
    s_done = 1;
    ypool_init(0);        /* 0 = 按 CPU 核心数自动 */
}

YStatus ym_load_memory(const void* data, size_t size, YGraph* g)
{
    if (!g) return YERR_INVALID_ARG;
    memset(g, 0, sizeof(*g));
    ensure_pool();

    YStatus st = yonnx_parse_memory(data, size, &g->onnx);
    if (st != YOK) return st;

    /* 判断输入是否动态 */
    g->input_dynamic = 0;
    if (yvec_size(&g->onnx.inputs) > 0) {
        const YOnnxValueInfo* vi = (const YOnnxValueInfo*)yvec_at(&g->onnx.inputs, 0);
        if (vi) g->input_dynamic = vi->has_dynamic_dim ? 1 : 0;
    }

    /* 输入尺寸：固定导出优先用模型声明的 H/W；动态导出回落默认 640（调用方可覆盖） */
    int gw = 640, gh = 640;
    if (yvec_size(&g->onnx.inputs) > 0) {
        const YOnnxValueInfo* vi0 = (const YOnnxValueInfo*)yvec_at(&g->onnx.inputs, 0);
        if (vi0 && !vi0->has_dynamic_dim && yvec_size(&vi0->dims) >= 4) {
            const int64_t d0 = *(const int64_t*)yvec_at(&vi0->dims, 0);
            const int64_t d1 = *(const int64_t*)yvec_at(&vi0->dims, 1);
            const int64_t d2 = *(const int64_t*)yvec_at(&vi0->dims, 2);
            const int64_t d3 = *(const int64_t*)yvec_at(&vi0->dims, 3);

            /* 【E3】输入布局校验：本引擎全程按 NCHW 实现（通道在第 2 维）。
             * NHWC 模型（TF/PyTorch 导出时未转 layout）通道在最后一维，
             * 若照旧取 dims[2]/dims[3]，会把通道数 3 当成宽度，
             * 得到 3x256 这种荒谬尺寸，随后 letterbox 越界写 -> 段错误。
             * 实测 midas-v2-small.onnx 声明 [1,256,256,3] 即属此类；
             * 其 NCHW 版 [1,3,256,256] 则完全正常。
             * 必须在加载阶段挡掉并给出可操作提示，不能让进程崩在更深处。 */
            if (d3 == 3 && d1 != 3) {
                graph_reset(g);
                yonnx_model_free(&g->onnx);
                memset(&g->onnx, 0, sizeof(g->onnx));
                g->input_dynamic = 0;
                yerr_set("不支持 NHWC 输入布局：模型输入声明为 [%d,%d,%d,%d]，通道在第 4 维。\n"
                         "  本引擎只支持 NCHW（通道在第 2 维）。\n"
                         "  解决：重新导出模型时转换为 NCHW，或改用已有的 NCHW 版本模型。",
                         (int)d0, (int)d1, (int)d2, (int)d3);
                return YERR_UNSUPPORTED;
            }

            if (d2 > 0 && d3 > 0) { gh = (int)d2; gw = (int)d3; }
            /* F3：整图静态且 N 维是 1 -> 这个模型永远只能单张 */
            g->batch_fixed1 = (d0 == 1) ? 1 : 0;
        }
    }
    st = graph_build(g, gw, gh);
    if (st != YOK) {
        /* 建图失败：连解析出来的 ONNX 一起收掉。
           只 reset 值表是不够的 —— 权重本体（几十 MB）挂在 onnx 上。 */
        graph_reset(g);
        yonnx_model_free(&g->onnx);
        memset(&g->onnx, 0, sizeof(g->onnx));
        g->input_dynamic = 0;
    }
    return st;
}

YStatus ym_load(const char* model_path, YGraph* g)
{
    if (!g) return YERR_INVALID_ARG;
    memset(g, 0, sizeof(*g));
    ensure_pool();

    YStatus st = yonnx_parse_file(model_path, &g->onnx);
    if (st != YOK) return st;

    g->input_dynamic = 0;
    if (yvec_size(&g->onnx.inputs) > 0) {
        const YOnnxValueInfo* vi = (const YOnnxValueInfo*)yvec_at(&g->onnx.inputs, 0);
        if (vi) g->input_dynamic = vi->has_dynamic_dim ? 1 : 0;
    }

    /* 输入尺寸：固定导出优先用模型声明的 H/W；动态导出回落默认 640（调用方可覆盖） */
    int gw = 640, gh = 640;
    if (yvec_size(&g->onnx.inputs) > 0) {
        const YOnnxValueInfo* vi0 = (const YOnnxValueInfo*)yvec_at(&g->onnx.inputs, 0);
        if (vi0 && !vi0->has_dynamic_dim && yvec_size(&vi0->dims) >= 4) {
            const int64_t d0 = *(const int64_t*)yvec_at(&vi0->dims, 0);
            const int64_t d1 = *(const int64_t*)yvec_at(&vi0->dims, 1);
            const int64_t d2 = *(const int64_t*)yvec_at(&vi0->dims, 2);
            const int64_t d3 = *(const int64_t*)yvec_at(&vi0->dims, 3);

            /* 【E3】输入布局校验：本引擎全程按 NCHW 实现（通道在第 2 维）。
             * NHWC 模型（TF/PyTorch 导出时未转 layout）通道在最后一维，
             * 若照旧取 dims[2]/dims[3]，会把通道数 3 当成宽度，
             * 得到 3x256 这种荒谬尺寸，随后 letterbox 越界写 -> 段错误。
             * 实测 midas-v2-small.onnx 声明 [1,256,256,3] 即属此类；
             * 其 NCHW 版 [1,3,256,256] 则完全正常。
             * 必须在加载阶段挡掉并给出可操作提示，不能让进程崩在更深处。 */
            if (d3 == 3 && d1 != 3) {
                graph_reset(g);
                yonnx_model_free(&g->onnx);
                memset(&g->onnx, 0, sizeof(g->onnx));
                g->input_dynamic = 0;
                yerr_set("不支持 NHWC 输入布局：模型输入声明为 [%d,%d,%d,%d]，通道在第 4 维。\n"
                         "  本引擎只支持 NCHW（通道在第 2 维）。\n"
                         "  解决：重新导出模型时转换为 NCHW，或改用已有的 NCHW 版本模型。",
                         (int)d0, (int)d1, (int)d2, (int)d3);
                return YERR_UNSUPPORTED;
            }

            if (d2 > 0 && d3 > 0) { gh = (int)d2; gw = (int)d3; }
            /* F3：整图静态且 N 维是 1 -> 这个模型永远只能单张 */
            g->batch_fixed1 = (d0 == 1) ? 1 : 0;
        }
    }
    st = graph_build(g, gw, gh);
    if (st != YOK) {
        /* 建图失败：连解析出来的 ONNX 一起收掉。
           只 reset 值表是不够的 —— 权重本体（几十 MB）挂在 onnx 上。 */
        graph_reset(g);
        yonnx_model_free(&g->onnx);
        memset(&g->onnx, 0, sizeof(g->onnx));
        g->input_dynamic = 0;
    }
    return st;
}

/* F3：带批量 N 的尺寸设定 */
YStatus ym_set_input_size_n(YGraph* g, int w, int h, int n)
{
    if (!g || !g->onnx.nodes.data) return YERR_NOT_INIT;
    if (w <= 0 || h <= 0) return YERR_INVALID_ARG;
    if (n <= 0) n = 1;

    /* 先把「这个模型能不能合批」挡在重建之前：
       固定 N=1 的模型去改 N 会在 build_input 里逐个输入报同样的错，
       这里提前给一条完整中文原因，用户才知道要去重新导出模型。 */
    if (n > 1 && g->batch_fixed1) {
        yerr_set("该模型的批量维被导出为固定 1，不支持 batch=%d；"
                 "需重新导出模型并指定动态 batch 轴（如 yolo export 的 dynamic=True）", n);
        return YERR_UNSUPPORTED;
    }

    if (w == g->input_w && h == g->input_h && n == g->n_batch && g->built) return YOK;

    g->n_batch = n;
    YStatus st = graph_build(g, w, h);
    if (st != YOK) g->n_batch = 1;   /* 建图失败就退回单张，别留下不一致的图 */
    return st;
}

YStatus ym_set_input_size(YGraph* g, int w, int h)
{
    if (!g || !g->onnx.nodes.data) return YERR_NOT_INIT;
    if (w <= 0 || h <= 0) return YERR_INVALID_ARG;
    if (w == g->input_w && h == g->input_h && g->built) return YOK;

    /* 尺寸变了，中间形状变了，必须整图重建（批量沿用当前值） */
    return graph_build(g, w, h);
}

int ym_batch_capable(const YGraph* g)
{
    if (!g || !g->onnx.nodes.data) return 0;
    return g->batch_fixed1 ? 0 : 1;
}

void ym_free(YGraph* g)
{
    if (!g) return;
    graph_reset(g);
    yonnx_model_free(&g->onnx);
    memset(g, 0, sizeof(*g));

    /* 卷积的常驻工作区（im2col 缓冲）在最后一次释放时回收 */
    yconv_release_workspace();
}

/* ================= 算子耗时剖析 ================= */

#define Y_PROF_SLOTS 64

static double g_prof_us[Y_PROF_SLOTS];
static int    g_prof_cnt[Y_PROF_SLOTS];
static int    g_prof_on = -1;

static void prof_probe(void)
{
    if (g_prof_on >= 0) return;
    {
        const char* e = getenv("YOLO_PROF");
        g_prof_on = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
}

/* 按累计耗时降序打印 */
void ym_print_profile(void)
{
    prof_probe();
    if (!g_prof_on) return;

    double total = 0.0;
    for (int i = 0; i < Y_PROF_SLOTS; i++) total += g_prof_us[i];

    printf("\n=== 算子耗时排名（总计 %.1f ms）===\n", total / 1000.0);
    printf("  %-16s %10s %8s %8s\n", "算子", "耗时ms", "占比", "次数");

    for (int pass = 0; pass < 20; pass++) {
        int best = -1;
        double bv = 0.0;
        for (int i = 0; i < Y_PROF_SLOTS; i++) {
            if (g_prof_us[i] > bv) { bv = g_prof_us[i]; best = i; }
        }
        if (best < 0 || bv < 500.0) break;     /* 小于 0.5ms 的不再列 */
        printf("  %-16s %10.2f %7.1f%% %8d\n",
               k_op_names[best], bv / 1000.0,
               (total > 0.0) ? (bv * 100.0 / total) : 0.0, g_prof_cnt[best]);
        g_prof_us[best] = 0.0;                 /* 标记已输出 */
        g_prof_cnt[best] = 0;
    }
}

/* ================= 推理 ================= */

/*
 * 执行图节点：输入拷贝 + 逐节点执行。
 * 抽出来供 ym_forward / ym_forward_multi 共用，避免两处各写一份循环后走偏。
 */
/* C1：只归还数据块，保留形状元信息。
 * 不能用 yt_free —— 它会把 ndim/numel 清零，而这些形状是建图时算好的、
 * 第二帧按需分配时要复用的。清了就会变成"节点 #0 输出分配失败"。
 * （实测：调 yt_free 后第 1 帧 89.9 ms 正常，第 2 帧 0.37 ms 后返回 status=-3） */
static void value_release_data(YTensor* t)
{
    if (!t || !t->data || !t->own_data) return;
    yfree(t->data, (size_t)t->numel * (size_t)yt_esize(t->dtype));
    t->data     = NULL;
    t->own_data = 0;
    /* dims / ndim / dtype / numel 全部保留 */
}

/*
 * F3 诊断：沿第 d 维切开的第 0 片与第 s 片是否逐位相同。
 * 沿中间维切开时每一片并不连续 —— 它是 outer 段、每段 inner 个元素的
 * 连续块，块之间被其它片隔开。所以要逐段 memcmp，不能一整块比。
 */
static int bc_slice_same(const YTensor* t, int d, int s)
{
    const size_t esz = (size_t)yt_esize(t->dtype);
    size_t inner = 1, outer = 1;
    for (int k = d + 1; k < t->ndim; k++) inner *= (size_t)t->dims[k];
    for (int k = 0; k < d; k++)         outer *= (size_t)t->dims[k];

    const size_t chunk = inner * esz;
    const unsigned char* b = (const unsigned char*)t->data;
    const size_t nsl = (size_t)t->dims[d];
    for (size_t o = 0; o < outer; o++) {
        const unsigned char* p0 = b + (o * nsl + 0) * chunk;
        const unsigned char* ps = b + (o * nsl + (size_t)s) * chunk;
        if (memcmp(p0, ps, chunk) != 0) return 0;
    }
    return 1;
}

static YStatus run_graph_nodes(YGraph* g, const float* input_chw)
{
    if (!g || !g->built) {
        yerr_set("推理失败：图未加载");
        return YERR_NOT_INIT;
    }
    if (!input_chw) return YERR_INVALID_ARG;

    /* 拷入输入 */
    YMValue* iv = &g->values[g->in_idx[0]];
    if (!iv->t.data) return YERR_NOT_INIT;

    const size_t in_bytes = (size_t)iv->t.numel * (size_t)yt_esize(iv->t.dtype);
    const YInt64 t_pre0 = yqpc_ticks();
    memcpy(iv->t.data, input_chw, in_bytes);
    g->stage_us[0] = yqpc_us_since(t_pre0);
    g->n_runs++;                    /* 涨一次：用来判断是否真的跑过 */

    /* 逐节点执行 */
    const YInt64 t0 = yqpc_ticks();
    for (int i = 0; i < g->n_nodes; i++) {
        YMNode* nd = &g->nodes[i];
        if (!nd->op[0]) continue;          /* 已折叠 */

        prof_probe();
        const YInt64 tnode = g_prof_on ? yqpc_ticks() : 0;

        /* C1：中间张量按需分配 —— 建图时只算了形状，这里才真正占内存 */
        if (g->lazy_alloc) {
            int aok = 1;
            for (int k2 = 0; k2 < nd->n_out; k2++) {
                const int oi2 = nd->out_idx[k2];
                YTensor* ot;
                if (oi2 < 0 || oi2 >= g->n_values) continue;
                ot = &g->values[oi2].t;
                if (ot->data) continue;               /* 常量折叠时已经分配过 */
                if (yt_alloc(ot, ot->dims, ot->ndim, ot->dtype) != YOK) {
                    aok = 0; break;
                }
            }
            if (!aok) {
                yerr_set("内存不足：节点 #%d（%s）的输出分配失败", i, nd->op);
                return YERR_OUT_OF_MEMORY;
            }
        }

        if (g_rtrace < 0) {
            const char* re_ = getenv("YM_RTRACE");
            g_rtrace = (re_ && re_[0] && re_[0] != '0') ? 1 : 0;
        }
        if (g_rtrace) {
            printf("    [RT] #%-4d %-14s in=", i, nd->op);
            for (int q = 0; q < nd->n_in; q++) {
                if (q) printf(" ");
                if (nd->in_idx[q] < 0) { printf("-"); continue; }
                const YTensor* qt = &g->values[nd->in_idx[q]].t;
                printf("[");
                for (int d2 = 0; d2 < qt->ndim; d2++) printf("%s%d", d2 ? "," : "", qt->dims[d2]);
                printf("]%s", qt->data ? "" : "*");
            }
            printf("  out=");
            for (int q = 0; q < nd->n_out; q++) {
                if (q) printf(" ");
                const int oq = nd->out_idx[q];
                if (oq < 0) { printf("-"); continue; }
                const YTensor* qt = &g->values[oq].t;
                printf("[");
                for (int d2 = 0; d2 < qt->ndim; d2++) printf("%s%d", d2 ? "," : "", qt->dims[d2]);
                printf("]%s", qt->data ? "" : "*");
            }
            printf("\n");
            fflush(stdout);
        }

        YStatus st = exec_node(g, nd);
        if (st != YOK) {
            yerr_set("节点 #%d（%s）执行失败：%s", i, nd->op, ylast_error());
            return st;
        }

        if (g_range > 0 && nd->out_idx[0] >= 0) {
            YTensor* rt = &g->values[nd->out_idx[0]].t;
            if (rt->data && rt->dtype == YT_F32 && rt->numel > 0 && i >= g_range_lo) {
                const float* q = (const float*)rt->data;
                float a = 0.0f; long long nz = 0;
                for (int k2 = 0; k2 < rt->numel; k2++) {
                    float v = q[k2];
                    if (v != v) continue;
                    float av = (v < 0) ? -v : v;
                    if (av > a) a = av;
                    nz++;
                }
                printf("    [R] #%-4d %-14s max|v|=%-14.6g n=%d nan=%lld\n",
                       i, nd->op, (double)a, rt->numel, (long long)(rt->numel - nz));
            }
        }
        /*
         * F3 诊断：喂 N 份相同输入时，输出的 N 个切片必须逐位相同。
         * 只在不一致时打印，所以输出很小；用 memcmp，扫描开销可接受。
         */
        if (g_bcmp < 0) {
            const char* be_ = getenv("YM_BCMP");
            g_bcmp = (be_ && be_[0] && be_[0] != '0') ? atoi(be_) : 0;
        }
        if (g_bcmp && nd->out_idx[0] >= 0 && nd->out_idx[0] < g->n_values) {
            YTensor* bt = &g->values[nd->out_idx[0]].t;
            if (bt->data && bt->dtype == YT_F32 && bt->ndim > 0 && bt->numel > 0) {
                /*
                 * batch 不一定在第 0 维 —— Transpose 会把它搬到别处
                 * （depth-anything 里 qkv 是 [3,N,6,2026,64]，batch 在第 1 维）。
                 * 所以逐个试所有长度 == bn 的维：只要有一维的切片一致，
                 * 就说明这个节点没丢 batch。
                 */
                int any_same = 0, nd_bad = 0, bad_dim = -1;
                for (int d = 0; d < bt->ndim; d++) {
                    if (bt->dims[d] != g_bcmp) continue;
                    int same = 1;
                    for (int s = 1; s < bt->dims[d] && same; s++)
                        if (!bc_slice_same(bt, d, s)) same = 0;
                    if (same) { any_same = 1; break; }
                    nd_bad++; bad_dim = d;
                }
                if (!any_same && nd_bad > 0) {
                    printf("    [BC] #%-4d %-14s 长为 %d 的维都不同(第%d维) shape=[",
                           i, nd->op, g_bcmp, bad_dim);
                    for (int d2 = 0; d2 < bt->ndim; d2++)
                        printf("%s%d", d2 ? "," : "", bt->dims[d2]);
                    printf("]\n");
                    fflush(stdout);
                }
            }
        }

        if (g_prof_on && nd->op_code >= 0 && nd->op_code < Y_PROF_SLOTS) {
            g_prof_us[nd->op_code]  += (double)yqpc_us_since(tnode);
            g_prof_cnt[nd->op_code] += 1;
        }

        /* C1：本节点是这些值的最后一个消费者 -> 立刻还内存。
           把峰值从「全部中间张量之和」压到「当前活跃集」。 */
        if (g->lazy_alloc) {
            for (int r = g->rel_off[i]; r < g->rel_off[i + 1]; r++) {
                const int vi2 = g->rel_val[r];
                YMValue* rv;
                if (vi2 < 0 || vi2 >= g->n_values) continue;
                rv = &g->values[vi2];
                if (rv->is_const || rv->is_output || !rv->t.data) continue;
                value_release_data(&rv->t);       /* 只还数据，形状留着给下一帧用 */                  /* own_data=0 的引用张量内部会跳过 */
            }
        }
    }
    g->stage_us[1] = yqpc_us_since(t0);
    return YOK;
}

YStatus ym_forward_multi(YGraph* g, const float* input_chw,
                         YTensor* outs, int max_outs, int* n_out)
{
    if (n_out) *n_out = 0;

    YStatus st = run_graph_nodes(g, input_chw);
    if (st != YOK) return st;

    /* P1-9：输出回读计时。这段 loop 里有 yt_alloc + memcpy，[1,84,8400] 的头就是 2.8 MB，
       分割/姿态更大，不是零成本。原来 stage_us[2] 没人写，「取性能统计」里「输出」永远是 0.00 ms。 */
    const YInt64 t_out = yqpc_ticks();
    YStatus ost = YOK;
    int k = 0;
    for (int i = 0; i < g->n_outputs; i++) {
        YMValue* ov = &g->values[g->out_idx[i]];
        if (!ov->t.data) continue;
        if (outs) {
            if (k >= max_outs) break;
            if (yt_alloc(&outs[k], ov->t.dims, ov->t.ndim, ov->t.dtype) != YOK) {
                ost = YERR_OUT_OF_MEMORY;
                break;
            }
            /* 按真实元素字节数拷：写死 4 会让 int64 输出少拷一半 */
            memcpy(outs[k].data, ov->t.data,
                   (size_t)ov->t.numel * (size_t)yt_esize(ov->t.dtype));
        }
        k++;
    }

    g->stage_us[2] = yqpc_us_since(t_out);
    if (ost != YOK) return ost;

    if (n_out) *n_out = k;
    if (k <= 0) {
        yerr_set("图没有可用的输出张量");
        return YERR_NOT_INIT;
    }
    return YOK;
}

/* 单输出前向：保留旧语义（只取第 0 个输出） */
YStatus ym_forward(YGraph* g, const float* input_chw, YTensor* out)
{
    int n = 0;
    return ym_forward_multi(g, input_chw, out, out ? 1 : 0, &n);
}

/* ================= 诊断 ================= */

void ym_print_info(const YGraph* g)
{
    if (!g) return;
    printf("=== 图信息 ===\n");
    printf("  节点数(含折叠) = %d\n", g->n_nodes);
    printf("  值数量         = %d\n", g->n_values);
    printf("  输入           = %d 个，尺寸 %dx%d%s\n",
           g->n_inputs, g->input_w, g->input_h,
           g->input_dynamic ? "（动态导出）" : "（固定）");

    int folded = 0;
    for (int i = 0; i < g->n_nodes; i++) if (!g->nodes[i].op[0]) folded++;
    printf("  已折叠节点     = %d\n", folded);
    printf("  实际执行节点   = %d\n", g->n_nodes - folded);

    for (int i = 0; i < g->n_outputs; i++) {
        const YTensor* t = &g->values[g->out_idx[i]].t;
        yt_print_shape(t, "  输出");
    }
}

int ym_node_count(const YGraph* g)
{
    return g ? g->n_nodes : 0;
}

const char* ym_input_name(const YGraph* g)
{
    if (!g || g->n_inputs <= 0) return "";
    return g->values[g->in_idx[0]].name;
}

const char* ym_output_name(const YGraph* g)
{
    if (!g || g->n_outputs <= 0) return "";
    return g->values[g->out_idx[0]].name;
}

YInt64 ym_stage_us(const YGraph* g, int stage)
{
    if (!g || stage < 0 || stage > 2) return 0;
    return g->stage_us[stage];
}

int ym_run_count(const YGraph* g)
{
    return g ? g->n_runs : 0;
}

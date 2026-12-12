/*
 * ybackend_dml.cpp -- DirectML inference backend (stage 2, batch 3)
 *
 * Contract:
 *   - ydml_create(): compile every active graph node into DML operators,
 *     upload weights once into a persistent GPU buffer, pre-create per-op
 *     binding tables in one shader-visible descriptor heap.
 *   - ydml_forward(): one command list per frame:
 *       upload input -> per-op dispatch (+ global UAV barrier) -> readback.
 *   - anything unsupported => create returns NULL, caller falls back to CPU.
 *
 * Value layout: (resource, byte offset, dims[4], strides[4] in elements).
 *   Transpose    => strided view (no dispatch; DML-native).
 *   Reshape etc. => alias when producer storage is contiguous; otherwise
 *                   ELEMENT_WISE_IDENTITY copy (strided read -> packed write).
 *   Conv epi / standalone Silu => Sigmoid + Mul expansion.
 *
 * Zero load-time dependency: GUIDs via __uuidof (C++), DMLCreateDevice via
 * GetProcAddress; directml.lib is never linked.
 */
/* 老 NTDDI 门会把 SDK 头裁到 0x1000/0x2000；显式钉到 1.15（0x6400）。
 * 系统直接ml.dll 支持特性等级 5.2，运行时无碍。 */
#define DML_TARGET_VERSION 0x6400

/* DML graph 分片：整图编译在 Arc 驱动上执行静默无效（CompileGraph hr=0 但不写输出），
 * 参照 ONNX Runtime DML EP 分片编译。每片一个 compiled graph，片间共享池衔接。 */
#define DML_GRAPH_SLICE 32
#define DML_MAX_SLICES  96
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <dxgi.h>
#include <d3d12.h>
#include <DirectML.h>

#include "ycommon.h"
#include "ydml.h"

/* ---- 编译期执行标志：默认禁用 meta command ----
 * 2026-10-21 探针实证（test_dml_init.exe / INITVAR=20、NOMETA=1）：
 *   Arc A770 上 Conv 默认走 meta command → GetBindingProperties 会报持久资源
 *   （引擎 op11 实测 pers=1344），必须建 IDMLOperatorInitializer 并在其中把持久
 *   资源当 output 绑；而这条路径在我们手里无论按官方写法还是按 ONNX Runtime
 *   写法，都在 RecordDispatch 内直接 AV 崩溃（x86/x64、DML 1.15.2/1.15.6 全一致）。
 *   关掉 meta command 后同一算子报 desc=0 temp=0 pers=0，initializer 整段消失，
 *   RecordDispatch 返回 hr=0。代价是少一条驱动侧优化路径，用 YDML_META=1 可对照。
 */
static DML_EXECUTION_FLAGS y_compile_flags(void)
{
    static int inited = 0;
    static DML_EXECUTION_FLAGS f = DML_EXECUTION_FLAG_DISABLE_META_COMMANDS;
    if (!inited) {
        inited = 1;
        if (getenv("YDML_META")) f = DML_EXECUTION_FLAG_NONE;
    }
    return f;
}
#include "ygpu.h"

typedef HRESULT(WINAPI* PFN_DMLCreateDevice)(ID3D12Device*, DML_CREATE_DEVICE_FLAGS, REFIID, void**);
typedef HRESULT(WINAPI* PFN_D3D12CreateDevice)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
typedef HRESULT(WINAPI* PFN_CreateDXGIFactory1)(REFIID, void**);
static PFN_D3D12CreateDevice s_pD3D12 = NULL;
static PFN_CreateDXGIFactory1 s_pFactory1 = NULL;

static PFN_DMLCreateDevice s_pCreate = NULL;
static HMODULE             s_dmlmod  = NULL;
static char                s_err[512];
static char                g_cur_node[160];

/* 诊断输出总开关：默认安静，只有 YDML_VERBOSE=1 才往 stdout 打调试信息。
 * 库跑在易语言宿主里时 stdout 直接进 IDE/窗口输出，不能常开。 */
static int y_verbose(void)
{
    static int v = -1;
    if (v < 0) { const char* e = getenv("YDML_VERBOSE"); v = (e && e[0]) ? 1 : 0; }
    return v;
}

static void dtrace(const char* msg)
{
    HANDLE hf = CreateFileA("ydml_trace.txt", FILE_APPEND_DATA,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                            OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) return;
    DWORD w = 0;
    WriteFile(hf, msg, (DWORD)strlen(msg), &w, NULL);
    CloseHandle(hf);
}

static void derr(const char* fmt, ...)
{
    va_list ap; va_start(ap, fmt);
    _vsnprintf(s_err, sizeof(s_err) - 1, fmt, ap);
    s_err[sizeof(s_err) - 1] = 0;
    va_end(ap);
}

const char* ydml_last_error(void) { return s_err; }

/* ================= layout model ================= */

struct VLayout {
    ID3D12Resource* res;      /* storage (may be shared) */
    UINT64 offset;
    UINT64 bytes;             /* span covered by the packed/strided layout */
    UINT   nd;
    UINT64 dims[4];
    UINT64 strides[4];        /* elements */
    bool   contig;
    int    expanded;          /* const 已按广播形状预展开 */
    int    owned;             /* graph 模式：常量权重 = DML_TENSOR_FLAG_OWNED_BY_DML */
    int    dt;                /* 0=FLOAT32（默认） 1=UINT32（索引/形状类整数张量）
                               * DML 的 TopK/Gather/GatherElements 索引必须是 UINT32，
                               * 而上游 ONNX 里这些值都是 int64；这里统一按 4 字节 UINT32
                               * 承载（int64 常量在上传时转成 uint32），下游一律看 dt 取描述符。 */
};

static UINT64 align256(UINT64 v) { return (v + 255) / 256 * 256; }

static void vl_from_tensor(VLayout& v, const YTensor& t)
{
    v.nd = (UINT)t.ndim;
    UINT64 s = 1;
    for (int d = t.ndim - 1; d >= 0; d--) { v.strides[d] = s; s *= (UINT64)t.dims[d]; }
    for (int d = 0; d < t.ndim; d++) v.dims[d] = (UINT64)t.dims[d];
    v.contig = true;
    v.bytes = s * 4;                 /* int/索引张量也按 4 字节/元素承载（UINT32） */
    v.dt = (t.dtype == YT_I64 || t.dtype == YT_I32) ? 1 : 0;
    v.res = NULL; v.offset = 0;
    /* 必须清零：这两个字段若留栈垃圾，会让临时张量被当成"DML 自有常量"，
       输出张量带上 OWNED_BY_DML 后 CreateOperator 直接 E_INVALIDARG */
    v.expanded = 0;
    v.owned = 0;
}

static UINT64 vl_span(const VLayout& v)
{
    if (v.contig) return v.bytes;
    UINT64 span = 1;
    for (UINT d = 0; d < v.nd; d++)
        span += (v.dims[d] ? v.dims[d] - 1 : 0) * v.strides[d];
    return span * 4;
}

/* ================= desc ================= */

struct TDescRef {
    DML_BUFFER_TENSOR_DESC b;
    DML_TENSOR_DESC        d;
    UINT                   sz[4];
    UINT                   sd[4];
};

static void vl_desc(const VLayout& v, TDescRef& t, int pad_rank = 0)
{
    UINT nd = v.nd;
    if (pad_rank > (int)nd) nd = (UINT)pad_rank;
    if (nd > 4) nd = 4;
    for (UINT i = 0; i < 4; i++) { t.sz[i] = 1; t.sd[i] = 1; }
    UINT r = v.nd; if (r > 4) r = 4;
    for (UINT i = 0; i < r; i++) {
        t.sz[nd - r + i] = (UINT)v.dims[i];
        t.sd[nd - r + i] = (UINT)v.strides[i];
    }
    if (nd > r) {
        UINT s = (UINT)(v.bytes / 4); if (!s) s = 1;
        for (UINT i = 0; i < nd - r; i++) t.sd[i] = s;
    }
    t.b.DataType = v.dt ? DML_TENSOR_DATA_TYPE_UINT32 : DML_TENSOR_DATA_TYPE_FLOAT32;
    /* graph 模式：常量权重用 OWNED_BY_DML（init dispatch 时绑定数据由 DML 永久持有；
     * Arc 驱动的 Conv persistent 初始化依赖此 flag，否则 init dispatch 炸设备） */
    t.b.Flags = v.owned ? DML_TENSOR_FLAG_OWNED_BY_DML : DML_TENSOR_FLAG_NONE;
    t.b.DimensionCount = nd;
    t.b.Sizes = t.sz;
    t.b.Strides = v.contig ? NULL : t.sd;
    t.b.TotalTensorSizeInBytes = vl_span(v);
    t.b.GuaranteedBaseOffsetAlignment = 0;
    t.d.Type = DML_TENSOR_TYPE_BUFFER;
    t.d.Desc = &t.b;
}

/* [1,M,1,1] conv bias desc over a 1D storage */
static void bias_desc(const VLayout& v, TDescRef& t)
{
    UINT M = (UINT)(v.bytes / 4);
    for (int i = 0; i < 4; i++) { t.sz[i] = 1; t.sd[i] = 1; }
    t.sz[1] = M;
    t.b.DataType = DML_TENSOR_DATA_TYPE_FLOAT32;
    t.b.Flags = DML_TENSOR_FLAG_NONE;
    t.b.DimensionCount = 4;
    t.b.Sizes = t.sz;
    t.b.Strides = NULL;
    t.b.TotalTensorSizeInBytes = (UINT64)M * 4;
    t.b.GuaranteedBaseOffsetAlignment = 0;
    t.d.Type = DML_TENSOR_TYPE_BUFFER;
    t.d.Desc = &t.b;
}

/* ================= context ================= */

struct BindRef { ID3D12Resource* res; UINT64 off, sz; };

struct OpEntry {
    IDMLCompiledOperator* cop;
    IDMLBindingTable*     bt;
    /* graph 模式：未编译的 IDMLOperator（CompileGraph 后释放） */
    IDMLOperator*         dop;
    /* graph 模式：每个输入的边来源（node=产出节点下标 / slot=图输入槽，互斥 -1） */
    int    gin_node[8];
    int    gin_slot[8];
    /* 两阶段绑定：先全量编译，后统一 bind（规避 Arc 驱动 bind 后 CreateOperator 失败的 bug） */
    BindRef  in[8];  int n_in;
    BindRef  out[4]; int n_out;
    BindRef  tmp, pers;
    UINT     req_desc;
    char     name[40];   /* 产出该算子的节点 op 名，bind 失败时点名用 */
};

/* (存储,偏移) -> 产出节点/图输入槽 的登记表（graph 模式数据流溯源） */
struct VProdReg {
    ID3D12Resource* res;
    UINT64          off;
    UINT64          sz;
    int node;   /* -1 = 非节点产出 */
    int slot;   /* -1 = 非图输入 */
    int owned;  /* OWNED_BY_DML（常量权重） */
};

struct ExpVal {
    VLayout v;          /* 展开后的布局（连续，目标形状） */
    float*  data;       /* CPU 端展开数据（拥有） */
    int     src_vi;     /* 来源常量值下标 */
    int     gslot;      /* graph 模式图输入槽（-1 = 未被 emit 引用，未分配） */
};

struct YDml {
    ID3D12Device*              d3d;
    IDMLDevice*                dml;
    IDMLDevice1*               dml1;    /* graph API（DML 1.1+），NULL = 不支持 */
    ID3D12CommandQueue*        queue;
    ID3D12CommandAllocator*    alloc;
    ID3D12GraphicsCommandList* cl;
    ID3D12Fence*               fence;
    IDMLCommandRecorder*       rec;
    HANDLE                     ev;
    UINT64                     fval;
    UINT                       inc;

    ID3D12DescriptorHeap*      heap;
    D3D12_CPU_DESCRIPTOR_HANDLE cpu_h;
    D3D12_GPU_DESCRIPTOR_HANDLE gpu_h;
    UINT                       heap_used;
    int                        own_dev;
    int                        cl_dirty;   /* Reset 后是否录过命令（空列表 Close 会 E_FAIL） */
    int                        fatal;      /* 1 = GPU 已卡死/fence 超时，此后不再尝试等待 */
    ID3D12GraphicsCommandList* pending_list;
    ID3D12CommandAllocator*    pending_alloc;
    UINT                       heap_ptr_base;

    ID3D12Resource* act;  UINT64 act_used;  UINT64 act_total;
    ID3D12Resource* wbuf; UINT64 wbuf_used; UINT64 wbuf_total;
    ID3D12Resource* wstage;
    UINT64 stage_bytes;
    ID3D12Resource* instage;
    ID3D12Resource* res_in;
    ID3D12Resource* res_out;
    ID3D12Resource* res_rb;
    UINT64           dump_base;      /* dump 槽起点（out_bytes 之后 4KB 对齐），必须避开输出回读区 */
    ID3D12Resource* tmp;  UINT64 tmp_used;  UINT64 tmp_total;
    ID3D12Resource* pers; UINT64 pers_used; UINT64 pers_total;

    VLayout  val[YM_MAX_VALUES];
    int      alias[YM_MAX_VALUES];   /* -1 none, -2 identity-copy, -3 strided view, >=0 alias src */
    OpEntry  ops[YM_MAX_NODES * 3];
    int      n_ops;

    /* ---- graph 模式（T5 第二轮）---- */
    int      graph_mode;             /* 1 = CompileGraph 整图编译 */
    YGraph*  gg;                     /* 供 emit 链查询 is_const */
    VProdReg vprod[4096];            /* (res,off) -> {node,slot} */
    int      n_vprod;
    int      const_slot[YM_MAX_VALUES]; /* const 值 -> 图输入槽（-1 未分配，旧机制保留兼容） */
    int      n_slots;                /* 已分配图输入槽（0 = 模型输入） */
    IDMLCompiledOperator*  gop;      /* 整图编译产物（单图模式，已废弃保留） */
    IDMLBindingTable*      gbt;
    ID3D12Resource* gtmp;  UINT64 gtmp_sz;
    ID3D12Resource* gpers; UINT64 gpers_sz;
    /* 分片编译模式 */
    IDMLCompiledOperator*  scops[DML_MAX_SLICES];
    IDMLBindingTable*      scbts[DML_MAX_SLICES];
    BindRef                sctmp[DML_MAX_SLICES];
    BindRef                scpers[DML_MAX_SLICES];
    int      n_scops;

    ExpVal   exp[64];                /* const 广播展开副本 */
    ID3D12Resource* init_tmp;   UINT64 init_tmp_sz;
    ID3D12Resource* init_pers;  UINT64 init_pers_sz;
    int      n_exp;
    int      in_vi, out_vi;
    UINT64   in_bytes, out_bytes;
    /* 多输出（实例分割模型有 output0 + proto 两个输出）：
     * 全部输出在 res_out 里各占一段，读回时按 out_off/out_len 分别拷出。 */
    int      n_out;
    int      out_vi_all[8];
    UINT64   out_off[8], out_len[8];
    int      built_w, built_h;
    bool     ok;

    YDml() {
        memset(this, 0, sizeof(*this));
        for (int i = 0; i < YM_MAX_VALUES; i++) { alias[i] = -1; const_slot[i] = -1; }
    }
};

/* in act pool: same shape as t, packed, fresh storage */
static void internal_from(YDml* c, VLayout& o, const YTensor& t)
{
    vl_from_tensor(o, t);
    o.res = c->act;
    o.offset = align256(c->act_used);
    c->act_used = o.offset + o.bytes;
}

/* ensure storage for a value: const -> weight pool (uploaded once), else act pool */
/* vi 是不是图输出槽？返回值 = 输出序号+1（0 = 不是）。 */
static int is_graph_out(YDml* c, int vi)
{
    for (int k = 0; k < c->n_out; k++) if (c->out_vi_all[k] == vi) return k + 1;
    return 0;
}

static bool ensure_alloc_any(YDml* c, YGraph* g, int vi, bool& wup)
{
    VLayout& v = c->val[vi];
    if (v.res) return true;
    if (!v.nd || v.nd > 4) { derr("value %d no layout (consumer node=%s rank=%u)", vi, g_cur_node, v.nd); return false; }
    if (g->values[vi].is_const) {
        v.res = c->wbuf;
        v.offset = align256(c->wbuf_used);
        c->wbuf_used = v.offset + v.bytes;
        if (c->graph_mode) v.owned = 1;
        wup = true;
        return true;
    }
    v.res = c->act;
    v.offset = align256(c->act_used);
    c->act_used = v.offset + v.bytes;
    if (c->act_used > c->act_total) { derr("act pool overflow"); return false; }
    return true;
}

/* 取输入布局前先补齐：layout 链里的值可能只有 tensor 形状、还没落到 c->val。
 * 26n/TopK 链上就撞过 `value 612 no layout` —— 生产者（Split/Reshape）产出时没写回布局，
 * 我这里补一次 vl_from_tensor 再分配，并带上「被谁用」的诊断。 */
static bool ensure_in_layout(YDml* c, YGraph* g, int vi, bool& wup, const char* who)
{
    VLayout& v = c->val[vi];
    if (!v.res && v.nd == 0) {
        const YTensor& t = g->values[vi].t;
        if (t.ndim > 0) vl_from_tensor(v, t);
        else { derr("%s: value %d has no layout (tensor ndim=0, dtype=%d)", who, vi, t.dtype); return false; }
    }
    return ensure_alloc_any(c, g, vi, wup);
}

/* 列表健康自检 */
static void cl_selftest(YDml* c, const char* tag)
{
    HRESULT h1 = c->cl->Close();
    HRESULT h2 = c->cl->Reset(c->alloc, NULL);
    c->cl_dirty = 0;
    printf("[selftest] %s close=0x%08lX reset=0x%08lX\n", tag,
           (unsigned long)h1, (unsigned long)h2);
    (void)0;
}

/* global UAV barrier + explicit transition */
static void uav_barrier(ID3D12GraphicsCommandList* cl)
{
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = NULL;
    cl->ResourceBarrier(1, &b);
}

/* ================= C4b：屏障策略（默认 0 = 与历史完全一致） =================
 *
 * 现状：每个算子 dispatch 之后发一条 UAV(NULL) 屏障。UAV(NULL) 是"全设备写后读"
 * 硬同步，等于把 GPU 完全串行化。C4 实测 YDML_NOBAR=1（全去掉，结果**不正确**）
 * 30.8→25.5 ms，即屏障成本约 17%，所以值得问一句"有几条是必须的"。
 *
 * YDML_BAR=<n>：
 *   0 = 现状：每条 dispatch 后一条全局 UAV(NULL) 屏障
 *   1 = 按资源：只对本次 dispatch 真正绑定的资源发 UAV 屏障（缩小刷新范围）
 *   2 = 依赖分析 + 全局屏障：只在「本算子要读的区间 ∩ 前面某算子写过的区间 ≠ 空」时发
 *   3 = 依赖分析 + 按资源屏障（只刷真正有依赖的那个资源）
 * YDML_BARSTAT=1 打印一次统计（发了多少条 / 省了多少条）。
 *
 * 依赖分析的前提（逐条核实过源码，不是假设）：
 *   - 临时/持久资源是【每算子独占区间】：tmp_used / pers_used 单调递增分配，
 *     相邻算子的 tmp 区间不重叠 → 两个 dispatch 并发执行不会互相踩。
 *   - 激活值在 act 池里按 256 对齐分配，不同值占不同的 256 块。
 *   - 常量权重在 build 阶段（另一次 submit，另有 fence）上传，前向里只读不写。
 *   - 模型输入由 CopyResource + COMMON→UAV transition 同步，不是 UAV 写。
 * 因此唯一的真依赖是「算子 j 读的区间 == 算子 i 写过的区间」，用 (res,off,sz) 判相交。
 *
 * 区间一律【按 256 向上取整】：DML 有可能因为向量化读到张量尾部之外的填充字节，
 * 取整后每个值正好占满自己那几个 256 块，既不漏依赖也不会误判相邻值。
 */
#define BAR_PEND_MAX 512

static int g_bar_emit = 0, g_bar_skip = 0, g_bar_oflow = 0, g_bar_stat = -1;
struct BarRange { ID3D12Resource* res; UINT64 off, sz; };
static BarRange g_pend[BAR_PEND_MAX];
static int      g_npend = 0;

static UINT64 bar_up256(UINT64 v) { return (v + 255) / 256 * 256; }

/* 区间相交（同资源才算；NULL 资源不参与） */
static int bar_overlap(const BarRange& a, const BarRange& b)
{
    if (!a.res || a.res != b.res) return 0;
    UINT64 ae = a.off + (a.sz ? bar_up256(a.sz) : 256);
    UINT64 be = b.off + (b.sz ? bar_up256(b.sz) : 256);
    return (a.off < be) && (b.off < ae);
}

static int bar_pending_hit(const BindRef& r)
{
    BarRange a; a.res = r.res; a.off = r.off; a.sz = r.sz;
    for (int i = 0; i < g_npend; i++) if (bar_overlap(a, g_pend[i])) return 1;
    return 0;
}

static void bar_pending_add(const BindRef& r)
{
    if (!r.res) return;
    if (g_npend >= BAR_PEND_MAX) { g_bar_oflow = 1; return; }  /* 溢出后一律发屏障，保守 */
    g_pend[g_npend].res = r.res; g_pend[g_npend].off = r.off; g_pend[g_npend].sz = r.sz;
    g_npend++;
}

static void bar_add_res(ID3D12Resource** rs, int& n, int cap, ID3D12Resource* r)
{
    if (!r || n >= cap) return;
    for (int i = 0; i < n; i++) if (rs[i] == r) return;
    rs[n++] = r;
}

/* per_res=1 时按资源发（rs 里是真正有依赖的资源）；否则发全局 */
static void bar_emit(ID3D12GraphicsCommandList* cl, int per_res,
                     ID3D12Resource** rs, int nrs)
{
    if (per_res && nrs > 0) {
        for (int i = 0; i < nrs; i++) {
            D3D12_RESOURCE_BARRIER b = {};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            b.UAV.pResource = rs[i];
            cl->ResourceBarrier(1, &b);
        }
        g_bar_emit += nrs;
    } else {
        uav_barrier(cl);
        g_bar_emit += 1;
    }
}

/* YDML_DUMP_VI="vi1,vi2,..."（最多 8 个）：每个前向把指定中间值的前 4KB 拷进
 * 回读缓冲的第 4096 起的槽位并打印前 6 个 float。用来一次扫完一整条嫌疑链。 */
static int g_dump_vi[8];
static int g_dump_n = -1;
static void dump_parse(void)
{
    if (g_dump_n >= 0) return;
    g_dump_n = 0;
    const char* de = getenv("YDML_DUMP_VI");
    if (!de || !de[0]) return;
    const char* p = de;
    while (*p && g_dump_n < 8) {
        g_dump_vi[g_dump_n++] = atoi(p);
        while (*p && *p != ',') p++;
        if (*p == ',') p++;
    }
}

static void transition(ID3D12GraphicsCommandList* cl, ID3D12Resource* r,
                       D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.StateBefore = from;
    b.Transition.StateAfter = to;
    cl->ResourceBarrier(1, &b);
}

static void release_all(YDml* c)
{
#define REL(x) if (x) { (x)->Release(); (x) = NULL; }
    for (int i = 0; i < c->n_ops; i++) {
        REL(c->ops[i].cop); REL(c->ops[i].bt);
        REL(c->ops[i].dop);
    }
    c->n_ops = 0;
    REL(c->gop); REL(c->gbt); REL(c->gtmp); REL(c->gpers);
    for (int s = 0; s < c->n_scops; s++) { REL(c->scops[s]); REL(c->scbts[s]); }
    c->n_scops = 0;
    for (int i = 0; i < c->n_exp; i++) {
        if (c->exp[i].data) { free(c->exp[i].data); c->exp[i].data = NULL; }
    }
    c->n_exp = 0;
    REL(c->act); REL(c->wbuf); REL(c->wstage); REL(c->instage);
    REL(c->init_tmp); REL(c->init_pers);
    REL(c->res_in); REL(c->res_out); REL(c->res_rb);
    REL(c->tmp); REL(c->pers);
    REL(c->heap); REL(c->rec); REL(c->fence); REL(c->cl); REL(c->alloc); REL(c->queue);
    if (c->own_dev) { REL(c->dml); REL(c->d3d); }
    if (c->ev) { CloseHandle(c->ev); c->ev = NULL; }
#undef REL
}

/* ================= emit helper ================= */

/* ---- graph 模式数据流溯源 ----
 * 每个被算子引用的 (存储,偏移) 都登记一次：节点输出登记 {node=k,slot=-1}，
 * 图输入（模型输入/常量/展开副本）登记 {node=-1,slot=k}。 */
static void vprod_reg(YDml* c, const VLayout& v, int node, int slot)
{
    if (!v.res) return;
    for (int i = 0; i < c->n_vprod; i++)
        if (c->vprod[i].res == v.res && c->vprod[i].off == v.offset) {
            if (node >= 0) c->vprod[i].node = node;
            if (slot >= 0) c->vprod[i].slot = slot;
            return;
        }
    if (c->n_vprod >= 4096) { derr("vprod table full"); return; }
    c->vprod[c->n_vprod].res = v.res;
    c->vprod[c->n_vprod].off = v.offset;
    c->vprod[c->n_vprod].sz  = vl_span(v);
    c->vprod[c->n_vprod].node = node;
    c->vprod[c->n_vprod].slot = slot;
    c->vprod[c->n_vprod].owned = v.owned;
    c->n_vprod++;
}

/* 图输入槽惰性分配 */
static int slot_alloc(YDml* c)
{
    return c->n_slots++;
}

/* 取 (res,off) 的 vprod 下标（作为图输入槽），必要时登记 */
static int vprod_slot_of(YDml* c, const VLayout& v)
{
    for (int i = 0; i < c->n_vprod; i++)
        if (c->vprod[i].res == v.res && c->vprod[i].off == v.offset) return i;
    if (c->n_vprod >= 4096) { derr("vprod table full (slot)"); return 0; }
    c->vprod[c->n_vprod].res = v.res;
    c->vprod[c->n_vprod].off = v.offset;
    c->vprod[c->n_vprod].sz  = vl_span(v);
    c->vprod[c->n_vprod].node = -1;
    c->vprod[c->n_vprod].slot = -1;
    c->vprod[c->n_vprod].owned = v.owned;
    return c->n_vprod++;
}

/*   /   exp  
 *   upload_weights   GPU src_vi   */
static VLayout* add_host_const(YDml* c, const UINT64* d4, const float* host)
{
    if (c->n_exp >= 63) { derr("exp table full (const)"); return NULL; }
    UINT64 total = d4[0] * d4[1] * d4[2] * d4[3];
    if (total == 0 || total > (1ull << 27)) { derr("host const size %I64u", total); return NULL; }
    ExpVal& e = c->exp[c->n_exp];
    memset(&e, 0, sizeof(e));
    e.src_vi = -100 - c->n_exp;
    e.gslot  = -1;
    e.data = (float*)malloc((size_t)total * 4);
    if (!e.data) { derr("host const malloc"); return NULL; }
    memcpy(e.data, host, (size_t)total * 4);
    e.v.res = c->wbuf;
    e.v.offset = align256(c->wbuf_used);
    e.v.nd = 4;
    for (int d = 0; d < 4; d++) e.v.dims[d] = d4[d];
    UINT64 s = 1;
    for (int d = 3; d >= 0; d--) { e.v.strides[d] = s; s *= d4[d]; }
    e.v.contig = true;
    e.v.bytes = total * 4;
    e.v.expanded = 1;
    c->wbuf_used = e.v.offset + e.v.bytes;
    if (c->wbuf_total && c->wbuf_used > c->wbuf_total) {
        derr("wbuf overflow (host const, used=%I64u total=%I64u)", c->wbuf_used, c->wbuf_total);
        free(e.data); e.data = NULL;
        return NULL;
    }
    c->n_exp++;
    return &e.v;
}

/* act   */
static VLayout* alloc_act4(YDml* c, UINT64 d0, UINT64 d1, UINT64 d2, UINT64 d3, VLayout* o)
{
    memset(o, 0, sizeof(*o));
    o->res = c->act;
    o->offset = align256(c->act_used);
    o->nd = 4;
    o->dims[0] = d0; o->dims[1] = d1; o->dims[2] = d2; o->dims[3] = d3;
    UINT64 s = 1;
    for (int d = 3; d >= 0; d--) { o->strides[d] = s; s *= o->dims[d]; }
    o->contig = true;
    o->bytes = d0 * d1 * d2 * d3 * 4;
    c->act_used = o->offset + o->bytes;
    if (c->act_total && c->act_used > c->act_total) {
        derr("act overflow (synthetic, used=%I64u total=%I64u)", c->act_used, c->act_total);
        return NULL;
    }
    return o;
}

static bool emit_op(YDml* c, const DML_OPERATOR_DESC& od,
                    const VLayout* ins, const int* in_vi, int n_in,
                    const VLayout* outs, int out_vi, int n_out)
{
    {
        char eb[96];
        _snprintf(eb, sizeof(eb) - 1, "[emit] #%d type=%d create\r\n", c->n_ops, (int)od.Type);
        dtrace(eb);
    }
    /* 绑定自检：DML 收到空指针/缺项不会报错返回，而是把设备标成
     * DEVICE_REMOVED(0x887A0005)，之后整图 dispatch 静默变成空操作。
     * 所以这里必须先自己拦住并点名，宁可回退 CPU 也不能挂设备。 */
    for (int i = 0; i < n_in; i++) {
        if (!ins[i].res && ins[i].nd > 0) {
            derr("emit: null input %d @op%d [%s] type=%d nd=%d", i, c->n_ops, g_cur_node,
                 (int)od.Type, ins[i].nd);
            return false;
        }
    }
    for (int i = 0; i < n_out; i++) {
        if (!outs[i].res && outs[i].nd > 0) {
            derr("emit: null output %d @op%d [%s] type=%d nd=%d", i, c->n_ops, g_cur_node,
                 (int)od.Type, outs[i].nd);
            return false;
        }
    }
    IDMLOperator* op = NULL;
    HRESULT hrc = c->dml->CreateOperator(&od, IID_PPV_ARGS(&op));
    {
        char eb[96];
        _snprintf(eb, sizeof(eb) - 1, "[emit] #%d create hr=0x%08lX\r\n", c->n_ops, (unsigned long)hrc);
        dtrace(eb);
    }
    if (FAILED(hrc)) {
        derr("CreateOperator fail @op%d [%s] type=%d hr=0x%08lX removed=0x%08lX",
             c->n_ops, g_cur_node, (int)od.Type, (unsigned long)hrc,
             (unsigned long)c->dml->GetDeviceRemovedReason());
        return false;
    }

    if (c->graph_mode) {
        /* graph 模式：只建不编，登记边来源，CompileGraph 阶段统一处理 */
        if (c->n_ops >= YM_MAX_NODES * 3) { derr("op table full"); op->Release(); return false; }
        OpEntry& e = c->ops[c->n_ops];
        memset(&e, 0, sizeof(e));
        e.dop = op;
        e.req_desc = 0;
        e.n_in = (n_in > 8) ? 8 : n_in;
        for (int i = 0; i < e.n_in; i++) {
            e.gin_node[i] = -1;
            e.gin_slot[i] = -1;
            int vi = in_vi ? in_vi[i] : -1;
            if (vi >= 0 && ins[i].res == c->wbuf) {
                /* 常量（含权重）：图输入槽 = vprod 下标（登记即分配） */
                e.gin_slot[i] = vprod_slot_of(c, ins[i]);
            } else {
                /* 节点产出 / 模型输入 / 展开副本：查登记表 */
                bool found = false;
                for (int q = 0; q < c->n_vprod && !found; q++) {
                    if (c->vprod[q].res == ins[i].res && c->vprod[q].off == ins[i].offset) {
                        e.gin_node[i] = c->vprod[q].node;
                        /* 槽 = vprod 下标（节点产出的输入走 node 边，slot 置 -1） */
                        e.gin_slot[i] = (c->vprod[q].node >= 0) ? -1 : q;
                        found = true;
                    }
                }
                if (!found) {
                    derr("graph edge unresolved @op%d in%d (vi=%d res=%p off=%I64u)",
                         c->n_ops, i, vi, (void*)ins[i].res, ins[i].offset);
                    op->Release();
                    return false;
                }
            }
        }
        for (int i = 0; i < n_out && i < 4; i++)
            vprod_reg(c, outs[i], c->n_ops, -1);
        c->n_ops++;
        return true;
    }

    /* ---- 旧逐算子模式 ---- */
    IDMLCompiledOperator* cop = NULL;
    HRESULT hr = c->dml->CompileOperator(op, y_compile_flags(), IID_PPV_ARGS(&cop));
    {
        char eb2[96];
        _snprintf(eb2, sizeof(eb2) - 1, "[emit] #%d compile hr=0x%08lX\r\n", c->n_ops, (unsigned long)hr);
        dtrace(eb2);
    }
    op->Release();
    if (FAILED(hr)) {
        derr("CompileOperator fail @op%d type=%d hr=0x%08lX removed=0x%08lX",
             c->n_ops, (int)od.Type, (unsigned long)hr, (unsigned long)c->dml->GetDeviceRemovedReason());
        return false;
    }

    DML_BINDING_PROPERTIES bp = cop->GetBindingProperties();
    if (c->heap_used + bp.RequiredDescriptorCount > 16384) { derr("heap overflow"); cop->Release(); return false; }

    if (getenv("YBIND"))
        if (y_verbose()) printf("[emit] op%d type=%d n_in=%d n_out=%d flags=0x%X desc=%u tmp=%llu pers=%llu\n",
               c->n_ops, (int)od.Type, n_in, n_out, (unsigned)y_compile_flags(),
               bp.RequiredDescriptorCount,
               (unsigned long long)bp.TemporaryResourceSize,
               (unsigned long long)bp.PersistentResourceSize);
    OpEntry& e = c->ops[c->n_ops];
    memset(&e, 0, sizeof(e));
    e.cop = cop;
    e.bt = NULL;
    e.req_desc = bp.RequiredDescriptorCount;
    e.n_in = (n_in > 8) ? 8 : n_in;
    for (int i = 0; i < e.n_in; i++) {
        e.in[i].res = ins[i].res; e.in[i].off = ins[i].offset; e.in[i].sz = vl_span(ins[i]);
    }
    e.n_out = (n_out > 4) ? 4 : n_out;
    for (int i = 0; i < e.n_out; i++) {
        e.out[i].res = outs[i].res; e.out[i].off = outs[i].offset; e.out[i].sz = vl_span(outs[i]);
    }
    if (bp.TemporaryResourceSize) {
        e.tmp.off = align256(c->tmp_used);
        c->tmp_used = e.tmp.off + bp.TemporaryResourceSize;
        e.tmp.sz = bp.TemporaryResourceSize;
        e.tmp.res = c->tmp;
        if (c->tmp_used > c->tmp_total) { derr("tmp pool overflow"); return false; }
    }
    if (bp.PersistentResourceSize) {
        e.pers.off = align256(c->pers_used);
        c->pers_used = e.pers.off + bp.PersistentResourceSize;
        e.pers.sz = bp.PersistentResourceSize;
        e.pers.res = c->pers;
        if (c->pers_used > c->pers_total) { derr("pers pool overflow"); return false; }
    }
    /* 绑定数自检：RequiredDescriptorCount 是 DML 认为该算子需要的绑定总数。
     * 我们少绑时 DML 不报错，而是在 bind 阶段把设备标成 DEVICE_REMOVED，
     * 之后整图 dispatch 静默空转（26n 的 Div/Mod 就这么白查了很久）。
     * YDML_AUDIT=1 时只记录不中断，一次跑完列出全部漏绑点。 */
    {
        int have = n_in + n_out + (bp.TemporaryResourceSize ? 1 : 0) +
                   (bp.PersistentResourceSize ? 1 : 0);
        if ((int)bp.RequiredDescriptorCount > have) {
            derr("emit: BINDCOUNT @op%d [%s] type=%d req=%u have=%d (in=%d out=%d tmp=%I64u pers=%I64u)",
                 c->n_ops, g_cur_node ? g_cur_node : "?", (int)od.Type,
                 bp.RequiredDescriptorCount, have, n_in, n_out,
                 (unsigned long long)bp.TemporaryResourceSize,
                 (unsigned long long)bp.PersistentResourceSize);
            /* 注意：RequiredDescriptorCount 不等于「输入+输出」的个数
             * （Concat 3in+1out 实测 req=6），所以这条只能当线索，不能当闸门。 */
            (void)0;
        }
    }
    c->heap_used += bp.RequiredDescriptorCount;
    _snprintf(c->ops[c->n_ops].name, sizeof(c->ops[c->n_ops].name) - 1, "%s",
              g_cur_node ? g_cur_node : "?");
    c->ops[c->n_ops].name[sizeof(c->ops[c->n_ops].name) - 1] = 0;
    c->n_ops++;
    return true;
}

/* 阶段 2：全部编译完成后统一创建绑定表并绑定 */
static bool bind_all(YDml* c)
{
    /* 2a：创建全部算子绑定表（必须在任何 dispatch 之前——此驱动 dispatch 后禁止创建） */
    for (int i = 0; i < c->n_ops; i++) {
        OpEntry& e = c->ops[i];
        DML_BINDING_TABLE_DESC btd;
        btd.Dispatchable = e.cop;
        btd.CPUDescriptorHandle = { c->cpu_h.ptr + (SIZE_T)c->heap_ptr_base * c->inc };
        btd.GPUDescriptorHandle = { c->gpu_h.ptr + (UINT64)c->heap_ptr_base * c->inc };
        btd.SizeInDescriptors = e.req_desc;
        IDMLBindingTable* bt = NULL;
        HRESULT hr = c->dml->CreateBindingTable(&btd, IID_PPV_ARGS(&bt));
        if (FAILED(hr)) {
            derr("CreateBindingTable fail @op%d hr=0x%08lX", i, (unsigned long)hr);
            return false;
        }
        c->heap_ptr_base += e.req_desc;
        e.bt = bt;
        if (c->dml->GetDeviceRemovedReason() != S_OK) {
            printf("[bind-fail 2a] op%d req=%u n_in=%d n_out=%d removed=0x%08lX\n", i, e.req_desc,
                   e.n_in, e.n_out, (unsigned long)c->dml->GetDeviceRemovedReason());
            (void)0;
        }
        {   /* 设名字，方便 DML 调试层在报错里点名是哪个对象（SetName 收 LPCWSTR） */
            wchar_t nm[32]; swprintf_s(nm, 32, L"bt-op%d", i); bt->SetName(nm);
            wchar_t nm2[32]; swprintf_s(nm2, 32, L"op%d", i); e.cop->SetName(nm2);
        }
    }
    /* 2b：统一绑定 */
    for (int i = 0; i < c->n_ops; i++) {
        OpEntry& e = c->ops[i];
        IDMLBindingTable* bt = e.bt;
        DML_BUFFER_BINDING bbi[8], bbo[4], bbt, bbp;
        DML_BINDING_DESC bdi[8], bdo[4], bdt, bdp;
        for (int k = 0; k < e.n_in; k++) {
            bbi[k].Buffer = e.in[k].res; bbi[k].Offset = e.in[k].off; bbi[k].SizeInBytes = e.in[k].sz;
            /* Buffer 为 NULL 的输入（DML 自有/常量）必须用 NONE + Desc=NULL；
               用 BUFFER + NULL 会被 DML 当成"没提供"，报
               "expected N bindings but 0 were provided" 并移除设备 */
            if (bbi[k].Buffer) { bdi[k].Type = DML_BINDING_TYPE_BUFFER; bdi[k].Desc = &bbi[k]; }
            else { bdi[k].Type = DML_BINDING_TYPE_NONE; bdi[k].Desc = NULL; }
        }
        for (int k = 0; k < e.n_out; k++) {
            bbo[k].Buffer = e.out[k].res; bbo[k].Offset = e.out[k].off; bbo[k].SizeInBytes = e.out[k].sz;
            /* 同输入侧：Buffer 为 NULL 时必须是 NONE + Desc=NULL，否则 DML 计为"未提供"并移除设备 */
            if (bbo[k].Buffer) { bdo[k].Type = DML_BINDING_TYPE_BUFFER; bdo[k].Desc = &bbo[k]; }
            else {
                bdo[k].Type = DML_BINDING_TYPE_NONE; bdo[k].Desc = NULL;
                if (getenv("YBIND")) printf("[nullout] op%d out%d sz=%llu n_out=%d\n", i, k,
                                            (unsigned long long)e.out[k].sz, e.n_out);
            }
        }
        if (getenv("YBIND") && i >= 8 && i <= 13) {
            printf("[bind-op%d] n_in=%d n_out=%d req=%u pers=%llu tmp=%llu\n", i, e.n_in, e.n_out,
                   e.req_desc, (unsigned long long)e.pers.sz, (unsigned long long)e.tmp.sz);
            for (int k = 0; k < e.n_in; k++)
                printf("    in%d res=%p off=%llu sz=%llu\n", k, (void*)e.in[k].res,
                       (unsigned long long)e.in[k].off, (unsigned long long)e.in[k].sz);
        }
        if (e.n_in == 0 && c->n_ops > 0 && getenv("YBIND"))
            printf("[warn] op%d n_in=0 n_out=%d req_desc=%u pers=%llu  <-- 疑似漏绑输入\n",
                   i, e.n_out, e.req_desc, (unsigned long long)e.pers.sz);
        if (getenv("YBIND")) {
            int nn = 0; for (int k = 0; k < e.n_in; k++) if (!e.in[k].res) nn++;
            printf("[pre-bind] op%d n_in=%d nullin=%d\n", i, e.n_in, nn); (void)0;
            if (e.n_in >= 3 && nn == e.n_in) printf("[ALLNULL] op%d n_in=%d 全空输入\n", i, e.n_in);
            if (i == 132 || i == 133 || i == 134 || i == 135 || i == 136)
                for (int k = 0; k < e.n_in; k++)
                    printf("[det] op%d in%d res=%p off=%llu sz=%llu\n", i, k, (void*)e.in[k].res,
                           (unsigned long long)e.in[k].off, (unsigned long long)e.in[k].sz);
        }
        if (e.n_in) bt->BindInputs((UINT)e.n_in, bdi);
        if (e.n_out) bt->BindOutputs((UINT)e.n_out, bdo);
        if (e.tmp.res && e.tmp.sz) {
            bbt.Buffer = e.tmp.res; bbt.Offset = e.tmp.off; bbt.SizeInBytes = e.tmp.sz;
            bdt.Type = DML_BINDING_TYPE_BUFFER; bdt.Desc = &bbt;
            bt->BindTemporaryResource(&bdt);
        }
        if (e.pers.res && e.pers.sz) {
            bbp.Buffer = e.pers.res; bbp.Offset = e.pers.off; bbp.SizeInBytes = e.pers.sz;
            bdp.Type = DML_BINDING_TYPE_BUFFER; bdp.Desc = &bbp;
            bt->BindPersistentResource(&bdp);
        }
        if (c->dml->GetDeviceRemovedReason() != S_OK) {
            printf("[bind-fail 2b] op%d [%s] n_in=%d n_out=%d req=%u tmp=%llu pers=%llu removed=0x%08lX\n",
                   i, e.name, e.n_in, e.n_out, e.req_desc, (unsigned long long)e.tmp.sz,
                   (unsigned long long)e.pers.sz, (unsigned long)c->dml->GetDeviceRemovedReason());
            for (int k = 0; k < e.n_in && k < 8; k++)
                printf("[bind-fail 2b]   in%d res=%p off=%llu sz=%llu type=%d\n", k, (void*)e.in[k].res,
                       (unsigned long long)e.in[k].off, (unsigned long long)e.in[k].sz, (int)bdi[k].Type);
            for (int k = 0; k < e.n_out && k < 4; k++)
                printf("[bind-fail 2b]   out%d res=%p off=%llu sz=%llu type=%d\n", k, (void*)e.out[k].res,
                       (unsigned long long)e.out[k].off, (unsigned long long)e.out[k].sz, (int)bdo[k].Type);
            (void)0;
            return false;
        }
    }
    return true;
}

static void dump_desc(const char* tag, const TDescRef& t);
static bool emit_sigmoid(YDml* c, const VLayout& in, int ivi, VLayout& out, int ovi)
{
    TDescRef ti, to;
    vl_desc(in, ti); vl_desc(out, to);
    DML_TENSOR_DESC di = ti.d, dno = to.d;
    if (getenv("YDUMP")) { dump_desc("sig-in ", ti); dump_desc("sig-out", to); }
    DML_ACTIVATION_SIGMOID_OPERATOR_DESC sd = { &di, &dno };
    DML_OPERATOR_DESC od = { DML_OPERATOR_ACTIVATION_SIGMOID, &sd };
    int vis[1] = { ivi };
    return emit_op(c, od, &in, vis, 1, &out, ovi, 1);
}

/* 失败诊断辅助：打印三个 desc 的尺寸/步长 */
static void dump_desc(const char* tag, const TDescRef& t)
{
    if (y_verbose()) printf("[%s] nd=%u sizes=%u,%u,%u,%u strides=%s%u,%u,%u,%u total=%I64u\n",
           tag, t.b.DimensionCount,
           t.b.Sizes[0], t.b.Sizes[1], t.b.Sizes[2], t.b.Sizes[3],
           t.b.Strides ? "" : "packed:",
           t.b.Strides ? t.b.Strides[0] : t.sd[0],
           t.b.Strides ? t.b.Strides[1] : t.sd[1],
           t.b.Strides ? t.b.Strides[2] : t.sd[2],
           t.b.Strides ? t.b.Strides[3] : t.sd[3],
           t.b.TotalTensorSizeInBytes);
    (void)0;
}

/* 查找/创建 const 广播展开副本（系统 directml.dll 不支持元素级广播） */
static ExpVal* find_or_create_exp(YDml* c, YGraph* g, int vi, const UINT64* tgt)
{
    for (int q = 0; q < c->n_exp; q++) {
        ExpVal& e = c->exp[q];
        if (e.src_vi != vi) continue;
        if (e.v.nd != 4) continue;
        if (e.v.dims[0] == tgt[0] && e.v.dims[1] == tgt[1] &&
            e.v.dims[2] == tgt[2] && e.v.dims[3] == tgt[3]) return &e;
    }
    if (c->n_exp >= 64) { derr("exp table full"); return NULL; }
    if (!g->values[vi].is_const) { derr("exp src not const"); return NULL; }

    VLayout& src = c->val[vi];
    UINT r = src.nd; if (r > 4) r = 4;
    UINT64 sd[4] = { 1, 1, 1, 1 };
    for (UINT d = 0; d < r; d++) sd[4 - r + d] = src.dims[d];
    for (int d = 0; d < 4; d++)
        if (sd[d] != tgt[d] && sd[d] != 1) { derr("exp shape mismatch dim%d", d); return NULL; }
    UINT64 total = tgt[0] * tgt[1] * tgt[2] * tgt[3];
    if (total > (1ull << 27)) { derr("exp too big"); return NULL; }

    ExpVal& e = c->exp[c->n_exp];
    memset(&e, 0, sizeof(e));
    e.src_vi = vi;
    e.gslot = -1;
    e.data = (float*)malloc((size_t)total * 4);
    if (!e.data) return NULL;
    const float* sp = (const float*)g->values[vi].t.data;
    UINT64 ss[4];
    ss[3] = 1; ss[2] = sd[3]; ss[1] = sd[3] * sd[2]; ss[0] = sd[3] * sd[2] * sd[1];
    UINT64 idx = 0;
    for (UINT64 i0 = 0; i0 < tgt[0]; i0++)
    for (UINT64 i1 = 0; i1 < tgt[1]; i1++)
    for (UINT64 i2 = 0; i2 < tgt[2]; i2++)
    for (UINT64 i3 = 0; i3 < tgt[3]; i3++, idx++) {
        UINT64 si = (i0 % sd[0]) * ss[0] + (i1 % sd[1]) * ss[1] + (i2 % sd[2]) * ss[2] + (i3 % sd[3]) * ss[3];
        e.data[idx] = sp[si];
    }
    e.v.res = NULL; e.v.offset = 0;
    e.v.nd = 4;
    for (int d = 0; d < 4; d++) e.v.dims[d] = tgt[d];
    UINT64 s = 1;
    for (int d = 3; d >= 0; d--) { e.v.strides[d] = s; s *= tgt[d]; }
    e.v.contig = true;
    e.v.bytes = total * 4;
    e.v.expanded = 1;
    /* 分配权重池存储 */
    e.v.res = c->wbuf;
    e.v.offset = align256(c->wbuf_used);
    c->wbuf_used = e.v.offset + e.v.bytes;
    if (c->graph_mode) e.v.owned = 1;
    /* emit 期惰性新建的副本可能超出步骤4预算：越界必须干净失败（回退 CPU），
       否则 upload 阶段 memcpy 会写穿 wstage */
    if (c->wbuf_total && c->wbuf_used > c->wbuf_total) {
        derr("wbuf overflow (late exp, used=%I64u total=%I64u)", c->wbuf_used, c->wbuf_total);
        e.v.res = NULL;
        return NULL;
    }
    c->n_exp++;
    /* graph 模式：槽在 emit 真正引用时惰性分配（见 emit_binary），
     * 避免预扫描创建但未被 emit 使用的副本占空槽（CompileGraph 后绑定会报 unbound） */
    return &e;
}

static bool emit_binary(YDml* c, DML_OPERATOR_TYPE type, YGraph* g,
                        int via, int vib, int ovi,
                        const VLayout& a, const VLayout& b, VLayout& out,
                        int force_u32 = 0)
{
    const VLayout* pa_ = &a;
    const VLayout* pb_ = &b;
    TDescRef ta, tb, to;
    vl_desc(a, ta, 4); vl_desc(b, tb, 4); vl_desc(out, to, 4);
    if (force_u32) {   /* 整数算术（索引/形状链）：两端与输出都按 UINT32 描述 */
        ta.b.DataType = DML_TENSOR_DATA_TYPE_UINT32;
        tb.b.DataType = DML_TENSOR_DATA_TYPE_UINT32;
        to.b.DataType = DML_TENSOR_DATA_TYPE_UINT32;
    }
    /* 广播检测：不匹配则尝试展开 const 操作数 */
    for (int i = 0; i < 4; i++) {
        UINT64 x = ta.sz[i], y = tb.sz[i];
        if (x == y) continue;
        if (x != 1 && y != 1) {
            derr("emit_binary: broadcast mismatch dim%d: %I64u vs %I64u", i, x, y);
            return false;
        }
    }
    if (memcmp(ta.sz, tb.sz, sizeof(ta.sz)) != 0) {
        /* 需要广播：目标形状 = 逐维 max；const 操作数用展开副本 */
        UINT64 tgt[4];
        for (int i = 0; i < 4; i++) tgt[i] = ta.sz[i] > tb.sz[i] ? ta.sz[i] : tb.sz[i];
        /* 注意：必须写到 pa_/pb_（绑定用的那两个），写成本地 pa/pb 会导致
           "张量描述用展开副本、绑定却用原始 4 字节常量" —— DML 报
           SizeInBytes is too small: 4 provided, but N expected */
        bool ok = true;
        if (ta.sz[0] != tb.sz[0] || ta.sz[1] != tb.sz[1] ||
            ta.sz[2] != tb.sz[2] || ta.sz[3] != tb.sz[3]) {
            if (g->values[via].is_const) {
                ExpVal* e = find_or_create_exp(c, g, via, tgt);
                if (!e) ok = false; else pa_ = &e->v;
            }
            if (ok && g->values[vib].is_const) {
                ExpVal* e = find_or_create_exp(c, g, vib, tgt);
                if (!e) ok = false; else pb_ = &e->v;
            }
            if (ok && (g->values[via].is_const || g->values[vib].is_const)) {
                /* 源操作数可能原本未分配 —— 现在不需要了 */
            }
            if (!ok) {
                derr("emit_binary: runtime broadcast unsupported (op%d) A=%s B=%s",
                     c->n_ops, g->values[via].name, g->values[vib].name);
                return false;
            }
            vl_desc(*pa_, ta, 4);
            vl_desc(*pb_, tb, 4);
            vl_desc(out, to, 4);
        }
    }
    /* 形状诊断：广播合法性 + 输出形状匹配（DML 会严格校验） */
    for (int i = 0; i < 4; i++) {
        UINT64 x = ta.sz[i], y = tb.sz[i], o = to.sz[i];
        UINT64 bc = (x == y) ? x : ((x == 1) ? y : ((y == 1) ? x : 0));
        if (!bc) {
            derr("emit_binary: broadcast mismatch dim%d: %I64u vs %I64u", i, x, y);
            return false;
        }
        if (o != bc) {
            derr("emit_binary: out dim%d=%I64u != broadcast %I64u (a=%I64u b=%I64u)", i, o, bc, x, y);
            return false;
        }
    }
    DML_TENSOR_DESC da = ta.d, db = tb.d, dno = to.d;
    VLayout ins[2] = { *pa_, *pb_ };
    /* exp 副本替换后的操作数：惰性分配图输入槽 + 登记（graph 模式） */
    int bvis[2];
    if (pa_ == &a) {
        bvis[0] = via;
    } else {
        ExpVal* ev = (ExpVal*)((char*)pa_ - offsetof(ExpVal, v));
        if (ev->gslot < 0) ev->gslot = vprod_slot_of(c, ev->v);
        bvis[0] = -1;
    }
    if (pb_ == &b) {
        bvis[1] = vib;
    } else {
        ExpVal* ev = (ExpVal*)((char*)pb_ - offsetof(ExpVal, v));
        if (ev->gslot < 0) ev->gslot = vprod_slot_of(c, ev->v);
        bvis[1] = -1;
    }
    switch (type) {
    case DML_OPERATOR_ELEMENT_WISE_ADD: {
        DML_ELEMENT_WISE_ADD_OPERATOR_DESC d = { &da, &db, &dno };
        DML_OPERATOR_DESC od = { type, &d };
        return emit_op(c, od, ins, bvis, 2, &out, ovi, 1); }
    case DML_OPERATOR_ELEMENT_WISE_SUBTRACT: {
        DML_ELEMENT_WISE_SUBTRACT_OPERATOR_DESC d = { &da, &db, &dno };
        DML_OPERATOR_DESC od = { type, &d };
        return emit_op(c, od, ins, bvis, 2, &out, ovi, 1); }
    case DML_OPERATOR_ELEMENT_WISE_MULTIPLY: {
        DML_ELEMENT_WISE_MULTIPLY_OPERATOR_DESC d = { &da, &db, &dno };
        DML_OPERATOR_DESC od = { type, &d };
        static int dbg_mul = -1;
        if (dbg_mul < 0) { const char* e = getenv("YDML_DBGMUL"); dbg_mul = (e && e[0]) ? 1 : 0; }
        if (dbg_mul && c->n_ops >= 130 && c->n_ops <= 140) {
            dump_desc("mulA", ta); dump_desc("mulB", tb); dump_desc("mulO", to);
        }
        bool r = emit_op(c, od, ins, bvis, 2, &out, ovi, 1);
        if (!r && dbg_mul) printf("  ^ failed at op%d\n", c->n_ops), (void)0;
        return r; }
    case DML_OPERATOR_ELEMENT_WISE_DIVIDE: {
        DML_ELEMENT_WISE_DIVIDE_OPERATOR_DESC d = { &da, &db, &dno };
        DML_OPERATOR_DESC od = { type, &d };
        return emit_op(c, od, ins, bvis, 2, &out, ovi, 1); }
    default:
        derr("bad binary type");
        return false;
    }
}


/* ================= misc ================= */

static UINT64 g_fail_bytes = 0; static int g_fail_ht = -1; static HRESULT g_fail_hr = 0;
static ID3D12Resource* make_buf(ID3D12Device* d3d, UINT64 bytes,
                                D3D12_HEAP_TYPE ht, D3D12_RESOURCE_STATES st)
{
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = (bytes + 255) / 256 * 256;
    rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    /* DirectML 把所有绑定的缓冲区当 UAV 访问：DEFAULT 堆必须带 ALLOW_UNORDERED_ACCESS，
       否则 Intel Arc 驱动直接 TDR -> DXGI_ERROR_DEVICE_REMOVED(0x887A0005)。
       UPLOAD/READBACK 堆不支持 UAV，保持 NONE。 */
    rd.Flags = (ht == D3D12_HEAP_TYPE_DEFAULT) ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                                                : D3D12_RESOURCE_FLAG_NONE;
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = ht;
    ID3D12Resource* r = NULL;
    { HRESULT _hr = d3d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, NULL,
                                            IID_PPV_ARGS(&r));
      if (FAILED(_hr)) { g_fail_bytes = bytes; g_fail_ht = (int)ht; g_fail_hr = _hr; return NULL; } }
    return r;
}

static void ytrace2(const char* msg);   /* fwd decl: defined later, used by submit_flush */
static bool submit_wait(YDml* c)
{
    /* 开始一次提交：拿全新 allocator+list（open 可录制；此驱动上长生命周期列表会失效）。
     * 调用方录制到 c->pending_list，最后必须 submit_flush 提交并等待。 */
    ID3D12CommandAllocator* al = NULL;
    ID3D12GraphicsCommandList* l = NULL;
    if (FAILED(c->d3d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&al))) ||
        FAILED(c->d3d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, al, NULL, IID_PPV_ARGS(&l)))) {
        derr("fresh list create fail");
        return false;
    }
    /* mini_graph 实测：Arc 驱动上新建 list 需先 Close 再 Reset 才能正确录制 dispatch */
    l->Close();
    if (FAILED(l->Reset(al, NULL))) { derr("fresh list reset fail"); l->Release(); al->Release(); return false; }
    c->pending_list = l;      /* open 状态，供调用方录制 */
    c->pending_alloc = al;
    return true;
}

/* 空 list 探测：创建 fresh allocator+list 立即 Close，验证录制通道是否健康 */
static void probe_list_close(YDml* c, const char* tag)
{
    ID3D12CommandAllocator* al = NULL;
    ID3D12GraphicsCommandList* l = NULL;
    if (FAILED(c->d3d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&al))) ||
        FAILED(c->d3d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, al, NULL, IID_PPV_ARGS(&l)))) {
        printf("[probe] %s create fail\n", tag); (void)0;
        if (al) al->Release();
        return;
    }
    ID3D12DescriptorHeap* heaps[1] = { c->heap };
    l->SetDescriptorHeaps(1, heaps);
    HRESULT h = l->Close();
    printf("[probe] %s close=0x%08lX removed=0x%08lX\n", tag, (unsigned long)h,
           (unsigned long)c->dml->GetDeviceRemovedReason());
    (void)0;
    l->Release();
    al->Release();
}

/* D3D12 InfoQueue 诊断 dump（Close E_FAIL 时抓真实原因） */
static void dump_infoq(YDml* c)
{
    if (c->dml) {
        printf("[diag] dml removed reason=0x%08lX\n",
               (unsigned long)c->dml->GetDeviceRemovedReason());
    }
    ID3D12Device* d3d = c->d3d;
    ID3D12InfoQueue* q = NULL;
    if (SUCCEEDED(d3d->QueryInterface(IID_PPV_ARGS(&q)))) {
        UINT64 n = q->GetNumStoredMessages();
        for (UINT64 i = 0; i < n && i < 24; i++) {
            SIZE_T len = 0;
            if (SUCCEEDED(q->GetMessageA(i, NULL, &len)) && len) {
                D3D12_MESSAGE* m = (D3D12_MESSAGE*)malloc(len);
                if (m && SUCCEEDED(q->GetMessageA(i, m, &len))) {
                    int cl = (int)(m->DescriptionByteLength > 300 ? 300 : m->DescriptionByteLength);
                    printf("[infoq] %.*s\n", cl, m->pDescription);
                }
                free(m);
            }
        }
        q->Release();
    } else {
        printf("[infoq] unavailable\n");
    }
    (void)0;
}

/* 提交 pending_list 并等待完成 */
static bool submit_flush(YDml* c)
{
    ID3D12GraphicsCommandList* l = c->pending_list;
    if (!l) { derr("no pending list"); return false; }
    HRESULT hcc = l->Close();
    if (FAILED(hcc)) {
        derr("list close [%s] hr=0x%08lX", g_cur_node, (unsigned long)hcc);
        dump_infoq(c);
        return false;
    }
    ID3D12CommandList* ls[] = { l };
    c->queue->ExecuteCommandLists(1, ls);
    c->fval++;
    c->fence->SetEventOnCompletion(c->fval, c->ev);
    c->queue->Signal(c->fence, c->fval);
    if (WaitForSingleObject(c->ev, 3000) != WAIT_OBJECT_0) {
        c->fatal = 1;
        { char yfb[192]; _snprintf(yfb,192,"TIMEOUT node=%s ops=%d fval=%llu\r\n",
              g_cur_node, c->n_ops, (unsigned long long)c->fval); ytrace2(yfb); }
        derr("gpu wait timeout node=%s", g_cur_node);
        return false;
    }
    l->Release();
    c->pending_alloc->Release();
    c->pending_list = NULL;
    c->pending_alloc = NULL;
    c->cl_dirty = 0;
    return true;
}

static int read_const_ints(YGraph* g, int vi, int* out, int maxn)
{
    const YTensor& t = g->values[vi].t;
    if (!t.data || t.numel <= 0) return 0;
    int n = t.numel < maxn ? t.numel : maxn;
    for (int i = 0; i < n; i++) {
        switch (t.dtype) {
        case YT_I64: out[i] = (int)((const int64_t*)t.data)[i]; break;
        case YT_I32: out[i] = ((const int*)t.data)[i]; break;
        case YT_F32: out[i] = (int)((const float*)t.data)[i]; break;
        default: return 0;
        }
    }
    return n;
}

/* 权重上传（分块，32 位宿主友好）：
 * - 不分配整块 CPU 镜像（yolo11m 的 wbuf 达 116MB，32 位 e.exe 里 malloc 会失败）；
 * - 每块 8MB 暂存：先清零，再把与 [off,off+k) 有重叠的每个权重张量按段拷进去；
 * - 每块独立 submit_wait → CopyBufferRegion → submit_flush。
 *   （同一片 list 内复用暂存会让两次拷贝读到同一份后写数据，必须逐块等待） */
static bool upload_weights(YDml* c, YGraph* g)
{
    if (c->wbuf_used == 0) return true;
    static int nomap = -1;
    if (nomap < 0) { const char* e = getenv("YDML_NOMAP"); nomap = (e && e[0]) ? 1 : 0; }
    if (nomap) {
        if (!submit_wait(c)) return false;
        ID3D12GraphicsCommandList* ucl = c->pending_list;
        transition(ucl, c->wbuf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        transition(ucl, c->wbuf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        return submit_flush(c);
    }

    /* int64 常量（形状/索引/axes）在 GPU 上按 UINT32 承载：DML 没有 I64，索引类算子只认
     * UINT32。这里在分块上传前先把它们逐个元素转成 uint32，循环里改用转换后的指针。
     * 只转常量：运行时产生的 int 值由各自算子直接写 UINT32 布局。 */
    unsigned char** conv = (unsigned char**)calloc((size_t)g->n_values, sizeof(void*));
    int n_conv = 0;
    if (conv) {
        for (int i = 0; i < g->n_values; i++) {
            const YTensor& t = g->values[i].t;
            if (!t.data || t.numel <= 0) continue;
            if (t.dtype != YT_I64 && t.dtype != YT_I32) continue;
            if (c->val[i].res != c->wbuf) continue;
            unsigned char* buf = (unsigned char*)malloc((size_t)t.numel * 4);
            if (!buf) continue;
            if (t.dtype == YT_I64) {
                const long long* p64 = (const long long*)t.data;
                unsigned int* p32 = (unsigned int*)buf;
                for (int q = 0; q < t.numel; q++) p32[q] = (unsigned int)p64[q];
            } else {
                memcpy(buf, t.data, (size_t)t.numel * 4);
            }
            conv[i] = buf; n_conv++;
        }
    }

    UINT64 limit = c->wbuf_used;
    if (limit > c->wbuf_total) limit = c->wbuf_total;
    UINT64 stage = c->stage_bytes ? c->stage_bytes : (8ull << 20);
    D3D12_RANGE zr = { 0, 0 };
    int chunks = 0;
    for (UINT64 off = 0; off < limit; ) {
        UINT64 k = limit - off;
        if (k > stage) { k = stage & ~255ull; if (!k) k = stage; }

        void* m = NULL;
        if (FAILED(c->wstage->Map(0, &zr, &m))) { derr("wstage map"); return false; }
        memset(m, 0, (size_t)k);

        for (int pass = 0; pass < 2; pass++) {
            int n = (pass == 0) ? g->n_values : c->n_exp;
            for (int i = 0; i < n; i++) {
                VLayout* v; const void* src; UINT64 nb;
                if (pass == 0) {
                    v = &c->val[i];
                    if (v->res != c->wbuf || !g->values[i].t.data || g->values[i].t.numel <= 0) continue;
                    src = g->values[i].t.data;
                    nb = (UINT64)g->values[i].t.numel * 4;
                    if (conv && conv[i]) src = conv[i];   /* int64 → uint32 */
                } else {
                    v = &c->exp[i].v;
                    if (v->res != c->wbuf || !c->exp[i].data) continue;
                    src = c->exp[i].data;
                    nb = v->bytes;
                }
                if (v->offset >= limit) continue;
                if (v->offset + nb > limit) nb = limit - v->offset;
                UINT64 a = v->offset, b = v->offset + nb;              /* 条目区间 */
                UINT64 c0 = off, c1 = off + k;                        /* 本块区间 */
                if (b <= c0 || a >= c1) continue;
                UINT64 st = (a > c0) ? a : c0;
                UINT64 en = (b < c1) ? b : c1;
                memcpy((char*)m + (st - off), (const char*)src + (st - a), (size_t)(en - st));
            }
        }
        c->wstage->Unmap(0, NULL);

        if (!submit_wait(c)) return false;
        ID3D12GraphicsCommandList* ucl = c->pending_list;
        transition(ucl, c->wbuf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        ucl->CopyBufferRegion(c->wbuf, off, c->wstage, 0, k);
        transition(ucl, c->wbuf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (!submit_flush(c)) return false;
        off += k; chunks++;
    }
    if (conv) {
        for (int i = 0; i < g->n_values; i++) if (conv[i]) free(conv[i]);
        free(conv);
    }
    { char _m[192]; _snprintf(_m, 191, "[up] chunks=%d conv_i64=%d stage=%lluKB wbuf_used=%llu\r\n",
                              chunks, n_conv, (unsigned long long)(stage >> 10),
                              (unsigned long long)c->wbuf_used); dtrace(_m); }
    return true;
}

/* ================= op compile pass ================= */

static bool compile_ops(YDml* c, YGraph* g, bool& wup)
{
    for (int i = 0; i < g->n_nodes; i++) {
        YMNode* nd = &g->nodes[i];
        if (!nd->op[0]) continue;                 /* folded away (fused silu) */
        if (getenv("YDML_TRACE")) {
            char nb[96];
            _snprintf(nb, sizeof(nb) - 1, "[node] i=%d op=%s\r\n", i, nd->op);
            dtrace(nb);
        }
        if (nd->out_idx[0] < 0 || nd->out_idx[0] >= g->n_values) continue;  /* 无输出节点 */
        _snprintf(g_cur_node, sizeof(g_cur_node) - 1, "#%d %s out=%s", i, nd->op,
                  g->values[nd->out_idx[0]].name);
        int ovi = nd->out_idx[0];

        /* ---- no-op nodes: views / aliases ---- */
        if (c->alias[ovi] == -3) {
            int src = nd->in_idx[0];
            if (!ensure_alloc_any(c, g, src, wup)) return false;
            if (c->graph_mode) {
                /* 物化为 identity 拷贝：strided 视图读 -> packed 写。
                 * 图边两端允许 dims 不同，但 TotalTensorSizeInBytes 必须一致；
                 * 转置视图 span == numel 恰好满足。 */
                VLayout srcv = c->val[src];
                TDescRef ti;
                vl_desc(c->val[ovi], ti);          /* strided 视图 desc（步骤2已设） */
                vl_from_tensor(c->val[ovi], g->values[ovi].t);   /* 重置为 packed */
                if (!ensure_alloc_any(c, g, ovi, wup)) return false;
                TDescRef to;
                vl_desc(c->val[ovi], to);
                DML_TENSOR_DESC din = ti.d, dout = to.d;
                DML_ELEMENT_WISE_IDENTITY_OPERATOR_DESC idd = { &din, &dout, NULL };
                DML_OPERATOR_DESC od = { DML_OPERATOR_ELEMENT_WISE_IDENTITY, &idd };
                int tvis[1] = { src };
                if (!emit_op(c, od, &srcv, tvis, 1, &c->val[ovi], ovi, 1)) return false;
                continue;
            }
            c->val[ovi].res = c->val[src].res;
            c->val[ovi].offset = c->val[src].offset;
            continue;
        }
        if (c->alias[ovi] >= 0) {
            int src = c->alias[ovi];
            if (!ensure_alloc_any(c, g, src, wup)) return false;
            c->val[ovi].res = c->val[src].res;
            c->val[ovi].offset = c->val[src].offset;
            continue;
        }

        if (!strcmp(nd->op, "Conv")) {
            int ivi = nd->in_idx[0], wvi = nd->in_idx[1], bvi = nd->in_idx[2];
            const YTensor& wt = g->values[wvi].t;
            if (wt.dtype != YT_F32 || wt.ndim != 4) { derr("conv weight"); return false; }

            VLayout& w = c->val[wvi];
            if (!w.res) {
                w.res = c->wbuf;
                w.offset = align256(c->wbuf_used);
                c->wbuf_used = w.offset + w.bytes;
                if (c->graph_mode) w.owned = 1;
                wup = true;
            }
            bool has_bias = (bvi >= 0 && g->values[bvi].t.numel > 0);
            if (has_bias) {
                VLayout& b = c->val[bvi];
                if (!b.res) {
                    b.res = c->wbuf;
                    b.offset = align256(c->wbuf_used);
                    c->wbuf_used = b.offset + b.bytes;
                    if (c->graph_mode) b.owned = 1;
                    wup = true;
                }
            }

            if (!ensure_alloc_any(c, g, ivi, wup)) return false;
            VLayout xin = c->val[ivi];
            if (nd->in_act) {
                VLayout sig, xs;
                internal_from(c, sig, g->values[ivi].t);
                internal_from(c, xs,  g->values[ivi].t);
                if (!emit_sigmoid(c, xin, ivi, sig, -1)) return false;
                if (!emit_binary(c, DML_OPERATOR_ELEMENT_WISE_MULTIPLY, g, ivi, -1, -1, xin, sig, xs)) return false;
                xin = xs;
            }

            const YTensor& ot = g->values[ovi].t;
            VLayout raw;
            if (nd->epi) {
                if (!ensure_alloc_any(c, g, ovi, wup)) return false;
                internal_from(c, raw, ot);
            } else {
                if (!ensure_alloc_any(c, g, ovi, wup)) return false;
                raw = c->val[ovi];
            }

            TDescRef tx, tw, tb, ty;
            vl_desc(xin, tx);
            vl_desc(c->val[wvi], tw);
            vl_desc(raw, ty);
            DML_TENSOR_DESC din = tx.d, dfil = tw.d, dout = ty.d, dbias = {};
            if (has_bias) { bias_desc(c->val[bvi], tb); dbias = tb.d; }
            {
                const char* nm[3] = { "in", "filter", "out" };
                TDescRef* rf[3] = { &tx, &tw, &ty };
                for (int q = 0; q < 3; q++) {
                    if (y_verbose()) printf("[dml-desc] %-6s nd=%u sz=[%u,%u,%u,%u] sd=[%u,%u,%u,%u] total=%llu strides=%s\n",
                           nm[q], (unsigned)rf[q]->b.DimensionCount,
                           rf[q]->sz[0], rf[q]->sz[1], rf[q]->sz[2], rf[q]->sz[3],
                           rf[q]->sd[0], rf[q]->sd[1], rf[q]->sd[2], rf[q]->sd[3],
                           (unsigned long long)rf[q]->b.TotalTensorSizeInBytes,
                           rf[q]->b.Strides ? "给定" : "NULL");
                }
            }
            /* 注意：DML_CONVOLUTION 的 DimensionCount 是"空间维数"(1..3)，2D 卷积填 2，
               不是张量秩；各数组也只描述空间维。填 4 会被 DML 以 E_INVALIDARG 拒绝 */
            UINT st2[2] = { (UINT)nd->stride[0], (UINT)nd->stride[1] };
            UINT di2[2] = { (UINT)nd->dil[0],    (UINT)nd->dil[1] };
            UINT sp2[2] = { (UINT)nd->pads[0],   (UINT)nd->pads[1] };
            UINT ep2[2] = { (UINT)nd->pads[2],   (UINT)nd->pads[3] };
            UINT op2[2] = { 0, 0 };
            DML_CONVOLUTION_OPERATOR_DESC cd = {
                &din, &dfil, has_bias ? &dbias : NULL, &dout,
                DML_CONVOLUTION_MODE_CROSS_CORRELATION, DML_CONVOLUTION_DIRECTION_FORWARD,
                2, st2, di2, sp2, ep2, op2, (UINT)nd->group, NULL
            };
            if (y_verbose()) printf("[conv] in=[%u,%u,%u,%u] w=[%u,%u,%u,%u] out=[%u,%u,%u,%u] g=%u st=%u,%u k=%ux%u pad=%u,%u/%u,%u bias=%d\n",
                   (unsigned)tx.sz[0],(unsigned)tx.sz[1],(unsigned)tx.sz[2],(unsigned)tx.sz[3],
                   (unsigned)tw.sz[0],(unsigned)tw.sz[1],(unsigned)tw.sz[2],(unsigned)tw.sz[3],
                   (unsigned)ty.sz[0],(unsigned)ty.sz[1],(unsigned)ty.sz[2],(unsigned)ty.sz[3],
                   (unsigned)nd->group, st2[0], st2[1], nd->kernel[0], nd->kernel[1],
                   sp2[0], sp2[1], ep2[0], ep2[1], (int)has_bias);
            (void)0;
            DML_OPERATOR_DESC od = { DML_OPERATOR_CONVOLUTION, &cd };
            VLayout ins[3];
            ins[0] = xin; ins[1] = c->val[wvi];
            /* DML_CONVOLUTION 固定 3 个输入槽（输入/卷积核/偏置）：无 bias 时第 3 槽
               也必须占位（绑定为 NONE），否则 DML 报 "expected 3 bindings but 0 were provided" */
            memset(&ins[2], 0, sizeof(ins[2]));
            int n_in = 3;
            if (has_bias) ins[2] = c->val[bvi];
            {
                int cvis[3] = { -1, wvi, has_bias ? bvi : -1 };
                /* in_act 时 xin 是 internal（xs），否则是 val[ivi] */
                if (!nd->in_act) cvis[0] = ivi;
                if (!emit_op(c, od, ins, cvis, n_in, &raw, nd->epi ? -1 : ovi, 1)) return false;
            }

            if (nd->epi) {
                VLayout sig;
                internal_from(c, sig, ot);
                if (!emit_sigmoid(c, raw, -1, sig, -1)) return false;
                if (!emit_binary(c, DML_OPERATOR_ELEMENT_WISE_MULTIPLY, g, -1, -1, ovi, raw, sig, c->val[ovi])) return false;
            }
            continue;
        }

        if (!strcmp(nd->op, "Silu") || !strcmp(nd->op, "Sigmoid")) {
            int ivi = nd->in_idx[0];
            if (!ensure_alloc_any(c, g, ivi, wup)) return false;
            if (!ensure_alloc_any(c, g, ovi, wup)) return false;
            VLayout in = c->val[ivi];
            VLayout& o = c->val[ovi];
            if (!strcmp(nd->op, "Sigmoid")) {
                if (!emit_sigmoid(c, in, ivi, o, ovi)) return false;
            } else {
                VLayout sig;
                internal_from(c, sig, g->values[ovi].t);
                if (!emit_sigmoid(c, in, ivi, sig, -1)) return false;
                if (!emit_binary(c, DML_OPERATOR_ELEMENT_WISE_MULTIPLY, g, ivi, -1, ovi, in, sig, o)) return false;
            }
            continue;
        }

        if (!strcmp(nd->op, "Add") || !strcmp(nd->op, "Sub") ||
            !strcmp(nd->op, "Mul") || !strcmp(nd->op, "Div")) {
            int via = nd->in_idx[0], vib = nd->in_idx[1];
            int is_int = (g->values[via].t.dtype != YT_F32 || g->values[vib].t.dtype != YT_F32);
            if (is_int && !strcmp(nd->op, "Div")) {
                /* DML 没有整数除法。索引链上的 Div 都是「算 stride / 归一化坐标」这类
                 * 小整数运算（|x| < 2^24 时 float 精确），走 u32→f32 DIV→u32。 */
                /* 某一侧可能是「无缓冲的空布局」（常量没被折叠、也没分配）：当作
                 * 标量常量从 host 数据里取值重建一个 1x1x1x1 常量。 */
                {
                    int side[2] = { via, vib };
                    for (int k = 0; k < 2; k++) {
                        VLayout& v = c->val[side[k]];
                        if (v.res && v.bytes) continue;
                        const YTensor& t = g->values[side[k]].t;
                        if (!t.data || t.numel <= 0) {
                            derr("int div: side%d empty (no data, numel=%d)", k, t.numel);
                            return false;
                        }
                        float sc = 1.0f;
                        if (t.dtype == YT_I64) sc = (float)((const long long*)t.data)[0];
                        else                   sc = ((const float*)t.data)[0];
                        UINT64 d4[4] = { 1, 1, 1, 1 };
                        VLayout* cv = add_host_const(c, d4, &sc);
                        if (!cv) return false;
                        v = *cv;
                    }
                }
                VLayout& va = c->val[via];
                VLayout& vb = c->val[vib];
                TDescRef sa0, sb0;
                vl_desc(va, sa0, 4); vl_desc(vb, sb0, 4);
                /* CAST 不支持广播：临时缓冲必须用各自原形状；DIV 侧交给 DML 广播 */
                UINT64 ga[4], gb[4], gg[4];
                for (int d = 0; d < 4; d++) {
                    ga[d] = sa0.sz[d]; gb[d] = sb0.sz[d];
                    gg[d] = sa0.sz[d] > sb0.sz[d] ? sa0.sz[d] : sb0.sz[d];
                }
                VLayout fa, fb, fo;
                if (!alloc_act4(c, ga[0], ga[1], ga[2], ga[3], &fa)) return false;
                if (!alloc_act4(c, gb[0], gb[1], gb[2], gb[3], &fb)) return false;
                if (!alloc_act4(c, gg[0], gg[1], gg[2], gg[3], &fo)) return false;
                int one[1] = { -1 };
                /* a,b: UINT32(原形) -> F32(目标形) */
                struct { VLayout src; TDescRef s, t; } st[2];
                st[0].src = va; st[1].src = vb;

                VLayout* f2[2] = { &fa, &fb };
                int sv[2] = { via, vib };
                for (int k = 0; k < 2; k++) {
                    vl_desc(st[k].src, st[k].s, 4);
                    /* CAST 的源必须按"实际存储"描述，不能用 dt 之外的假设：
                     *   dt=1 -> 缓冲里是 UINT32 位模式（TopK/Tile 出来的索引）
                     *   dt=0 -> 缓冲里是 FLOAT32（add_host_const 上传的常量就是这样，
                     *           26n 的除数 80 实测 [div-cast] k=1 dt=0 bytes=4）
                     * 以前无条件按 UINT32 读，把 80.0f 的位模式 0x42A00000 当成
                     * 1115684864 → a/1.1e9 得 0 → 整数除法全 0 → 下游 GatherElements
                     * 索引全 0 → 框坐标全部等于第 0 个锚点。 */
                    st[k].s.b.DataType = st[k].src.dt ? DML_TENSOR_DATA_TYPE_UINT32
                                                      : DML_TENSOR_DATA_TYPE_FLOAT32;
                    vl_desc(*f2[k], st[k].t);
                    if (getenv("YDML_DIV_DBG")) {
                        const DML_BUFFER_BINDING* sb = (const DML_BUFFER_BINDING*)st[k].s.d.Desc;
                        (void)sb;
                        printf("[div-cast] k=%d src.res=%p off=%llu bytes=%llu dt=%d "
                               "src_sz=%u,%u,%u,%u src_sd=%u,%u,%u,%u tsz=%llu "
                               "dst_sz=%u,%u,%u,%u dst_sd=%u,%u,%u,%u tts=%llu\n",
                               k, (void*)st[k].src.res, (unsigned long long)st[k].src.offset,
                               (unsigned long long)st[k].src.bytes, st[k].src.dt,
                               st[k].s.sz[0], st[k].s.sz[1], st[k].s.sz[2], st[k].s.sz[3],
                               st[k].s.sd[0], st[k].s.sd[1], st[k].s.sd[2], st[k].s.sd[3],
                               (unsigned long long)st[k].s.b.TotalTensorSizeInBytes,
                               st[k].t.sz[0], st[k].t.sz[1], st[k].t.sz[2], st[k].t.sz[3],
                               st[k].t.sd[0], st[k].t.sd[1], st[k].t.sd[2], st[k].t.sd[3],
                               (unsigned long long)st[k].t.b.TotalTensorSizeInBytes);
                        (void)0;
                    }
                    DML_CAST_OPERATOR_DESC cd = { &st[k].s.d, &st[k].t.d };
                    DML_OPERATOR_DESC cod = { DML_OPERATOR_CAST, &cd };
                    if (!emit_op(c, cod, &st[k].src, &sv[k], 1, f2[k], -1, 1)) return false;
                }
                /* DirectML 不做隐式广播：形状不同的一侧先用 TILE 铺到 gg */
                VLayout fa2, fb2;
                VLayout* pa2 = &fa;
                VLayout* pb2 = &fb;
                int same_a = 1, same_b = 1;
                for (int d = 0; d < 4; d++) { if (ga[d] != gg[d]) same_a = 0; if (gb[d] != gg[d]) same_b = 0; }
                if (!same_a) {
                    if (!alloc_act4(c, gg[0], gg[1], gg[2], gg[3], &fa2)) return false;
                }
                if (!same_b) {
                    if (!alloc_act4(c, gg[0], gg[1], gg[2], gg[3], &fb2)) return false;
                }
                if (!same_a || !same_b) {
                    VLayout* src[2] = { &fa, &fb };
                    VLayout* dst[2] = { &fa2, &fb2 };
                    UINT64* gsrc[2] = { ga, gb };
                    int need[2] = { !same_a, !same_b };
                    for (int k = 0; k < 2; k++) {
                        if (!need[k]) continue;
                        UINT rp[4] = { 1, 1, 1, 1 };
                        for (int d = 0; d < 4; d++) {
                            if (gsrc[k][d] == gg[d]) { rp[d] = 1; continue; }
                            if (gsrc[k][d] != 1) {
                                derr("int div: dim%d %llu -> %llu not broadcastable", d,
                                     (unsigned long long)gsrc[k][d], (unsigned long long)gg[d]);
                                return false;
                            }
                            rp[d] = (UINT)gg[d];
                        }
                        TDescRef s0, s1;
                        vl_desc(*src[k], s0); vl_desc(*dst[k], s1);
                        DML_TILE_OPERATOR_DESC td = { &s0.d, &s1.d, 4, rp };
                        DML_OPERATOR_DESC tod = { DML_OPERATOR_TILE, &td };
                        if (!emit_op(c, tod, src[k], one, 1, dst[k], -1, 1)) return false;
                        if (k == 0) pa2 = &fa2; else pb2 = &fb2;
                    }
                }
                TDescRef da, db, dq;
                vl_desc(*pa2, da); vl_desc(*pb2, db); vl_desc(fo, dq);
                DML_ELEMENT_WISE_DIVIDE_OPERATOR_DESC dv = { &da.d, &db.d, &dq.d };
                DML_OPERATOR_DESC dod = { DML_OPERATOR_ELEMENT_WISE_DIVIDE, &dv };
                {
                    /* DIVIDE 是二元算子：必须把除数也绑进去。只传 1 个输入时
                     * DML 会判定 prepared binding 数与算子定义不符，直接移除设备
                     * （0x887A0005），之后整图 dispatch 全成空操作、输出全 0。 */
                    VLayout dv2[2]; dv2[0] = *pa2; dv2[1] = *pb2;
                    int bv2[2] = { -1, -1 };
                    if (!emit_op(c, dod, dv2, bv2, 2, &fo, -1, 1)) return false;
                }
                /* F32 -> UINT32 写回输出。c->val[ovi] 可能是引擎没推形状的中间值
                 * （26n 的 /model.23/Add_2_output_0 就是），res 为空会让 DML 移除设备。 */
                {
                    bool wu = false;
                    if (!ensure_in_layout(c, g, ovi, wu, "int-div-out")) return false;
                }
                TDescRef so;
                vl_desc(c->val[ovi], so, 4);
                so.b.DataType = DML_TENSOR_DATA_TYPE_UINT32;
                TDescRef fo2; vl_desc(fo, fo2);
                /* 形状按 fo 对齐（输出的真实形状可能比 gg 少一维；CAST 不做广播） */
                so.b.DimensionCount = fo2.b.DimensionCount;
                for (int d = 0; d < 4; d++) { so.sz[d] = fo2.sz[d]; so.sd[d] = fo2.sd[d]; }
                so.b.Sizes = so.sz;
                so.b.Strides = fo2.b.Strides ? so.sd : NULL;
                /* TotalTensorSizeInBytes 必须跟形状/类型一致：探针实测填 0 或与
                 * Sizes 不匹配一律 E_INVALIDARG（test_intops：desc4 里少填这一项时
                 * 连 f32->f32 都建不起来）。 */
                so.b.TotalTensorSizeInBytes = fo2.b.TotalTensorSizeInBytes;
                DML_CAST_OPERATOR_DESC cd2 = { &fo2.d, &so.d };
                DML_OPERATOR_DESC cod2 = { DML_OPERATOR_CAST, &cd2 };
                if (!emit_op(c, cod2, &fo, one, 1, &c->val[ovi], ovi, 1)) return false;
                continue;
            }
            if (!ensure_in_layout(c, g, via, wup, "binop-a") ||
                !ensure_in_layout(c, g, vib, wup, "binop-b") ||
                !ensure_alloc_any(c, g, ovi, wup)) return false;
            if (is_int) c->val[ovi].dt = 1;   /* 索引算术结果继续按整数承载 */
            DML_OPERATOR_TYPE ty =
                !strcmp(nd->op, "Add") ? DML_OPERATOR_ELEMENT_WISE_ADD :
                !strcmp(nd->op, "Sub") ? DML_OPERATOR_ELEMENT_WISE_SUBTRACT :
                !strcmp(nd->op, "Mul") ? DML_OPERATOR_ELEMENT_WISE_MULTIPLY :
                                         DML_OPERATOR_ELEMENT_WISE_DIVIDE;
            if (!emit_binary(c, ty, g, via, vib, ovi, c->val[via], c->val[vib], c->val[ovi], is_int)) return false;
            continue;
        }

        if (!strcmp(nd->op, "Concat")) {
            int n = 0; VLayout ins[8]; int cvis[8];
            for (int k = 0; k < nd->n_in && n < 8; k++) {
                int vi = nd->in_idx[k];
                if (vi < 0) continue;
                if (!ensure_alloc_any(c, g, vi, wup)) return false;
                ins[n] = c->val[vi];
                cvis[n] = vi;
                n++;
            }
            if (n < 1) { derr("concat empty"); return false; }
            if (!ensure_alloc_any(c, g, ovi, wup)) return false;
            TDescRef tin[8], to;
            DML_TENSOR_DESC din8[8];
            for (int k = 0; k < n; k++) { vl_desc(ins[k], tin[k]); din8[k] = tin[k].d; }
            vl_desc(c->val[ovi], to);
            int axis = nd->axis; if (axis < 0) axis += (int)ins[0].nd;
            if (axis < 0 || axis >= (int)ins[0].nd) { derr("concat axis"); return false; }
            if (getenv("YDML_TRACE"))
                if (y_verbose()) printf("[concat] n=%d axis=%d o=%s\n", n, axis, g->values[ovi].name), (void)0;
            DML_JOIN_OPERATOR_DESC jd = { (UINT)n, din8, &to.d, (UINT)axis };
            DML_OPERATOR_DESC od = { DML_OPERATOR_JOIN, &jd };
            if (getenv("YDML_TRACE")) printf("[concat] pre-emit\n"), (void)0;
            if (!emit_op(c, od, ins, cvis, n, &c->val[ovi], ovi, 1)) return false;
            if (getenv("YDML_TRACE")) printf("[concat] post-emit\n"), (void)0;
            if (getenv("YDML_OUT_DBG"))
                printf("[concat] #? ovi=%d res=%p off=%llu bytes=%llu n_in=%d axis=%d\n",
                       ovi, (void*)c->val[ovi].res, (unsigned long long)c->val[ovi].offset,
                       (unsigned long long)c->val[ovi].bytes, n, axis), (void)0;
            continue;
        }

        if (!strcmp(nd->op, "Split")) {
            int ivi = nd->in_idx[0];
            if (!ensure_alloc_any(c, g, ivi, wup)) return false;
            VLayout v = c->val[ivi];
            int axis = nd->axis; if (axis < 0) axis += (int)v.nd;
            if (axis < 0 || axis >= (int)v.nd) { derr("split axis"); return false; }
            int nout = nd->n_out;
            if (nout < 1 || nout > 4) { derr("split nout=%d", nout); return false; }
            /* sizes: explicit or equal split */
            int sizes[4] = { 0, 0, 0, 0 };
            /* 老 opset 把各份长度放在属性里（YMNode::split_vals），
             * 新 opset 放在第二个输入（常量）。两条都要认：
             * 分类头的 attention 是 qkv 沿通道切成 128/128/1 这种不等分，
             * 只看等分会报 "split not divisible"（256 % 3 != 0）。 */
            if (nd->n_split > 0) {
                for (int q = 0; q < nout && q < nd->n_split && q < 8; q++)
                    sizes[q] = (int)nd->split_vals[q];
            } else if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
                int tmp[4];
                int n = read_const_ints(g, nd->in_idx[1], tmp, 4);
                if (n == nout) { for (int q = 0; q < nout; q++) sizes[q] = tmp[q]; }
            }
            if (!sizes[0]) {
                if ((int)v.dims[axis] % nout) { derr("split not divisible"); return false; }
                for (int q = 0; q < nout; q++) sizes[q] = (int)v.dims[axis] / nout;
            }
            /* emit one Slice per output (covers equal & unequal) */
            int off_acc = 0;
            for (int q = 0; q < nout; q++) {
                int vi = nd->out_idx[q];
                vl_from_tensor(c->val[vi], g->values[vi].t);
                /* 引擎对多输出的第 2..n 份经常不推导形状（nd=0 / bytes=0）。
                 * 形状必须用「输入布局 + 本份长度」自己补，否则这个输出永远没有
                 * 布局，下游的 Unsqueeze/Gather 拿到空索引 → 整条链全 0。
                 * 26n 的断点就在这里（Split 第 2 份 vi=612 nd=0）。 */
                if (c->val[vi].nd == 0 && v.nd > 0) {
                    VLayout nv = v;
                    nv.dims[axis] = (UINT64)sizes[q];
                    nv.res    = c->val[vi].res;      /* 图输出已绑定则保留 */
                    nv.offset = c->val[vi].offset;
                    UINT64 nb = 4;
                    for (UINT d = 0; d < nv.nd; d++) nb *= nv.dims[d];
                    nv.bytes = nb;
                    c->val[vi] = nv;
                }
                if (!ensure_alloc_any(c, g, vi, wup)) return false;
                UINT off[4], sz[4], stp[4];
                for (UINT d = 0; d < 4; d++) { off[d] = 0; sz[d] = 1; stp[d] = 1; }
                for (UINT d = 0; d < v.nd; d++) sz[d] = (UINT)v.dims[d];
                sz[axis] = (UINT)sizes[q];
                off[axis] = (UINT)off_acc;
                off_acc += sizes[q];
                TDescRef ti, to;
                vl_desc(v, ti); vl_desc(c->val[vi], to);
                DML_TENSOR_DESC din = ti.d, dout = to.d;
                DML_SLICE_OPERATOR_DESC sd = { &din, &dout, v.nd, off, sz, stp };
                DML_OPERATOR_DESC od = { DML_OPERATOR_SLICE, &sd };
                int svis[1] = { ivi };
                if (!emit_op(c, od, &v, svis, 1, &c->val[vi], vi, 1)) return false;
            }
            if (off_acc != (int)v.dims[axis]) { derr("split total %d != %d", off_acc, (int)v.dims[axis]); return false; }
            continue;
        }

        if (!strcmp(nd->op, "Slice")) {
            int ivi = nd->in_idx[0];
            if (!ensure_alloc_any(c, g, ivi, wup)) return false;
            VLayout v = c->val[ivi];
            int st[8], en[8], ax[8], sp[8];
            int ns = read_const_ints(g, nd->in_idx[1], st, 8);
            int ne = read_const_ints(g, nd->in_idx[2], en, 8);
            int na = (nd->n_in > 3 && nd->in_idx[3] >= 0) ? read_const_ints(g, nd->in_idx[3], ax, 8) : 0;
            int np = (nd->n_in > 4 && nd->in_idx[4] >= 0) ? read_const_ints(g, nd->in_idx[4], sp, 8) : 0;
            if (ns <= 0 || ne <= 0) { derr("slice consts missing"); return false; }
            UINT off[4], sz[4], stp[4];
            for (UINT d = 0; d < 4; d++) { off[d] = 0; sz[d] = 1; stp[d] = 1; }
            for (UINT d = 0; d < v.nd; d++) sz[d] = (UINT)v.dims[d];
            for (int q = 0; q < ns; q++) {
                int d = (q < na) ? ax[q] : q;
                if (d < 0) d += (int)v.nd;
                if (d < 0 || d >= (int)v.nd) { derr("slice axis"); return false; }
                int dim = (int)v.dims[d];
                int s = st[q], e = (q < ne) ? en[q] : dim;
                if (s < 0) s += dim;
                if (e < 0) e += dim;
                int step = (q < np) ? sp[q] : 1;
                if (step <= 0) { derr("slice step"); return false; }
                if (s < 0) s = 0; if (s > dim) s = dim;
                if (e < 0) e = 0; if (e > dim) e = dim;
                if (e < s) e = s;
                off[d] = (UINT)s;
                stp[d] = (UINT)step;
                sz[d] = (UINT)((e - s + step - 1) / step);
            }
            if (!ensure_alloc_any(c, g, ovi, wup)) return false;
            UINT64 onumel = 1;
            for (UINT d = 0; d < v.nd; d++) onumel *= sz[d];
            if ((UINT64)g->values[ovi].t.numel != onumel) { derr("slice numel %I64u != %d", onumel, g->values[ovi].t.numel); return false; }
            TDescRef ti, to;
            vl_desc(v, ti);
            vl_desc(c->val[ovi], to);
            DML_TENSOR_DESC din = ti.d, dout = to.d;
            DML_SLICE_OPERATOR_DESC sd = { &din, &dout, v.nd, off, sz, stp };
            DML_OPERATOR_DESC od = { DML_OPERATOR_SLICE, &sd };
            int svis1[1] = { ivi };
            if (!emit_op(c, od, &v, svis1, 1, &c->val[ovi], ovi, 1)) return false;
            continue;
        }

        if (!strcmp(nd->op, "Softmax")) {
            int ivi = nd->in_idx[0];
            if (!ensure_alloc_any(c, g, ivi, wup) || !ensure_alloc_any(c, g, ovi, wup)) return false;
            VLayout v = c->val[ivi];
            int axis = nd->axis; if (axis < 0) axis += (int)v.nd;
            if (axis < 0 || axis >= (int)v.nd) { derr("softmax axis"); return false; }
            TDescRef ti, to;
            vl_desc(v, ti); vl_desc(c->val[ovi], to);
            DML_TENSOR_DESC din = ti.d, dout = to.d;
            UINT axes1[1] = { (UINT)axis };
            DML_ACTIVATION_SOFTMAX1_OPERATOR_DESC sd = { &din, &dout, 1, axes1 };
            DML_OPERATOR_DESC od = { DML_OPERATOR_ACTIVATION_SOFTMAX1, &sd };
            int svis2[1] = { ivi };
            if (!emit_op(c, od, &v, svis2, 1, &c->val[ovi], ovi, 1)) return false;
            continue;
        }

        if (!strcmp(nd->op, "MaxPool")) {
            int ivi = nd->in_idx[0];
            if (c->val[ivi].nd != 4) { derr("maxpool rank"); return false; }
            if (!ensure_alloc_any(c, g, ivi, wup) || !ensure_alloc_any(c, g, ovi, wup)) return false;
            TDescRef ti, to;
            vl_desc(c->val[ivi], ti); vl_desc(c->val[ovi], to);
            DML_TENSOR_DESC din = ti.d, dout = to.d;
            UINT st2[2] = { (UINT)nd->stride[0], (UINT)nd->stride[1] };
            UINT ks2[2] = { (UINT)nd->kernel[0], (UINT)nd->kernel[1] };
            UINT sp2[2] = { (UINT)nd->pads[0], (UINT)nd->pads[1] };
            UINT ep2[2] = { (UINT)nd->pads[2], (UINT)nd->pads[3] };
            DML_MAX_POOLING_OPERATOR_DESC md = { &din, &dout, 2, st2, ks2, sp2, ep2 };
            DML_OPERATOR_DESC od = { DML_OPERATOR_MAX_POOLING, &md };
            int svis3[1] = { ivi };
            if (!emit_op(c, od, &c->val[ivi], svis3, 1, &c->val[ovi], ovi, 1)) return false;
            continue;
        }

        if (!strcmp(nd->op, "Resize")) {
            int ivi = nd->in_idx[0];
            if (c->val[ivi].nd != 4) { derr("resize rank"); return false; }
            if (!ensure_alloc_any(c, g, ivi, wup) || !ensure_alloc_any(c, g, ovi, wup)) return false;
            TDescRef ti, to;
            vl_desc(c->val[ivi], ti); vl_desc(c->val[ovi], to);
            float scales[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
            /* dims 是 UINT64：x86 上 UINT64→float 的转换在 VC98 静态链接环境会产出
             * 垃圾值（实测 -inf，显式 double+unsigned 则正确），必须先截断成 32 位
             * （模型维度远小于 2^32，安全）。 */
            scales[2] = (float)((double)(unsigned)c->val[ovi].dims[2] /
                                (double)(unsigned)c->val[ivi].dims[2]);
            scales[3] = (float)((double)(unsigned)c->val[ovi].dims[3] /
                                (double)(unsigned)c->val[ivi].dims[3]);
            {
                char rb2[192];
                const DML_TENSOR_DESC* pdin = &ti.d;
                const DML_BUFFER_TENSOR_DESC* pbi = (const DML_BUFFER_TENSOR_DESC*)pdin->Desc;
                const DML_BUFFER_TENSOR_DESC* pbo = (const DML_BUFFER_TENSOR_DESC*)to.d.Desc;
                _snprintf(rb2, sizeof(rb2) - 1,
                    "[resize] in nd=%u dims=%u,%u,%u,%u str=%u,%u,%u,%u | out dims=%u,%u,%u,%u str=%u,%u,%u,%u scale=%.3f,%.3f bil=%d flags=%u\r\n",
                    pbi->DimensionCount,
                    (unsigned)pbi->Sizes[0], (unsigned)pbi->Sizes[1], (unsigned)pbi->Sizes[2], (unsigned)pbi->Sizes[3],
                    pbi->Strides ? pbi->Strides[0] : 0, pbi->Strides ? pbi->Strides[1] : 0,
                    pbi->Strides ? pbi->Strides[2] : 0, pbi->Strides ? pbi->Strides[3] : 0,
                    (unsigned)pbo->Sizes[0], (unsigned)pbo->Sizes[1], (unsigned)pbo->Sizes[2], (unsigned)pbo->Sizes[3],
                    pbo->Strides ? pbo->Strides[0] : 0, pbo->Strides ? pbo->Strides[1] : 0,
                    pbo->Strides ? pbo->Strides[2] : 0, pbo->Strides ? pbo->Strides[3] : 0,
                    scales[2], scales[3], (int)nd->bilinear, (unsigned)pbi->Flags);
                dtrace(rb2);
                char rb3[128];
                _snprintf(rb3, sizeof(rb3) - 1,
                    "[resize] VL in=%d,%d,%d,%d out=%d,%d,%d,%d\r\n",
                    (unsigned)c->val[ivi].dims[0], (unsigned)c->val[ivi].dims[1], (unsigned)c->val[ivi].dims[2], (unsigned)c->val[ivi].dims[3],
                    (unsigned)c->val[ovi].dims[0], (unsigned)c->val[ovi].dims[1], (unsigned)c->val[ovi].dims[2], (unsigned)c->val[ovi].dims[3]);
                dtrace(rb3);
                {
                    char sb[64];
                    _snprintf(sb, sizeof(sb) - 1, "[resize] s2=%.3f\r\n", scales[2]);
                    dtrace(sb);
                    _snprintf(sb, sizeof(sb) - 1, "[resize] s3=%.3f\r\n", scales[3]);
                    dtrace(sb);
                    unsigned u2 = (unsigned)c->val[ivi].dims[2], uo2 = (unsigned)c->val[ovi].dims[2];
                    _snprintf(sb, sizeof(sb) - 1, "[resize] int %u / %u = %f\r\n", uo2, u2, (double)uo2 / (double)u2);
                    dtrace(sb);
                }
            }

            /*
             * ---- E2：坐标变换模式与抗锯齿 ----
             * DML 的 RESAMPLE1/2 用 Input/OutputPixelOffsets 表达任意坐标偏移。
             * 实测公式（probe_dml_kernel.py，单位冲激提取核后反解）：
             *     InputCoord = (OutputCoord - OutputPixelOffset) / Scale - InputPixelOffset
             * 注意 OutputPixelOffset 是**减**：第一版按 "+" 写，half_pixel 整体
             * 偏了 0.5 个像素（16 个输出列里 15 列质心差 -0.5）。
             * 于是
             *     asymmetric     : Scale = out/in,              偏移 (Input=0,   Output=0  )
             *     half_pixel    : Scale = out/in,              偏移 (Input=+0.5, Output=-0.5)
             *     pytorch_half  : 同 half_pixel（仅在 out==1 时不同，极少见）
             *     align_corners : 把 Scale 换成 (out-1)/(in-1)，偏移 (0, 0)
             * asymmetric 与 align_corners 两组用例与 ORT 逐位相同，反过来印证了
             * 公式的其余部分；half_pixel 单独验证过符号。
             *
             * 以下三种 DML 表达不了，一律 return false 让上层整模型回退 CPU：
             *   - cubic     ：DML 只有 NEAREST_NEIGHBOR / LINEAR 两种插值模式
             *   - antialias ：要 DML_RESAMPLE3（FL 6_4），本机 FL 5_2
             *   - tf_crop_and_resize / nearest 的 floor、ceil：DML 表达不了 roi 与这两种取整
             * 回退 CPU 的后果只是没有加速，结果仍然正确；
             * 而悄悄退化成双线性会让 depth-anything 这类模型算出错误的深度图。
             */
            if (nd->resize_mode == YRZ_CUBIC) {
                derr("resize cubic: DML 无三次插值模式，回退 CPU");
                return false;
            }
            if (nd->resize_aa) {
                derr("resize antialias: 需要 DML_RESAMPLE3(FL 6_4)，当前 FL 5_2，回退 CPU");
                return false;
            }
            if (nd->resize_ctm == YRZCTM_TFCR) {
                derr("resize tf_crop_and_resize: DML 无法表达 roi，回退 CPU");
                return false;
            }
            {
                /* DML 的 NEAREST 取整只有两种方向（RoundingDirection），
                   实测行为是 floor / ceil，**不是** 规范的 round(x+0.5)。 */
                const unsigned in_h0  = (unsigned)c->val[ivi].dims[2];
                const unsigned in_w0  = (unsigned)c->val[ivi].dims[3];
                const unsigned out_h0 = (unsigned)c->val[ovi].dims[2];
                const unsigned out_w0 = (unsigned)c->val[ovi].dims[3];
                if (nd->resize_mode == YRZ_NEAREST) {
                    int ok_gpu = 0;
                    if (nd->resize_nm == YRZNM_FLOOR || nd->resize_nm == YRZNM_CEIL) {
                        ok_gpu = 1;
                    } else if (nd->resize_nm == YRZNM_RPF &&
                               nd->resize_ctm == YRZCTM_ASYM &&
                               out_h0 > 0 && out_w0 > 0 &&
                               ((2u * in_h0) % out_h0) == 0 &&
                               ((2u * in_w0) % out_w0) == 0) {
                        /*
                         * round_prefer_floor 与 floor 等价的**充要条件**：
                         * 对任意 i，x = i*in/out 的小数部分恒为 0 或 0.5，
                         * 即 (2*in) % out == 0。
                         * YOLO 的 2 倍上采样（20->40、40->80）都满足，
                         * 所以常见检测模型仍能留在 GPU 上。
                         * 不满足时（如 9->13）floor 会有 71.5% 的像素取错，
                         * 必须回退 CPU，绝不能拿 floor 冒充 RPF。
                         */
                        ok_gpu = 1;
                    }
                    if (!ok_gpu) {
                        /* 收尾引号前留 ASCII（"CPU"）：UTF-8 里汉字紧贴半角引号
                           会被 MSVC 按 GBK 吞掉引号，见 patch_e2_dml3.py 顶部说明。 */
                        derr("resize nearest(ctm=%d nm=%d %ux%u->%ux%u): "
                             "DML 只能表达 floor/ceil, 与 round_prefer_floor 不等价 -> CPU",
                             (int)nd->resize_ctm, (int)nd->resize_nm,
                             in_h0, in_w0, out_h0, out_w0);
                        return false;
                    }
                }
            }
            {
                float ipo[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float opo[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float sc[4]  = { 1.0f, 1.0f, 1.0f, 1.0f };
                const unsigned in_h  = (unsigned)c->val[ivi].dims[2];
                const unsigned in_w  = (unsigned)c->val[ivi].dims[3];
                const unsigned out_h = (unsigned)c->val[ovi].dims[2];
                const unsigned out_w = (unsigned)c->val[ovi].dims[3];

                if (nd->resize_ctm == YRZCTM_ALIGN) {
                    /* align_corners：把缩放比换成 (out-1)/(in-1)，偏移取 0
                       这样 i/Scale' 正好等于 i*(in-1)/(out-1)。 */
                    sc[2] = (in_h > 1 && out_h > 1)
                        ? (float)((double)(out_h - 1) / (double)(in_h - 1)) : 1.0f;
                    sc[3] = (in_w > 1 && out_w > 1)
                        ? (float)((double)(out_w - 1) / (double)(in_w - 1)) : 1.0f;
                } else {
                    sc[2] = (float)((double)out_h / (double)in_h);
                    sc[3] = (float)((double)out_w / (double)in_w);
                    if (nd->resize_ctm == YRZCTM_HALF ||
                        nd->resize_ctm == YRZCTM_PYTORCH) {
                        /* 实测：DML 用 (i - OutputPixelOffset)/Scale - InputPixelOffset，
                           要得到 (i+0.5)/Scale - 0.5，Output 偏移必须取 -0.5。 */
                        ipo[2] = ipo[3] =  0.5f;
                        opo[2] = opo[3] = -0.5f;
                    }
                }

                DML_TENSOR_DESC din = ti.d, dout = to.d;
                DML_INTERPOLATION_MODE im =
                    (nd->resize_mode == YRZ_LINEAR)
                        ? DML_INTERPOLATION_MODE_LINEAR
                        : DML_INTERPOLATION_MODE_NEAREST_NEIGHBOR;
                /* RoundingDirection 实测语义：DECREASING = floor(x)，INCREASING = ceil(x)。
                   （7->13 用例：DECREASING 的抽样质心是 0,0,1,1,2,2...，即逐列向下取整） */
                DML_AXIS_DIRECTION rd =
                    (nd->resize_nm == YRZNM_CEIL)
                        ? DML_AXIS_DIRECTION_INCREASING
                        : DML_AXIS_DIRECTION_DECREASING;
                DML_RESAMPLE2_OPERATOR_DESC rd2;
                rd2.InputTensor        = &din;
                rd2.OutputTensor       = &dout;
                rd2.InterpolationMode  = im;
                rd2.RoundingDirection  = rd;
                rd2.DimensionCount     = 4;
                rd2.Scales             = sc;
                rd2.InputPixelOffsets  = ipo;
                rd2.OutputPixelOffsets = opo;
                DML_OPERATOR_DESC od = { DML_OPERATOR_RESAMPLE2, &rd2 };
                int svis4[1] = { ivi };
                if (!emit_op(c, od, &c->val[ivi], svis4, 1, &c->val[ovi], ovi, 1)) return false;
            }
            continue;
        }

        if (!strcmp(nd->op, "MatMul")) {
            int via = nd->in_idx[0], vib = nd->in_idx[1];
            if (g->values[via].t.dtype != YT_F32 || g->values[vib].t.dtype != YT_F32) { derr("gemm dtype"); return false; }
            /* operands: const goes to weight pool, others to act pool */
            int vis[2] = { via, vib };
            for (int q = 0; q < 2; q++) {
                VLayout& v = c->val[vis[q]];
                if (v.res) continue;
                if (g->values[vis[q]].is_const) {
                    v.res = c->wbuf;
                    v.offset = align256(c->wbuf_used);
                    c->wbuf_used = v.offset + v.bytes;
                    if (c->graph_mode) v.owned = 1;
                    wup = true;
                } else if (!ensure_alloc_any(c, g, vis[q], wup)) return false;
            }
            if (!ensure_alloc_any(c, g, ovi, wup)) return false;
            int rank = c->val[via].nd > c->val[vib].nd ? c->val[via].nd : c->val[vib].nd;
            if (rank < 2 || rank > 4) { derr("gemm rank %d", rank); return false; }
            TDescRef ta, tb, to;
            vl_desc(c->val[via], ta, rank); vl_desc(c->val[vib], tb, rank); vl_desc(c->val[ovi], to, rank);
            for (int d = 0; d < rank - 2; d++) {
                UINT64 x = ta.sz[d], y = tb.sz[d];
                if (x != y && x != 1 && y != 1) { derr("gemm batch mismatch"); return false; }
            }
            DML_TENSOR_DESC da = ta.d, db = tb.d, dno = to.d;
            DML_GEMM_OPERATOR_DESC gd = { &da, &db, NULL, &dno,
                DML_MATRIX_TRANSFORM_NONE, DML_MATRIX_TRANSFORM_NONE, 1.0f, 0.0f, NULL };
            DML_OPERATOR_DESC od = { DML_OPERATOR_GEMM, &gd };
            /* GEMM 固定 3 个输入槽（A/B/C），C 为 NULL 时仍要占位：
               绑定数必须等于算子声明的输入数，第 3 槽用 NONE 占位，
               否则 DML 报 "expected 3 bindings but 0 were provided" 并移除设备 */
            VLayout ins2[3]; ins2[0] = c->val[via]; ins2[1] = c->val[vib];
            memset(&ins2[2], 0, sizeof(ins2[2]));
            int gvis[3] = { via, vib, -1 };
            if (!emit_op(c, od, ins2, gvis, 3, &c->val[ovi], ovi, 1)) return false;
            continue;
        }

        if (c->alias[ovi] == -2) {
            /* identity copy: strided producer -> packed output */
            int ivi = nd->in_idx[0];
            /* dtype 必须跟输入一致：这类节点是纯视图搬运（Reshape/Unsqueeze/Flatten），
             * 输入若是 int（UINT32 承载）而输出按 tensor.dtype 被标成 float，
             * 两端 DataType 不一致 → CreateOperator 直接 E_INVALIDARG
             * （实测 26n 的 op366 Unsqueeze out=/model.23/Expand_output_0 type=1 hr=0x80070057）。 */
            if (!c->val[ivi].res && c->val[ivi].nd == 0) vl_from_tensor(c->val[ivi], g->values[ivi].t);
            c->val[ovi].dt = c->val[ivi].dt;
            if (!ensure_in_layout(c, g, ivi, wup, "alias-copy-in") ||
                !ensure_in_layout(c, g, ovi, wup, "alias-copy-out")) return false;
            TDescRef ti, to;
            vl_desc(c->val[ivi], ti); vl_desc(c->val[ovi], to);
            if (getenv("YDML_ALIAS_DBG")) {
                printf("[alias-copy] %s vi=%d/%d nd=%u/%u bytes=%llu/%llu dt=%d/%d contig=%d/%d "
                       "in_dims=%llu,%llu,%llu,%llu out_dims=%llu,%llu,%llu,%llu "
                       "in_sz=%u,%u,%u,%u out_sz=%u,%u,%u,%u in_sd=%u,%u,%u,%u out_sd=%u,%u,%u,%u\n",
                       g_cur_node, ivi, ovi, ti.b.DimensionCount, to.b.DimensionCount,
                       (unsigned long long)ti.b.TotalTensorSizeInBytes,
                       (unsigned long long)to.b.TotalTensorSizeInBytes,
                       c->val[ivi].dt, c->val[ovi].dt, c->val[ivi].contig, c->val[ovi].contig,
                       (unsigned long long)c->val[ivi].dims[0], (unsigned long long)c->val[ivi].dims[1],
                       (unsigned long long)c->val[ivi].dims[2], (unsigned long long)c->val[ivi].dims[3],
                       (unsigned long long)c->val[ovi].dims[0], (unsigned long long)c->val[ovi].dims[1],
                       (unsigned long long)c->val[ovi].dims[2], (unsigned long long)c->val[ovi].dims[3],
                       ti.sz[0], ti.sz[1], ti.sz[2], ti.sz[3],
                       to.sz[0], to.sz[1], to.sz[2], to.sz[3],
                       ti.sd[0], ti.sd[1], ti.sd[2], ti.sd[3],
                       to.sd[0], to.sd[1], to.sd[2], to.sd[3]);
                (void)0;
            }
            /* 形状必须两端一致：Unsqueeze/Squeeze 只是视图，字节数相同，但 DML 的
             * ELEMENT_WISE_IDENTITY 不接受 rank 不同的两个张量（实测 in [1,300] vs
             * out [1,300,1] → hr=0x80070057）。这里把输出按「输入的形状」描述，
             * 只保留输出自己的 Buffer/Offset —— 语义等价，因为两者字节数相等。 */
            TDescRef tsh; vl_desc(c->val[ivi], tsh);
            if (ti.b.TotalTensorSizeInBytes != to.b.TotalTensorSizeInBytes) {
                derr("alias copy: size mismatch in=%llu out=%llu (%s)",
                     (unsigned long long)ti.b.TotalTensorSizeInBytes,
                     (unsigned long long)to.b.TotalTensorSizeInBytes, g_cur_node);
                return false;
            }
            /* 注意：TDescRef 里 d.Desc 是指向 b 的指针，结构体拷贝后仍指向原对象，
             * 必须显式重定向，否则改 to2.b 是无效的（踩过一次：三次修形状都没生效）。 */
            TDescRef to2 = to;
            to2.d.Desc = &to2.b;
            to2.b.DimensionCount = tsh.b.DimensionCount;
            for (int d = 0; d < 4; d++) { to2.sz[d] = tsh.sz[d]; to2.sd[d] = tsh.sd[d]; }
            to2.b.Sizes = to2.sz;
            to2.b.Strides = tsh.b.Strides ? to2.sd : NULL;
            /* identity 只是按字节搬运，类型无关；UINT32 在部分驱动上会被
             * CreateOperator 拒绝（hr=0x80070057），这里两端统一按 FLOAT32 描述，
             * 下游仍按各自的 dt 取类型（Gather 用 UINT32）。 */
            ti.b.DataType = DML_TENSOR_DATA_TYPE_FLOAT32;
            to2.b.DataType = DML_TENSOR_DATA_TYPE_FLOAT32;
            DML_TENSOR_DESC din = ti.d, dout = to2.d;
            DML_ELEMENT_WISE_IDENTITY_OPERATOR_DESC idd = { &din, &dout, NULL };
            DML_OPERATOR_DESC od = { DML_OPERATOR_ELEMENT_WISE_IDENTITY, &idd };
            int ivis5[1] = { ivi };
            if (!emit_op(c, od, &c->val[ivi], ivis5, 1, &c->val[ovi], ovi, 1)) return false;
            continue;
        }

        /* ---- ConvTranspose DirectML   ----
         * conv_transpose(s=2,k=2,pad=0) == conv( zero_upsample(x), flip(W), s=1, pad=1 )
         *   = RESAMPLE(nearest, 2x)    
         *   stride=2 / kernel=2 / group=1 YOLO   */
        if (!strcmp(nd->op, "ConvTranspose")) {
            /* DirectML 没有 conv-transpose，这里用零插值上采样 + 2x2 翻转核卷积等价模拟。
             * 2026-10-21 探针定案（test_ctr.cpp，变体 0..10）：
             *   DML_CONVOLUTION_OPERATOR_DESC.OutputPadding 传 NULL 会让 DirectML 1.15.2
             *   在 CreateOperator 里直接访问违例、宿主进程 rc=127 秒崩（既不是 E_INVALIDARG
             *   也不是设备 removed）；传 {0,0} 则 hr=0、CompileOperator 也 hr=0。
             *   引擎里普通 Conv 一直传 op2={0,0}，所以只有这条新写的路径踩到。
             * 语义（s=2/k=2/pad=0）: y[2i+a] = sum_c x[c,i] * W[c,m,a,b]
             *   等价式 = conv(zero_upsample(x), flip(W), start_pad=1, end_pad=0)：
             *   p=2i   -> up[2i-1]*F0 + up[2i]*F1 = x[i]*F1  => F1 = W0
             *   p=2i+1 -> up[2i]  *F0 + up[2i+1]*F1 = x[i]*F0 => F0 = W1
             *   即 F[a,b] = W[1-a,1-b]，且 padding 必须在低侧（start=1/end=0）才不溢出到 2H+1。
             */
            if (c->graph_mode) { derr("ConvTranspose: per-op mode only"); return false; }
            int xvi = nd->in_idx[0], wvi = nd->in_idx[1], bvi = nd->in_idx[2];
            if (xvi < 0 || wvi < 0) { derr("ConvTranspose: missing input"); return false; }
            int sh = nd->stride[0] ? nd->stride[0] : 1, sw = nd->stride[1] ? nd->stride[1] : 1;
            int kh = nd->kernel[0] ? nd->kernel[0] : 2, kw = nd->kernel[1] ? nd->kernel[1] : 2;
            int gg = nd->group ? nd->group : 1;
            if (sh != 2 || sw != 2 || kh != 2 || kw != 2 || gg != 1) {
                derr("ConvTranspose: only s=2/k=2/g=1 supported (s=%d,%d k=%d,%d g=%d)", sh, sw, kh, kw, gg);
                return false;
            }
            VLayout& X = c->val[xvi];
            VLayout& Wt = c->val[wvi];
            if (X.nd != 4 || Wt.nd != 4) { derr("ConvTranspose: nd=%d/%d", X.nd, Wt.nd); return false; }
            const YTensor& wt = g->values[wvi].t;
            if (!wt.data || wt.numel <= 0) { derr("ConvTranspose: weight has no data"); return false; }
            UINT64 N = X.dims[0], Cin = X.dims[1], H = X.dims[2], Wd = X.dims[3];
            UINT64 M = Wt.dims[1];
            if (Wt.dims[0] != Cin || Wt.dims[2] != 2 || Wt.dims[3] != 2) {
                derr("ConvTranspose: weight shape [%I64u,%I64u,%I64u,%I64u] mismatch input",
                     Wt.dims[0], Wt.dims[1], Wt.dims[2], Wt.dims[3]);
                return false;
            }
            if (!ensure_alloc_any(c, g, xvi, wup)) return false;
            if (!ensure_alloc_any(c, g, ovi, wup)) return false;

            UINT64 mh = H * 2, mw = Wd * 2;
            /* 1)   [1,1,2H,2W] */
            /* DML 的 ELEMENT_WISE_MULTIPLY 不做广播，B 必须与 A/输出同形状，
             * 所以掩码按通道复制成 [1,C,2H,2W]（32 通道 * 160 * 160 约 3.3MB，可接受）。 */
            UINT64 mn = Cin * mh * mw;
            float* mask = (float*)malloc((size_t)mn * 4);
            if (!mask) { derr("ConvTranspose: mask malloc"); return false; }
            for (UINT64 cc = 0; cc < Cin; cc++)
                for (UINT64 yy = 0; yy < mh; yy++)
                    for (UINT64 xx = 0; xx < mw; xx++)
                        mask[(cc * mh + yy) * mw + xx] = (((yy & 1) == 0) && ((xx & 1) == 0)) ? 1.0f : 0.0f;
            UINT64 md[4] = { 1, Cin, mh, mw };
            VLayout* vmask = add_host_const(c, md, mask);
            free(mask);
            if (!vmask) return false;

            /* 2)  + F[m,c,a,b] = W[c,m,1-a,1-b] */
            UINT64 fd[4] = { M, Cin, 2, 2 };
            float* filt = (float*)malloc((size_t)(M * Cin * 4) * 4);
            if (!filt) { derr("ConvTranspose: filter malloc"); return false; }
            const float* wp = (const float*)wt.data;
            for (UINT64 m = 0; m < M; m++)
                for (UINT64 cc = 0; cc < Cin; cc++)
                    for (UINT64 a = 0; a < 2; a++)
                        for (UINT64 b = 0; b < 2; b++) {
                            /* pad   start=0/end=1  
                             *   conv   */
                            UINT64 si = ((cc * M + m) * 2 + (1 - a)) * 2 + (1 - b);
                            filt[((m * Cin + cc) * 2 + a) * 2 + b] = wp[si];
                        }
            VLayout* vfilt = add_host_const(c, fd, filt);
            free(filt);
            if (!vfilt) return false;

            /* 3)       */
            VLayout up, up2;
            if (!alloc_act4(c, N, Cin, mh, mw, &up)) return false;
            if (!alloc_act4(c, N, Cin, mh, mw, &up2)) return false;
            {
                TDescRef tx, tup;
                vl_desc(X, tx); vl_desc(up, tup);
                DML_TENSOR_DESC di = tx.d, dop = tup.d;
                FLOAT sc[4] = { 1.0f, 1.0f, 2.0f, 2.0f };
                DML_RESAMPLE_OPERATOR_DESC rs = { &di, &dop, DML_INTERPOLATION_MODE_NEAREST_NEIGHBOR, 4, sc };
                DML_OPERATOR_DESC od = { DML_OPERATOR_RESAMPLE, &rs };
                VLayout inx = X;
                int iv[1] = { xvi };
                if (!emit_op(c, od, &inx, iv, 1, &up, -1, 1)) return false;
            }
            {
                TDescRef ta, tb2, tc;
                vl_desc(up, ta); vl_desc(*vmask, tb2); vl_desc(up2, tc);
                DML_TENSOR_DESC d1 = ta.d, d2 = tb2.d, d3 = tc.d;
                DML_ELEMENT_WISE_MULTIPLY_OPERATOR_DESC mm = { &d1, &d2, &d3 };
                DML_OPERATOR_DESC od = { DML_OPERATOR_ELEMENT_WISE_MULTIPLY, &mm };
                VLayout ins2[2]; ins2[0] = up; ins2[1] = *vmask;
                int iv[2] = { -1, -1 };
                if (!emit_op(c, od, ins2, iv, 2, &up2, -1, 1)) return false;
            }

            /* 4) 2x2  stride 1 pad 1    */
            bool has_bias = (bvi >= 0 && g->values[bvi].t.numel > 0);
            if (has_bias && !ensure_alloc_any(c, g, bvi, wup)) return false;
            TDescRef ti, tf, ty, tbz;
            vl_desc(up2, ti); vl_desc(*vfilt, tf); vl_desc(c->val[ovi], ty);
            DML_TENSOR_DESC di = ti.d, df = tf.d, dy = ty.d, dbias = {};
            if (has_bias) { bias_desc(c->val[bvi], tbz); dbias = tbz.d; }
            /* start=0 / end=1  = 2H + 0 + 1 - 2 + 1 = 2H 
             *   pad 1  2H+1   CreateOperator   E_INVALIDARG  */
            UINT stride[2] = { 1, 1 }, dil[2] = { 1, 1 };
            UINT padStart[2] = { 1, 1 }, padEnd[2] = { 0, 0 };
            DML_CONVOLUTION_OPERATOR_DESC cv = {};
            cv.InputTensor = &di; cv.FilterTensor = &df;
            cv.BiasTensor = has_bias ? &dbias : NULL;
            cv.OutputTensor = &dy;
            cv.Mode = DML_CONVOLUTION_MODE_CROSS_CORRELATION;
            cv.Direction = DML_CONVOLUTION_DIRECTION_FORWARD;
            cv.DimensionCount = 2;
            cv.Strides = stride; cv.Dilations = dil;
            cv.StartPadding = padStart; cv.EndPadding = padEnd;
            UINT op2[2] = { 0, 0 };
            cv.OutputPadding = op2;   /* 必须给零数组：传 NULL 会让 DML 1.15.2 在 CreateOperator 内崩进程 */
            cv.GroupCount = 1;
            cv.FusedActivation = NULL;
            DML_OPERATOR_DESC od = { DML_OPERATOR_CONVOLUTION, &cv };
            VLayout ins3[3]; ins3[0] = up2; ins3[1] = *vfilt;
            memset(&ins3[2], 0, sizeof(ins3[2]));
            if (has_bias) ins3[2] = c->val[bvi];
            int iv3[3] = { -1, -1, bvi };
            if (y_verbose()) {
                printf("[ctr] N=%llu Cin=%llu M=%llu H=%llu W=%llu up2=[%llu,%llu,%llu,%llu] filt=[%llu,%llu,2,2] out=[%llu,%llu,%llu,%llu] bias=%d\n",
                       (unsigned long long)N, (unsigned long long)Cin, (unsigned long long)M,
                       (unsigned long long)H, (unsigned long long)Wd,
                       (unsigned long long)up2.dims[0], (unsigned long long)up2.dims[1],
                       (unsigned long long)up2.dims[2], (unsigned long long)up2.dims[3],
                       (unsigned long long)vfilt->dims[0], (unsigned long long)vfilt->dims[1],
                       (unsigned long long)c->val[ovi].dims[0], (unsigned long long)c->val[ovi].dims[1],
                       (unsigned long long)c->val[ovi].dims[2], (unsigned long long)c->val[ovi].dims[3],
                       (int)has_bias);
                (void)0;
            }
            if (!emit_op(c, od, ins3, iv3, 3, &c->val[ovi], ovi, 1)) return false;
            continue;
        }

        /* ---- ReduceMax / ReduceMin / ReduceMean / ReduceSum / GlobalMaxPool ----
         * DML 统一走 DML_OPERATOR_REDUCE + DML_REDUCE_FUNCTION_*。
         * 限制：被归约的维度在输出里必须是 1（即 ONNX 的 keepdims=1）；keepdims=0 会让 rank 变，
         * 需要在 DML 之后再补一次 Reshape，暂时不支持，直接报错让上层回退（不假装支持）。 */
        if (!strcmp(nd->op, "ReduceMax") || !strcmp(nd->op, "ReduceMin") ||
            !strcmp(nd->op, "ReduceMean") || !strcmp(nd->op, "ReduceSum") ||
            !strcmp(nd->op, "GlobalMaxPool")) {
            int ivi = nd->in_idx[0];
            if (ivi < 0) { derr("reduce input"); return false; }
            if (!ensure_alloc_any(c, g, ivi, wup) || !ensure_alloc_any(c, g, ovi, wup)) return false;
            int rank = (int)c->val[ivi].nd;
            if (rank < 1 || rank > 4) { derr("reduce rank %d", rank); return false; }
            /* keepdims=0 时输出 rank 会小于输入 rank（seg 的 ReduceMax 是 3 -> 2）。
             * DML 的 REDUCE 要求被归约维度在输出描述里仍然是 1，所以这里给描述符造一个
             * 「keepdims 形状」的临时布局 tmp（同一块显存、同样的连续字节顺序），
             * 实际登记给下游的 c->val[ovi] 仍是 rank-2 连续布局——
             * 两者元素顺序完全一致（归约只是把该维压掉），下游线性读不会错。 */
            VLayout tmp;
            int need_keep = ((int)c->val[ovi].nd != rank);
            UINT axes[4]; int nax = 0;
            if (!strncmp(nd->op, "Global", 6)) {
                for (int d = 2; d < rank; d++) axes[nax++] = (UINT)d;   /* 全局池化只归约空间轴 */
            } else if (nd->n_axes > 0) {
                for (int k = 0; k < nd->n_axes && nax < 4; k++) {
                    int a = (int)nd->axes[k];
                    if (a < 0) a += rank;
                    if (a < 0 || a >= rank) { derr("reduce axis %d", a); return false; }
                    axes[nax++] = (UINT)a;
                }
            } else {
                /* opset 18+ 把 axes 放在第二个输入（常量）；读到就用，读不到才退回「除 batch 外全归约」 */
                int iv[8];
                int nn = (nd->n_in > 1 && nd->in_idx[1] >= 0) ? read_const_ints(g, nd->in_idx[1], iv, 8) : 0;
                if (nn > 0) {
                    for (int k = 0; k < nn && nax < 4; k++) {
                        int a = iv[k];
                        if (a < 0) a += rank;
                        if (a < 0 || a >= rank) { derr("reduce axis %d", a); return false; }
                        axes[nax++] = (UINT)a;
                    }
                } else {
                    for (int d = 1; d < rank; d++) axes[nax++] = (UINT)d;
                }
            }
            if (nax == 0) { derr("reduce no axes"); return false; }
            DML_REDUCE_FUNCTION fn = DML_REDUCE_FUNCTION_MAX;
            if (!strcmp(nd->op, "ReduceMin")) fn = DML_REDUCE_FUNCTION_MIN;
            else if (!strcmp(nd->op, "ReduceMean")) fn = DML_REDUCE_FUNCTION_AVERAGE;
            else if (!strcmp(nd->op, "ReduceSum")) fn = DML_REDUCE_FUNCTION_SUM;
            VLayout* ov = &c->val[ovi];
            if (need_keep) {
                tmp = c->val[ovi];
                tmp.nd = (UINT)rank;
                for (int dd = 0; dd < rank; dd++) tmp.dims[dd] = c->val[ivi].dims[dd];
                for (int k = 0; k < nax; k++) tmp.dims[axes[k]] = 1;
                UINT64 st = 1;
                for (int dd = rank - 1; dd >= 0; dd--) { tmp.strides[dd] = st; st *= tmp.dims[dd]; }
                tmp.contig = true;
                ov = &tmp;
            }
            TDescRef ti, to;
            vl_desc(c->val[ivi], ti); vl_desc(*ov, to);
            DML_TENSOR_DESC din = ti.d, dout = to.d;
            DML_REDUCE_OPERATOR_DESC rd = { fn, &din, &dout, (UINT)nax, axes };
            DML_OPERATOR_DESC od = { DML_OPERATOR_REDUCE, &rd };
            int ins_vi[1] = { ivi };
            if (!emit_op(c, od, &c->val[ivi], ins_vi, 1, ov, ovi, 1)) return false;
            continue;
        }

        /* ---- GlobalAveragePool: [N,C,H,W] → [N,C,1,1]（DML_MEAN，沿空间两轴求均值）---- */
        if (!strcmp(nd->op, "GlobalAveragePool")) {
            int ivi = nd->in_idx[0];
            if (!ensure_alloc_any(c, g, ivi, wup) || !ensure_alloc_any(c, g, ovi, wup)) return false;
            TDescRef ti, to;
            vl_desc(c->val[ivi], ti); vl_desc(c->val[ovi], to);
            DML_TENSOR_DESC din = ti.d, dout = to.d;
            UINT axes[2] = { 2, 3 };
            /* DirectML 没有 DML_MEAN 这个算子，求均值走 DML_REDUCE + REDUCE_FUNCTION_AVERAGE；
             * 被归约的维度在输出里必须是 1（这里输出就是 [N,C,1,1]）。 */
            DML_REDUCE_OPERATOR_DESC md = { DML_REDUCE_FUNCTION_AVERAGE, &din, &dout, 2, axes };
            DML_OPERATOR_DESC od = { DML_OPERATOR_REDUCE, &md };
            int ins_vi[1] = { ivi };
            if (!emit_op(c, od, &c->val[ivi], ins_vi, 1, &c->val[ovi], ovi, 1)) return false;
            continue;
        }

        /* ---- Gemm: Y = A*B (+C)，按 transA/transB 透传（分类头用）---- */
        if (!strcmp(nd->op, "Gemm")) {
            int via = nd->in_idx[0], vib = nd->in_idx[1], vic = nd->in_idx[2];
            if (via < 0 || vib < 0) { derr("gemm inputs"); return false; }
            if (!ensure_alloc_any(c, g, via, wup) || !ensure_alloc_any(c, g, vib, wup)) return false;
            if (vic >= 0 && !ensure_alloc_any(c, g, vic, wup)) return false;
            if (!ensure_alloc_any(c, g, ovi, wup)) return false;
            TDescRef ta, tb, to, tc;
            vl_desc(c->val[via], ta, 2); vl_desc(c->val[vib], tb, 2); vl_desc(c->val[ovi], to, 2);
            DML_TENSOR_DESC da = ta.d, db = tb.d, dno = to.d;
            DML_TENSOR_DESC dcc; DML_TENSOR_DESC* pc = NULL;
            if (vic >= 0) { vl_desc(c->val[vic], tc, 2); dcc = tc.d; pc = &dcc; }
            DML_GEMM_OPERATOR_DESC gd = { &da, &db, pc, &dno,
                nd->trans_a ? DML_MATRIX_TRANSFORM_TRANSPOSE : DML_MATRIX_TRANSFORM_NONE,
                nd->trans_b ? DML_MATRIX_TRANSFORM_TRANSPOSE : DML_MATRIX_TRANSFORM_NONE,
                1.0f, (vic >= 0) ? 1.0f : 0.0f, NULL };
            DML_OPERATOR_DESC od = { DML_OPERATOR_GEMM, &gd };
            /* 固定 3 输入槽：无 C 时第 3 槽占位 NONE（同 Conv/MatMul 的约定） */
            VLayout ins3[3]; ins3[0] = c->val[via]; ins3[1] = c->val[vib];
            memset(&ins3[2], 0, sizeof(ins3[2]));
            if (vic >= 0) ins3[2] = c->val[vic];
            int gvis[3] = { via, vib, vic };
            if (!emit_op(c, od, ins3, gvis, 3, &c->val[ovi], ovi, 1)) return false;
            continue;
        }


        /* ================= 26n（NMS-free）解码链所需 =================
         * 这一组算子本来是 yolo26n / pose / depth 上 GPU 的拦路虎：
         * TopK 需要 INT32 索引输出，而引擎值系统只有 F32；索引类张量在 ONNX 里
         * 一律是 int64。处理方式：整条链路按 4 字节 UINT32 承载（VLayout::dt=1），
         * int64 常量在上传时转成 uint32，描述符按 dt 取 DataType。
         */

        /* ---- Cast：类型转换（PAD/ARRAY 里用来把 bool/float 转成 int 索引）---- */
        if (!strcmp(nd->op, "Cast")) {
            int ivi = nd->in_idx[0];
            if (!ensure_in_layout(c, g, ivi, wup, "cast-in") || !ensure_in_layout(c, g, ovi, wup, "cast-out")) return false;
            VLayout vout = c->val[ovi];
            int want_int = (nd->cast_to == YT_I64 || nd->cast_to == YT_I32) ? 1 : 0;
            vout.dt = want_int;
            c->val[ovi].dt = want_int;          /* 记回值表，下游描述符跟着变 */
            VLayout& vin = c->val[ivi];
            TDescRef ti, to;
            vl_desc(vin, ti); vl_desc(vout, to);
            if (ti.b.DataType == to.b.DataType) {
                /* 同类转换 = 恒等拷贝（DML_CAST 不允许同类型？允许，但省一个算子更稳） */
                DML_TENSOR_DESC din = ti.d, dout = to.d;
                DML_ELEMENT_WISE_IDENTITY_OPERATOR_DESC id = { &din, &dout, NULL };
                DML_OPERATOR_DESC od = { DML_OPERATOR_ELEMENT_WISE_IDENTITY, &id };
                int ins_vi[1] = { ivi };
                if (!emit_op(c, od, &vin, ins_vi, 1, &vout, ovi, 1)) return false;
            } else {
                DML_TENSOR_DESC din = ti.d, dout = to.d;
                DML_CAST_OPERATOR_DESC cd = { &din, &dout };
                DML_OPERATOR_DESC od = { DML_OPERATOR_CAST, &cd };
                int ins_vi[1] = { ivi };
                if (!emit_op(c, od, &vin, ins_vi, 1, &vout, ovi, 1)) return false;
            }
            continue;
        }


        /* ---- Mod：取模（整数索引链）。DML 无取模算子，用
         * r = a - floor(a/b)*b 组合（索引都是非负数，floor 与截断一致）。 ---- */
        if (!strcmp(nd->op, "Mod")) {
            int via = nd->in_idx[0], vib = nd->in_idx[1];
            if (!ensure_in_layout(c, g, via, wup, "mod-a") ||
                !ensure_in_layout(c, g, vib, wup, "mod-b") ||
                !ensure_in_layout(c, g, ovi, wup, "mod-out")) return false;
            {
                int side[2] = { via, vib };
                for (int k = 0; k < 2; k++) {
                    VLayout& v = c->val[side[k]];
                    if (v.res && v.bytes) continue;
                    const YTensor& t = g->values[side[k]].t;
                    if (!t.data || t.numel <= 0) { derr("mod: side%d empty", k); return false; }
                    float sc = (t.dtype == YT_I64) ? (float)((const long long*)t.data)[0]
                                                   : ((const float*)t.data)[0];
                    UINT64 d4[4] = { 1, 1, 1, 1 };
                    VLayout* cv = add_host_const(c, d4, &sc);
                    if (!cv) return false;
                    v = *cv;
                }
            }
            VLayout& va = c->val[via];
            VLayout& vb = c->val[vib];
            c->val[ovi].dt = 1;
            TDescRef sa0, sb0;
            vl_desc(va, sa0, 4); vl_desc(vb, sb0, 4);
            UINT64 ga[4], gb[4], gg[4];
            for (int d = 0; d < 4; d++) {
                ga[d] = sa0.sz[d]; gb[d] = sb0.sz[d];
                gg[d] = sa0.sz[d] > sb0.sz[d] ? sa0.sz[d] : sb0.sz[d];
            }
            VLayout fa, fb, fq, ft, fr;
            if (!alloc_act4(c, ga[0], ga[1], ga[2], ga[3], &fa)) return false;
            if (!alloc_act4(c, gb[0], gb[1], gb[2], gb[3], &fb)) return false;
            if (!alloc_act4(c, gg[0], gg[1], gg[2], gg[3], &fq)) return false;
            if (!alloc_act4(c, gg[0], gg[1], gg[2], gg[3], &ft)) return false;
            if (!alloc_act4(c, gg[0], gg[1], gg[2], gg[3], &fr)) return false;
            int one[1] = { -1 };
            /* a,b -> f32 */
            for (int k = 0; k < 2; k++) {
                VLayout* src = (k == 0) ? &va : &vb;
                VLayout* dst = (k == 0) ? &fa : &fb;
                TDescRef s0, s1;
                vl_desc(*src, s0, 4);
                /* 同 Div：按实际存储类型描述，dt=0 的常量不能被当 UINT32 读 */
                s0.b.DataType = src->dt ? DML_TENSOR_DATA_TYPE_UINT32
                                        : DML_TENSOR_DATA_TYPE_FLOAT32;
                vl_desc(*dst, s1);
                DML_CAST_OPERATOR_DESC cd = { &s0.d, &s1.d };
                DML_OPERATOR_DESC cod = { DML_OPERATOR_CAST, &cd };
                if (!emit_op(c, cod, src, one, 1, dst, -1, 1)) return false;
            }
            /* 形状不同则 TILE 到 gg */
            VLayout fa2, fb2, fsa, fsb;
            VLayout* pa = &fa; VLayout* pb = &fb;
            int na = 1, nb = 1;
            for (int d = 0; d < 4; d++) { if (ga[d] != gg[d]) na = 0; if (gb[d] != gg[d]) nb = 0; }
            if (!na || !nb) {
                if (!na) { if (!alloc_act4(c, gg[0], gg[1], gg[2], gg[3], &fa2)) return false; }
                if (!nb) { if (!alloc_act4(c, gg[0], gg[1], gg[2], gg[3], &fb2)) return false; }
                VLayout* srcs[2] = { &fa, &fb };
                VLayout* dsts[2] = { &fa2, &fb2 };
                UINT64* gsrc[2] = { ga, gb };
                int need[2] = { !na, !nb };
                for (int k = 0; k < 2; k++) {
                    if (!need[k]) continue;
                    UINT rp[4] = { 1, 1, 1, 1 };
                    for (int d = 0; d < 4; d++) {
                        if (gsrc[k][d] == gg[d]) { rp[d] = 1; continue; }
                        if (gsrc[k][d] != 1) {
                            derr("mod: dim%d %llu -> %llu not broadcastable", d,
                                 (unsigned long long)gsrc[k][d], (unsigned long long)gg[d]);
                            return false;
                        }
                        rp[d] = (UINT)gg[d];
                    }
                    TDescRef a0, a1;
                    vl_desc(*srcs[k], a0); vl_desc(*dsts[k], a1);
                    DML_TILE_OPERATOR_DESC td = { &a0.d, &a1.d, 4, rp };
                    DML_OPERATOR_DESC tod = { DML_OPERATOR_TILE, &td };
                    if (!emit_op(c, tod, srcs[k], one, 1, dsts[k], -1, 1)) return false;
                    if (k == 0) pa = &fa2; else pb = &fb2;
                }
            }
            TDescRef da, db, dq, dt2, dr;
            vl_desc(*pa, da); vl_desc(*pb, db);
            /* q = a / b */
            vl_desc(fq, dq);
            DML_ELEMENT_WISE_DIVIDE_OPERATOR_DESC dv = { &da.d, &db.d, &dq.d };
            DML_OPERATOR_DESC dod = { DML_OPERATOR_ELEMENT_WISE_DIVIDE, &dv };
            {
                /* 同上：二元算子必须绑两个输入 */
                VLayout dv2[2]; dv2[0] = *pa; dv2[1] = *pb;
                int bv2[2] = { -1, -1 };
                if (!emit_op(c, dod, dv2, bv2, 2, &fq, -1, 1)) return false;
            }
            /* q = floor(q) —— 输出换一个缓冲：DML 的 element-wise 不支持原地
             * （输入输出绑定同一区间会 CreateOperator 失败） */
            vl_desc(ft, dt2);
            DML_ELEMENT_WISE_FLOOR_OPERATOR_DESC fd = { &dq.d, &dt2.d, NULL };
            DML_OPERATOR_DESC fod = { DML_OPERATOR_ELEMENT_WISE_FLOOR, &fd };
            if (!emit_op(c, fod, &fq, one, 1, &ft, -1, 1)) return false;
            /* t = floor(q) * b，写回 fq */
            DML_ELEMENT_WISE_MULTIPLY_OPERATOR_DESC md = { &dt2.d, &db.d, &dq.d };
            DML_OPERATOR_DESC mod_ = { DML_OPERATOR_ELEMENT_WISE_MULTIPLY, &md };
            {
                VLayout mv[2]; mv[0] = ft; mv[1] = *pb;
                int mb[2] = { -1, -1 };
                if (!emit_op(c, mod_, mv, mb, 2, &fq, -1, 1)) return false;
            }
            /* r = a - t */
            vl_desc(fr, dr);
            DML_ELEMENT_WISE_SUBTRACT_OPERATOR_DESC sd = { &da.d, &dq.d, &dr.d };
            DML_OPERATOR_DESC sod = { DML_OPERATOR_ELEMENT_WISE_SUBTRACT, &sd };
            {
                VLayout sv[2]; sv[0] = *pa; sv[1] = fq;
                int sb[2] = { -1, -1 };
                if (!emit_op(c, sod, sv, sb, 2, &fr, -1, 1)) return false;
            }
            /* r -> u32 输出 */
            TDescRef so;
            vl_desc(c->val[ovi], so, 4);
            so.b.DataType = DML_TENSOR_DATA_TYPE_UINT32;
            so.b.DimensionCount = dr.b.DimensionCount;
            for (int d = 0; d < 4; d++) { so.sz[d] = dr.sz[d]; so.sd[d] = dr.sd[d]; }
            so.b.Sizes = so.sz;
            so.b.Strides = dr.b.Strides ? so.sd : NULL;
            so.b.TotalTensorSizeInBytes = dr.b.TotalTensorSizeInBytes;
            DML_CAST_OPERATOR_DESC cd2 = { &dr.d, &so.d };
            DML_OPERATOR_DESC cod2 = { DML_OPERATOR_CAST, &cd2 };
            if (!emit_op(c, cod2, &fr, one, 1, &c->val[ovi], ovi, 1)) return false;
            continue;
        }

        /* ---- TopK：输出「值」和「索引」两条；索引按 UINT32 ---- */
        if (!strcmp(nd->op, "TopK")) {
            int ivi = nd->in_idx[0];
            if (!ensure_in_layout(c, g, ivi, wup, "topk-in")) return false;
            VLayout vin = c->val[ivi];
            int axis = nd->axis; if (axis < 0) axis += (int)vin.nd;
            if (axis < 0 || axis >= (int)vin.nd) { derr("topk axis=%d rank=%d", axis, (int)vin.nd); return false; }
            int K = 0;
            if (nd->n_in > 1 && nd->in_idx[1] >= 0) {
                int t1[1];
                if (read_const_ints(g, nd->in_idx[1], t1, 1) == 1) K = t1[0];
            }
            if (K <= 0) K = (int)vin.dims[axis];
            if (K > (int)vin.dims[axis]) K = (int)vin.dims[axis];
            int vov = nd->out_idx[0];
            int iov = (nd->n_out > 1) ? nd->out_idx[1] : -1;
            if (!ensure_in_layout(c, g, vov, wup, "topk-val")) return false;
            /* 文档：K 必须 >0 且【严格小于】Axis 维元素数。等于时 DML 不接受，
             * 静默不出结果（症状是下游全 0，而不是报错）。这里只报告，不改语义。 */
            if (getenv("YDML_IDX_DBG")) {
                printf("[topk] axis=%d K=%d dim[axis]=%llu in=%llux%llux%llux%llu rank=%u outv=%llux%llux%llux%llu%s\n",
                       axis, K, (unsigned long long)vin.dims[axis],
                       (unsigned long long)vin.dims[0],(unsigned long long)vin.dims[1],
                       (unsigned long long)vin.dims[2],(unsigned long long)vin.dims[3], (UINT)vin.nd,
                       (unsigned long long)c->val[vov].dims[0],(unsigned long long)c->val[vov].dims[1],
                       (unsigned long long)c->val[vov].dims[2],(unsigned long long)c->val[vov].dims[3],
                       (K >= (int)vin.dims[axis]) ? "  <== ILLEGAL (K>=dim)" : "");
                (void)0;
            }

            if (iov >= 0) {
                if (getenv("YDML_IDX_DBG"))
                    printf("[topk] iov=%d nd=%d bytes=%llu outv_nd=%d outv_bytes=%llu dt=%d\n",
                           iov, (int)c->val[iov].nd, (unsigned long long)c->val[iov].bytes,
                           (int)c->val[vov].nd, (unsigned long long)c->val[vov].bytes, c->val[iov].dt);
                c->val[iov].dt = 1;
                /* 多输出算子（Split/TopK）的第 2..n 份输出在引擎里往往没形状
                 * （nd=0/bytes=0）。没有形状 ensure_in_layout 什么也做不了，
                 * 于是 indices 缓冲从未分配 -> DML 把索引写进空绑定 ->
                 * 下游 GatherElements 全部按 0 取（26n 的框坐标全等于第 0 个锚点）。
                 * 这里用 values 输出（与 indices 同 rank、同 dims，element 都是 4 字节）反推。 */
                /* indices 布局：优先用自身（若解析器填了），否则无条件从 values 反推
                 * （同 rank、同 dims、同为 4 字节元素）。printf 走 stderr 不缓冲，
                 * 避免正常退出时丢行造成的误判。 */
                if (c->val[iov].nd == 0 && c->val[vov].nd > 0) {
                    c->val[iov].nd = c->val[vov].nd;
                    for (int q = 0; q < 4; q++) c->val[iov].dims[q] = c->val[vov].dims[q];
                    c->val[iov].bytes = c->val[vov].bytes;
                }
                /* strides/contig 必须和 nd/dims 一起补：vl_desc() 的
                 *   t.b.Strides = v.contig ? NULL : t.sd;
                 * 若 contig 仍为 0（memset 过的布局），DML 会读到 sd[] 里的全零步长，
                 * 于是 Sizes 完全正确也照样 CreateOperator -> E_INVALIDARG(0x80070057)。
                 * 26n 的 TopK 就死在这里。按行主序算紧凑 strides。 */
                {
                    UINT64 st = 1;
                    for (int q = (int)c->val[iov].nd - 1; q >= 0; q--) {
                        c->val[iov].strides[q] = st;
                        st *= (c->val[iov].dims[q] ? c->val[iov].dims[q] : 1);
                    }
                    for (int q = (int)c->val[iov].nd; q < 4; q++) c->val[iov].strides[q] = 1;
                    c->val[iov].contig = 1;
                }
                if (!ensure_alloc_any(c, g, iov, wup)) {
                    fprintf(stderr, "[topk] idx alloc FAILED vi=%d nd=%d bytes=%llu\n",
                            iov, (int)c->val[iov].nd, (unsigned long long)c->val[iov].bytes);
                    return false;
                }
                fprintf(stderr, "[topk] idx vi=%d nd=%d bytes=%llu res=%p\n",
                        iov, (int)c->val[iov].nd, (unsigned long long)c->val[iov].bytes,
                        (void*)c->val[iov].res);
            }
            /* 三个张量统一补到 4 维：
             * 文档 Tensor constraints 要求 Input/OutputValue/OutputIndex 同 DimensionCount，
             * 且 feature-level 表里 2.x 只支持 4D——按自然 rank=2 描述时 DML 不报错，
             * 但 dispatch 不出结果（症状：下游全 0）。 */
            TDescRef ti, tv, tix;
            vl_desc(vin, ti, 4); vl_desc(c->val[vov], tv, 4);
            UINT dml_axis = (UINT)axis + (4u - (UINT)(vin.nd ? vin.nd : 4));
            if (dml_axis > 3) dml_axis = 3;
            DML_TENSOR_DESC din = ti.d, dv = tv.d;
            DML_TENSOR_DESC dix;
            /* DML_TOP_K_OPERATOR_DESC 的三个张量【全部必填】，OutputIndexTensor 传 NULL
             * 会得到 hr=0x80070057(E_INVALIDARG)（设备不会移除，只是建不成算子）。
             * ONNX 里某个 TopK 的 indices 输出没人用时 out_idx[1]=-1 —— 这时仍必须
             * 提供一块 OutputIndex 缓冲，内容直接丢弃。直接从 act 池切一段给它。 */
            VLayout vix;
            if (iov >= 0) {
                /* 多输出算子的第 2..n 个输出在引擎里常常只有名字没有布局
                 * （nd=0/bytes=0）。TopK 的 indices 与 values 同 rank、同 dims、
                 * 同为 4 字节元素，直接从 values 反推再分配。 */
                if (c->val[iov].nd == 0 && c->val[vov].nd > 0) {
                    c->val[iov].nd = c->val[vov].nd;
                    for (int q = 0; q < 4; q++) c->val[iov].dims[q] = c->val[vov].dims[q];
                    c->val[iov].bytes = c->val[vov].bytes;
                }
                c->val[iov].dt = 1;
                if (!c->val[iov].res && !ensure_alloc_any(c, g, iov, wup)) {
                    fprintf(stderr, "[topk] idx alloc FAILED vi=%d nd=%d bytes=%llu\n",
                            iov, (int)c->val[iov].nd, (unsigned long long)c->val[iov].bytes);
                    return false;
                }
                vix = c->val[iov];
            } else {
                memset(&vix, 0, sizeof(vix));
                vix.nd = c->val[vov].nd;
                for (int q = 0; q < 4; q++) vix.dims[q] = c->val[vov].dims[q];
                vix.bytes = c->val[vov].bytes;
                vix.dt = 1;
                {
                    UINT64 st = 1;
                    for (int q = (int)vix.nd - 1; q >= 0; q--) {
                        vix.strides[q] = st;
                        st *= (vix.dims[q] ? vix.dims[q] : 1);
                    }
                    for (int q = (int)vix.nd; q < 4; q++) vix.strides[q] = 1;
                    vix.contig = 1;   /* 否则 vl_desc 送全零 Strides -> E_INVALIDARG */
                }
                vix.res = c->act;
                vix.offset = align256(c->act_used);
                c->act_used = vix.offset + vix.bytes;
                if (c->act_used > c->act_total) { derr("topk: act pool overflow (discard idx)"); return false; }
            }
            vl_desc(vix, tix, 4); dix = tix.d;
            DML_TENSOR_DESC* pdix = &dix;
            {
                const DML_BUFFER_TENSOR_DESC* bi = (const DML_BUFFER_TENSOR_DESC*)din.Desc;
                const DML_BUFFER_TENSOR_DESC* bv = (const DML_BUFFER_TENSOR_DESC*)dv.Desc;
                const DML_BUFFER_TENSOR_DESC* bx = (const DML_BUFFER_TENSOR_DESC*)dix.Desc;
                fprintf(stderr, "[topk] desc iov=%d dt=%d axis=%u K=%u | in=%u,%u,%u,%u "
                        "outv=%u,%u,%u,%u idx=%u,%u,%u,%u\n",
                        iov, vix.dt, dml_axis, (UINT)K,
                        bi->Sizes[0], bi->Sizes[1], bi->Sizes[2], bi->Sizes[3],
                        bv->Sizes[0], bv->Sizes[1], bv->Sizes[2], bv->Sizes[3],
                        bx->Sizes[0], bx->Sizes[1], bx->Sizes[2], bx->Sizes[3]);
            }
            DML_TOP_K_OPERATOR_DESC tk = { &din, &dv, pdix, dml_axis, (UINT)K };
            DML_OPERATOR_DESC od = { DML_OPERATOR_TOP_K, &tk };
            VLayout outs[2];
            outs[0] = c->val[vov];
            outs[1] = vix;
            int ins_vi[1] = { ivi };
            if (!emit_op(c, od, &vin, ins_vi, 1, outs, vov, 2)) return false;
            continue;
        }

        /* ---- Gather：沿 axis 按索引取值（索引必须 UINT32）---- */
        if (!strcmp(nd->op, "Gather")) {
            int ia = nd->in_idx[0], ii = nd->in_idx[1];
            if (ii < 0) { derr("gather: no indices"); return false; }
            if (!ensure_in_layout(c, g, ia, wup, "gather-data") || !ensure_in_layout(c, g, ii, wup, "gather-idx") ||
                !ensure_in_layout(c, g, ovi, wup, "gather-out")) return false;
            VLayout va = c->val[ia], vx = c->val[ii];
            int axis = nd->axis; if (axis < 0) axis += (int)va.nd;
            if (!vx.dt) {
                derr("gather: indices value type is F32 (need int); node axis=%d idx_rank=%d",
                     axis, (int)vx.nd);
                return false;
            }
            TDescRef ta, tx, to;
            /* 三者统一补到 4 维：文档要求 IndicesTensor.DimensionCount 与
             * InputTensor.DimensionCount 相同，Output 的 DimensionCount 也要一致。
             * 补维后 DML 坐标的 axis = onnx_axis + (4 - data_rank)。 */
            vl_desc(va, ta, 4);
            vl_desc(vx, tx, 4);
            vl_desc(c->val[ovi], to, 4);
            UINT dml_axis = (UINT)axis + (4u - (UINT)(va.nd ? va.nd : 4));
            if (dml_axis > 3) dml_axis = 3;

            /* IndexDimensions 按官方公式反解（不再靠猜）：
             *   Out = in.Sizes[0..Axis) ++ idx.Sizes[DC-IndexDimensions..DC) ++ in.Sizes[Axis+1..)
             * 注意取的指数组的【末尾】IndexDimensions 维，且右侧对齐、裁掉前导 1。
             * 实测踩过：按“从 IndexDimensions 开始”理解会算成 3（26n），输出映射错位。 */
            UINT idxdim = 0;
            {
                int ok = 0;
                for (UINT k = 1; k <= (UINT)vx.nd && !ok; k++) {
                    UINT cand[4] = { 1, 1, 1, 1 };
                    int L = 0; UINT tmp[8];
                    for (UINT i = 0; i < dml_axis; i++) tmp[L++] = ta.sz[i];
                    for (UINT i = 4 - k; i < 4; i++) tmp[L++] = tx.sz[i];
                    for (UINT i = dml_axis + 1; i < 4; i++) tmp[L++] = ta.sz[i];
                    if (L > 4) continue;                    /* 超过输出维数，公式本身不成立 */
                    for (int i = 0; i < L; i++) cand[4 - L + i] = tmp[i];   /* 右对齐 */
                    int same = 1;
                    for (int i = 0; i < 4; i++) if (cand[i] != to.sz[i]) { same = 0; break; }
                    if (same) { idxdim = k; ok = 1; }
                }
                if (!ok) {
                    derr("gather: no IndexDimensions fits (onnx_axis=%d dml_axis=%u data=%llux%llux%llux%llu idx=%llux%llux%llux%llu out=%llux%llux%llux%llu)",
                         axis, dml_axis,
                         (unsigned long long)ta.sz[0],(unsigned long long)ta.sz[1],(unsigned long long)ta.sz[2],(unsigned long long)ta.sz[3],
                         (unsigned long long)tx.sz[0],(unsigned long long)tx.sz[1],(unsigned long long)tx.sz[2],(unsigned long long)tx.sz[3],
                         (unsigned long long)to.sz[0],(unsigned long long)to.sz[1],(unsigned long long)to.sz[2],(unsigned long long)to.sz[3]);
                    return false;
                }
                /* 文档：original_rank + IndexDimensions - 1 <= Output.DimensionCount */
                UINT orig = (UINT)(va.nd ? va.nd : 4);
                if (orig + idxdim - 1 > 4) {
                    derr("gather: rank rule violated orig=%u idxdim=%u", orig, idxdim);
                    return false;
                }
            }
            if (getenv("YDML_IDX_DBG")) {
                printf("[gather] onnx_axis=%d dml_axis=%u idxdim=%u data=%llux%llux%llux%llu idx=%llux%llux%llux%llu out=%llux%llux%llux%llu\n",
                       axis, dml_axis, idxdim,
                       (unsigned long long)ta.sz[0],(unsigned long long)ta.sz[1],(unsigned long long)ta.sz[2],(unsigned long long)ta.sz[3],
                       (unsigned long long)tx.sz[0],(unsigned long long)tx.sz[1],(unsigned long long)tx.sz[2],(unsigned long long)tx.sz[3],
                       (unsigned long long)to.sz[0],(unsigned long long)to.sz[1],(unsigned long long)to.sz[2],(unsigned long long)to.sz[3]);
                (void)0;
            }
            DML_TENSOR_DESC da = ta.d, dx = tx.d, doo = to.d;
            DML_GATHER_OPERATOR_DESC gd = { &da, &dx, &doo, dml_axis, idxdim };
            DML_OPERATOR_DESC od = { DML_OPERATOR_GATHER, &gd };
            VLayout ins2[2]; ins2[0] = va; ins2[1] = vx;
            int gvis[2] = { ia, ii };
            if (!emit_op(c, od, ins2, gvis, 2, &c->val[ovi], ovi, 1)) return false;
            continue;
        }

        /* ---- GatherElements：逐元素取值（索引与输出同形状）---- */
        if (!strcmp(nd->op, "GatherElements")) {
            int ia = nd->in_idx[0], ii = nd->in_idx[1];
            if (ii < 0) { derr("gather_elements: no indices"); return false; }
            if (!ensure_in_layout(c, g, ia, wup, "gele-data") || !ensure_in_layout(c, g, ii, wup, "gele-idx") ||
                !ensure_in_layout(c, g, ovi, wup, "gele-out")) return false;
            VLayout va = c->val[ia], vx = c->val[ii];
            int axis = nd->axis; if (axis < 0) axis += (int)va.nd;
            if (!vx.dt) { derr("gather_elements: indices value type is F32 (need int)"); return false; }
            TDescRef ta, tx, to;
            /* 三者都用“自然 rank”：DML 的 Gather 输出式子要求维数逐段拼接，
             * 补到 4 维会把空维混进去，导致形状对不上。 */
            vl_desc(va, ta, (int)(va.nd ? va.nd : 4));
            vl_desc(vx, tx, (int)(vx.nd ? vx.nd : 4));
            vl_desc(c->val[ovi], to, (int)(c->val[ovi].nd ? c->val[ovi].nd : 4));
            DML_TENSOR_DESC da = ta.d, dx = tx.d, doo = to.d;
            DML_GATHER_ELEMENTS_OPERATOR_DESC gd = { &da, &dx, &doo, (UINT)axis };
            DML_OPERATOR_DESC od = { DML_OPERATOR_GATHER_ELEMENTS, &gd };
            VLayout ins2[2]; ins2[0] = va; ins2[1] = vx;
            int gvis[2] = { ia, ii };
            if (!emit_op(c, od, ins2, gvis, 2, &c->val[ovi], ovi, 1)) return false;
            continue;
        }

        /* ---- Tile：按 repeats 平铺（常量为第二输入）---- */
        if (!strcmp(nd->op, "Tile")) {
            int ivi = nd->in_idx[0];
            if (!ensure_in_layout(c, g, ivi, wup, "tile-in") || !ensure_in_layout(c, g, ovi, wup, "tile-out")) return false;
            int reps[4] = { 1, 1, 1, 1 };
            int n = (nd->n_in > 1 && nd->in_idx[1] >= 0) ? read_const_ints(g, nd->in_idx[1], reps, 4) : 0;
            if (n <= 0) { derr("tile: repeats not const"); return false; }
            VLayout vin = c->val[ivi];
            UINT nd4 = vin.nd; if (nd4 > 4) nd4 = 4;
            TDescRef ti, to;
            vl_desc(vin, ti); vl_desc(c->val[ovi], to);
            DML_TENSOR_DESC din = ti.d, dout = to.d;
            UINT rp[4] = { 1, 1, 1, 1 };
            for (UINT d = 0; d < nd4; d++) rp[d] = (d < (UINT)n && reps[d] > 0) ? (UINT)reps[d] : 1;
            DML_TILE_OPERATOR_DESC td = { &din, &dout, nd4, rp };
            DML_OPERATOR_DESC od = { DML_OPERATOR_TILE, &td };
            int ins_vi[1] = { ivi };
            if (!emit_op(c, od, &vin, ins_vi, 1, &c->val[ovi], ovi, 1)) return false;
            continue;
        }

        /* ---- Expand：把长度为 1 的轴广播到目标形状（等价于按目标/原 平铺）---- */
        if (!strcmp(nd->op, "Expand")) {
            int ivi = nd->in_idx[0];
            if (!ensure_in_layout(c, g, ivi, wup, "expand-in") || !ensure_in_layout(c, g, ovi, wup, "expand-out")) return false;
            VLayout vin = c->val[ivi];
            VLayout vout = c->val[ovi];
            UINT r = vout.nd; if (r > 4) r = 4;
            int same = (vin.nd == vout.nd);
            if (same) for (UINT d = 0; d < r; d++) if (vin.dims[d] != vout.dims[d]) { same = 0; break; }
            TDescRef ti, to;
            vl_desc(vin, ti); vl_desc(vout, to);
            DML_TENSOR_DESC din = ti.d, dout = to.d;
            if (same) {
                DML_ELEMENT_WISE_IDENTITY_OPERATOR_DESC id = { &din, &dout, NULL };
                DML_OPERATOR_DESC od = { DML_OPERATOR_ELEMENT_WISE_IDENTITY, &id };
                int ins_vi[1] = { ivi };
                if (!emit_op(c, od, &vin, ins_vi, 1, &vout, ovi, 1)) return false;
            } else {
                if (vin.nd != vout.nd) { derr("expand: rank %d -> %d", (int)vin.nd, (int)vout.nd); return false; }
                UINT rp[4] = { 1, 1, 1, 1 };
                for (UINT d = 0; d < r; d++) {
                    UINT64 a = vin.dims[d], b = vout.dims[d];
                    if (a == b) { rp[d] = 1; continue; }
                    if (a != 1) { derr("expand: dim%u %llu -> %llu not broadcastable", d,
                                       (unsigned long long)a, (unsigned long long)b); return false; }
                    rp[d] = (UINT)b;
                }
                DML_TILE_OPERATOR_DESC td = { &din, &dout, r, rp };
                DML_OPERATOR_DESC od = { DML_OPERATOR_TILE, &td };
                int ins_vi[1] = { ivi };
                if (!emit_op(c, od, &vin, ins_vi, 1, &vout, ovi, 1)) return false;
            }
            continue;
        }

        derr("op '%s' not whitelisted", nd->op);
        return false;
    }
    return true;
}

/* ================= graph 模式：组装 + 编译 + 初始化 ================= */

static int g_slice_sz = DML_GRAPH_SLICE;   /* YDML_SLICE 运行期可调 */

static bool build_and_compile_graph(YDml* c, YGraph* g)
{
    int N = c->n_ops;
    if (N <= 0) { derr("graph: no ops"); return false; }

    {
        const char* e = getenv("YDML_SLICE");
        if (e && e[0]) { g_slice_sz = atoi(e); if (g_slice_sz < 1) g_slice_sz = 1; }
        if (g_slice_sz > DML_GRAPH_SLICE) g_slice_sz = DML_GRAPH_SLICE;
    }
    int nslice = (N + g_slice_sz - 1) / g_slice_sz;
    if (nslice > DML_MAX_SLICES) { derr("graph: too many slices (%d)", nslice); return false; }
    if (y_verbose()) printf("[graph] slices=%d (N=%d)\n", nslice, N);
    (void)0;

    /* ---- 收集跨片图输出：遍历全图输入，prod 片 != 消费片 => prod 值是图输出 ---- */
    static int oe_lists[DML_MAX_SLICES][128];
    static int oe_cnt[DML_MAX_SLICES];
    static int owned_lists[DML_MAX_SLICES][256];   /* OWNED_BY_DML 图输入槽（新编号） */
    static int owned_cnt[DML_MAX_SLICES];
    memset(oe_cnt, 0, sizeof(oe_cnt));
    memset(owned_cnt, 0, sizeof(owned_cnt));
    for (int k = 0; k < N; k++) {
        if (c->ops[k].dop == NULL) continue;
        for (int i = 0; i < c->ops[k].n_in; i++) {
            int pn = c->ops[k].gin_node[i];
            if (pn < 0) continue;                       /* 图输入 */
            if (pn / g_slice_sz == k / g_slice_sz) continue;  /* 片内 */
            int prod_slice = pn / g_slice_sz;
            int vi_idx = -1;
            for (int q = 0; q < c->n_vprod; q++)
                if (c->vprod[q].node == pn) { vi_idx = q; break; }
            if (vi_idx < 0) { derr("graph: prod node %d output not registered", pn); return false; }
            int* lst = oe_lists[prod_slice];
            int n = oe_cnt[prod_slice];
            if (n >= 128) { derr("graph: slice %d outputs full", prod_slice); return false; }
            bool dup = false;
            for (int q = 0; q < n; q++) if (lst[q] == vi_idx) { dup = true; break; }
            if (!dup) lst[n] = vi_idx, oe_cnt[prod_slice] = n + 1;
        }
    }
    /* 每个输出都必须是其所在片的图输出 */
    for (int ko = 0; ko < c->n_out; ko++) {
        VLayout& ov = c->val[c->out_vi_all[ko]];
        int vi_idx = -1;
        for (int q = 0; q < c->n_vprod; q++)
            if (c->vprod[q].res == ov.res && c->vprod[q].off == ov.offset) { vi_idx = q; break; }
        if (vi_idx < 0) { derr("graph: output %d value not registered", ko); return false; }
        int oslice = c->vprod[vi_idx].node / g_slice_sz;
        int* lst = oe_lists[oslice];
        int n = oe_cnt[oslice];
        if (n >= 128) { derr("graph: out slice outputs full"); return false; }
        bool dup = false;
        for (int q = 0; q < n; q++) if (lst[q] == vi_idx) { dup = true; break; }
        if (!dup) lst[n] = vi_idx, oe_cnt[oslice] = n + 1;
    }

    /* ---- 逐片组装 + 编译 ---- */
    for (int s = 0; s < nslice; s++) {
        int lo = s * g_slice_sz;
        int hi = N < lo + g_slice_sz ? N : lo + g_slice_sz;
        int nn = hi - lo;

        DML_OPERATOR_GRAPH_NODE_DESC* onodes =
            (DML_OPERATOR_GRAPH_NODE_DESC*)malloc(sizeof(*onodes) * (size_t)nn);
        DML_GRAPH_NODE_DESC* nodes =
            (DML_GRAPH_NODE_DESC*)malloc(sizeof(*nodes) * (size_t)nn);
        DML_INPUT_GRAPH_EDGE_DESC* iedes =
            (DML_INPUT_GRAPH_EDGE_DESC*)malloc(sizeof(*iedes) * (size_t)(nn * 8 + 8));
        DML_INTERMEDIATE_GRAPH_EDGE_DESC* jedes =
            (DML_INTERMEDIATE_GRAPH_EDGE_DESC*)malloc(sizeof(*jedes) * (size_t)(nn * 8 + 8));
        DML_OUTPUT_GRAPH_EDGE_DESC* odes =
            (DML_OUTPUT_GRAPH_EDGE_DESC*)malloc(sizeof(*odes) * (size_t)(oe_cnt[s] + 1));
        DML_GRAPH_EDGE_DESC* iedges =
            (DML_GRAPH_EDGE_DESC*)malloc(sizeof(*iedges) * (size_t)(nn * 8 + 8));
        DML_GRAPH_EDGE_DESC* jedges =
            (DML_GRAPH_EDGE_DESC*)malloc(sizeof(*jedges) * (size_t)(nn * 8 + 8));
        DML_GRAPH_EDGE_DESC* oedges =
            (DML_GRAPH_EDGE_DESC*)malloc(sizeof(*oedges) * (size_t)(oe_cnt[s] + 1));
        if (!onodes || !nodes || !iedes || !jedes || !odes || !iedges || !jedges || !oedges) {
            derr("graph slice %d: oom", s); return false;
        }
        for (int k = lo; k < hi; k++) {
            int j = k - lo;
            onodes[j].Operator = c->ops[k].dop;
            onodes[j].Name = NULL;
            nodes[j].Type = DML_GRAPH_NODE_TYPE_OPERATOR;
            nodes[j].Desc = &onodes[j];
        }
        int n_ie = 0, n_je = 0;
        bool ok = true;
        /* 本片实际引用的 vprod 槽重映射：未连接的图输入会触发驱动 device-removed */
        static int slot_map[4096];
        for (int q = 0; q < c->n_vprod; q++) slot_map[q] = -1;
        int n_slots_used = 0;
        for (int k = lo; k < hi; k++) {
            for (int i = 0; i < c->ops[k].n_in; i++) {
                int sl = c->ops[k].gin_slot[i];
                if (sl < 0) {
                    int pn0 = c->ops[k].gin_node[i];
                    if (pn0 >= 0 && pn0 / g_slice_sz != s) {
                        for (int q = 0; q < c->n_vprod; q++)
                            if (c->vprod[q].node == pn0) { sl = q; break; }
                    }
                }
                if (sl >= 0 && slot_map[sl] < 0) slot_map[sl] = n_slots_used++;
            }
        }
        for (int k = lo; k < hi && ok; k++) {
            int j = k - lo;
            for (int i = 0; i < c->ops[k].n_in; i++) {
                int slot = c->ops[k].gin_slot[i];
                if (slot >= 0) slot = slot_map[slot];
                int pn   = c->ops[k].gin_node[i];
                if (slot >= 0) {
                    iedes[n_ie].GraphInputIndex = (UINT)slot;
                    iedes[n_ie].ToNodeIndex = (UINT)j;
                    iedes[n_ie].ToNodeInputIndex = (UINT)i;
                    iedes[n_ie].Name = NULL;
                    iedges[n_ie].Type = DML_GRAPH_EDGE_TYPE_INPUT;
                    iedges[n_ie].Desc = &iedes[n_ie];
                    n_ie++;
                } else if (pn >= 0 && pn / g_slice_sz == s) {
                    jedes[n_je].FromNodeIndex = (UINT)(pn - lo);
                    jedes[n_je].FromNodeOutputIndex = 0;
                    jedes[n_je].ToNodeIndex = (UINT)j;
                    jedes[n_je].ToNodeInputIndex = (UINT)i;
                    jedes[n_je].Name = NULL;
                    jedges[n_je].Type = DML_GRAPH_EDGE_TYPE_INTERMEDIATE;
                    jedges[n_je].Desc = &jedes[n_je];
                    n_je++;
                } else if (pn >= 0) {
                    int vi_idx = -1;
                    for (int q = 0; q < c->n_vprod; q++)
                        if (c->vprod[q].node == pn) { vi_idx = q; break; }
                    if (vi_idx < 0) { derr("graph: cross-slice prod %d unregistered", pn); ok = false; break; }
                    iedes[n_ie].GraphInputIndex = (UINT)slot_map[vi_idx];
                    iedes[n_ie].ToNodeIndex = (UINT)j;
                    iedes[n_ie].ToNodeInputIndex = (UINT)i;
                    iedes[n_ie].Name = NULL;
                    iedges[n_ie].Type = DML_GRAPH_EDGE_TYPE_INPUT;
                    iedges[n_ie].Desc = &iedes[n_ie];
                    n_ie++;
                } else {
                    derr("graph: op%d in%d has no source", k, i);
                    ok = false;
                }
            }
        }
        for (int q = 0; q < oe_cnt[s]; q++) {
            odes[q].FromNodeIndex = (UINT)(c->vprod[oe_lists[s][q]].node - lo);
            odes[q].FromNodeOutputIndex = 0;
            odes[q].GraphOutputIndex = (UINT)q;
            odes[q].Name = NULL;
            oedges[q].Type = DML_GRAPH_EDGE_TYPE_OUTPUT;
            oedges[q].Desc = &odes[q];
        }
        if (ok) {
            DML_GRAPH_DESC gd = {};
            gd.InputCount = (UINT)n_slots_used;
            gd.OutputCount = (UINT)oe_cnt[s];
            gd.NodeCount = (UINT)nn;
            gd.Nodes = nodes;
            gd.InputEdgeCount = (UINT)n_ie;
            gd.InputEdges = iedges;
            gd.OutputEdgeCount = (UINT)oe_cnt[s];
            gd.OutputEdges = oedges;
            gd.IntermediateEdgeCount = (UINT)n_je;
            gd.IntermediateEdges = jedges;
            HRESULT hr = c->dml1->CompileGraph(&gd, y_compile_flags(),
                                               IID_PPV_ARGS(&c->scops[s]));
            printf("[graph] slice %d: nodes=%d ie=%d je=%d oe=%d hr=0x%08lX removed=0x%08lX\n",
                   s, nn, n_ie, n_je, oe_cnt[s], (unsigned long)hr,
                   (unsigned long)c->dml->GetDeviceRemovedReason());
            (void)0;
            if (FAILED(hr)) {
                derr("CompileGraph slice %d fail hr=0x%08lX", s, (unsigned long)hr);
                ok = false;
            }
        }
        free(onodes); free(nodes); free(iedes); free(jedes); free(odes);
        free(iedges); free(jedges); free(oedges);
        if (!ok) return false;

        DML_BINDING_PROPERTIES bp = c->scops[s]->GetBindingProperties();
        BindRef tb = {}, pb2 = {};
        if (bp.TemporaryResourceSize) {
            tb.res = c->tmp;
            tb.off = align256(c->tmp_used);
            c->tmp_used = tb.off + bp.TemporaryResourceSize;
            tb.sz = bp.TemporaryResourceSize;
            if (c->tmp_used > c->tmp_total) { derr("slice %d tmp pool overflow", s); return false; }
        }
        if (bp.PersistentResourceSize) {
            pb2.res = c->pers;
            pb2.off = align256(c->pers_used);
            c->pers_used = pb2.off + bp.PersistentResourceSize;
            pb2.sz = bp.PersistentResourceSize;
            if (c->pers_used > c->pers_total) { derr("slice %d pers pool overflow", s); return false; }
        }
        D3D12_DESCRIPTOR_HEAP_DESC hd = c->heap->GetDesc();
        if (c->heap_ptr_base + bp.RequiredDescriptorCount > hd.NumDescriptors) {
            derr("slice %d heap overflow", s); return false;
        }
        DML_BINDING_TABLE_DESC btd;
        btd.Dispatchable = c->scops[s];
        btd.CPUDescriptorHandle = { c->cpu_h.ptr + (SIZE_T)c->heap_ptr_base * c->inc };
        btd.GPUDescriptorHandle = { c->gpu_h.ptr + (UINT64)c->heap_ptr_base * c->inc };
        /* RequiredDescriptorCount 可能为 0：SizeInDescriptors=0 会让 CreateBindingTable 报错 */
        UINT sdesc = bp.RequiredDescriptorCount > 0 ? bp.RequiredDescriptorCount : 1;
        btd.SizeInDescriptors = sdesc;
        if (FAILED(c->dml->CreateBindingTable(&btd, IID_PPV_ARGS(&c->scbts[s])))) {
            derr("slice %d binding table fail (desc=%u base=%u total=%u removed=0x%08lX)",
                 s, bp.RequiredDescriptorCount, c->heap_ptr_base, hd.NumDescriptors,
                 (unsigned long)c->dml->GetDeviceRemovedReason());
            return false;
        }
        c->heap_ptr_base += sdesc;
        {
            UINT n_in = (UINT)n_slots_used;
            DML_BUFFER_BINDING* bb =
                (DML_BUFFER_BINDING*)malloc(sizeof(*bb) * (size_t)(n_in + oe_cnt[s] + 2));
            DML_BINDING_DESC* bd =
                (DML_BINDING_DESC*)malloc(sizeof(*bd) * (size_t)(n_in + oe_cnt[s] + 2));
            if (!bb || !bd) { free(bb); free(bd); derr("slice %d bind oom", s); return false; }
            /* 新槽号 -> vprod 条目（按 slot_map 反查） */
            for (UINT q = 0; q < n_in; q++) {
                int old_idx = -1;
                for (int t = 0; t < c->n_vprod; t++)
                    if (slot_map[t] == (int)q) { old_idx = t; break; }
                bb[q].Buffer = c->vprod[old_idx].res;
                bb[q].Offset = c->vprod[old_idx].off;
                bb[q].SizeInBytes = c->vprod[old_idx].sz;
                if (getenv("YBIND"))
                    printf("[bind%d] vi=%d res=%p off=%llu sz=%llu bytes=%llu\n", (int)q, (int)old_idx,
                           (void*)c->vprod[old_idx].res, (unsigned long long)c->vprod[old_idx].off,
                           (unsigned long long)c->vprod[old_idx].sz,
                           (unsigned long long)c->val[old_idx].bytes);
                /* OWNED_BY_DML（常量权重）：执行时解绑（数据已在 init 时被 DML 持有）
                   注意：Type=NONE 时 Desc 必须为 NULL，否则 DML 判非法并直接移除设备，
                   报错原文 "invalid type ... expected DML_BINDING_TYPE_NONE" */
                if (c->vprod[old_idx].owned) { bd[q].Type = DML_BINDING_TYPE_NONE; bd[q].Desc = NULL; }
                else { bd[q].Type = DML_BINDING_TYPE_BUFFER; bd[q].Desc = &bb[q]; }
                if (c->vprod[old_idx].owned && owned_cnt[s] < 256)
                    owned_lists[s][owned_cnt[s]++] = old_idx;
            }
            if (getenv("YBIND"))
                for (UINT q = 0; q < n_in && q < 4; q++)
                    printf("[bd%d] type=%d desc=%p buf=%p off=%llu sz=%llu owned=%d\n", (int)q,
                           (int)bd[q].Type, (void*)bd[q].Desc, (void*)bb[q].Buffer,
                           (unsigned long long)bb[q].Offset, (unsigned long long)bb[q].SizeInBytes,
                           (int)0);
            c->scbts[s]->BindInputs(n_in, bd);
            printf("[slice %d] BindInputs(%u) done removed=0x%08lX\n", s, n_in,
                   (unsigned long)c->dml->GetDeviceRemovedReason());
            (void)0;
            for (int q = 0; q < oe_cnt[s]; q++) {
                int vi = oe_lists[s][q];
                bb[n_in + q].Buffer = c->vprod[vi].res;
                bb[n_in + q].Offset = c->vprod[vi].off;
                bb[n_in + q].SizeInBytes = c->vprod[vi].sz;
                bd[n_in + q].Type = DML_BINDING_TYPE_BUFFER;
                bd[n_in + q].Desc = &bb[n_in + q];
            }
            if (oe_cnt[s]) c->scbts[s]->BindOutputs((UINT)oe_cnt[s], bd + n_in);
            printf("[slice %d] bound in=%u out=%d removed=0x%08lX\n", s, n_in, oe_cnt[s],
                   (unsigned long)c->dml->GetDeviceRemovedReason());
            (void)0;
            free(bb); free(bd);
        }
        if (tb.res) {
            DML_BUFFER_BINDING x = { tb.res, tb.off, tb.sz };
            DML_BINDING_DESC xd = { DML_BINDING_TYPE_BUFFER, &x };
            c->scbts[s]->BindTemporaryResource(&xd);
        }
        if (pb2.res) {
            DML_BUFFER_BINDING x = { pb2.res, pb2.off, pb2.sz };
            DML_BINDING_DESC xd = { DML_BINDING_TYPE_BUFFER, &x };
            c->scbts[s]->BindPersistentResource(&xd);
        }
        c->sctmp[s] = tb;
        c->scpers[s] = pb2;
        if (!ok) return false;


        DML_BINDING_PROPERTIES gbp = c->scops[s]->GetBindingProperties();
        if (gbp.PersistentResourceSize == 0) {
            printf("[graph] slice %d: no persistent, skip initializer\n", s);
            (void)0;
            continue;
        }
        IDMLCompiledOperator* cops1[1] = { c->scops[s] };
        IDMLDispatchable* init = NULL;
        HRESULT hri = c->dml->CreateOperatorInitializer(1, cops1, IID_PPV_ARGS(&init));
        if (FAILED(hri)) {
            derr("slice %d initializer create hr=0x%08lX (d3d12=0x%08lX dml=0x%08lX) ops=%d pers=%llu",
                 s, (unsigned long)hri,
                 (unsigned long)(c->d3d ? c->d3d->GetDeviceRemovedReason() : 0),
                 (unsigned long)c->dml->GetDeviceRemovedReason(),
                 (int)1, (unsigned long long)gbp.PersistentResourceSize);
            return false;
        }
        DML_BINDING_PROPERTIES ibp = init->GetBindingProperties();
        ID3D12Resource* itmp = NULL;
        if (ibp.TemporaryResourceSize)
            itmp = make_buf(c->d3d, ibp.TemporaryResourceSize, D3D12_HEAP_TYPE_DEFAULT,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        DML_BINDING_TABLE_DESC ibtd;
        ibtd.Dispatchable = init;
        ibtd.CPUDescriptorHandle = { c->cpu_h.ptr + (SIZE_T)c->heap_ptr_base * c->inc };
        ibtd.GPUDescriptorHandle = { c->gpu_h.ptr + (UINT64)c->heap_ptr_base * c->inc };
        ibtd.SizeInDescriptors = ibp.RequiredDescriptorCount > 16 ? ibp.RequiredDescriptorCount : 16;
        IDMLBindingTable* ibt = NULL;
        if (FAILED(c->dml->CreateBindingTable(&ibtd, IID_PPV_ARGS(&ibt)))) {
            derr("slice %d init binding table fail", s);
            if (itmp) itmp->Release();
            init->Release();
            return false;
        }
        c->heap_ptr_base += ibtd.SizeInDescriptors;
        if (itmp) {
            DML_BUFFER_BINDING x = { itmp, 0, ibp.TemporaryResourceSize };
            DML_BINDING_DESC xd = { DML_BINDING_TYPE_BUFFER, &x };
            ibt->BindTemporaryResource(&xd);
        }
        /* initializer 绑定（官方序列）：inputs 每个目标算子一项（无自有输入时用 NONE 占位），
         * outputs 是该算子的持久资源。1 个 slice = 1 个编译算子。 */
        DML_BUFFER_BINDING ipb = { c->scpers[s].res, c->scpers[s].off, c->scpers[s].sz };
        DML_BINDING_DESC   ipd = { DML_BINDING_TYPE_BUFFER, &ipb };
        DML_BINDING_DESC   ind = { DML_BINDING_TYPE_NONE, NULL };
        if (c->scpers[s].res) ibt->BindOutputs(1, &ipd);
        /* OWNED_BY_DML 输入的数据在 init 时绑定（DML 永久持有，执行时无需再绑）。
         * 官方要求每个算子一项 BUFFER_ARRAY；这里仍按槽位 NONE 占位，graph 模式另有
         * edge unresolved 问题（开发文档 B13），暂不作为主路径。 */
        if (owned_cnt[s]) {
            UINT n_in = (UINT)n_slots_used;
            DML_BUFFER_BINDING* ob =
                (DML_BUFFER_BINDING*)malloc(sizeof(*ob) * (size_t)(n_in + 2));
            DML_BINDING_DESC* od = (DML_BINDING_DESC*)malloc(sizeof(*od) * (size_t)(n_in + 2));
            if (ob && od) {
                for (UINT q = 0; q < n_in; q++) {
                    int old_idx = -1;
                    for (int t = 0; t < c->n_vprod; t++)
                        if (slot_map[t] == (int)q) { old_idx = t; break; }
                    ob[q].Buffer = (old_idx >= 0 && c->vprod[old_idx].owned)
                                   ? c->vprod[old_idx].res : NULL;
                    ob[q].Offset = (old_idx >= 0) ? c->vprod[old_idx].off : 0;
                    ob[q].SizeInBytes = (old_idx >= 0) ? c->vprod[old_idx].sz : 0;
                    /* Type=NONE 时 Desc 必须是 NULL，否则 DML 判非法并移除设备 */
                    if (ob[q].Buffer) { od[q].Type = DML_BINDING_TYPE_BUFFER; od[q].Desc = &ob[q]; }
                    else { od[q].Type = DML_BINDING_TYPE_NONE; od[q].Desc = NULL; }
                }
                ibt->BindInputs(n_in, od);
                free(ob); free(od);
            }
        }
        else ibt->BindInputs(1, &ind);   /* 无 OWNED 输入也必须显式占位，否则报"expects something bound for input" */
        if (!submit_wait(c)) {
            ibt->Release();
            if (itmp) itmp->Release();
            init->Release();
            return false;
        }
        {
            ID3D12GraphicsCommandList* icl = c->pending_list;
            ID3D12DescriptorHeap* heaps[1] = { c->heap };
            icl->SetDescriptorHeaps(1, heaps);
            c->rec->RecordDispatch(icl, init, ibt);
            uav_barrier(icl);
        }
        if (!submit_flush(c)) {
            ibt->Release();
            if (itmp) itmp->Release();
            init->Release();
            return false;
        }
        ibt->Release();
        if (itmp) itmp->Release();
        init->Release();
        printf("[graph] slice %d initializer dispatched\n", s);
        (void)0;
    }
    for (int k = 0; k < N; k++) {
        if (c->ops[k].dop) { c->ops[k].dop->Release(); c->ops[k].dop = NULL; }
    }
    c->n_scops = nslice;
    printf("[graph] all CompileGraph done, removed=0x%08lX\n",
           (unsigned long)c->dml->GetDeviceRemovedReason());
    (void)0;

    return true;
}

/* ================= public API ================= */

static void ytrace2(const char* msg)
{
    HANDLE h = CreateFileA("YOLO_dml_trace.txt", GENERIC_WRITE, FILE_SHARE_READ, NULL,
                           OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h != INVALID_HANDLE_VALUE) {
        DWORD w = 0;
        SetFilePointer(h, 0, NULL, FILE_END);
        WriteFile(h, msg, (DWORD)strlen(msg), &w, NULL);
        WriteFile(h, "\r\n", 2, &w, NULL);
        CloseHandle(h);
    }
}

static YInt64 qpc_us_now(void);   /* fwd decl: defined later, used by create timing */
void* ydml_create(YGraph* g)
{
    const YInt64 yt0 = qpc_us_now();
    ytrace2("create: enter");
    if (!g || !g->built) { derr("graph not built"); return NULL; }
    if (!ygpu_ready()) { derr("gpu not enabled"); return NULL; }
    ytrace2("create: gpu_ready");

    if (!s_dmlmod) {
        s_dmlmod = LoadLibraryA("directml.dll");
        if (!s_dmlmod) { derr("directml.dll missing"); return NULL; }
        s_pCreate = (PFN_DMLCreateDevice)GetProcAddress(s_dmlmod, "DMLCreateDevice");
        if (!s_pCreate) { derr("DMLCreateDevice missing"); return NULL; }
    }

    YDml* c = new YDml();
    static int owndevice = -1;
    if (owndevice < 0) { const char* e = getenv("YDML_OWNDEV"); owndevice = (e && e[0]) ? 1 : 0; }
    if (owndevice) {
        /* 自建设备对（复刻 v7 探针路径） */
        IDXGIFactory1* f = NULL; IDXGIAdapter1* a = NULL;
        if (!s_pFactory1) {
            HMODULE hx = LoadLibraryA("dxgi.dll");
            s_pFactory1 = (PFN_CreateDXGIFactory1)GetProcAddress(hx, "CreateDXGIFactory1");
            HMODULE hd = LoadLibraryA("d3d12.dll");
            s_pD3D12 = (PFN_D3D12CreateDevice)GetProcAddress(hd, "D3D12CreateDevice");
        }
        if (FAILED(s_pFactory1(IID_PPV_ARGS(&f)))) { derr("factory"); delete c; return NULL; }
        f->EnumAdapters1(0, &a);
        if (FAILED(s_pD3D12(a, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&c->d3d)))) { derr("own d3d"); delete c; return NULL; }
        if (!s_pCreate) {
            s_dmlmod = LoadLibraryA("directml.dll");
            s_pCreate = (PFN_DMLCreateDevice)GetProcAddress(s_dmlmod, "DMLCreateDevice");
        }
        if (FAILED(s_pCreate(c->d3d, DML_CREATE_DEVICE_FLAG_NONE, IID_PPV_ARGS(&c->dml)))) { derr("own dml"); delete c; return NULL; }
        c->own_dev = 1;
        a->Release(); f->Release();
        printf("[ydml] own device pair\n"); (void)0;
    } else {
        c->d3d = (ID3D12Device*)ygpu_d3d_device();
        c->dml = (IDMLDevice*)ygpu_dml_device();
    }
    if (!c->d3d || !c->dml) { derr("device ptr null"); delete c; return NULL; }
    ytrace2("create: devices ok");

    /* 执行路径选择。默认【逐算子】（graph_mode=0）：
     *  - 2026-10-21 实测定案：关掉 meta command 后逐算子路径 321 个算子 tmp=0 pers=0、
     *    initializer 为 0、前向成功，与 CPU 对拍 max_rel_err=1.87e-04，10 次平均
     *    9.3 ms/run（CPU 83.7 ms）。
     *  - graph 路径（IDMLDevice1::CompileGraph 分片）仍有未解决的连边问题：
     *    `graph edge unresolved @op133 in2 (vi=-1 res=00000000)`，故不再作默认。
     *  - 需要试 graph 时用 YDML_GRAPH=1；旧的 YDML_NOGRAPH 仍被识别（等价于默认）。 */
    c->dml->QueryInterface(IID_PPV_ARGS(&c->dml1));
    {
        static int mode = -1;
        if (mode < 0) {
            const char* eg = getenv("YDML_GRAPH");
            mode = (eg && eg[0]) ? 1 : 0;
        }
        c->graph_mode = (c->dml1 && mode) ? 1 : 0;
    }
    ytrace2("create: graph_mode resolved");
    printf("[ydml] graph_mode=%d dml1=%p\n", c->graph_mode, (void*)c->dml1);
    (void)0;
    c->gg = g;

    /* 26n 这类「图内 NMS」模型的尾部是整数索引链（TopK/GatherElements/Div/Mod）。
     * 2026-10-21 已与 CPU 逐元素对拍通过（max_rel_err=1.83e-04，1800 元），
     * 索引链默认走 DML。若将来某模型在这条链上出问题，用 YDML_CPU_IDXCHAIN=1
     * 可强制退回 CPU 回退，便于隔离定位。 */
    if (getenv("YDML_CPU_IDXCHAIN")) {
        for (int i = 0; i < g->n_nodes; i++) {
            const char* op = g->nodes[i].op;
            if (!strcmp(op, "TopK") || !strcmp(op, "GatherElements")) {
                derr("graph has %s at node #%d: forced CPU by YDML_CPU_IDXCHAIN", op, i);
                delete c;
                return NULL;
            }
        }
    }

    { char yb[192]; _snprintf(yb,192,"create: ptr d3d=%p dml=%p dml1=%p gm=%d\r\n",(void*)c->d3d,(void*)c->dml,(void*)c->dml1,c->graph_mode); ytrace2(yb); }
    c->inc = c->d3d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    ytrace2("create: inc ok");

    {
        ytrace2("create: infra begin");
        D3D12_COMMAND_QUEUE_DESC qd = {};
        qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        if (FAILED(c->d3d->CreateCommandQueue(&qd, IID_PPV_ARGS(&c->queue))) ||
            FAILED(c->d3d->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&c->alloc))) ||
            FAILED(c->d3d->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, c->alloc, NULL, IID_PPV_ARGS(&c->cl))) ||
            FAILED(c->d3d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&c->fence))) ||
            FAILED(c->dml->CreateCommandRecorder(IID_PPV_ARGS(&c->rec)))) {
            derr("infra create fail");
            release_all(c); delete c; return NULL;
        }
        ytrace2("create: infra com ok");
        c->ev = CreateEventA(NULL, FALSE, FALSE, NULL);
        cl_selftest(c, "A-after-infra");
        ytrace2("create: infra ok");
        { char yb[128]; _snprintf(yb,128,"create: T1_infra=%lldus\r\n",(long long)(qpc_us_now()-yt0)); ytrace2(yb); }
    }

    dtrace("[create] start values\r\n");
    /* ---------- 1. 值布局 ---------- */
    for (int i = 0; i < g->n_values; i++) {
        const YTensor& t = g->values[i].t;
        if (t.dtype == YT_F32 && t.numel > 0 && t.ndim >= 1 && t.ndim <= 4)
            vl_from_tensor(c->val[i], t);
    }
    c->in_vi = g->in_idx[0];
    c->out_vi = g->out_idx[0];
    {
        const YTensor& ti = g->values[c->in_vi].t;
        const YTensor& to = g->values[c->out_vi].t;
        if (ti.dtype != YT_F32 || to.dtype != YT_F32) { derr("io not f32"); release_all(c); delete c; return NULL; }
        if (g->n_outputs < 1 || g->n_outputs > 8) {
            derr("n_outputs=%d out of range", g->n_outputs);
            release_all(c); delete c; return NULL;
        }
        c->n_out = g->n_outputs;
        {
            UINT64 reach = 0;
            for (int k = 0; k < c->n_out; k++) {
                int vi = g->out_idx[k];
                if (vi < 0 || vi >= g->n_values) {
                    derr("out_idx[%d]=%d invalid", k, vi);
                    release_all(c); delete c; return NULL;
                }
                const YTensor& tk = g->values[vi].t;
                if (tk.dtype != YT_F32 || tk.numel <= 0) {
                    derr("out[%d] dtype/numel bad (%d/%d)", k, (int)tk.dtype, tk.numel);
                    release_all(c); delete c; return NULL;
                }
                c->out_vi_all[k] = vi;
                c->out_off[k] = align256(reach);
                c->out_len[k] = (UINT64)tk.numel * 4;
                reach = c->out_off[k] + c->out_len[k];
            }
            c->out_bytes = reach;                 /* res_out / res_rb 的总大小 */
            c->out_vi = c->out_vi_all[0];
        }
        c->in_bytes = (UINT64)ti.numel * 4;
    }

    /* ---------- 2. 转置视图 / 重塑别名 ---------- */
    for (int i = 0; i < g->n_nodes; i++) {
        YMNode* nd = &g->nodes[i];
        if (!nd->op[0] || strcmp(nd->op, "Transpose")) continue;
        int ivi = nd->in_idx[0], ovi = nd->out_idx[0];
        if (ovi < 0 || ivi < 0) continue;
        int rank = (int)c->val[ivi].nd;
        if (rank < 1 || rank > 4) { derr("transpose rank %d", rank); release_all(c); delete c; return NULL; }
        int perm[4];
        if (nd->n_axes == rank) { for (int d = 0; d < rank; d++) perm[d] = (int)nd->axes[d]; }
        else { for (int d = 0; d < rank; d++) perm[d] = rank - 1 - d; }
        VLayout in = c->val[ivi];
        VLayout& o = c->val[ovi];
        o.res = NULL; o.offset = 0;
        o.nd = (UINT)rank;
        UINT64 span = 1;
        for (int d = 0; d < rank; d++) {
            int s = perm[d];
            if (s < 0 || s >= rank) { derr("transpose perm"); release_all(c); delete c; return NULL; }
            o.dims[d] = in.dims[s];
            o.strides[d] = in.strides[s];
            span += (o.dims[d] ? o.dims[d] - 1 : 0) * o.strides[d];
        }
        o.contig = false;
        o.bytes = span * 4;
        c->alias[ovi] = -3;
    }
    for (int i = 0; i < g->n_nodes; i++) {
        YMNode* nd = &g->nodes[i];
        if (!nd->op[0]) continue;
        if (strcmp(nd->op, "Reshape") && strcmp(nd->op, "Flatten") &&
            strcmp(nd->op, "Unsqueeze") && strcmp(nd->op, "Squeeze")) continue;
        int ivi = nd->in_idx[0], ovi = nd->out_idx[0];
        if (ovi < 0 || ivi < 0) continue;
        vl_from_tensor(c->val[ovi], g->values[ovi].t);
        int src = ivi, guard = 0;
        while (guard++ < 256) {
            if (c->alias[src] >= 0) { src = c->alias[src]; continue; }
            if (c->alias[src] == -3) {
                int p = -1;
                for (int k = i - 1; k >= 0; k--)
                    if (g->nodes[k].op[0] && g->nodes[k].out_idx[0] == src) { p = g->nodes[k].in_idx[0]; break; }
                if (p < 0) break;
                src = p;
                continue;
            }
            break;
        }
        if (src < 0) {
            derr("reshape chain broken: node=%d(%s) in=%d out=%d src=%d", i, nd->op, ivi, ovi, src);
            release_all(c); delete c; return NULL;
        }
        if (!c->val[src].nd) {
            /* 链尾落在「还没分配 layout 的中间张量」上（典型：Split/Conv 的输出，
             * 它们的 layout 要到第 4 段 emit 时才建立）。
             * 以前这里直接判失败 → 整个模型回退 CPU，实测 yolo11n-seg 每次都栽在
             * node=369(Unsqueeze) in=612 上。
             * 正确做法：这类链不要 alias，改走 -2「运行时逐元素拷贝」，
             * 到 emit 到自己这一步时生产者的 layout 一定已经建好。 */
            if (y_verbose())
                printf("[alias] node=%d(%s) src=%d layout pending -> copy path\n", i, nd->op, src);
            c->alias[ovi] = -2;
            continue;
        }
        /* 图输出绝不能走纯别名：纯别名会把 val[ovi].res 改写成源的 act 缓冲，
         * 创建阶段绑到 res_out 的输出槽就再也无人写入（实测 26n：输出全 0，
         * YDML_PROBE 预填后读回仍是预填数据 → 证明 res_out 一次都没被写）。
         * 这类节点（26n 尾部是 Reshape/Squeeze）一律改走 identity 拷贝。 */
        if (is_graph_out(c, ovi)) c->alias[ovi] = -2;
        else c->alias[ovi] = c->val[src].contig ? src : -2;
    }

    /* ---------- 3. 常量权重池布局 + 广播展开预扫描（决定 wbuf 预算）---------- */
    for (int i = 0; i < g->n_values; i++) {
        VLayout& v = c->val[i];
        if (v.res || !v.nd || v.nd > 4) continue;
        if (!g->values[i].is_const) continue;
        if (g->values[i].t.dtype != YT_F32 || g->values[i].t.numel <= 0) continue;
        v.res = c->wbuf;
        v.offset = align256(c->wbuf_used);
        c->wbuf_used = v.offset + v.bytes;
        if (c->graph_mode) v.owned = 1;
    }
    for (int i = 0; i < g->n_nodes; i++) {
        YMNode* nd = &g->nodes[i];
        if (!nd->op[0]) continue;
        if (strcmp(nd->op, "Add") && strcmp(nd->op, "Sub") &&
            strcmp(nd->op, "Mul") && strcmp(nd->op, "Div")) continue;
        int via = nd->in_idx[0], vib = nd->in_idx[1];
        if (via < 0 || vib < 0) continue;
        if (!g->values[via].is_const && !g->values[vib].is_const) continue;
        VLayout& va = c->val[via];
        VLayout& vb = c->val[vib];
        if (!va.nd || !vb.nd) continue;
        UINT64 da[4] = {1,1,1,1}, db[4] = {1,1,1,1};
        for (UINT d = 0; d < 4; d++) {
            UINT r = va.nd; if (r > 4) r = 4;
            if ((int)d >= 4 - (int)r) da[d] = va.dims[d - (4 - r)];
            r = vb.nd; if (r > 4) r = 4;
            if ((int)d >= 4 - (int)r) db[d] = vb.dims[d - (4 - r)];
        }
        bool same = true;
        for (int d = 0; d < 4; d++) if (da[d] != db[d]) { same = false; break; }
        if (same) continue;
        UINT64 tgt[4];
        for (int d = 0; d < 4; d++) tgt[d] = da[d] > db[d] ? da[d] : db[d];
        if (g->values[via].is_const) find_or_create_exp(c, g, via, tgt);
        if (g->values[vib].is_const) find_or_create_exp(c, g, vib, tgt);
    }

    /* ---------- 4. 预算 / 堆 / 资源 ---------- */
    /* wbuf 预算额外预留 32MB：emit 阶段惰性新建的广播展开副本会继续增长 */
    c->wbuf_total  = align256(c->wbuf_used) + (32ull << 20);   /* 含广播展开副本 */
    UINT64 sum_act = 0;
    for (int i = 0; i < g->n_values; i++) {
        const YTensor& t = g->values[i].t;
        if (t.dtype != YT_F32 || t.numel <= 0 || g->values[i].is_const) continue;
        sum_act += (UINT64)t.numel * 4;
    }
    /* C3: act 池的分配器是单调 bump（每个非 const 值一个偏移、从不回收），
     * 所以"不复用"时的真实需求就是 sum_act 本身。原来写 sum_act*3 + 16MB
     * 是个三倍冗余的拍脑袋值：
     *   实测 11n  sum_act=278.34MB，act 真正用到 260MB，却分配了 851MB
     *        11s  sum_act=495.01MB，act 真正用到 474MB，却分配了 1501MB
     *        11m  sum_act=1003.8MB                     分配 3027MB（32 位给不出）
     * 三个模型实测 act_used/sum_act = 0.94，sum_act + 16MB 有约 13% 余量。
     * YDML_ACT=<MB> 可手工覆盖，给低显存机器留个阀门。 */
    c->act_total = align256(sum_act) + (16ull << 20);
    {
        const char* _ae = getenv("YDML_ACT");
        if (_ae && _ae[0]) {
            UINT64 _av = (UINT64)_strtoui64(_ae, NULL, 10);
            if (_av >= 16ull) c->act_total = align256((UINT64)_av << 20);
        }
    }
    /* tmp/pers 是 DML 自己要求的临时区，尺寸只有在 compile_ops 之后才知道
     * （实测 11n 用 26MB、11s 77MB、11m 172MB，而这里给的是固定 256MB），
     * 所以默认值不敢砍。给两个环境变量让低显存机器自己压：
     *   YDML_TMP=<MB>  YDML_PERS=<MB>（下限分别为 16MB / 8MB） */
    c->tmp_total  = 256ull << 20;
    c->pers_total = 64ull << 20;
    {
        const char* _te = getenv("YDML_TMP");
        if (_te && _te[0]) {
            UINT64 _tv = (UINT64)_strtoui64(_te, NULL, 10);
            if (_tv >= 16ull) c->tmp_total = align256(_tv << 20);
        }
        {
            const char* _pe = getenv("YDML_PERS");
            if (_pe && _pe[0]) {
                UINT64 _pv = (UINT64)_strtoui64(_pe, NULL, 10);
                if (_pv >= 8ull) c->pers_total = align256(_pv << 20);
            }
        }
    }

    {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 16384;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(c->d3d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&c->heap)))) {
            derr("heap create fail");
            release_all(c); delete c; return NULL;
        }
        c->cpu_h = c->heap->GetCPUDescriptorHandleForHeapStart();
        c->gpu_h = c->heap->GetGPUDescriptorHandleForHeapStart();
    }

    c->wbuf    = make_buf(c->d3d, c->wbuf_total, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
    /* 32 位进程用户空间只有 2GB：直接给权重按整块分配会撞 E_OUTOFMEMORY
       （实测 e.exe 内 111MB UPLOAD 必败，独立进程同样请求却成功）。
       改为固定 8MB 暂存区 + 分块 CopyBufferRegion。 */
    { UINT64 _sb = 8ull << 20; const char* _e = getenv("YSTAGE");
      if (_e && _e[0]) { UINT64 _v = (UINT64)_strtoui64(_e, NULL, 10); if (_v >= 4096) _sb = _v; }
      c->stage_bytes = (c->wbuf_total < _sb) ? c->wbuf_total : _sb;
      c->stage_bytes = (c->stage_bytes + 255) & ~255ull; }
    c->wstage  = make_buf(c->d3d, c->stage_bytes, D3D12_HEAP_TYPE_UPLOAD,  D3D12_RESOURCE_STATE_GENERIC_READ);
    /* 预扫描阶段创建的展开副本（广播常量）与常量值：那时 c->wbuf 还是 NULL，
       它们的 v.res 存成了 NULL。这里统一回填，否则绑定时该槽为空
       （DML 报 invalid type / SizeInBytes too small），上传时也会被过滤掉。 */
    if (c->wbuf) {
        for (int q = 0; q < c->n_exp; q++) if (!c->exp[q].v.res) c->exp[q].v.res = c->wbuf;
        for (int q = 0; q < g->n_values; q++) {
            VLayout& v = c->val[q];
            if (!v.res && v.offset > 0) v.res = c->wbuf;
        }
    }
    c->act     = make_buf(c->d3d, c->act_total,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    /* tmp/pers 池直接以 UAV 态创建：DML dispatch 的 temp/pers 绑定要求 UAV，
     * Arc 驱动对 COMMON->UAV 隐式提升不可靠（mini 对照实验证实） */
    c->tmp     = make_buf(c->d3d, c->tmp_total,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    c->pers    = make_buf(c->d3d, c->pers_total, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    c->res_in  = make_buf(c->d3d, c->in_bytes,   D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    c->res_out = make_buf(c->d3d, c->out_bytes,  D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    /* 回读缓冲额外留 8 个 4KB 槽：YDML_DUMP_VI 会把中间值拷到 4096 起的槽位，
     * 与图输出的回读区（0 起）互不覆盖。 */
    c->dump_base = (c->out_bytes + 4095) & ~(UINT64)4095;   /* dump 槽起点，避开输出回读区 */
    c->res_rb  = make_buf(c->d3d, c->dump_base + 8 * 4096, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    c->instage = make_buf(c->d3d, c->in_bytes,   D3D12_HEAP_TYPE_UPLOAD,  D3D12_RESOURCE_STATE_GENERIC_READ);
    { char _m[320]; _snprintf(_m, 319, "[size] act=%llu tmp=%llu pers=%llu in=%llu out=%llu wb=%d ws=%d a=%d t=%d p=%d ri=%d ro=%d rb=%d is=%d\r\n", (unsigned long long)c->act_total, (unsigned long long)c->tmp_total, (unsigned long long)c->pers_total, (unsigned long long)c->in_bytes, (unsigned long long)c->out_bytes, c->wbuf?1:0, c->wstage?1:0, c->act?1:0, c->tmp?1:0, c->pers?1:0, c->res_in?1:0, c->res_out?1:0, c->res_rb?1:0, c->instage?1:0); dtrace(_m); }
    { char _f[256]; _snprintf(_f, 255, "[fail] bytes=%llu ht=%d hr=0x%08X wbuf_total=%llu\r\n", (unsigned long long)g_fail_bytes, g_fail_ht, (unsigned)g_fail_hr, (unsigned long long)c->wbuf_total); dtrace(_f); }
    if (!c->wbuf || !c->wstage || !c->act || !c->tmp || !c->pers ||
        !c->res_in || !c->res_out || !c->res_rb || !c->instage) {
        derr("resource create fail");
        release_all(c); delete c; return NULL;
    }
    /* 值→资源挂接 */
    c->val[c->in_vi].res  = c->res_in;   c->val[c->in_vi].offset  = 0;
    for (int k = 0; k < c->n_out; k++) {
        c->val[c->out_vi_all[k]].res    = c->res_out;
        c->val[c->out_vi_all[k]].offset = c->out_off[k];
    }
    /* YDML_OUT_DBG=1：打印图输出槽的绑定与它的生产节点/别名标记。
     * 26n 出现「建图全过但输出全 0」时，这一行能立刻区分三种情况：
     *   res 不是 res_out / alias 是纯别名（>=0）/ 生产节点根本没被 emit。 */
    /* YDML_TRACE_VI=<vi>：沿生产链向上回溯 3 层，打印每级算子与输入 vi。
     * 配合 YDML_DUMP_VI 用：先看链，再逐个 dump 找第一个全 0 的节点。 */
    /* YDML_HEAD_N=<n>：打印前 n 个节点的 op / 输出 vi / 输入 vi，用来挑 dump 目标。 */
    if (getenv("YDML_HEAD_N")) {
        int hn = atoi(getenv("YDML_HEAD_N"));
        if (hn > 0 && hn > g->n_nodes) hn = g->n_nodes;
        for (int i = 0; i < hn; i++) {
            printf("[head] #%d %s out=%d", i, g->nodes[i].op, g->nodes[i].out_idx[0]);
            for (int j = 0; j < g->nodes[i].n_in; j++) printf(" in[%d]=%d", j, g->nodes[i].in_idx[j]);
            printf("\n");
        }
        (void)0;
    }
    if (getenv("YDML_TRACE_VI")) {
        int tv = atoi(getenv("YDML_TRACE_VI"));
        for (int depth = 0; depth < 4 && tv >= 0; depth++) {
            int found = -1;
            for (int i = 0; i < g->n_nodes; i++) if (g->nodes[i].out_idx[0] == tv) { found = i; break; }
            if (found < 0) { printf("[trace] vi=%d <- (no producer: graph input or const)\n", tv); (void)0; break; }
            printf("[trace] vi=%d <- #%d %s n_in=%d bytes=%llu\n", tv, found, g->nodes[found].op,
                   g->nodes[found].n_in, (unsigned long long)c->val[tv].bytes);
            for (int j = 0; j < g->nodes[found].n_in; j++) {
                int iv = g->nodes[found].in_idx[j];
                VLayout& vl = c->val[iv];
                printf("[trace]      in[%d]=%d nd=%u dims=%llux%llux%llux%llu bytes=%llu dt=%d const=%d alias=%d\n",
                       j, iv, (UINT)vl.nd,
                       (unsigned long long)vl.dims[0], (unsigned long long)vl.dims[1],
                       (unsigned long long)vl.dims[2], (unsigned long long)vl.dims[3],
                       (unsigned long long)vl.bytes, vl.dt,
                       iv >= 0 && iv < YM_MAX_VALUES ? (int)g->values[iv].is_const : -1,
                       (iv >= 0 && iv < YM_MAX_VALUES) ? c->alias[iv] : -99);
            }
            (void)0;
            tv = g->nodes[found].in_idx[0];
        }
    }
    if (getenv("YDML_OUT_DBG")) {
        printf("[dbg] n_nodes=%d n_ops=%d out_vi=%d\n", g->n_nodes, c->n_ops, c->out_vi);
        for (int k = 0; k < c->n_out; k++) {
            int vi = c->out_vi_all[k];
            VLayout& ov = c->val[vi];
            printf("[out] k=%d vi=%d res=%p off=%llu bytes=%llu dt=%d nd=%u dims=%llu,%llu,%llu,%llu alias=%d\n",
                   k, vi, (void*)ov.res, (unsigned long long)ov.offset, (unsigned long long)ov.bytes,
                   ov.dt, ov.nd,
                   (unsigned long long)ov.dims[0], (unsigned long long)ov.dims[1],
                   (unsigned long long)ov.dims[2], (unsigned long long)ov.dims[3], c->alias[vi]);
            for (int i = 0; i < g->n_nodes; i++) {
                if (g->nodes[i].out_idx[0] == vi) {
                    printf("[out]   producer #%d op=%s alias=%d n_in=%d\n", i, g->nodes[i].op, c->alias[vi], g->nodes[i].n_in);
                    for (int j = 0; j < g->nodes[i].n_in; j++)
                        printf("[out]     in[%d] vi=%d nd=%u bytes=%llu\n", j, g->nodes[i].in_idx[j],
                               (UINT)c->val[g->nodes[i].in_idx[j]].nd,
                               (unsigned long long)c->val[g->nodes[i].in_idx[j]].bytes);
                    break;
                }
            }
            (void)0;
        }
    }
    /* graph 模式：模型输入 = 图输入槽（vprod 下标 0，首个登记） */
    if (c->graph_mode) c->n_vprod = 0, vprod_slot_of(c, c->val[c->in_vi]);

    /* ---------- 5/6. 编译全部算子（graph 模式只建不编）---------- */
    /* 权重上传移到 emit 之后：广播展开副本可能在 emit 阶段惰性创建，
       其 wbuf 区必须在创建后再上传才有效 */
    bool wupload = false;
    dtrace("[create] before compile_ops\r\n");
    if (!compile_ops(c, g, wupload)) { release_all(c); delete c; return NULL; }
    printf("[ydml] ops=%d act=%I64u/%I64uMB tmp=%I64u/%I64uMB heap=%u\n",
           c->n_ops, c->act_used >> 20, c->act_total >> 20,
           c->tmp_used >> 20, c->tmp_total >> 20, c->heap_used);
    (void)0;
    if (c->wbuf_used > 0 && !upload_weights(c, g)) { release_all(c); delete c; return NULL; }
    printf("[ydml] upload ok wbuf=%I64uKB exp=%d\n", c->wbuf_used >> 10, c->n_exp);
    (void)0;

    if (c->graph_mode) {
        /* graph 模式：组装边 -> CompileGraph -> 单 initializer -> 执行绑定 */
        if (!build_and_compile_graph(c, g)) { release_all(c); delete c; return NULL; }
    } else {
        /* ---------- 7. 全部绑定表创建+绑定（必须在任何 dispatch 之前）---------- */
        if (!bind_all(c)) { release_all(c); delete c; return NULL; }
        printf("[check] bind_all 之后: d3d12=0x%08lX dml=0x%08lX\n",
               (unsigned long)c->d3d->GetDeviceRemovedReason(),
               (unsigned long)c->dml->GetDeviceRemovedReason());
        (void)0;

        /* ---------- 8. 初始化器 dispatch（逐算子） ----------
         * 2026-10-21 根因：init->GetBindingProperties() 在本机（Intel 驱动 +
         * DirectML 1.15）上返回 tmp=0 pers=0，于是既不绑临时资源也不绑持久资源，
         * RecordDispatch 时调试层报：
         *   "The dispatchable object (IDMLOperatorInitializer) expects something
         *    to be bound for output, but no bindings were set on the binding table."
         * 接着 Removing Device，下一轮 CreateOperatorInitializer 才收到 0x887A0005，
         * 看上去像"创建失败"，其实设备是在**上一次 dispatch** 被移除的。
         * 修法三条：
         *   1) 临时资源尺寸回退到算子自身的 tmp.sz（initializer 的属性不可信）。
         *   2) 持久资源**不再另建**，直接绑该算子在 c->pers 里的那一段：
         *      执行期读的就是这段；另建缓冲区会让 init 写的数据执行期读不到。
         *   3) 因此必须逐算子建 initializer。合并成批时 DML 把 N 个算子的持久数据
         *      从绑定偏移 0 起连续写，和引擎的 per-op 偏移对不上。 */
        {
            int batches = 0;
            const YInt64 yt2 = qpc_us_now();
            { char yb[128]; _snprintf(yb,128,"create: T2_build=%lldus\r\n",(long long)(yt2-yt0)); ytrace2(yb); }
            if (getenv("YDML_NOINIT")) {
                printf("[ydml] YDML_NOINIT=1：跳过 initializer（A/B 用）\n");
                (void)0;
                goto init_done;
            }
            for (int i = 0; i < c->n_ops; i++) {
                OpEntry& q = c->ops[i];
                if (!q.pers.sz) continue;   /* 无持久资源：不需要也不允许建 initializer */
                IDMLCompiledOperator* cops1[1] = { q.cop };
                IDMLDispatchable* init = NULL;
                HRESULT hi = c->dml->CreateOperatorInitializer(1, cops1, IID_PPV_ARGS(&init));
                if (FAILED(hi)) {
                    derr("initializer create hr=0x%08lX (op%d d3d12=0x%08lX)",
                         (unsigned long)hi, i, (unsigned long)c->d3d->GetDeviceRemovedReason());
                    release_all(c); delete c; return NULL;
                }
                {   /* 给 initializer 也设名字：否则调试层只报 <unnamed>，只能靠推断定位 */
                    wchar_t inm[32];
                    swprintf_s(inm, 32, L"init-op%d", i);
                    init->SetName(inm);
                }
                DML_BINDING_PROPERTIES ibp = init->GetBindingProperties();
                UINT64 tmpSz = ibp.TemporaryResourceSize ? ibp.TemporaryResourceSize : q.tmp.sz;
                ID3D12Resource* tmpR = NULL;
                if (tmpSz)
                    tmpR = make_buf(c->d3d, tmpSz, D3D12_HEAP_TYPE_DEFAULT,
                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                UINT descs = ibp.RequiredDescriptorCount > 16 ? ibp.RequiredDescriptorCount : 16;
                DML_BINDING_TABLE_DESC btd;
                btd.Dispatchable = init;
                btd.CPUDescriptorHandle = { c->cpu_h.ptr + (SIZE_T)c->heap_ptr_base * c->inc };
                btd.GPUDescriptorHandle = { c->gpu_h.ptr + (UINT64)c->heap_ptr_base * c->inc };
                btd.SizeInDescriptors = descs;
                IDMLBindingTable* bt = NULL;
                if (FAILED(c->dml->CreateBindingTable(&btd, IID_PPV_ARGS(&bt)))) {
                    derr("init binding table fail (op%d)", i);
                    if (tmpR) tmpR->Release();
                    init->Release();
                    release_all(c); delete c; return NULL;
                }
                c->heap_ptr_base += descs;
                /* 官方绑定序列（learn.microsoft.com IDMLOperatorInitializer::Remarks）：
                 *   inputs  = 每个目标算子一个绑定，写该算子的输入（OWNED_BY_DML 数据）；
                 *             没有自有输入时必须显式绑 NONE，不能"不调用 BindInputs"
                 *   outputs = 每个目标算子的【持久资源】（不是 BindPersistentResource！）
                 *   temp    = 照常
                 * 官方同时说明：initializer 自身永远不需要持久资源，
                 * GetBindingProperties 对 initializer 恒返回 PersistentResourceSize=0。 */
                DML_BUFFER_BINDING tb2 = { tmpR, 0, tmpSz };
                DML_BINDING_DESC   td2 = { DML_BINDING_TYPE_BUFFER, &tb2 };
                DML_BUFFER_BINDING pb2 = { c->pers, q.pers.off, q.pers.sz };
                DML_BINDING_DESC   pd2 = { DML_BINDING_TYPE_BUFFER, &pb2 };
                DML_BINDING_DESC   nd2 = { DML_BINDING_TYPE_NONE, NULL };
                bt->BindInputs(1, &nd2);
                bt->BindOutputs(1, &pd2);
                if (tmpR) bt->BindTemporaryResource(&td2);
                if (!submit_wait(c)) {
                    bt->Release();
                    if (tmpR) tmpR->Release();
                    init->Release();
                    release_all(c); delete c; return NULL;
                }
                {
                    ID3D12GraphicsCommandList* bcl = c->pending_list;
                    ID3D12DescriptorHeap* heaps[1] = { c->heap };
                    bcl->SetDescriptorHeaps(1, heaps);
                    c->rec->RecordDispatch(bcl, init, bt);
                    uav_barrier(bcl);
                }
                if (!submit_flush(c)) {
                    bt->Release();
                    if (tmpR) tmpR->Release();
                    init->Release();
                    release_all(c); delete c; return NULL;
                }
                printf("[init] ok op%d tmp=%llu pers=%llu d3d12=0x%08lX\n", i,
                       (unsigned long long)tmpSz, (unsigned long long)q.pers.sz,
                       (unsigned long)c->d3d->GetDeviceRemovedReason()); (void)0;
                bt->Release();
                if (tmpR) tmpR->Release();
                init->Release();
                batches++;
            }
            /* pers=0 的图（关掉 meta command 后就是常态）一个 initializer 都不建，
             * 此时 pending_list 为 NULL，这里必须跳过 —— 否则会把"没有东西可提交"
             * 当错误报成 "no pending list"。 */
            if (batches && !submit_flush(c)) { release_all(c); delete c; return NULL; }
            printf("[ydml] initializer dispatched ops=%d\n", batches);
            (void)0;
        init_done: ;
        }
    }

    { char yb[160]; _snprintf(yb,160,"create: T3_init=%lldus total=%lldus\r\n",(long long)(qpc_us_now()-yt0),(long long)(qpc_us_now()-yt0)); ytrace2(yb); }
    c->built_w = g->input_w;
    c->built_h = g->input_h;
    c->ok = true;
    c->cl->Close();   /* park closed; forward() resets */
    return (void*)c;
}


void ydml_destroy(void* ctx)
{
    ytrace2("destroy: enter");
    YDml* c = (YDml*)ctx;
    if (!c) return;
    release_all(c);
    delete c;
}

int ydml_invalidate(void* ctx, YGraph* g, int w, int h)
{
    ytrace2("invalidate: enter");
    YDml* c = (YDml*)ctx;
    if (!c) return 0;
    return (c->built_w != w || c->built_h != h) ? 1 : 0;
}

/* 计时包装：ym_stage_us(g,1) 是「前向计算」的唯一来源，CPU 路径在 ym_forward 里写。
 * GPU 路径以前从来不写它，于是「33 视觉_取性能统计」在 GPU 模式下报的是上一次 CPU 前向的旧值
 * （实测 11m 报 586 ms，而引擎级 DML 只有 32 ms）——数字不可信比没数字更糟，这里补上。 */
YStatus ydml_forward_impl(void* ctx, YGraph* g, const float* input_chw, YTensor* out);

/* 本地 QPC 取微秒：yqpc_* 在 C 侧导出但没有 extern "C"，C++ 里链接会找不到符号
 * （LNK2001 _yqpc_us_since），所以这里直接用 QPC。 */
static YInt64 qpc_us_now(void)
{
    static LARGE_INTEGER freq = { 0 };
    LARGE_INTEGER c;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return (YInt64)((double)c.QuadPart * 1000000.0 / (double)freq.QuadPart);
}

YStatus ydml_forward(void* ctx, YGraph* g, const float* input_chw, YTensor* out)
{
    ytrace2("forward: enter");
    { YDml* cf = (YDml*)ctx; if (cf && cf->fatal) return YERR_IO; }  /* fused: stop waiting, let upper layer fall back to CPU */
    const YInt64 t0 = qpc_us_now();
    YStatus st = ydml_forward_impl(ctx, g, input_chw, out);
    if (g) g->stage_us[1] = qpc_us_now() - t0;
    return st;
}

/* ---- C4：前向分段计时（YDML_TRACE=2 打开） ----
 * 不测清楚就上「双缓冲 + 延迟取结果」纯属自嗨：这是同步 API，
 * 调用方要的就是这一帧的结果，GPU 不等出结果根本交不了差。
 * 所以先把 31 ms 拆成 上传 / 等上一帧 / 录制 / 提交等待 / 回读 五段，
 * 看哪一段真值得动，再决定做什么。 */
static LARGE_INTEGER g_t2f;
static int    g_t2on = -1;
static double g_t2_upload, g_t2_prev, g_t2_record, g_t2_flush, g_t2_read;
static int    g_t2_n;

static void t2_init(void)
{
    if (g_t2on >= 0) return;
    const char* e = getenv("YDML_TRACE");
    g_t2on = (e && e[0] && atoi(e) >= 2) ? 1 : 0;
    if (g_t2on) QueryPerformanceFrequency(&g_t2f);
}

static double t2_us(const LARGE_INTEGER& a, const LARGE_INTEGER& b)
{
    return 1000000.0 * (double)(b.QuadPart - a.QuadPart) / (double)g_t2f.QuadPart;
}

YStatus ydml_forward_impl(void* ctx, YGraph* g, const float* input_chw, YTensor* out)
{
    YDml* c = (YDml*)ctx;
    LARGE_INTEGER t0, t1, t2, t3, t4, t5;
    if (!c || !c->ok || !g) { derr("ctx invalid"); return YERR_NOT_INIT; }
    if (!input_chw) { derr("input null"); return YERR_INVALID_ARG; }
    t2_init();
    if (g_t2on) QueryPerformanceCounter(&t0);

    if (c->built_w != g->input_w || c->built_h != g->input_h) {
        derr("input size changed (%dx%d != %dx%d), backend rebuild needed",
             g->input_w, g->input_h, c->built_w, c->built_h);
        return YERR_UNSUPPORTED;
    }

    if (getenv("YDML_IN_DBG")) {
        VLayout& iv = c->val[c->in_vi];
        printf("[in] in_vi=%d res=%p(=%d) off=%llu bytes=%llu dt=%d nd=%u dims=%llux%llu in_bytes=%llu first=%g\n",
               c->in_vi, (void*)iv.res, iv.res == c->res_in, (unsigned long long)iv.offset,
               (unsigned long long)iv.bytes, iv.dt, (UINT)iv.nd,
               (unsigned long long)iv.dims[0], (unsigned long long)iv.dims[1],
               (unsigned long long)c->in_bytes,
               input_chw ? (double)input_chw[0] : -12345.0);
        (void)0;
    }
    /* upload input */
    {
        void* m = NULL;
        D3D12_RANGE zr = { 0, 0 };
        if (FAILED(c->instage->Map(0, &zr, &m))) { derr("instage map"); return YERR_IO; }
        memcpy(m, input_chw, (size_t)c->in_bytes);
        c->instage->Unmap(0, NULL);
    }
    /* 开始一次提交：fresh allocator+list（open），全部命令录到它上面 */
    if (g_t2on) QueryPerformanceCounter(&t1);
    if (!submit_wait(c)) return YERR_IO;
    if (g_t2on) QueryPerformanceCounter(&t2);
    ID3D12GraphicsCommandList* fcl = c->pending_list;
    static int skipf = -1;
    if (skipf < 0) { const char* e = getenv("YDML_SKIP"); skipf = (e && e[0]) ? atoi(e) : 0; }
    /* 1=无堆 2=无输入拷贝/转换 4=无输出转换/拷贝 */
    ID3D12DescriptorHeap* heaps[1] = { c->heap };
    if (!(skipf & 1)) fcl->SetDescriptorHeaps(1, heaps);
    if (!(skipf & 2)) {
        fcl->CopyResource(c->res_in, c->instage);
        transition(fcl, c->res_in, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    /* 图输出以 UAV 写入：dispatch 前显式转 UAV（buffer 执行后 decay 回 COMMON）。
     * 同时显式转换所有 DML 绑定资源（wbuf/gtmp/gpers 均已 decay 到 COMMON，
     * 不依赖驱动对 COMMON->UAV 隐式提升的支持） */
    if (!(skipf & 4)) {
        /* YDML_PROBE=1：首次 dispatch 前把输入数据预填 res_out，
         * 若读回仍是它则证明 dispatch 从未写输出 */
        static int probe = -1;
        static int fwd_cnt = 0;
        if (probe < 0) { const char* e = getenv("YDML_PROBE"); probe = (e && e[0]) ? 1 : 0; }
        if (probe && fwd_cnt == 0) {
            fcl->CopyResource(c->res_out, c->instage);
            printf("[probe] res_out prefilled with input data\n");
            (void)0;
        }
        fwd_cnt++;
        transition(fcl, c->res_out, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    if (c->wbuf) transition(fcl, c->wbuf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (c->gtmp) transition(fcl, c->gtmp, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (c->gpers) transition(fcl, c->gpers, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    static int kmax = -1;
    if (kmax < 0) { const char* e = getenv("YDML_K"); kmax = (e && e[0]) ? atoi(e) : 1000000; }
    /* C4 诊断：YDML_NOBAR=1 跳过逐算子的 UAV 屏障。
     * UAV(NULL) 是"全设备 UAV 写后读"硬同步，每算子上一个等于把 GPU 完全串行化。
     * 这个开关**会让结果不正确**（跨算子无序执行），只为测出"屏障吃掉多少时间"的
     * 上界，据此判断「合并屏障」值不值得做。默认关闭，永远不要在产品里打开。 */
    static int nobar = -1;
    if (nobar < 0) { const char* e = getenv("YDML_NOBAR"); nobar = (e && e[0] == '1') ? 1 : 0; }
    /* C4b：屏障策略。默认 3 = 依赖分析 + 按资源（实测 6 个模型输出指纹与现状逐一相同，
     * yolo11n 前向 10.62→10.26 ms）。YDML_BAR=0 可退回"每条 dispatch 后一条全局屏障"，
     * 这是排错时的对照开关——任何"结果不对"的怀疑都先用它排除屏障因素。 */
    static int barmode = -1;
    if (barmode < 0) {
        const char* e = getenv("YDML_BAR");
        barmode = (e && e[0]) ? atoi(e) : 3;
        g_bar_stat = getenv("YDML_BARSTAT") ? 1 : 0;
    }
    if (c->graph_mode) {
        /* 逐片 dispatch + UAV 屏障（片间经共享池衔接） */
        for (int s = 0; s < c->n_scops; s++) {
            c->rec->RecordDispatch(fcl, c->scops[s], c->scbts[s]);
            if (!nobar) uav_barrier(fcl);
        }
    } else if (barmode == 1 && !nobar) {
        /* C4b-1：按资源。本次 dispatch 绑定的每个资源各发一条 */
        g_bar_emit = 0;
        for (int i = 0; i < c->n_ops && i < kmax; i++) {
            OpEntry& e = c->ops[i];
            ID3D12Resource* rs[16]; int nrs = 0;
            for (int k = 0; k < e.n_in; k++)  bar_add_res(rs, nrs, 16, e.in[k].res);
            for (int k = 0; k < e.n_out; k++) bar_add_res(rs, nrs, 16, e.out[k].res);
            bar_add_res(rs, nrs, 16, e.tmp.res);
            bar_add_res(rs, nrs, 16, e.pers.res);
            c->rec->RecordDispatch(fcl, e.cop, e.bt);
            bar_emit(fcl, 1, rs, nrs);
        }
    } else if (barmode >= 2 && !nobar) {
        /* C4b-2/3：依赖分析。只在「本算子要读的区间被前面某算子写过」时发屏障 */
        g_npend = 0; g_bar_emit = 0; g_bar_skip = 0; g_bar_oflow = 0;
        for (int i = 0; i < c->n_ops && i < kmax; i++) {
            OpEntry& e = c->ops[i];
            ID3D12Resource* rs[8]; int nrs = 0; int need = 0;
            /* OpEntry::in[] 最多存 8 项。若该算子的输入正好是 8 个（可能更多但被截断），
             * 依赖信息不全 —— 一律发屏障，绝不赌"剩下的没有依赖"。 */
            if (e.n_in >= 8) need = 1;
            for (int k = 0; k < e.n_in; k++) {
                if (bar_pending_hit(e.in[k])) {
                    need = 1;
                    bar_add_res(rs, nrs, 8, e.in[k].res);
                }
            }
            if (g_bar_oflow) need = 1;          /* 待写集合溢出：不再分析，一律发 */
            if (need && nrs == 0 && (barmode & 1)) {
                /* 按资源模式却没查到具体资源（只可能是 n_in>=8 触发）：退回全局屏障 */
                for (int k = 0; k < e.n_in; k++) bar_add_res(rs, nrs, 8, e.in[k].res);
            }
            if (need) {
                bar_emit(fcl, barmode & 1, rs, nrs);
                g_npend = 0; g_bar_oflow = 0;   /* 屏障已把此前所有写刷完 */
            } else {
                g_bar_skip++;
            }
            c->rec->RecordDispatch(fcl, e.cop, e.bt);
            for (int k = 0; k < e.n_out; k++) bar_pending_add(e.out[k]);
        }
        /* 尾部补一条：现状是"每条 dispatch 后都有屏障"，最后一条之后也有。
         * 依赖分析模式不能悄悄把这条省掉 —— 后面紧跟 res_out 的 transition + CopyResource，
         * 虽然 transition 出 UAV 按规范自带刷新，但这条屏障只占 1/321，不值得为它赌。 */
        if (c->n_ops > 0) { uav_barrier(fcl); g_bar_emit += 1; }
    } else {
        g_bar_emit = 0;
        for (int i = 0; i < c->n_ops && i < kmax; i++) {
            c->rec->RecordDispatch(fcl, c->ops[i].cop, c->ops[i].bt);
            if (!nobar) { uav_barrier(fcl); g_bar_emit++; }
        }
    }
    if (g_bar_stat) {
        g_bar_stat = 0;
        printf("[bar] mode=%d ops=%d emit=%d skip=%d oflow=%d\n",
               barmode, c->n_ops, g_bar_emit, g_bar_skip, g_bar_oflow);
    }
    if (getenv("YDML_DISP_DBG"))
        printf("[disp] graph=%d n_scops=%d n_ops=%d kmax=%d removed=0x%08lX\n", c->graph_mode,
               c->n_scops, c->n_ops, kmax, (unsigned long)(c->d3d ? c->d3d->GetDeviceRemovedReason() : 0));

    /* YDML_DUMP_VI=<value index>：把某个中间值的显存区间拷进回读缓冲并打印前几个元素。
     * 用来定位「图输出全 0」的真正断点——比逐个改参数猜快得多。
     * 开了这个开关时输出回读被顶掉（res_rb 让给 dump），对拍会失败，属预期。 */
    dump_parse();
    if (g_dump_n > 0) {
        for (int k = 0; k < g_dump_n; k++) {
            int dv = g_dump_vi[k];
            if (dv < 0 || dv >= YM_MAX_VALUES) continue;
            if (!c->val[dv].res || !c->val[dv].bytes) continue;
            UINT64 bb = c->val[dv].bytes;
            if (bb > 4096) bb = 4096;
            /* 状态不明时不能只声明一种：wbuf 在 initializer 后已 decay 回 COMMON，
             * act 上的值在本 list 里被显式转过 UAV。两条 barrier 都发，谁匹配谁生效，
             * 另一条是 COMMON->COMMON 的合法 no-op。 */
            {
                D3D12_RESOURCE_BARRIER tb[2];
                for (int q = 0; q < 2; q++) {
                    tb[q].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    tb[q].Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
                    tb[q].Transition.pResource = c->val[dv].res;
                    tb[q].Transition.Subresource = 0;
                    tb[q].Transition.StateBefore = q ? D3D12_RESOURCE_STATE_COMMON
                                                     : D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                    tb[q].Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
                }
                fcl->ResourceBarrier(2, tb);
            }
            fcl->CopyBufferRegion(c->res_rb, c->dump_base + (UINT64)k * 4096, c->val[dv].res, c->val[dv].offset, bb);
            printf("[dumpdbg] vi=%d dst=%llu src_off=%llu bb=%llu base=%llu res=%p(=wbuf%d,=act%d,=in%d)\n",
                   dv, (unsigned long long)(c->dump_base + (UINT64)k * 4096),
                   (unsigned long long)c->val[dv].offset, (unsigned long long)bb,
                   (unsigned long long)c->dump_base, (void*)c->val[dv].res,
                   c->val[dv].res == c->wbuf, c->val[dv].res == c->act, c->val[dv].res == c->res_in);
            (void)0;
        }
    }
    /* dump 与输出回读并存：dump 占 4096 起的槽位，图输出仍写 0 起的回读区，
     * 否则 [4a] 会读到未写的残留，把"全 0"和"有值"判反。 */
    if (!(skipf & 4)) {
        transition(fcl, c->res_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        fcl->CopyResource(c->res_rb, c->res_out);   /* COMMON buffer 可作 copy 源 */
    }
    if (g_t2on) QueryPerformanceCounter(&t3);
    {
        static int tf = -1;
        if (tf < 0) { const char* e = getenv("YDML_TRACE"); tf = (e && e[0]) ? atoi(e) : 0; }
        LARGE_INTEGER t0b, t1b, tqf;
        if (tf == 1) { QueryPerformanceFrequency(&tqf); QueryPerformanceCounter(&t0b); }
        if (!submit_flush(c)) return YERR_IO;
        if (tf == 1) {
            QueryPerformanceCounter(&t1b);
            char tb[160];
            int tn = _snprintf(tb, sizeof(tb),
                "[fwd] ops=%d submit_flush=%.2fms\r\n", c->n_ops,
                (double)(t1b.QuadPart - t0b.QuadPart) * 1000.0 / (double)tqf.QuadPart);
            HANDLE hf = CreateFileA("ydml_trace.txt", FILE_APPEND_DATA,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                                    OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
            if (hf != INVALID_HANDLE_VALUE) {
                DWORD w2 = 0;
                WriteFile(hf, tb, (DWORD)tn, &w2, NULL);
                CloseHandle(hf);
            }
        }
    }
    if (g_t2on) QueryPerformanceCounter(&t4);

    /* readback：一次 Map，按每个输出的偏移分别拷出。
     * 第 0 个输出同时写进调用方给的 out；其余输出直接落回图里的 YTensor.data
     * （分割模型后续用 g->values[out_idx[1]].t.data 取 proto）。
     *
     * C6：Map 的 pReadRange 是"CPU 打算读哪些字节"的声明，原写法声明到
     * dump_base + 8*4096（比输出区多出 32KB 的 dump 槽），每次回读都多声明一截。
     * 拷贝本身早就是精确的（res_out 恰好 = sum(out_len)，见 out_bytes），
     * 所以这里只把声明改准：开 dump 时含 dump 槽，不开时只声明输出区。
     * 实测收益接近 0（本机 0.28ms 的回读里这部分不到 0.02ms），
     * 但它同时是"别谎报读取范围"的正确性问题，顺手改掉。 */
    float* src = NULL;
    D3D12_RANGE rb = { 0, (SIZE_T)((g_dump_n > 0) ? (c->dump_base + 8 * 4096) : c->out_bytes) };
    HRESULT hr = c->res_rb->Map(0, &rb, (void**)&src);
    if (FAILED(hr) || !src) { derr("readback map hr=0x%08lX", (unsigned long)hr); return YERR_IO; }
    if (g_dump_n > 0) {
        for (int k = 0; k < g_dump_n; k++) {
            int dv = g_dump_vi[k];
            if (dv < 0 || dv >= YM_MAX_VALUES) continue;
            float* dp = (float*)((char*)src + c->dump_base + (UINT64)k * 4096);
            int nq = (int)(c->val[dv].bytes / 4); if (nq > 6) nq = 6;
            printf("[dump] vi=%d dt=%d bytes=%llu=", dv, c->val[dv].dt,
                   (unsigned long long)c->val[dv].bytes);
            if (c->val[dv].dt == 1) {
                unsigned* up = (unsigned*)dp;
                for (int q = 0; q < nq; q++) printf("%u ", up[q]);
            } else {
                for (int q = 0; q < nq; q++) printf("%.3f ", dp[q]);
            }
            printf("\n");
        }
        (void)0;
    }
    for (int k = 0; k < c->n_out; k++) {
        YTensor* gv = &g->values[c->out_vi_all[k]].t;
        float* dst = NULL;
        if (k == 0 && out) {
            if (yt_alloc(out, gv->dims, gv->ndim, gv->dtype) != YOK) {
                c->res_rb->Unmap(0, NULL);
                return YERR_OUT_OF_MEMORY;
            }
            dst = (float*)out->data;
        } else {
            if (!gv->data) {
                if (yt_alloc(gv, gv->dims, gv->ndim, gv->dtype) != YOK) {
                    c->res_rb->Unmap(0, NULL);
                    return YERR_OUT_OF_MEMORY;
                }
            }
            dst = (float*)gv->data;
        }
        memcpy(dst, (const char*)src + c->out_off[k], (size_t)c->out_len[k]);
    }
    c->res_rb->Unmap(0, NULL);
    if (g_t2on) {
        QueryPerformanceCounter(&t5);
        g_t2_upload = t2_us(t0, t1);
        g_t2_prev   = t2_us(t1, t2);
        g_t2_record = t2_us(t2, t3);
        g_t2_flush  = t2_us(t3, t4);
        g_t2_read   = t2_us(t4, t5);
        g_t2_n++;
        fprintf(stderr,
            "[t2] n=%d ops=%d outs=%d | 上传 %.2f 等上一帧 %.2f 录制 %.2f 提交+等GPU %.2f 回读 %.2f | 合计 %.2f ms\n",
            g_t2_n, c->n_ops, c->n_out,
            g_t2_upload / 1000.0, g_t2_prev / 1000.0, g_t2_record / 1000.0,
            g_t2_flush / 1000.0, g_t2_read / 1000.0,
            (g_t2_upload + g_t2_prev + g_t2_record + g_t2_flush + g_t2_read) / 1000.0);
    }
    return YOK;
}

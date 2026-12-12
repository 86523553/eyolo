/*
 * ybackend.c -- 后端抽象实现（CPU 后端 + 分派器）
 *
 * CPU 后端直接包装 ym_*，行为与抽象前完全一致（验收：一条龙 47 用例 + test_detect diff）。
 * DML 后端：实现 yb_backend_dml() 返回同构结构并 yb_set_backend() 即可接入，
 *           算子图编译与 GPU 资源管理在该后端内部完成（下一批交付）。
 */
#include "ybackend.h"
#include "ydml.h"
#include "ygpu.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

static const YbBackend* g_active = NULL;

/* ---------- DML 后端（实验性：默认关闭，YOLO_BACKEND=dml 开启；失败自动回退 CPU）---------- */
static YGraph* g_dml_owner = NULL;
static void*   g_dml_ctx   = NULL;
static YGraph* g_dml_fail  = NULL;   /* 建图失败过的 graph：别每次前向都重试 */

/* 销毁当前 DML ctx（若有）。加载新模型/回退 CPU 前必须调用，
 * 否则旧 ctx 被覆盖 => 显存资源泄漏（upload 缓冲/绑定表/命令分配器全套）。 */
static void dml_drop_ctx(void)
{
    if (g_dml_ctx) {
        ydml_destroy(g_dml_ctx);
        g_dml_ctx = NULL; g_dml_owner = NULL;
    }
}

/* 惰性启用 GPU 子系统：dml 后端装载时若 ygpu 尚未初始化则尝试一次。
 * 此前 ygpu_enable 只在独立探针程序里被调用过，库路径 ygpu_ready() 恒为假，
 * 导致 YOLO_BACKEND=dml 从未真正启用（静默回退 CPU）。 */
static void dml_log(const char* msg)
{
    HANDLE hf = CreateFileA("ydml_trace.txt", FILE_APPEND_DATA,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                            OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) return;
    DWORD w = 0;
    WriteFile(hf, msg, (DWORD)strlen(msg), &w, NULL);
    CloseHandle(hf);
}

/* 回退 CPU 时给用户一条看得见的结论（stdout/stderr 会进易语言 IDE 的输出），
 * 同一原因只报一次，避免每次推理刷屏。 */
static void dml_warn_fallback(const char* why)
{
    static char last[256] = { 0 };
    if (!why || !why[0]) why = "unknown";
    if (strcmp(last, why) == 0) return;
    strncpy(last, why, sizeof(last) - 1);
    last[sizeof(last) - 1] = 0;
    char m[400];
    _snprintf(m, sizeof(m) - 1, "[YOLO GPU] 该模型未走 GPU，已回退 CPU：%s\r\n", why);
    fprintf(stderr, "%s", m);
    (void)0;
    dml_log(m);
}

static void dml_ensure_gpu(void)
{
    static int tried = 0;
    if (tried) return;
    tried = 1;
    if (ygpu_ready()) { dml_log("[ensure] already ready\r\n"); return; }
    char err[256] = { 0 };
    if (ygpu_enable(0, err, sizeof(err)))
        dml_log("[ensure] ygpu_enable OK\r\n");
    else
        dml_log("[ensure] ygpu_enable FAIL\r\n");
}

static YStatus dml_load_model(const char* path, YGraph* g)
{
    YStatus st = ym_load(path, g);
    if (st != YOK) return st;
    /* 尝试 DML 编译；失败保持 CPU 路径（ym_* 直调） */
    dml_ensure_gpu();
    if (ygpu_ready()) {
        dml_drop_ctx();
        void* ctx = ydml_create(g);
        if (ctx) {
            dml_log("[load] ydml_create OK\r\n");
        } else {
            char eb2[400];
            _snprintf(eb2, sizeof(eb2) - 1, "[load] ydml_create FAIL: %s\r\n",
                      ydml_last_error());
            dml_log(eb2);
            dml_warn_fallback(ydml_last_error());
        }
        if (ctx) { g_dml_owner = g; g_dml_ctx = ctx; }
    }
    return YOK;
}

static YStatus dml_load_model_memory(const void* data, size_t size, YGraph* g)
{
    YStatus st = ym_load_memory(data, size, g);
    if (st != YOK) return st;
    dml_ensure_gpu();
    if (ygpu_ready()) {
        dml_drop_ctx();
        void* ctx = ydml_create(g);
        if (ctx) { g_dml_owner = g; g_dml_ctx = ctx; }
        else     { dml_warn_fallback(ydml_last_error()); }
    }
    return YOK;
}

static void dml_free_model(YGraph* g)
{
    if (g_dml_owner == g && g_dml_ctx) {
        ydml_destroy(g_dml_ctx);
        g_dml_ctx = NULL; g_dml_owner = NULL;
    }
    if (g_dml_fail == g) g_dml_fail = NULL;   /* 别留悬空指针 */
    ym_free(g);
}

static YStatus dml_set_input_size(YGraph* g, int w, int h)
{
    const int old_w = g->input_w, old_h = g->input_h;
    YStatus st = ym_set_input_size(g, w, h);
    if (st != YOK) return st;
    /* 尺寸其实没变就什么都别做。
     * 原来这里无条件 dml_drop_ctx() + ydml_create()：一次识别流程里 5 个命令各设一次
     * 640x640，等于把整张 DML 图和全部权重（11m 81 MB）重建/重传 5 遍，
     * 实测把「前向 32 ms」顶成「526 ms」，加速收益被吃光。 */
    if (old_w == g->input_w && old_h == g->input_h) return YOK;
    /* 尺寸变化使 DML 图失效：销毁后按新尺寸重建；失败则留在 CPU 路径 */
    if (g_dml_owner == g && g_dml_ctx) {
        dml_drop_ctx();
        if (ygpu_ready()) {
            void* ctx = ydml_create(g);
            if (ctx) { g_dml_owner = g; g_dml_ctx = ctx; }
            else     { dml_warn_fallback(ydml_last_error()); }
        }
    }
    return YOK;
}

/* F3：尺寸 + 批量一起设。批量变化同样使 DML 图失效，必须销毁重建。 */
static YStatus dml_set_input_size_n(YGraph* g, int w, int h, int n)
{
    const int old_w = g->input_w, old_h = g->input_h;
    const int old_n = (g->n_batch > 0) ? g->n_batch : 1;
    if (n <= 0) n = 1;
    YStatus st = ym_set_input_size_n(g, w, h, n);
    if (st != YOK) return st;
    if (old_w == g->input_w && old_h == g->input_h && old_n == n) return YOK;
    if (g_dml_owner == g && g_dml_ctx) {
        dml_drop_ctx();
        if (ygpu_ready()) {
            void* ctx = ydml_create(g);
            if (ctx) { g_dml_owner = g; g_dml_ctx = ctx; }
            else     { dml_warn_fallback(ydml_last_error()); }
        }
    }
    return YOK;
}

static YStatus dml_forward(YGraph* g, const float* input_chw, YTensor* out)
{
    /* 关键：ctx 是「某个 graph 编译出来的」资源，一个进程只能有一个。
     * 原来这里只在 g_dml_owner == g 时用 GPU，其它情况（换了另一个模型、或前面
     * 有别的模型建图失败把 ctx 丢掉）就**静默走 CPU**——测试台一次跑几十条命令、
     * 中途加载别的模型时，33 报的「前向」其实是 CPU 时间（11m 526 ms vs 引擎级 32 ms
     * 就是这么来的）。这里改成：ctx 不属于当前 graph 就当场为它建一次。 */
    if (g_dml_owner != g) {
        dml_drop_ctx();
        if (ygpu_ready() && g_dml_fail != g) {
            void* ctx = ydml_create(g);
            if (ctx) { g_dml_ctx = ctx; g_dml_owner = g; }
            else { g_dml_fail = g; dml_warn_fallback(ydml_last_error()); }
        }
    }
    /* YFWD=1：每次前向打一行「走了哪条路 + 耗时」，用来核对「33 性能统计」到底统计了谁。 */
    { LARGE_INTEGER fq, f0, f1; QueryPerformanceFrequency(&fq); QueryPerformanceCounter(&f0);
      (void)0;
    if (g_dml_owner == g && g_dml_ctx) {
        /* C1：CPU 路径改成按需分配后，中间张量的 data 可能是 NULL；
           DML 有自己的显存/主机镜像模型，看不见 NULL，所以进来前先补齐全量分配。
           补齐失败也不在这里处理 —— let it fail：DML 自己会报错，上层照样回退到 CPU。 */
        if (g->lazy_alloc) (void)ym_ensure_all_alloc(g);
        YStatus st = ydml_forward(g_dml_ctx, g, input_chw, out);
        if (getenv("YFWD")) { QueryPerformanceCounter(&f1);
            fprintf(stderr, "[fwd] gpu g=%p ops=%d %dx%d %.2f ms st=%d\r\n", (void*)g,
                ym_node_count(g), g->input_w, g->input_h,
                1000.0 * (double)(f1.QuadPart - f0.QuadPart) / (double)fq.QuadPart, (int)st); }
        if (st == YOK) return YOK;
        dml_warn_fallback(ylast_error());         /* 运行期失败：说清楚原因再退 CPU */
        dml_drop_ctx();                          /* 销毁；并把该 graph 记为失败，别每帧重试 */
        g_dml_fail = g;
    }
    { YStatus st2 = ym_forward(g, input_chw, out);
      if (getenv("YFWD")) { LARGE_INTEGER f2; QueryPerformanceCounter(&f2);
        fprintf(stderr, "[fwd] cpu g=%p ops=%d %dx%d %.2f ms st=%d\r\n", (void*)g,
            ym_node_count(g), g->input_w, g->input_h,
            1000.0 * (double)(f2.QuadPart - f0.QuadPart) / (double)fq.QuadPart, (int)st2); }
      return st2; }
    }
}

/*
 * C4：DML 多输出前向。
 *
 * ydml_forward_impl 本来就按输出分段回读（YDml.out_vi_all / out_off / out_len），
 * 之前这里写 NULL 的唯一理由是"显存池按单输出写死"——那个判断是错的。
 * 结果是 yolo26s / 26m 这两个真·双输出模型每帧都整段回退 CPU，显卡等于没开。
 *
 * 第 0 个输出由 ydml_forward_impl 直接写进 outs[0]；
 * 第 1..n 个它已经写进图里对应的 YTensor，这里再按调用方语义各拷一份，
 * 使 outs[] 的语义与 CPU 后端 ym_forward_multi 完全一致。
 */
static YStatus dml_forward_multi(YGraph* g, const float* input_chw,
                                 YTensor* outs, int max_outs, int* n_out)
{
    if (n_out) *n_out = 0;
    if (!g || !outs || max_outs <= 0)
        return ym_forward_multi(g, input_chw, outs, max_outs, n_out);

    /* ctx 归属检查：与 dml_forward 完全一致，不在这里另立一套规矩 */
    if (g_dml_owner != g) {
        dml_drop_ctx();
        if (ygpu_ready() && g_dml_fail != g) {
            void* ctx = ydml_create(g);
            if (ctx) { g_dml_ctx = ctx; g_dml_owner = g; }
            else { g_dml_fail = g; dml_warn_fallback(ydml_last_error()); }
        }
    }
    if (g_dml_owner == g && g_dml_ctx) {
        /* C1：CPU 侧改成按需分配后中间张量 data 可能是 NULL，
           DML 看不见 NULL，进来前先补齐（与 dml_forward 同） */
        if (g->lazy_alloc) (void)ym_ensure_all_alloc(g);
        YStatus st = ydml_forward(g_dml_ctx, g, input_chw, &outs[0]);
        if (st == YOK) {
            int k = 1;
            int lim = (g->n_outputs < max_outs) ? g->n_outputs : max_outs;
            for (; k < lim; k++) {
                YTensor* gv = &g->values[g->out_idx[k]].t;
                if (!gv->data || gv->numel <= 0) break;
                if (yt_alloc(&outs[k], gv->dims, gv->ndim, gv->dtype) != YOK) {
                    if (n_out) *n_out = 0;
                    return YERR_OUT_OF_MEMORY;
                }
                memcpy(outs[k].data, gv->data,
                       (size_t)gv->numel * (size_t)yt_esize(gv->dtype));
            }
            if (n_out) *n_out = k;
            return YOK;
        }
        dml_warn_fallback(ylast_error());
        dml_drop_ctx();
        g_dml_fail = g;
    }
    return ym_forward_multi(g, input_chw, outs, max_outs, n_out);
}

static int dml_node_count(const YGraph* g)
{ return ym_node_count(g); }

static const YbBackend g_dml_backend = {
    "dml",
    dml_load_model, dml_load_model_memory, dml_free_model,
    dml_set_input_size, dml_forward, dml_node_count,
    dml_forward_multi    /* C4：DML 已支持多输出回读，不再整段回退 CPU */
};

const YbBackend* yb_dml_backend(void) { return &g_dml_backend; }

static YStatus cpu_load_model(const char* path, YGraph* g)
{ return ym_load(path, g); }

static YStatus cpu_load_model_memory(const void* data, size_t size, YGraph* g)
{ return ym_load_memory(data, size, g); }

static void cpu_free_model(YGraph* g)
{ ym_free(g); }

static YStatus cpu_set_input_size(YGraph* g, int w, int h)
{ return ym_set_input_size(g, w, h); }

static YStatus cpu_set_input_size_n(YGraph* g, int w, int h, int n)
{ return ym_set_input_size_n(g, w, h, n); }

static YStatus cpu_forward(YGraph* g, const float* input_chw, YTensor* out)
{ return ym_forward(g, input_chw, out); }

static int cpu_node_count(const YGraph* g)
{ return ym_node_count(g); }

static YStatus cpu_forward_multi(YGraph* g, const float* input_chw,
                                 YTensor* outs, int max_outs, int* n_out)
{ return ym_forward_multi(g, input_chw, outs, max_outs, n_out); }

static const YbBackend g_cpu_backend = {
    "cpu",
    cpu_load_model, cpu_load_model_memory, cpu_free_model,
    cpu_set_input_size, cpu_forward, cpu_node_count,
    cpu_forward_multi
};

const YbBackend* yb_cpu_backend(void) { return &g_cpu_backend; }

void yb_set_backend(const YbBackend* b)
{
    g_active = (b != NULL) ? b : &g_cpu_backend;
}

void yb_init(void)
{
    if (g_active == NULL) {
        /* YOLO_BACKEND=dml 时启用实验性 GPU 后端（失败自动回退 CPU） */
        const char* be = getenv("YOLO_BACKEND");
        g_active = (be && be[0] == 'd') ? &g_dml_backend : &g_cpu_backend;
    }
}

const char* yb_name(void)
{
    yb_init();
    return g_active->name;
}

/* 当前是否跑在非 CPU 后端。GPU 后端的输入上传/输出回读都在设备侧完成，
 * 不走 ym_forward 里那两段 memcpy，所以 stage_us[0]/[2] 永远是 0 —— 需要在
 * 展示层说清楚，否则用户会把 0.00 读成"不花时间"。 */
int yb_is_gpu(void)
{
    yb_init();
    return (g_active != &g_cpu_backend) ? 1 : 0;
}

YStatus yb_load_model(const char* path, YGraph* g)
{ yb_init(); return g_active->load_model(path, g); }

YStatus yb_load_model_memory(const void* data, size_t size, YGraph* g)
{ yb_init(); return g_active->load_model_memory(data, size, g); }

void yb_free_model(YGraph* g)
{ yb_init(); g_active->free_model(g); }

YStatus yb_set_input_size(YGraph* g, int w, int h)
{ yb_init(); return g_active->set_input_size(g, w, h); }

/* F3：尺寸 + 批量一起设。走 GPU 分支时还要重建 DML 图，故单独分派。 */
YStatus yb_set_input_size_n(YGraph* g, int w, int h, int n)
{
    yb_init();
    if (g_active == &g_dml_backend) return dml_set_input_size_n(g, w, h, n);
    return cpu_set_input_size_n(g, w, h, n);
}

int yb_batch_capable(const YGraph* g)
{ return ym_batch_capable(g); }

/*
 * GPU 后端自己实现 forward，不会走 ym_forward 里的 run_graph_nodes，
 * 所以 g->n_runs 和 stage_us[] 一直是 0 —— 于是「取性能统计」在显卡模式下
 * 报「已推理 0 次」「前向 0.00 ms」，看着像没跑。
 * 这里在分发层统一补记：只有非 CPU 后端才在这里记，CPU 侧保持原样（避免重复计数）。
 */
static void yb_note_run(YGraph* g, YInt64 us, int is_gpu)
{
    if (!g || !is_gpu) return;
    g->n_runs++;
    g->stage_us[1] = us;
}

YStatus yb_forward(YGraph* g, const float* input_chw, YTensor* out)
{
    LARGE_INTEGER f, a, b;
    YStatus st;
    int gpu;
    yb_init();
    gpu = (g_active != &g_cpu_backend);
    if (!gpu) return g_active->forward(g, input_chw, out);
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&a);
    st = g_active->forward(g, input_chw, out);
    QueryPerformanceCounter(&b);
    if (st == YOK)
        yb_note_run(g, (YInt64)((b.QuadPart - a.QuadPart) * 1000000.0 / (double)f.QuadPart), gpu);
    return st;
}

YStatus yb_forward_multi(YGraph* g, const float* input_chw,
                         YTensor* outs, int max_outs, int* n_out)
{
    yb_init();
    if (n_out) *n_out = 0;
    if (!g) { yerr_set("多输出推理：graph 为空"); return YERR_INVALID_ARG; }

    /*
     * 单输出请求：直接走原路径，保持与改动前完全一致的行为
     * （包括 DML 后端的一切既有语义，不做任何多余判断）。
     */
    if (max_outs <= 1 && outs)
        return g_active->forward(g, input_chw, outs);

    if (g_active->forward_multi) {
        /* C4：与 yb_forward 一样补记计时，否则多输出模型在显卡上跑得再快，
           取性能统计 里也是 已推理 0 次 / 前向 0.00 ms */
        LARGE_INTEGER f, a, b;
        YStatus st;
        int gpu = (g_active != &g_cpu_backend);
        if (!gpu) return g_active->forward_multi(g, input_chw, outs, max_outs, n_out);
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&a);
        st = g_active->forward_multi(g, input_chw, outs, max_outs, n_out);
        QueryPerformanceCounter(&b);
        if (st == YOK)
            yb_note_run(g, (YInt64)((b.QuadPart - a.QuadPart) * 1000000.0 / (double)f.QuadPart), gpu);
        return st;
    }

    /*
     * 当前后端不支持多输出（目前只有 DML）。
     * 关键：绝不"只拷第 0 个输出"了事 —— 那正是 yolo26s/26m 检出恒 0 的根因。
     * 这里落到 CPU 后端重算一遍：结果一定正确，仅损失加速。
     * 提示只打一次，避免每帧刷屏。
     */
    {
        static int warned = 0;
        if (!warned) {
            warned = 1;
            fprintf(stderr,
                "[YOLO GPU] 该模型有 %d 个输出，当前后端(%s)只支持单输出，"
                "本次及后续前向改由 CPU 计算（结果正确，无 GPU 加速）\r\n",
                g->n_outputs, g_active->name);
        }
    }
    return yb_cpu_backend()->forward_multi(g, input_chw, outs, max_outs, n_out);
}

int yb_node_count(const YGraph* g)
{ yb_init(); return g_active->node_count(g); }

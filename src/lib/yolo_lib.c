// ============================================================
// yolo_lib.c —— 「YOLO视觉检测」易语言支持库接口层
//  32 条命令 + 8 个数据类型 + 12 个库常量，全中文（GBK 编码）
// 命令实现铁律见开发文档 8.5：__cdecl / CloneTextData / MMalloc
// ============================================================
#include "stdafx.h"
#include "elib/lib2.h"
#include "elib/lang.h"
#include "elib/fnshare.h"
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "ymem.h"
#include "yfastmath.h"      /* yf_sigmoid：替换 libm exp，见 sgnf 注释 */
#include "ymodel.h"
#include "ypost.h"
#include "yimage.h"
#include "ythread.h"
#include "yops.h"     /* H1：yobb_corners_to_wh（OBB 两角点还原） */
#include "ydraw.h"      /* F5：标注图绘制 */

/* ============================================================
 * D1：命令级全局锁
 *
 * 易语言宿主拿到的是 g_CmdFuncs 这个函数指针数组，逐条直接调用，没有统一
 * 分发入口 —— 所以并发保护只能做在每条命令外面。做法是把实体改名成
 * YL_Xxx_impl，外层套一个加锁包装（g_CmdFuncs 仍指原名，易语言侧零影响）。
 *
 * 定位要诚实：这不是"支持并发"，而是"并发调用不会把状态搅坏"，代价是串行。
 * 本库本来就只有一个模型、一份 CHW 缓冲、一个复用池，同一时刻只能算一帧。
 * ============================================================ */
static CRITICAL_SECTION g_lib_lock;
static volatile LONG    g_lib_lock_state = 0;   /* 0=未初始化 1=初始化中 2=可用 */

static void ylock_init_once(void)
{
    if (g_lib_lock_state >= 2) return;
    if (InterlockedCompareExchange(&g_lib_lock_state, 1, 0) == 0) {
        /* 返回 BOOL 的版本：失败不抛 SEH 异常（本库 /EHs-c- 编译） */
        InitializeCriticalSectionAndSpinCount(&g_lib_lock, 4000);
        InterlockedExchange(&g_lib_lock_state, 2);
    } else {
        while (g_lib_lock_state < 2) Sleep(0);
    }
}

static void ylib_lock(void)  { ylock_init_once(); EnterCriticalSection(&g_lib_lock); }
static void ylib_unlock(void) { LeaveCriticalSection(&g_lib_lock); }

/* 各命令实体（D1：加锁包装的数据面） */
static void YL_GetVersion_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetLastError_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetAvailableBackends_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetMachineInfo_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_LoadModel_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_LoadModelFromMemory_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_ReleaseModel_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetModelInfo_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetClassName_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetAllClassNames_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_TestDetArray_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetLastCode_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_TestClassArray_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_DetectFile_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_DetectMemory_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_DetectBitmap_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_DetectObjects_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_SegmentObjects_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_EstimatePose_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_DetectOriented_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_ClassifyImage_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_EstimateDepth_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetMaxDepth_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetMinDepth_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetObjectCenter_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_EnableGpu_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_DisableGpu_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetGpuDevices_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_LoadImage_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetImageInfo_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_ResizeImage_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_SaveImage_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_SetThreadCount_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetThreadCount_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetDetCount_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_DetListToText_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
static void YL_GetPerfStat_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetVersion(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetLastError(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetAvailableBackends(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetMachineInfo(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_LoadModel(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_LoadModelFromMemory(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_ReleaseModel(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetModelInfo(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetClassName(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetAllClassNames(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_SetClassTable(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_TestDetArray(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetLastCode(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_TestClassArray(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_DetectFile(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_DetectMemory(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_DetectBitmap(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_DetectObjects(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_SegmentObjects(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_EstimatePose(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_DetectOriented(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_ClassifyImage(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_EstimateDepth(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetMaxDepth(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetMinDepth(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetObjectCenter(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_EnableGpu(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_DisableGpu(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetGpuDevices(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_LoadImage(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetImageInfo(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_ResizeImage(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_SaveImage(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_SetThreadCount(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetThreadCount(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetDetCount(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_DetListToText(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_GetPerfStat(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_DrawDetections(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
void YL_DrawMasks(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf);
#include "ygpu.h"
#include "ybackend.h"
#include "ycommon.h"

// ---------------- 前置声明（取证函数在定义之前引用） ----------------
static void YL_Note(const char* fmt, ...);
void YL_LoadModel(PMDATA_INF, INT, PMDATA_INF);
void YL_LoadClassTableFor(const char* model_path);

// ---------------- 退出崩溃取证 ----------------
/* 退出码 0xC0000005 定位用：挂一个向量化异常处理器，只记 0xC0000005/0xC0000409
 * 之类致命码，把 EIP、模块、以及 EBP 链上的返回地址落到 yolo_lib_err.txt。
 * 不吞异常（CONTINUE_SEARCH），不影响程序原有行为。 */
static LONG WINAPI YL_CrashFilter(EXCEPTION_POINTERS* ep)
{
    static int once = 0;
    DWORD code;
    if (!ep || !ep->ExceptionRecord) return EXCEPTION_CONTINUE_SEARCH;
    code = ep->ExceptionRecord->ExceptionCode;
    if (!once) {
        once = 1;
        {
            char line[900];
            DWORD eip = 0, ebp = 0, esp = 0;
            HMODULE hExe = GetModuleHandleA(NULL);
            int i;
            if (ep->ContextRecord) {
                eip = ep->ContextRecord->Eip;
                ebp = ep->ContextRecord->Ebp;
                esp = ep->ContextRecord->Esp;
            }
            if (ep->ContextRecord) {
                PCONTEXT c = ep->ContextRecord;
                sprintf(line, "!! 寄存器 EAX=%08X EBX=%08X ECX=%08X EDX=%08X ESI=%08X EDI=%08X",
                        (unsigned)c->Eax, (unsigned)c->Ebx, (unsigned)c->Ecx,
                        (unsigned)c->Edx, (unsigned)c->Esi, (unsigned)c->Edi);
                YL_Note("%s", line);
                {
                    int k;
                    for (k = 0; k < 12; k++) {
                        DWORD v = 0;
                        __try { v = *(DWORD*)(ULONG_PTR)(c->Esp + k * 4); }
                        __except (EXCEPTION_EXECUTE_HANDLER) { break; }
                        sprintf(line, "   栈[ESP+%02d]=%08X", k * 4, (unsigned)v);
                        YL_Note("%s", line);
                    }
                }
            }
            sprintf(line, "!! 崩溃 code=%08X 地址=%p EIP=%08X EBP=%08X ESP=%08X 主模块基址=%p libfn=%p",
                    (unsigned)code, ep->ExceptionRecord->ExceptionAddress, (unsigned)eip,
                    (unsigned)ebp, (unsigned)esp, (void*)hExe, (void*)&YL_LoadModel);
            YL_Note("%s", line);
            for (i = 0; i < 8 && ebp > 0x10000 && ebp < 0x7FFFFFF0; i++) {
                DWORD ret = 0, nxt = 0;
                __try {
                    ret = *(DWORD*)(ULONG_PTR)(ebp + 4);
                    nxt = *(DWORD*)(ULONG_PTR)ebp;
                } __except (EXCEPTION_EXECUTE_HANDLER) { break; }
                if (!ret) break;
                sprintf(line, "   回溯[%d] %08X (主模块+%08X)", i, (unsigned)ret,
                        (unsigned)(ret - (DWORD)(ULONG_PTR)hExe));
                YL_Note("%s", line);
                ebp = nxt;
            }
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

// ---------------- 全局状态 ----------------

static YGraph g_graph;
static int    g_loaded = 0;
static int    g_is_cls = 0;   /* 1 = 当前模型是分类模型（输出 ndim==2 或 [1,C,1,1]） */
static int    g_num_classes = 80;
#define COCO_N 80
static int    g_in_w = 640, g_in_h = 640;
static int    g_in_forced = 0;   /* 1 = 本次加载时用户显式指定了宽高；0 = 用的引擎/模型默认值 */
static char   g_model_desc[512];

/* COCO 80 类中文名（顺序与 ultralytics 一致） */
static const char* g_coco_cn[] = {
    "人",
    "自行车",
    "汽车",
    "摩托车",
    "飞机",
    "公交车",
    "火车",
    "卡车",
    "船",
    "红绿灯",
    "消防栓",
    "停车标志",
    "停车计费器",
    "长椅",
    "鸟",
    "猫",
    "狗",
    "马",
    "羊",
    "牛",
    "大象",
    "熊",
    "斑马",
    "长颈鹿",
    "背包",
    "雨伞",
    "手提包",
    "领带",
    "行李箱",
    "飞盘",
    "滑雪板",
    "单板滑雪板",
    "运动球",
    "风筝",
    "棒球棒",
    "棒球手套",
    "滑板",
    "冲浪板",
    "网球拍",
    "瓶子",
    "酒杯",
    "杯子",
    "叉子",
    "刀",
    "勺子",
    "碗",
    "香蕉",
    "苹果",
    "三明治",
    "橙子",
    "西兰花",
    "胡萝卜",
    "热狗",
    "披萨",
    "甜甜圈",
    "蛋糕",
    "椅子",
    "沙发",
    "盆栽",
    "床",
    "餐桌",
    "马桶",
    "电视",
    "笔记本电脑",
    "鼠标",
    "遥控器",
    "键盘",
    "手机",
    "微波炉",
    "烤箱",
    "烤面包机",
    "水槽",
    "冰箱",
    "书",
    "时钟",
    "花瓶",
    "剪刀",
    "泰迪熊",
    "吹风机",
    "牙刷",
};

/* ---- 阶段 1.2：可配置类别表 ----
 * 视觉_设置类别表 加载自定义类名（逗号/分号分隔）；空文本恢复内置 COCO。
 * 未设置时 cls_name() 走 g_coco_cn，行为与旧版完全一致。
 */
/*
 * 上限从 512 提到 2048（P1-7）。
 * ImageNet 是 1000 类，512 会让编号 >=512 的类名全部被夹紧到第 512 个名字；
 * 2048 在 32 位下也只是 8 KB 指针表，成本可忽略。
 */
#define CLS_CUSTOM_MAX 2048
static char*   g_cls_custom[CLS_CUSTOM_MAX];
static int     g_cls_custom_n = 0;
/* F6：用户是否用「视觉_设置类别表」显式指定过类别表。
   为真时加载模型不再用 <模型名>.classes.txt / YOLO_CLASS_TABLE 覆盖它 ——
   否则「先设表、再加载模型」的写法会让设置静默失效。 */
static int     g_cls_user_set = 0;

/*
 * 当前模型真实的类别数（0 = 未知）。
 *
 * 为什么需要它：类别表是内置的 COCO 80 类，而专用模型类别数往往不是 80。
 * 实测 lp_v1n（车牌模型，1 类）的 class 0 被映射成 COCO 的「人」——
 * 框和置信度都对，只有名字错得离谱，用户拿去显示直接是错误信息。
 *
 * 有了这个值，当模型类别数与 COCO 不一致、且用户没提供 .classes.txt /
 * 环境变量 / 设置类别表时，cls_name 退化成「类别0 / 类别1 ...」，
 * 宁可不给名字，也不给错名字。
 */
static int     g_model_nc = 0;

/* 「类别N」这种动态名字的落点。环形 8 槽，够同时存在几个名字，
 * 且每次调用都立刻被上层 sprintf/CloneTextData 拷走，不会跨调用持有。 */
#define CLS_NAME_SLOTS 8
static char    g_cls_name_ring[CLS_NAME_SLOTS][64];
static int     g_cls_name_pos = 0;

static void cls_reset(void)
{
    for (int i = 0; i < g_cls_custom_n; i++) { yfree(g_cls_custom[i], strlen(g_cls_custom[i]) + 1); g_cls_custom[i] = NULL; }
    g_cls_custom_n = 0;
}

/* 分隔符判定：返回占用的字节数，0 = 不是分隔符。
    【P0 陷阱】p 是 const char*，MSVC 默认 char 有符号，
    GBK 首字节 0xA3 读出来是 -93，与整数 163 相比永远不成立
    —— 旧实现里全角逗号/分号分隔一直是失效的（F6 实测：
    “猫，狗；鸟” 被整串当成一个类名）。必须按 unsigned char 比较。 */
static int cls_sep_len(const char* p)
{
    unsigned char c = (unsigned char)p[0];
    if (c == ',' || c == ';' || c == ' ' || c == '\t' || c == '\r' || c == '\n') return 1;
    if (c == 0xA3) {
        unsigned char d = (unsigned char)p[1];
        if (d == 0xAC || d == 0xBB) return 2;    /* 全角逗号 ， 全角分号 ； */
    }
    return 0;
}

static int cls_load_ex(const char* csv, int* truncated)
{
    const char* p;
    if (truncated) *truncated = 0;
    cls_reset();
    if (!csv || !csv[0]) return 0;               /* 空文本 = 恢复默认 */
    p = csv;
    while (*p) {
        int sl;
        while ((sl = cls_sep_len(p)) > 0) p += sl;
        if (!*p) break;
        if (g_cls_custom_n >= CLS_CUSTOM_MAX) break;
        {
            const char* e = p;
            int len;
            char* s;
            while (*e && cls_sep_len(e) == 0) {
                /* 双字节字符（GBK 首字节 >= 0x81）整体跳过； e[1] == 0 时只跳 1 字节，
                   否则会越过串尾的 0 */
                e += (((unsigned char)*e) >= 0x81 && e[1]) ? 2 : 1;
            }
            len = (int)(e - p);
            if (len > 0) {
                s = (char*)yalloc((size_t)len + 1);
                if (!s) break;
                memcpy(s, p, (size_t)len); s[len] = 0;
                g_cls_custom[g_cls_custom_n++] = s;
            }
            p = e;
        }
    }
    /* 因到达上限退出循环、且原文还有剩余项 = 发生了截断。
       静默截断等于悄悄丢掉用户给的类名，必须让调用方能发现。 */
    if (truncated && g_cls_custom_n >= CLS_CUSTOM_MAX && *p) *truncated = 1;
    return g_cls_custom_n;
}

static int cls_load(const char* csv)
{
    return cls_load_ex(csv, NULL);
}

/* 统一查找：自定义表优先，其次按模型真实类别数，最后内置 COCO；越界一律夹紧 */
static const char* cls_name(int i)
{
    if (g_cls_custom_n > 0) {                    /* 1. 用户提供的类别表最权威 */
        if (i < 0) i = 0;
        if (i >= g_cls_custom_n) i = g_cls_custom_n - 1;
        return g_cls_custom[i];
    }
    if (g_model_nc > 0 && g_model_nc != COCO_N) {
        /* 2. 模型类别数和 COCO 不一致：返回「类别N」，绝不错映射成 COCO 名 */
        char* b;
        if (i < 0) i = 0;
        if (i >= g_model_nc) i = g_model_nc - 1;
        b = g_cls_name_ring[g_cls_name_pos];
        g_cls_name_pos = (g_cls_name_pos + 1) % CLS_NAME_SLOTS;
        sprintf(b, "类别%d", i);
        return b;
    }
    /* 3. 内置 COCO 80 类 */
    if (i < 0) i = 0;
    if (i >= COCO_N) i = COCO_N - 1;
    return g_coco_cn[i];
}

static int cls_count(void)
{
    if (g_cls_custom_n > 0) return g_cls_custom_n;
    if (g_model_nc > 0) return g_model_nc;
    return COCO_N;
}
/* 可空参数取值：参数没写、或写了但为空(_SDT_NULL) 时返回默认值 */
static int arg_i(PMDATA_INF a, INT n, INT i, int def)
{
    if (!a || n <= i) return def;
    if (a[i].m_dtDataType == _SDT_NULL) return def;
    return a[i].m_int;
}
static float arg_f(PMDATA_INF a, INT n, INT i, float def)
{
    if (!a || n <= i) return def;
    if (a[i].m_dtDataType == _SDT_NULL) return def;
    float v = a[i].m_float;
    return (v > 0) ? v : def;
}
/*
 * 库内统一的"非弹窗"报错：只把原因写进错误信息（可用「取错误信息」读到），
 * 不调用 GReportError。支持库主动弹模态框会打断调用方程序，
 * 而且调试版/发布版都弹，等于库替用户做了决定。
 */
/* 当前命令的「参考 错误码」出口 */
static int* g_cur_perr = NULL;
static int g_last_code = 0;
#include <windows.h>
/* 调试日志已移除（原先每条命令都往程序目录写 yolo_refdbg.txt） */
static void YL_Begin(PMDATA_INF a, INT n, INT idx)
{
    g_cur_perr = NULL;
    if (a && idx >= 0 && idx < n && a[idx].m_dtDataType == SDT_INT && a[idx].m_pInt)
        g_cur_perr = a[idx].m_pInt;
    if (g_cur_perr) *g_cur_perr = 0;
}
static char g_lib_err[512];   /* 库内错误文本：取错误信息优先读这里，避免线程局部缓冲丢消息 */

static void YL_Note(const char* fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    _vsnprintf_s(g_lib_err, sizeof(g_lib_err), _TRUNCATE, fmt, ap);
    va_end(ap);
    /* 失败原因只留在库内缓冲；落盘只在崩溃取证时做（见 YL_CrashFilter）。 */
    yerr_set("%s", g_lib_err);          /* 同时写引擎缓冲，保持两条路一致 */
}

static void YL_FailC(int code, const char* msg)
{
    YL_Note("%s", msg ? msg : "");
    g_last_code = code;
    if (g_cur_perr) *g_cur_perr = code;
}
static void YL_Fail(const char* msg)
{
    YL_Note("%s", msg ? msg : "");
    g_last_code = 1;
    if (g_cur_perr) *g_cur_perr = 1;
}

/* 前向声明：YL_Trace 的实现在后面（约 :740），但 run_detect_common 里的
 * 输出头诊断要用它。不声明会被隐式当成返回 int，与 static void 定义冲突
 * → C2371「重定义；不同的基类型」。 */
static void YL_Trace(const char* fmt, ...);

/* 每条命令入口清一次：错误码/错误文本都属于「上一条命令」，
 * 不清会残留（表现为命令成功但错误码还是 1）。 */
static void YL_ClearState(void)
{
    g_last_code = 0;
    g_lib_err[0] = '\0';
    if (g_cur_perr) *g_cur_perr = 0;
    yerr_clear();
}

static int clamp_i(int v, int lo, int hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static float clamp_f(float v, float lo, float hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

/* 字节集参数：数据指针与长度（易语言字节集头 8 字节 = 引用计数 + 长度） */
static const unsigned char* bin_data(PMDATA_INF p, int* pn)
{
    if (!p || !p->m_pBin) { if (pn) *pn = 0; return NULL; }
    LPINT h = (LPINT)p->m_pBin;
    if (pn) *pn = h[1];
    return (const unsigned char*)(p->m_pBin + 8);
}

/* ---------------- 推理公共流程 ----------------
 * chw 由本函数分配（yalloc），返回检测数；失败返回 -1 并报中文错误。
 */

static unsigned char* read_all_bytes(const char* path, size_t* out_len);
static float clamp_f(float v, float lo, float hi);

/* ---------- 阶段 2：任务命令公共链路 ----------
 * 图片路径 → 解码 → letterbox 预处理 → 推理 → 输出张量。
 * 成功返回 0；失败 -1（已 YL_Fail）。
 */
static int run_forward_file(const char* path, YTensor* out, YLetterbox* lb)
{
    if (!g_loaded) { YL_FailC(2, "请先用「加载模型」载入模型"); return -1; }
    if (!path || !path[0]) { YL_Fail("图片路径不能为空"); return -1; }
    size_t flen = 0;
    unsigned char* fb = read_all_bytes(path, &flen);
    if (!fb) { char e[1100]; sprintf(e, "读取图片失败：%s", path); YL_Fail(e); return -1; }
    /* C5c：大图走 WIC 的 DCT 域降采样（JPEG 专用）。img 可能已是降采样后的尺寸，
     * 所以必须同时拿回 dec_scale 与「文件的原始尺寸」，坐标才能还原到原图坐标系。 */
    float dec_scale = 1.0f;
    int   orig_w = 0, orig_h = 0;
    YImage img;
    yimg_init(&img);
    if (yimg_load_memory_fit(fb, flen, g_in_w, g_in_h, &img, &dec_scale, &orig_w, &orig_h) != YOK) {
        yfree(fb, flen);
        YL_Fail("图片解码失败，请确认是 jpg/png/bmp 格式");
        return -1;
    }
    yfree(fb, flen);
    if (orig_w <= 0 || orig_h <= 0) { orig_w = img.w; orig_h = img.h; }

    float* chw = (float*)yalloc((size_t)g_in_w * g_in_h * 3 * sizeof(float));
    if (!chw) { yimg_free(&img); YL_Fail("预处理缓冲分配失败"); return -1; }
    YStatus st = yimg_to_chw_scaled(&img, g_in_w, g_in_h, chw, lb, dec_scale, orig_w, orig_h);
    yimg_free(&img);
    if (st != YOK) { yfree(chw, (size_t)g_in_w * g_in_h * 12); YL_Fail("图片预处理失败"); return -1; }

    yt_init(out);
    /* 必须走 yb_forward：它才会按当前后端（GPU/CPU）分发。
     * 这里原来直接调 ym_forward（CPU 引擎），于是「检测/分类/分割」这条主链路
     * 即便开了 GPU 也永远跑 CPU——库层「GPU 没提速」的真因就是这一行。 */
    st = yb_forward(&g_graph, chw, out);
    yfree(chw, (size_t)g_in_w * g_in_h * 12);
    if (st != YOK) { YL_Fail("推理失败"); return -1; }
    return 0;
}

/* INT 一维数组（易语言布局：[维数=1][成员数][成员...]），返回块指针（MMalloc） */
static void* make_int_array(const INT* vals, int count)
{
    if (count < 0) count = 0;
    BYTE* p = (BYTE*)MMalloc(8 + (size_t)count * sizeof(INT));
    if (!p) return NULL;
    ((INT*)p)[0] = 1;
    ((INT*)p)[1] = count;
    if (count > 0) memcpy(p + 8, vals, (size_t)count * sizeof(INT));
    return p;
}

/*
 * 判断一组分数是不是已经是概率分布：全非负、每个 <= 1、总和 ≈ 1。
 * 用来区分「模型内部已带 Softmax」和「输出原始 logits」两种导出。
 */
static int cls_scores_are_probs(const float* v, int n)
{
    float sum = 0.0f;
    int i;
    if (!v || n <= 0) return 0;
    for (i = 0; i < n; i++) {
        const float x = v[i];
        if (!(x == x)) return 0;                 /* NaN */
        if (x < -1e-4f || x > 1.0001f) return 0; /* logits 会越界，概率不会 */
        sum += x;
    }
    return (sum > 0.95f && sum < 1.05f);
}

/*
 * 取 top1 并给出**概率**（P1-8）。
 *
 *   - 输入本身已是概率分布（Σ≈1）-> 不再做 softmax，原值就是概率。
 *     不能无条件再 softmax：会把本来正确的分布压平（实测出现过 0.001 级假置信度）。
 *   - 输入是原始 logits（可负、可 >1）-> 数值稳定的真 softmax：
 *     概率 = 1 / Σexp(x - max)。先减最大值，exp(0)=1 不会溢出。
 *
 * 关于 exp：原实现回避 softmax 的理由是「exp 在 VC98 静态链接环境有符号解析差异」。
 * 那个坑已在 B2 彻底修掉（e_crt_exp.c 的 x87 内联汇编 + /arch:SSE2），
 * 这里用的是工程自研 yf_exp（yfastmath.h，零 CRT 依赖，误差 ~1e-7）。
 *
 * 非有限值（NaN/±Inf）跳过；全部非法时返回 -1，概率写 0。
 */
static int softmax_top1(const float* v, int n, float* pprob)
{
    int best = -1;
    float bv = 0.0f;
    int i;
    if (pprob) *pprob = 0.0f;
    if (!v || n <= 0) return -1;

    for (i = 0; i < n; i++) {
        const float x = v[i];
        if (!(x == x)) continue;                 /* NaN 跳过 */
        if (best < 0 || x > bv) { bv = x; best = i; }
    }
    if (best < 0) return -1;

    if (cls_scores_are_probs(v, n)) {            /* 已经是概率分布，原值即概率 */
        if (pprob) *pprob = bv;
        return best;
    }

    {
        float sum = 0.0f;
        for (i = 0; i < n; i++) {
            const float x = v[i];
            if (!(x == x)) continue;
            sum += yf_exp(x - bv);
        }
        if (sum > 0.0f && sum == sum) {
            if (pprob) *pprob = 1.0f / sum;      /* exp(bv-bv) 恒为 1 */
        } else {
            if (pprob) *pprob = bv;              /* 兜底：宁可给原值也不给 NaN */
        }
    }
    return best;
}

/* sigmoid
 *
 * 原来写的是 1/(1+exp(-x))，直接用 libm 的 exp。
 * 实测在静态库（VC98 CRT）路径下 exp() 返回负值 → sigmoid > 1：
 *   26s 双输出解码出的置信度是 12.6059 / 1.0279，而正确值是 0.9461。
 * 该函数还被两处关键逻辑使用，一旦算错影响是静默的错误结果：
 *   · 实例分割掩码二值化   sgnf(acc) > 0.5
 *   · 姿态关键点可见度     sgnf(...)
 * 改用工程自研的 yf_sigmoid（纯算术，零 CRT 依赖，误差 ~1e-7）。 */
static float sgnf(float x) { return yf_sigmoid(x); }

/* ============================================================
 * 输出头识别（2026-10-22 新增，对应审查报告 P0-1 / P0-2）
 * ============================================================
 * 为什么必须有它：旧分派只有
 *     out.ndim==3 && dims[2]==6  -> 端到端
 *     out.ndim==3                -> 一律当 [1,4+nc,N]
 * 两条路，于是
 *   · yolo26s/26m 的 [1,300,80] 被当 [1,296+4,300]：框其实在第二个输出里、
 *     根本没读，结果「检出 0 / 错误码 0」，与"图里真没东西"不可区分；
 *   · yolo11n-pose 的 [1,56,8400] 被当检测、nc=52，其中 51 个通道是关键点
 *     像素坐标（实测 65.29% 的值 > 1），会造成海量误检；
 *   · yolo11n-seg 的 [1,116,8400] 被当检测、nc=112，类别直接越界。
 *
 * 所以改成：先认出「这是什么头」，再决定怎么解；认不出来就报错误码 6。
 */
#define YHEAD_NONE    0
#define YHEAD_CHW     1   /* [1, 4+nc, N]              v5/v8/v11 检测 */
#define YHEAD_E2E6    2   /* [1, N, 6]                 NMS-free 端到端 */
#define YHEAD_E2ELOG  3   /* logits[nq,nc] + boxes[nq,4] 双输出端到端 */
#define YHEAD_SEG     4   /* [1,4+nc+32,N] + proto [1,32,H,W] */
#define YHEAD_POSE    5   /* [1,4+1+51,N] */
#define YHEAD_OBB     6   /* [1,4+nc+1,N] */
#define YHEAD_CLS     7
#define YHEAD_DEPTH   8

/*
 * 判据：channel>=4 的部分是否全部落在 [0,1]。
 * 检测模型的这些通道是 sigmoid 后的类别概率；姿态/分割/定向框把这些通道
 * 挪作他用（像素坐标 / 掩码系数 / 角度），必然越界。
 *
 * 实测依据（02_文档/修复实测留档/_probe_*_full.txt，用 analyze_heads.py 统计）：
 *     yolo11n       越界 0 / 672000   = 0.0000%
 *     yolo11n-pose  越界 285182/436800 = 65.29%
 *     yolo11n-seg   越界 177949/940800 = 18.91%
 * 差距三个数量级，判据可靠。为控制开销最多抽样 256 个锚点。
 */
static int YL_ChwLooksLikeScores(const float* d, int ch, int na)
{
    int bad = 0, tot = 0;
    if (!d || ch <= 4 || na <= 0) return 0;
    const int step = (na > 256) ? (na / 256) : 1;
    for (int c = 4; c < ch; c++) {
        const float* row = d + (size_t)c * (size_t)na;
        for (int i = 0; i < na; i += step) {
            const float v = row[i];
            tot++;
            if (v > 1.001f || v < -0.001f) bad++;
        }
    }
    /* 允许 0.1% 的浮点抖动，再高就不是概率了 */
    if (tot <= 0) return 0;
    return (bad * 1000 <= tot);
}

/*
 * 判定单输出张量是不是 OBB（[1, 4+nc+1, N]，最后 1 个通道是弧度角度）。
 * 返回 1 = 是 OBB（同时写 *pnc）；返回 0 = 不是（同时写 why 说明原因）。
 *
 * 为什么要这个函数（P0-2）：
 *   原实现只判 out.dims[1] >= 6，检测模型的 [1,84,8400] 完全满足，
 *   于是第 83 通道被当成角度、第 4~82 通道被当成类别概率 —— 全是垃圾，
 *   解出来的中心点是 -1.#IND（NaN），角度每次跑都不一样。
 *
 * 判据顺序（形状优先，数值兜底）：
 *   1. 必须 3 维 [1,C,N]，C>=6（4 框 + 至少 1 类 + 1 角度），N>=100
 *   2. C 恰好等于 4 + 类别表长度 + 1 -> 直接认（最快最准）
 *   3. 否则看数值：
 *      a) 类别区 [4, C-2] 必须全落在 [0,1]（sigmoid 后的概率）
 *      b) 角度通道（第 C-1）必须有越界值（|v|>1.001 的比例 >= 0.5%），
 *         否则它和普通检测模型的最后一类根本分不开
 *   4. a 成立但 b 不成立 -> 这是轴对齐检测模型，明确告诉用户用「视觉_识别文件」
 *
 * 实测依据：YOLO OBB 的角度是弧度、定义域 [-pi/2, pi/2]，DOTA 这类真实
 * 权重的角度通道有 20% 以上是负数，远超 0.5% 的阈值。
 */
static int YL_LooksLikeObb(const YTensor* t, int* pnc, char* why, int whylen)
{
    if (pnc) *pnc = 0;
    if (why && whylen > 0) why[0] = '\0';
    if (!t) {
        if (why) sprintf(why, "当前模型没有输出张量");
        return 0;
    }
    if (t->ndim != 3) {
        if (why) sprintf(why,
            "当前模型不是定向框(OBB)模型：输出应为 [1, 4+类别数+1, N] 3 维，实际是 %d 维",
            t->ndim);
        return 0;
    }
    {
        const int ch0 = t->dims[1], na0 = t->dims[2];
        if (ch0 < 6 || na0 < 100) {
            if (why) sprintf(why,
                "当前模型不是定向框(OBB)模型：输出 [1,%d,%d] 太小（OBB 至少 [1,6,100]）",
                ch0, na0);
            return 0;
        }
    }
    {
        const int ch = t->dims[1], na = t->dims[2];
        const float* d = (const float*)t->data;
        int bad, tot, abad, atot, step, c, i;
        int cls_ok, ang_ok;
        if (!d) {
            if (why) sprintf(why, "模型输出没有数据指针");
            return 0;
        }

        /* 2. 形状精确匹配类别表 */
        if (g_num_classes > 0 && ch == 4 + g_num_classes + 1) {
            if (pnc) *pnc = g_num_classes;
            return 1;
        }

        /* 3a. 类别区 [4, ch-2] 全在 [0,1] */
        bad = 0; tot = 0;
        step = (na > 256) ? (na / 256) : 1;
        for (c = 4; c < ch - 1; c++) {
            const float* row = d + (size_t)c * (size_t)na;
            for (i = 0; i < na; i += step) {
                const float v = row[i];
                tot++;
                if (v > 1.001f || v < -0.001f) bad++;
            }
        }

        /* 3b. 角度通道必须有越界值 */
        abad = 0; atot = 0;
        {
            const float* row = d + (size_t)(ch - 1) * (size_t)na;
            for (i = 0; i < na; i += step) {
                const float v = row[i];
                atot++;
                if (v > 1.001f || v < -0.001f) abad++;
            }
        }

        cls_ok = (tot > 0) && (bad * 1000 <= tot);   /* 允许 0.1% 抖动 */
        ang_ok = (atot > 0) && (abad * 200 >= atot); /* 至少 0.5% 越界 */

        if (cls_ok && ang_ok) {
            if (pnc) *pnc = ch - 5;
            return 1;
        }
        if (cls_ok && !ang_ok) {
            if (why) sprintf(why,
                "当前是轴对齐检测模型（输出 [1,%d,%d] 的第 4~%d 通道全是 0~1 的类别概率，"
                "没有角度通道），不是定向框模型；请用「视觉_识别文件」", ch, na, ch - 1);
            return 0;
        }
        if (why) sprintf(why,
            "当前模型不是定向框(OBB)模型：输出 [1,%d,%d] 的第 4~%d 通道数值超出 [0,1]，"
            "不像类别概率（可能是姿态/分割模型）", ch, na, ch - 2);
        return 0;
    }
}

/* 识别输出头。返回 YHEAD_*；认不出返回 YHEAD_NONE 并写 why。 */
static int YL_DetectHead(const YTensor* outs, int nout, int* pnc,
                         char* why, int whylen)
{
    if (pnc) *pnc = 0;
    if (why && whylen > 0) why[0] = '\0';
    if (!outs || nout <= 0) {
        if (why) sprintf(why, "推理没有返回任何输出张量");
        return YHEAD_NONE;
    }

    const YTensor* a = &outs[0];

    /* --- 分类：[1,类数] 或 [1,类数,1,1] --- */
    if (a->ndim == 2) return YHEAD_CLS;
    if (a->ndim == 4 && a->dims[2] == 1 && a->dims[3] == 1) return YHEAD_CLS;

    /* --- 深度：[1,1,H,W]，H/W 都 >= 32（排除分类的 1x1） --- */
    if (a->ndim == 4 && a->dims[1] == 1 && a->dims[2] >= 32 && a->dims[3] >= 32)
        return YHEAD_DEPTH;

    /* --- 分割：第二输出是掩码 proto [1,32,H,W] --- */
    if (nout >= 2 && a->ndim == 3 &&
        outs[1].ndim == 4 && outs[1].dims[1] >= 1 &&
        outs[1].dims[2] >= 32 && outs[1].dims[3] >= 32) {
        const int proto_ch = outs[1].dims[1];
        if (pnc) *pnc = (a->dims[1] > 4 + proto_ch) ? (a->dims[1] - 4 - proto_ch)
                                                    : g_num_classes;
        return YHEAD_SEG;
    }

    /* --- 双输出端到端：logits[nq,nc] + pred_boxes[nq,4] --- */
    if (nout >= 2 && a->ndim == 3 && outs[1].ndim == 3 &&
        a->dims[1] == outs[1].dims[1] &&
        outs[1].dims[2] == 4 && a->dims[2] >= 2) {
        if (pnc) *pnc = a->dims[2];
        return YHEAD_E2ELOG;
    }

    if (a->ndim != 3) {
        if (why) sprintf(why, "输出维数 %d 不在支持范围（支持 2/3/4 维）", a->ndim);
        return YHEAD_NONE;
    }

    const int d1 = a->dims[1], d2 = a->dims[2];

    /* --- 端到端单输出 [1,N,6]（yolo26n 就是 [1,300,6]） --- */
    if (d2 == 6 && d1 >= 1 && d1 <= 10000) return YHEAD_E2E6;

    /*
     * --- [1,C,N]：先靠 C 与已知类别数的关系判，判不出再用数值判据兜底 ---
     * 顺序很重要：C 能精确对上时只看形状（最快、最准）；
     * 对不上说明是自定义类别数的模型，这时才去抽样算数值。
     */
    if (d1 >= 5 && d2 >= 100) {
        const int nc_known = g_num_classes;
        if (nc_known > 0) {
            if (d1 == 4 + 1 + 51) {          /* 姿态：person + 17*3 关键点 */
                if (pnc) *pnc = 1;
                return YHEAD_POSE;
            }
            if (d1 == 4 + nc_known + 1) {    /* 定向框：多 1 个角度 */
                if (pnc) *pnc = nc_known;
                return YHEAD_OBB;
            }
            if (d1 == 4 + nc_known) {        /* 检测 */
                if (pnc) *pnc = nc_known;
                return YHEAD_CHW;
            }
        }
        /* 类别数与已知不符：靠数值判据（类别分支必须全在 [0,1]） */
        if (YL_ChwLooksLikeScores((const float*)a->data, d1, d2)) {
            if (pnc) *pnc = d1 - 4;
            return YHEAD_CHW;
        }
        if (why) sprintf(why,
            "输出 [1,%d,%d] 的第 4~%d 通道数值超出 [0,1]，不像类别概率（可能是姿态/"
            "定向框/分割模型，但类别数不匹配，当前类别表 %d 类）",
            d1, d2, d1 - 1, nc_known);
        return YHEAD_NONE;
    }

    if (why) sprintf(why, "输出形状 [1,%d,%d] 不在支持的解码白名单内", d1, d2);
    return YHEAD_NONE;
}

static int run_detect_common(const unsigned char* px, int pw, int ph, int pbpp,
                             int pstride, size_t pbytes,
                             const unsigned char* file_bytes, size_t file_len,
                             float conf, float iou, YDet* dets, int max_out)
{
    /* 分类模型没有检测框：直接给「错误码 2 + 空数组」，别让它掉进检测解码。 */
    if (g_is_cls) {
        YL_FailC(2, "当前是分类模型（输出为类别概率），没有检测框；请用「视觉_图像分类」或「视觉_分类结果」");
        return -1;
    }
    /* C5c：见 run_forward_file 的说明 —— 降采样后坐标必须按 dec_scale 还原 */
    float dec_scale = 1.0f;
    int   orig_w = 0, orig_h = 0;
    YImage img;
    yimg_init(&img);
    if (file_bytes) {
        if (yimg_load_memory_fit(file_bytes, file_len, g_in_w, g_in_h,
                                 &img, &dec_scale, &orig_w, &orig_h) != YOK) {
            YL_Fail("图片解码失败，请确认是 jpg/png/bmp 格式");
            return -1;
        }
        if (orig_w <= 0 || orig_h <= 0) { orig_w = img.w; orig_h = img.h; }
    } else {
        /*
         * 内存位图：交给引擎按行距规整并统一成 RGB（F4）。
         * 相机帧的行距常大于 宽×每像素字节数（行首 4 字节对齐 / SDK 留复用余量），
         * 原来这里把 src_stride 写死成 pw*pbpp、且 yolo_lib 侧还校验 stride==w*4，
         * 导致「扫描行距」这个参数只有填对默认值一个用途。
         * 越界校验在 yimg_raw_to_rgb 里做：宁可报「数据不足」，绝不越界读用户缓冲。
         */
        const char* why = NULL;
        if (!px || pw <= 0 || ph <= 0) { YL_Fail("位图参数无效"); return -1; }
        if (yimg_raw_to_rgb(px, pw, ph, pbpp, pstride, pbytes, &img) != YOK) {
            why = ylast_error();
            YL_Fail((why && why[0]) ? why : "位图参数无效");
            return -1;
        }
        /* 位图是用户直接给的像素，不存在解码降采样，原尺寸就是 pw x ph */
        orig_w = pw; orig_h = ph;
    }

    float* chw = (float*)yalloc((size_t)g_in_w * g_in_h * 3 * sizeof(float));
    if (!chw) { yimg_free(&img); YL_Fail("预处理缓冲分配失败"); return -1; }

    YLetterbox lb;
    YStatus st = yimg_to_chw_scaled(&img, g_in_w, g_in_h, chw, &lb, dec_scale, orig_w, orig_h);
    yimg_free(&img);
    if (st != YOK) { yfree(chw, (size_t)g_in_w * g_in_h * 12); YL_Fail("图片预处理失败"); return -1; }

    /* 多输出推理：yolo26s/26m 的框在第二个输出里，只取第 1 个永远解不出框 */
    YTensor outs[2];
    yt_init(&outs[0]);
    yt_init(&outs[1]);
    int nout = 0;
    /* 只有真正多输出的模型才走 forward_multi。
       yb_forward_multi 收到 max_outs=2 时，如果当前后端不支持多输出（DML 就是），
       会整段退回 CPU 重算 —— 于是单输出模型（11n/11s/11m/26n）开了显卡也永远跑 CPU。
       实测：yolo11m 启用 GPU 后前向仍要 447ms，而直接走 GPU 只要 31ms。
       这里按图的真实输出个数分流，单输出直接走 yb_forward。 */
    if (g_graph.n_outputs <= 1) {
        st = yb_forward(&g_graph, chw, &outs[0]);
        if (st == YOK) nout = 1;
    } else {
        st = yb_forward_multi(&g_graph, chw, outs, 2, &nout);
    }
    yfree(chw, (size_t)g_in_w * g_in_h * 12);
    if (st != YOK) {
        yt_free(&outs[0]); yt_free(&outs[1]);
        YL_Fail("推理失败");
        return -1;
    }

    /* ---- 输出头白名单：认不出就报错，绝不静默出 0 或出垃圾 ---- */
    int nc_head = 0;
    char why[512];
    why[0] = '\0';
    const int head = YL_DetectHead(outs, nout, &nc_head, why, (int)sizeof(why));

    /* 记住模型真实类别数，供 cls_name 判断「能不能用 COCO 名字」 */
    if (nc_head > 0) g_model_nc = nc_head;
    else if (head == YHEAD_POSE) g_model_nc = 1;

    /* 诊断（YL_TRACE=1 才写文件，平时零开销）：把输出头与形状留痕，
     * 用来分清「解码器算错」还是「封装层读错」。 */
    YL_Trace("detect: nout=%d head=%d nc=%d canvas=%dx%d conf=%.3f iou=%.3f",
             nout, head, nc_head, g_in_w, g_in_h, conf, iou);
    for (int oi = 0; oi < nout && oi < 2; oi++) {
        YL_Trace("  out[%d] ndim=%d dims=[%d,%d,%d,%d] numel=%d",
                 oi, outs[oi].ndim, outs[oi].dims[0], outs[oi].dims[1],
                 outs[oi].dims[2], outs[oi].dims[3], outs[oi].numel);
    }

    int n = -1;
    switch (head) {
    case YHEAD_E2ELOG:
        /* 双输出端到端：logits[nq,nc] + pred_boxes[nq,4]（归一化 cx,cy,w,h） */
        n = ypost_decode_e2e_logits((const float*)outs[0].data,
                                    (const float*)outs[1].data,
                                    outs[0].dims[1], outs[0].dims[2],
                                    conf, max_out,
                                    (float)g_in_w, (float)g_in_h, dets);
        break;
    case YHEAD_E2E6:
        n = ypost_decode_e2e((const float*)outs[0].data, outs[0].dims[1],
                             conf, max_out, dets);
        break;
    case YHEAD_CHW:
        n = ypost_decode_chw((const float*)outs[0].data, outs[0].dims[1],
                             outs[0].dims[2], nc_head, conf, iou, max_out, dets);
        break;
    case YHEAD_SEG:
        yt_free(&outs[0]); yt_free(&outs[1]);
        YL_FailC(6, "当前是实例分割模型（输出带掩码 proto），没有独立检测框；请用「视觉_实例分割」");
        return -1;
    case YHEAD_POSE:
        yt_free(&outs[0]); yt_free(&outs[1]);
        YL_FailC(6, "当前是姿态估计模型（输出含 17 个关键点坐标），不是检测模型；请用「视觉_姿态估计」");
        return -1;
    case YHEAD_OBB:
        yt_free(&outs[0]); yt_free(&outs[1]);
        YL_FailC(6, "当前是定向框(OBB)模型（输出含旋转角度），不是轴对齐检测模型；请用「视觉_定向框检测」");
        return -1;
    case YHEAD_CLS:
        yt_free(&outs[0]); yt_free(&outs[1]);
        YL_FailC(2, "当前是分类模型（输出为类别概率），没有检测框；请用「视觉_图像分类」");
        return -1;
    case YHEAD_DEPTH:
        yt_free(&outs[0]); yt_free(&outs[1]);
        YL_FailC(6, "当前是深度估计模型（输出为单通道深度图），不是检测模型；请用「视觉_深度估计」");
        return -1;
    default:
        {
            char msg[900];
            if (nout > 0)
                sprintf(msg, "模型输出结构不支持：%s（本次 %d 个输出，第 1 个 %d 维，形状",
                        why, nout, outs[0].ndim);
            else
                sprintf(msg, "模型输出结构不支持：%s（本次 %d 个输出）", why, nout);
            if (nout > 0 && outs[0].ndim >= 1) {
                char sh[120];
                int off = 0;
                off += sprintf(sh + off, "[");
                for (int i = 0; i < outs[0].ndim && off < 100; i++)
                    off += sprintf(sh + off, (i ? ",%d" : "%d"), outs[0].dims[i]);
                sprintf(sh + off, "]");
                strncat(msg, " ", sizeof(msg) - strlen(msg) - 2);
                strncat(msg, sh, sizeof(msg) - strlen(msg) - 2);
                strncat(msg, "）；请核对模型是否为 YOLO 检测模型", sizeof(msg) - strlen(msg) - 2);
            } else {
                strncat(msg, "）", sizeof(msg) - strlen(msg) - 2);
            }
            yt_free(&outs[0]); yt_free(&outs[1]);
            YL_FailC(6, msg);
            return -1;
        }
    }

    for (int di = 0; di < n && di < 6; di++)
        YL_Trace("  det[%d] cls=%d score=%.6f box=%.1f,%.1f,%.1f,%.1f",
                 di, dets[di].cls, dets[di].score,
                 dets[di].x1, dets[di].y1, dets[di].x2, dets[di].y2);

    yt_free(&outs[0]);
    yt_free(&outs[1]);

    if (n < 0) YL_Fail("结果解码失败");
    else {
        /* YDet 是 24 字节（5 float + 1 int cls），yimg_unletterbox 的步长是
         * 4 个 float = 16 字节，直接传 dets/n 会从第 2 个元素起错位 8 字节，
         * 把 score/cls 当坐标做算术写回去 → cls 变巨大负数 → 显示 "?"。
         * 逐元素传 1 个，步长恒为 0，与 test_detect.c 的单框调用语义一致。 */
        for (int i = 0; i < n; i++) yimg_unletterbox(&dets[i].x1, 1, &lb);
    }
    return n;
}

/* 构造「检测框集合」返回值：{结果集数组指针, 数量}（自定义类型 8） */
/* 失败时也必须给出合法空数组：维数=1、长度=0（返回 NULL 会让易语言崩） */
static void fill_empty_ary(PMDATA_INF pRetData)
{
    LPBYTE p = (LPBYTE)MMalloc(8);
    if (p) { ((INT*)p)[0] = 1; ((INT*)p)[1] = 0; }
    pRetData->m_pAryData = p;
}

/* 返回「视觉_检测结果」数组：数组格式 [维数][长度][元素指针...]，复合类型元素各自 MMalloc */
static void fill_det_ary(PMDATA_INF pRetData, const YDet* dets, int n)
{
    const int ELEM = 28;
    pRetData->m_pAryData = NULL;
    LPBYTE p = (LPBYTE)MMalloc(8 + (n > 0 ? n : 1) * (INT)sizeof(void*));
    if (!p) { YL_Fail("结果内存分配失败"); return; }
    ((INT*)p)[0] = 1;
    ((INT*)p)[1] = n;
    void** slots = (void**)(p + 8);
    for (int i = 0; i < n; i++) {
        INT* e = (INT*)MMalloc(ELEM);
        if (!e) { ((INT*)p)[1] = i; slots[i] = NULL; break; }
        e[0] = dets[i].cls;
        *((float*)(e + 1)) = dets[i].score;
        e[2] = (int)dets[i].x1;
        e[3] = (int)dets[i].y1;
        e[4] = (int)(dets[i].x2 - dets[i].x1 + 0.5f);
        e[5] = (int)(dets[i].y2 - dets[i].y1 + 0.5f);
        /* 第 7 成员「掩码」是字节集：必须给合法的空字节集，不能写 0。
         * 写 0 时易语言销毁数组会按 (指针-8) 取块头释放 → free(0xFFFFFFF8) → 退出时 0xC0000005。 */
        e[6] = (INT)(ULONG_PTR)CloneBinData(NULL, 0);
        slots[i] = e;
    }
    pRetData->m_pAryData = p;
}
/* 调试跟踪：追加到当前目录 yl_trace.txt（Win32 直写；静态编译下 CRT stdio 不可靠）。
 * 仅当环境变量 YL_TRACE=1 时才写，平时零开销。 */
/* 调试开关的唯一判定：YL_TRACE 必须等于 "1"。
   原来调用点写 if (getenv("YL_TRACE"))，只判存在不判值，
   YL_TRACE=0 时照样格式化一遍再丢掉，且与 YL_Trace 内部口径不一致。 */
static int YL_TraceOn(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("YL_TRACE"); on = (e && e[0] == '1') ? 1 : 0; }
    return on;
}

static void YL_Trace(const char* fmt, ...)
{
    char buf[1024];
    va_list ap;
    HANDLE h; DWORD w = 0;
    if (!YL_TraceOn()) return;
    va_start(ap, fmt);
    _vsnprintf_s(buf, sizeof(buf), _TRUNCATE, fmt, ap);
    va_end(ap);
    h = CreateFileA("yl_trace.txt", FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
                    NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return;
    SetFilePointer(h, 0, NULL, FILE_END);
    WriteFile(h, buf, (DWORD)strlen(buf), &w, NULL);
    WriteFile(h, "\r\n", 2, &w, NULL);
    CloseHandle(h);
}



/* 复合类型返回值的「空实例」。
 * 宿主销毁返回值时会读 [复合指针 + 0x10] 之类的成员表，传 NULL 必崩（0xC0000005）。
 * 所以失败时也要给一个合法块：清零，文本成员填空文本，字节集成员填空字节集。 */
static void* empty_comp(int size, int off_text, int off_bin)
{
    BYTE* p = (BYTE*)MMalloc(size);
    if (!p) return NULL;
    memset(p, 0, size);
    if (off_text >= 0) *(void**)(p + off_text) = CloneTextData("");
    if (off_bin  >= 0) *(void**)(p + off_bin)  = CloneBinData(NULL, 0);
    return p;
}

/* Win32 整文件读取（静态编译下 CRT stdio 不可靠，统一走 Win32 API）。
   成功返回 yalloc 缓冲，调用方用 yfree(ptr,len) 释放；失败返回 NULL。 */
static unsigned char* read_all_bytes(const char* path, size_t* out_len)
{
    *out_len = 0;
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER li; li.QuadPart = 0;
    if (!GetFileSizeEx(h, &li) || li.QuadPart <= 0 || li.QuadPart > (LONGLONG)(256u * 1024u * 1024u)) {
        CloseHandle(h); return NULL;
    }
    size_t n = (size_t)li.QuadPart;
    unsigned char* buf = (unsigned char*)yalloc(n);
    if (!buf) { CloseHandle(h); return NULL; }
    size_t got = 0;
    while (got < n) {
        DWORD rd = 0;
        DWORD want = (DWORD)((n - got) > 0x1000000u ? 0x1000000u : (n - got));
        if (!ReadFile(h, buf + got, want, &rd, NULL) || rd == 0) {
            CloseHandle(h); yfree(buf, n); return NULL;
        }
        got += rd;
    }
    CloseHandle(h);
    *out_len = n;
    return buf;
}

// ---------------- 命令实现（32 条） ----------------

/* 1 取版本 */
static void YL_GetVersion_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    {
        char vb[128];
        sprintf(vb, "YOLO视觉检测支持库 %d.%d（自研AVX2推理内核 build %d）",
                LIB_MajorVersion, LIB_MinorVersion, LIB_BuildNumber);
        pRetData->m_pText = CloneTextData(vb);
    }
}

/* 2 取错误信息 */
static void YL_GetLastError_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    /* 只读不清零 —— 与 YL_GetLastCode 同一个坑（见 :788 的注释）。
     * 原先这里先调 YL_ClearState()，它会 g_lib_err[0]='\0' + yerr_clear()，
     * 于是下一行读到的必然是空串，永远返回「无错误」。
     * 2026-10-22 实测：加载不存在的模型 → 错误码 1，本命令却仍返回「无错误」。
     * 因为这条命令此前从未注册进命令表，这个 bug 一直没人撞到。 */
    const char* e = g_lib_err[0] ? g_lib_err : ylast_error();
    pRetData->m_pText = CloneTextData((e && e[0]) ? e : "无错误");
}

/* 3 取可用后端 */
static void YL_GetAvailableBackends_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    /* 位掩码：1=CPU内核；2=DirectML（系统组件可用时置位） */
    pRetData->m_int = 1 | (ygpu_dll_ok() ? 2 : 0);
}

/* 4 取计算机信息 */
static void YL_GetMachineInfo_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    char buf[256];
    /* SIMD 能力：复用引擎的 CPUID 检测 */
    extern int ysimd_level(void);
    int lvl = ysimd_level();
    const char* s = (lvl >= 3) ? "AVX2+FMA" : (lvl == 2 ? "AVX2" : (lvl == 1 ? "SSE2" : "无"));
    sprintf(buf, "逻辑核心 %d，物理核心 %d，指令集 %s",
            ypool_cpu_count(), ypool_physical_cores(), s);
    /* 附加后端状态（阶段 2） */
    char buf2[512];
    if (ygpu_dll_ok()) {
        char gname[256]; gname[0] = 0;
        int n = ygpu_adapter_count();
        ygpu_adapter_name(0, gname, sizeof(gname));
        if (ygpu_ready()) {
            char an[256]; an[0] = 0;
            ygpu_active_name(an, sizeof(an));
            _snprintf(buf2, sizeof(buf2) - 1, "%s；DirectML 可用（%d 块显卡：%.100s），已启用：%.100s",
                      buf, n, gname, an);
        } else {
            _snprintf(buf2, sizeof(buf2) - 1, "%s；DirectML 可用（%d 块显卡：%.100s），未启用",
                      buf, n, gname);
        }
    } else {
        _snprintf(buf2, sizeof(buf2) - 1, "%s；无 DirectML 组件", buf);
    }
    pRetData->m_pText = CloneTextData(buf2);
}

/* 5 加载模型 */
static void YL_LoadModel_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    const char* path = pArgInf[0].m_pText;
    int w = arg_i(pArgInf, nArgCount, 1, 0), h = arg_i(pArgInf, nArgCount, 2, 0);
    {
        static int veh_done = 0;
        if (!veh_done) { veh_done = 1; SetUnhandledExceptionFilter(YL_CrashFilter); }
    }
    if (!path || !path[0]) { YL_Fail("模型路径不能为空"); pRetData->m_bool = BL_FALSE; return; }
    if (g_loaded) {
        yb_free_model(&g_graph);
        /* 换模型：把上一个模型的复用池清掉。ym_free 会把整张图的块全部塞进池里
           （实测 11n 释放后池从 29MB 涨到 127.95MB，正好顶到 128MB 上限），
           不清的话新模型的分配会和这堆旧块叠在一起，峰值白涨 100 多 MB。 */
        ymem_pool_drain();
    }
    memset(&g_graph, 0, sizeof(g_graph));
    g_model_nc = 0;                          /* 换模型 = 类别数未知，等推理时再确定 */
    if (yb_load_model(path, &g_graph) != YOK) {
        char e[1100];
        sprintf(e, "模型加载失败[lib=ik2 nodes=%d in=%dx%d]：%s",
                g_graph.n_nodes, g_graph.input_w, g_graph.input_h, ylast_error());
        YL_Trace("load fail: %s", e);
        /* C2：引擎侧已经把自己收干净了，这里再兜一层 ——
           顺带把 DML 上下文（如果有）也释放掉，别留下悬空的 g_dml_ctx。 */
        yb_free_model(&g_graph);
        /* 失败不能留驻留内存：池里可能缓存着上百 MB 的空闲块，
           用户看到「加载失败」却发现内存没降会更慌。 */
        ymem_pool_drain();
        YL_Fail(e); pRetData->m_bool = BL_FALSE; return;
    }
    g_in_forced = (w > 0 && h > 0) ? 1 : 0;
    /* 拿 g_graph 的真实尺寸比较，不能拿 g_in_w：那还是上一个模型的残留值，
       连着加载两个同尺寸模型时会把用户显式指定的尺寸静默丢掉。 */
    if (g_in_forced && (w != g_graph.input_w || h != g_graph.input_h)) {
        /* 原来这里不看返回值：重建失败会留下一张 built=0 的坏图，
           后面每次识别都报一句莫名其妙的错。失败就当场认。 */
        if (yb_set_input_size(&g_graph, w, h) != YOK) {
            char e2[700];
            sprintf(e2, "按 %dx%d 重建计算图失败：%s", w, h, ylast_error());
            yb_free_model(&g_graph);
            YL_Fail(e2); pRetData->m_bool = BL_FALSE; return;
        }
    }
    else if (g_graph.input_dynamic)
        YL_Note("模型输入尺寸是动态的，未指定时按默认 %dx%d 推理；如果不是 YOLO 类模型（比如 224 的分类网络），请用 加载模型 的第 2/3 个参数显式指定宽高",
                g_graph.input_w, g_graph.input_h);
    g_in_w = g_graph.input_w; g_in_h = g_graph.input_h;
    g_loaded = 1;
    {
        /* 分类模型判定：输出 ndim==2（[1,类数]）或 [1,类数,1,1]。检测/分割/姿态都不会是这个形状。
           目的：拿检测命令去打分类模型时返回「错误码 2 + 空数组 + 一句话说明」，
           而不是掉进 YOLO 解码算出一堆没意义的框、再报「推理失败」。 */
        g_is_cls = 0;
        int oi = g_graph.out_idx[0];
        if (oi >= 0 && oi < g_graph.n_values) {
            const YTensor* ot = &g_graph.values[oi].t;
            if (ot->ndim == 2) g_is_cls = 1;
            else if (ot->ndim == 4 && ot->dims[2] == 1 && ot->dims[3] == 1) g_is_cls = 1;
        }
    }
    YL_LoadClassTableFor(path);   /* 阶段 1.2：<模型>.classes.txt 边车类别表 */
    pRetData->m_bool = BL_TRUE;
}

/* 6 加载模型数据 */
static void YL_LoadModelFromMemory_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    int n = 0;
    const unsigned char* p = bin_data(&pArgInf[0], &n);
    if (!p || n <= 0) { YL_Fail("模型字节集为空"); pRetData->m_bool = BL_FALSE; return; }
    if (g_loaded) {
        yb_free_model(&g_graph);
        /* 换模型：把上一个模型的复用池清掉。ym_free 会把整张图的块全部塞进池里
           （实测 11n 释放后池从 29MB 涨到 127.95MB，正好顶到 128MB 上限），
           不清的话新模型的分配会和这堆旧块叠在一起，峰值白涨 100 多 MB。 */
        ymem_pool_drain();
    }
    memset(&g_graph, 0, sizeof(g_graph));
    g_model_nc = 0;                          /* 换模型 = 类别数未知，等推理时再确定 */
    if (yb_load_model_memory(p, (size_t)n, &g_graph) != YOK) {
        char e[300]; sprintf(e, "模型解析失败：%s", ylast_error());
        yb_free_model(&g_graph);   /* C2：失败路径必须释放 */
        ymem_pool_drain();
        YL_Fail(e); pRetData->m_bool = BL_FALSE; return;
    }
    g_in_w = g_graph.input_w; g_in_h = g_graph.input_h;
    g_in_forced = 0;                         /* 内存加载没有尺寸参数，一律算"未指定" */
    if (g_graph.input_dynamic)
        YL_Note("模型输入尺寸是动态的，未指定时按默认 %dx%d 推理；需要别的尺寸请改用带宽高参数的「加载模型」",
                g_graph.input_w, g_graph.input_h);
    g_loaded = 1;
    {
        /* 分类模型判定：输出 ndim==2（[1,类数]）或 [1,类数,1,1]。检测/分割/姿态都不会是这个形状。
           目的：拿检测命令去打分类模型时返回「错误码 2 + 空数组 + 一句话说明」，
           而不是掉进 YOLO 解码算出一堆没意义的框、再报「推理失败」。 */
        g_is_cls = 0;
        int oi = g_graph.out_idx[0];
        if (oi >= 0 && oi < g_graph.n_values) {
            const YTensor* ot = &g_graph.values[oi].t;
            if (ot->ndim == 2) g_is_cls = 1;
            else if (ot->ndim == 4 && ot->dims[2] == 1 && ot->dims[3] == 1) g_is_cls = 1;
        }
    }
    YL_LoadClassTableFor(NULL);   /* 阶段 1.2：内存模型无路径，仅环境变量生效 */
    pRetData->m_bool = BL_TRUE;
}

/* 7 释放模型 */
static void YL_ReleaseModel_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    if (g_loaded) { yb_free_model(&g_graph); g_loaded = 0; g_is_cls = 0; }
    /* C1 的跨帧复用池最多留 128MB，用户点「释放模型」就是想把内存还回去，
       这里必须一起清掉，否则任务管理器里看着像没释放。 */
    ymem_pool_drain();
    g_model_nc = 0;
    g_in_forced = 0;
    pRetData->m_bool = BL_TRUE;
}

/* 8 取模型信息 */
static void YL_GetModelInfo_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    if (!g_loaded) { YL_Fail("尚未加载模型"); pRetData->m_pText = NULL; return; }
    char buf[640];
    /* 动态尺寸模型（onnx 输入声明成 dynamic axes）引擎读不到固定 H/W，会退回 640x640。
       这时「输入 640x640」是引擎猜的，不是模型要的 —— 必须在这里说清楚，
       否则用户拿 224 分类网络按 640 喂，能出结果但 top1/置信度全错，且不报任何错。 */
    if (g_graph.input_dynamic && !g_in_forced)
        sprintf(buf, "输入 %dx%d（模型为动态尺寸，此值由引擎默认给出，可在加载模型时自行指定），节点 %d，输出 %s",
                g_graph.input_w, g_graph.input_h, yb_node_count(&g_graph),
                ym_output_name(&g_graph));
    else
        sprintf(buf, "输入 %dx%d，节点 %d，输出 %s",
                g_graph.input_w, g_graph.input_h, yb_node_count(&g_graph),
                ym_output_name(&g_graph));
    pRetData->m_pText = CloneTextData(buf);
}

/* 9 取类别名称 */
static void YL_GetClassName_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    int i = arg_i(pArgInf, nArgCount, 0, 0);
    const int n = cls_count();
    if (i < 0 || i >= n) {
        int c = clamp_i(i, 0, n - 1);               /* 越界自动夹紧，绝不打断程序 */
        YL_Note("类别编号 %d 超出 0~%d，已按 %d 处理", i, n - 1, c);
        i = c;
    }
    pRetData->m_pText = CloneTextData(cls_name(i));
}

/* 10 取全部类别 */
static void YL_GetAllClassNames_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    /*
     * 原实现：char buf[4096] + 循环条件 off < 3900，1000 类（ImageNet）装不下会被
     * 悄悄截断（P1-7）。现在先算总长度再按需分配，不再有 4096 上限。
     */
    const int n = cls_count();
    size_t need = 1;
    char* buf;
    int off = 0;
    for (int i = 0; i < n; i++) need += strlen(cls_name(i)) + 1;
    if (need > 16u * 1024u * 1024u) {            /* 防呆：类名表不可能这么大 */
        YL_Fail("类别名列表过长，拒绝分配");
        pRetData->m_pText = CloneTextData("");
        return;
    }
    buf = (char*)yalloc(need);
    if (!buf) {
        YL_Fail("类别名列表内存不足");
        pRetData->m_pText = CloneTextData("");
        return;
    }
    for (int i = 0; i < n; i++)
        off += sprintf(buf + off, "%s%s", (i ? "," : ""), cls_name(i));
    pRetData->m_pText = CloneTextData(buf);
    yfree(buf, need);
}

/* 阶段 1.2：类别表边车文件
 * 模型加载后自动探测 <模型路径>.classes.txt（如 yolo26n.classes.txt），
 * 内容为逗号/换行分隔的类别名（GBK 编码，顺序=模型类别编号）；
 * 不存在时看环境变量 YOLO_CLASS_TABLE；都没有则用内置 COCO 80 类。
 */
void YL_LoadClassTableFor(const char* model_path)
{
    /* F6：用户显式指定过类别表时，加载模型不得覆盖。
       复位方式：再调一次「视觉_设置类别表」并传空文本。 */
    if (g_cls_user_set) return;
    cls_reset();
    char path[1024];
    if (model_path && model_path[0] && strlen(model_path) + 16 < sizeof(path)) {
        strcpy(path, model_path);
        char* dot = strrchr(path, '.');
        if (dot && strrchr(path, '/') < dot && strrchr(path, 92) < dot) *dot = 0;
        strcat(path, ".classes.txt");
        FILE* f = fopen(path, "rb");
        if (f) {
            /*
             * 原实现用 static char buf[16384] + fread(sizeof(buf)-1)：
             *   1. 1000 类中文类名（GBK 每字 2 字节）会超过 16 KB 被静默截断（P1-7）；
             *   2. static 意味着多个模型来回加载时上次的内容还在缓冲区里。
             * 改成按文件实际大小动态分配，两个问题一起解决。
             */
            long sz;
            fseek(f, 0, SEEK_END);
            sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (sz > 0 && sz < (long)(16 * 1024 * 1024)) {
                char* cbuf = (char*)yalloc((size_t)sz + 1);
                if (cbuf) {
                    int n = (int)fread(cbuf, 1, (size_t)sz, f);
                    fclose(f);
                    f = NULL;
                    cbuf[n > 0 ? n : 0] = 0;
                    if (n > 0) {
                        int i, k;
                        for (i = 0; i < n; i++)
                            if (cbuf[i] == 13 || cbuf[i] == 10) cbuf[i] = ',';
                        k = cls_load(cbuf);
                        yfree(cbuf, (size_t)sz + 1);
                        if (k > 0) { YL_Note("已加载自定义类别表 %d 类（%s）", k, path); return; }
                    } else {
                        yfree(cbuf, (size_t)sz + 1);
                    }
                }
            }
            if (f) fclose(f);
        }
    }
    {
        const char* env = getenv("YOLO_CLASS_TABLE");
        if (env && env[0]) { cls_load(env); YL_Note("类别表来自环境变量 YOLO_CLASS_TABLE"); }
    }
}

/* F6 设置类别表：把内部 cls_load 暴露成命令，不再只能靠边车文件或环境变量
 * 参数：类别表 文本型 —— 逗号 / 分号 / 换行（半角全角均可）分隔，顺序 = 类别编号
 *       传空文本 = 清除自定义表，恢复「边车文件 → 环境变量 → 内置 COCO」自动选择
 * 返回：整数型 = 本次生效的类别数；传空文本复位时返回 0
 * 超过 2048 类会截断，此时返回真实生效数并按参数无效报错（不静默截断）
 */
static void YL_SetClassTable_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    const char* csv = NULL;
    int n, trunc = 0;
    YL_ClearState();
    pRetData->m_int = 0;
    if (!pArgInf || nArgCount < 1) { YL_FailC(3, "「设置类别表」缺少「类别表」参数"); return; }
    if (pArgInf[0].m_dtDataType != _SDT_NULL) csv = pArgInf[0].m_pText;

    if (!csv || !csv[0]) {                       /* 空文本 = 恢复自动选择 */
        cls_load(NULL);
        g_cls_user_set = 0;
        YL_Note("类别表已复位：恢复「边车文件 / 环境变量 / 内置 COCO」自动选择");
        return;
    }
    n = cls_load_ex(csv, &trunc);
    g_cls_user_set = 1;
    if (n <= 0) {
        g_cls_user_set = 0;
        YL_FailC(3, "类别表内容为空：请用逗号 / 分号 / 换行分隔类别名");
        return;
    }
    pRetData->m_int = n;
    if (trunc) {
        char e[256];
        sprintf(e, "类别表超过上限 %d 类，只生效了前 %d 类（返回值为生效数）", CLS_CUSTOM_MAX, n);
        YL_FailC(3, e);
        return;
    }
    YL_Note("已设置自定义类别表 %d 类", n);
}

/* 10c 测试：返回 2 个假的 视觉_检测结果 数组（不依赖模型） */
static void YL_TestDetArray_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    YDet fake[2];
    memset(fake, 0, sizeof(fake));
    fake[0].cls = 0; fake[0].score = 0.91f; fake[0].x1 = 10; fake[0].y1 = 20; fake[0].x2 = 110; fake[0].y2 = 220;
    fake[1].cls = 2; fake[1].score = 0.55f; fake[1].x1 = 30; fake[1].y1 = 40; fake[1].x2 = 130; fake[1].y2 = 240;
    fill_det_ary(pRetData, fake, 2);
}

/* 2b 取最后错误码 */
static void YL_GetLastCode_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    /* 只读不清零：原先先 YL_ClearState() 再读 g_last_code，这条命令永远返回 0（真 bug，2026-10-20 修） */
    pRetData->m_int = g_last_code;
}

/* 10b 测试：返回文本型数组（验证数组返回值机制） */
static void YL_TestClassArray_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    LPBYTE p = (LPBYTE)MMalloc(8 + COCO_N * (INT)sizeof(void*));
    if (!p) { fill_empty_ary(pRetData); return; }
    ((INT*)p)[0] = 1;
    ((INT*)p)[1] = COCO_N;
    void** slots = (void**)(p + 8);
    for (int i = 0; i < COCO_N; i++) slots[i] = (void*)CloneTextData(g_coco_cn[i]);
    pRetData->m_pAryData = p;
}

/* 11 识别文件 */
static void YL_DetectFile_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    if (!g_loaded) { YL_FailC(2, "请先用「加载模型」载入模型"); fill_empty_ary(pRetData); return; }
    const char* path = pArgInf[0].m_pText;
    float conf = clamp_f(arg_f(pArgInf, nArgCount, 1, 0.25f), 0.0f, 1.0f);
    float iou  = clamp_f(arg_f(pArgInf, nArgCount, 2, 0.45f), 0.0f, 1.0f);

    if (!path || !path[0]) { YL_Fail("图片路径不能为空"); fill_empty_ary(pRetData); return; }
    /* 必须把文件字节交给 run_detect_common 的 file_bytes 分支：
       它内部按 jpg/png/bmp 解码；传 NULL 会被当成「原图位图」而报“位图参数无效”。 */
    size_t flen = 0;
    unsigned char* fb = read_all_bytes(path, &flen);
    if (!fb) { char e[1100]; sprintf(e, "读取图片失败（文件不存在或大小异常）：%s", path); YL_Fail(e); fill_empty_ary(pRetData); return; }
    YDet dets[300];
    int n = run_detect_common(NULL, 0, 0, 0, 0, 0, fb, flen, conf, iou, dets, 300);
    yfree(fb, flen);
    if (n < 0) { fill_empty_ary(pRetData); return; }
    fill_det_ary(pRetData, dets, n);
}

/* 12 识别图片数据 */
static void YL_DetectMemory_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    if (!g_loaded) { YL_FailC(2, "请先用「加载模型」载入模型"); fill_empty_ary(pRetData); return; }
    int nb = 0;
    const unsigned char* pb = bin_data(&pArgInf[0], &nb);
    /* P1-10：原来直接取 pArgInf[1].m_float。这两个参数是【可空】的（ARG_FLOAT_OPT），
       留空时 m_dtDataType == _SDT_NULL，m_float 读出来是联合体垃圾值 ——
       垃圾若是正数就被当成阈值，用户选"留空"却得到个诡异结果。
       统一走 arg_f（处理个数不足/空值/<=0/NaN）+ clamp_f（夹到 0~1），
       与 识别文件 / 识别位图数据 / 目标检测 三条命令行为一致。 */
    float conf = clamp_f(arg_f(pArgInf, nArgCount, 1, 0.25f), 0.0f, 1.0f);
    float iou  = clamp_f(arg_f(pArgInf, nArgCount, 2, 0.45f), 0.0f, 1.0f);
    if (!pb || nb <= 0) {
        /* 不判空的话，pb=NULL 会让 run_detect_common 掉进「内存位图」分支，
           报出「位图参数无效」——用户传的是空字节集，提示却指向位图，指错方向。 */
        YL_FailC(3, "图片数据为空：请传图片文件的原始字节集（例如 读入文件(\"a.jpg\") 的结果），不是像素数组");
        fill_empty_ary(pRetData);
        return;
    }
    YDet dets[300];
    int n = run_detect_common(NULL, 0, 0, 0, 0, 0, pb, (size_t)nb, conf, iou, dets, 300);
    if (n < 0) { fill_empty_ary(pRetData); return; }
    fill_det_ary(pRetData, dets, n);
}

/* 13 识别位图数据 */
static void YL_DetectBitmap_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{ YL_ClearState(); YL_Begin(pArgInf, nArgCount, 6);
    if (!g_loaded) { YL_FailC(2, "请先用「加载模型」载入模型"); fill_empty_ary(pRetData); return; }
    int w = arg_i(pArgInf, nArgCount, 0, 0), h = arg_i(pArgInf, nArgCount, 1, 0), stride = arg_i(pArgInf, nArgCount, 3, 0);
    int nb = 0;
    const unsigned char* px = bin_data(&pArgInf[2], &nb);
    float conf = clamp_f(arg_f(pArgInf, nArgCount, 4, 0.25f), 0.0f, 1.0f);
    float iou  = clamp_f(arg_f(pArgInf, nArgCount, 5, 0.45f), 0.0f, 1.0f);
    if (!px || nb <= 0) {
        YL_Fail("位图数据为空：请传 BMP/PNG/JPG 字节集，或 32 位 BGRA 像素");
        fill_empty_ary(pRetData); return;
    }
    /* 文件格式魔数：(BMP) 42 4D / (PNG) 89 50 4E 47 / (JPG) FF D8 FF */
    int is_file_img =
        (nb >= 2 && px[0] == 0x42 && px[1] == 0x4D) ||
        (nb >= 4 && px[0] == 0x89 && px[1] == 0x50 && px[2] == 0x4E && px[3] == 0x47) ||
        (nb >= 3 && px[0] == 0xFF && px[1] == 0xD8 && px[2] == 0xFF);
    YDet dets[300];
    int n;
    int bpp = 0;   /* F4：原始像素的每像素字节数，由行距 / 缓冲长度推出 */
    if (is_file_img) {
        /* 库内解码，宽高行距参数忽略 */
        n = run_detect_common(NULL, 0, 0, 0, 0, 0, px, (size_t)nb, conf, iou, dets, 300);
    } else {
        if (w <= 0 || h <= 0) {
            YL_Fail("原始像素模式必须传图像宽度与高度（或改用 BMP/PNG/JPG 字节集）");
            fill_empty_ary(pRetData); return;
        }
        /*
         * F4：每像素字节数自动推断，不额外加参数。
         *   4 = BGRA/BGRX（相机常见 32 位格式）
         *   3 = BGR（DirectShow RGB24，行距按 4 字节对齐后常是 ((w*3+3)&~3)）
         * 由【行距】定字节数（>= 宽×4 即 32 位，否则 24 位），再由【长度】校验；
         * 长度不够就报"数据不足"，不会退而用另一种字节数去读（那样图会斜切）。
         * 行距传 0 表示「紧凑」，此时按字节集总长度反推 4 还是 3。
         */
        /* 推断规则在引擎层 yimg_pick_bpp()，那边有穷举边界的单元测试；
           这里只负责把 0（不匹配）翻译成给用户看的报错。 */
        bpp = yimg_pick_bpp(w, h, &stride, (size_t)nb);
        if (!bpp) {
            /* 报错要能让用户自己改对。三种情况分开说：光讲"需要多少字节"
               在"行距填小了"的场景下反而更让人困惑（他给的字节数正好对）。 */
            char m[384];
            const size_t row4 = (size_t)w * 4;
            const size_t row3 = (size_t)w * 3;
            const size_t last = (size_t)(h - 1);
            if (stride > 0 && (size_t)stride < row4) {
                /* A：行距说 24 位，长度却够 32 位 → 行距填小了 */
                _snprintf_s(m, sizeof(m), _TRUNCATE,
                    "扫描行距 %d 小于 32 位一行所需的 %u 字节（宽 %d x 4）。"
                    "像素数据若是 32 位 BGRA，行距请填 %u 或留空（紧凑）；"
                    "若确实是 24 位 BGR，按行距 %d 只需 %u 字节，实际给了 %d 字节",
                    stride, (unsigned)row4, w, (unsigned)row4,
                    stride, (unsigned)(last * (size_t)stride + row3), nb);
            } else if (stride > 0) {
                /* B：行距够，但数据没给够 */
                _snprintf_s(m, sizeof(m), _TRUNCATE,
                    "位图像素数据不足：宽 %d 高 %d、行距 %d，至少需要 %u 字节"
                    "（前 %d 行各 %d 字节 + 最后一行 %u 字节），实际 %d 字节",
                    w, h, stride, (unsigned)(last * (size_t)stride + row4),
                    h - 1, stride, (unsigned)row4, nb);
            } else {
                /* C：没填行距，长度连 24 位都不够 */
                _snprintf_s(m, sizeof(m), _TRUNCATE,
                    "位图像素数据不足：宽 %d 高 %d 至少需要 %u 字节（32 位 BGRA）"
                    "或 %u 字节（24 位 BGR），实际 %d 字节",
                    w, h, (unsigned)((size_t)w * (size_t)h * 4),
                    (unsigned)((size_t)w * (size_t)h * 3), nb);
            }
            m[sizeof(m) - 1] = '\0';
            YL_Fail(m);
            fill_empty_ary(pRetData); return;
        }
        n = run_detect_common(px, w, h, bpp, stride, (size_t)nb, NULL, 0, conf, iou, dets, 300);
    }
    if (n < 0) { fill_empty_ary(pRetData); return; }
    fill_det_ary(pRetData, dets, n);
}

/* 14 目标检测（与识别文件一致，语义限定为仅检测） */
static void YL_DetectObjects_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    YL_DetectFile_impl(pRetData, nArgCount, pArgInf);
}

/* 15~21：分割/姿态/OBB/分类/深度及深度取值（均已实现，见各自 _impl） */
static void YL_SegmentObjects_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    const char* path = pArgInf[0].m_pText;
    float conf = clamp_f(arg_f(pArgInf, nArgCount, 1, 0.25f), 0.0f, 1.0f);
    float iou  = clamp_f(arg_f(pArgInf, nArgCount, 2, 0.45f), 0.0f, 1.0f);

    YTensor out; YLetterbox lb; YImage img;
    if (run_forward_file(path, &out, &lb) != 0) { fill_empty_ary(pRetData); return; }

    /*
     * F2b：掩码必须对齐原图，所以需要原图尺寸。
     * run_forward_file 内部已把图片读过一次但没把尺寸带出来，
     * 这里再读一次只取 w/h（不做第二次预处理）。
     */
    memset(&img, 0, sizeof(img));
    if (yimg_load_file(path, &img) != YOK) {
        yt_free(&out);
        YL_Fail("无法读取图片尺寸（掩码对齐原图需要）");
        fill_empty_ary(pRetData);
        return;
    }
    const int src_w = img.w, src_h = img.h;

    /* 分割模型两个输出：[1, 4+类数+掩码系数, 锚点] 与 [1, nm, proto_h, proto_w] */
    if (g_graph.n_outputs < 2 || out.ndim != 3) {
        yt_free(&out); yimg_free(&img);
        YL_Fail("当前模型不是实例分割模型（缺少掩码 proto 输出，请使用 -seg 模型）");
        fill_empty_ary(pRetData);
        return;
    }
    YTensor protos; yt_init(&protos);
    if (g_graph.n_outputs >= 2 && g_graph.out_idx[1] >= 0)
        protos = g_graph.values[g_graph.out_idx[1]].t;

    const int ch = out.dims[1], na = out.dims[2];
    /* nm 从 proto 张量形状推导，不再硬编码 32 */
    const int nm = (protos.ndim == 4) ? protos.dims[1] : 0;
    const int nc = ch - 4 - nm;
    if (nm <= 0 || nc < 1 || protos.data == NULL || protos.ndim != 4) {
        yt_free(&out); yimg_free(&img);
        YL_Fail("分割模型输出格式无法识别（掩码系数/proto 形状不符）");
        fill_empty_ary(pRetData);
        return;
    }
    if (nc > 0) g_model_nc = nc;
    const int ph = protos.dims[2], pw = protos.dims[3];
    const float* det = (const float*)out.data;        /* [ch][na] CHW */
    const float* pro = (const float*)protos.data;     /* [nm][ph][pw] */

    /*
     * F2b：走统一解码器 ypost_decode_chw_ex。
     * 旧实现自己扫一遍 argmax，且 nc 取 ch-4，把 nm 维掩码系数也拉进
     * 类别竞争（掩码系数可比类别分数大得多），解出的类别是垃圾。
     * 现在与「视觉_检测对象」共用同一条解码路径，行为一致。
     */
    enum { SEG_MAX = 64 };
    static YDet s_dets[SEG_MAX];
    float* coef = (float*)yalloc(sizeof(float) * (size_t)nm * SEG_MAX);
    if (!coef) {
        yt_free(&out); yimg_free(&img);
        YL_Fail("内存不足"); fill_empty_ary(pRetData); return;
    }

    const int n = ypost_decode_chw_ex(det, ch, na, nc, nm,
                                      conf, iou, SEG_MAX, s_dets, coef);
    if (n < 0) {
        yfree(coef, sizeof(float) * (size_t)nm * SEG_MAX);
        yt_free(&out); yimg_free(&img);
        YL_Fail("分割结果解码失败");
        fill_empty_ary(pRetData);
        return;
    }
    if (n == 0) {
        yfree(coef, sizeof(float) * (size_t)nm * SEG_MAX);
        yt_free(&out); yimg_free(&img);
        YL_Fail("未检出目标（可尝试调低置信度）");
        fill_empty_ary(pRetData);
        return;
    }

    /* 框换算到原图坐标系 */
    float* boxes = (float*)yalloc(sizeof(float) * (size_t)n * 4);
    if (!boxes) {
        yfree(coef, sizeof(float) * (size_t)nm * SEG_MAX);
        yt_free(&out); yimg_free(&img);
        YL_Fail("内存不足"); fill_empty_ary(pRetData); return;
    }
    for (int i = 0; i < n; i++) {
        float b[4] = { s_dets[i].x1, s_dets[i].y1, s_dets[i].x2, s_dets[i].y2 };
        yimg_unletterbox(b, 1, &lb);
        boxes[i*4+0] = b[0]; boxes[i*4+1] = b[1];
        boxes[i*4+2] = b[2]; boxes[i*4+3] = b[3];
    }

    /*
     * F2b：合成【原图尺寸】二值掩码。
     * ypost_seg_masks 严格对齐 Ultralytics process_mask_native：
     *   点积 -> 裁掉 letterbox padding -> 双线性缩放到原图
     *   -> 阈值 logit>0 -> 按框裁剪。
     * 已与 onnxruntime 官方实现逐像素对拍（IoU 0.9907 / 0.9966）。
     */
    const size_t mask_sz = (size_t)src_w * (size_t)src_h;
    unsigned char* masks = (unsigned char*)yalloc(mask_sz * (size_t)n);
    if (!masks) {
        yfree(boxes, sizeof(float) * (size_t)n * 4);
        yfree(coef, sizeof(float) * (size_t)nm * SEG_MAX);
        yt_free(&out); yimg_free(&img);
        YL_Fail("内存不足"); fill_empty_ary(pRetData); return;
    }
    memset(masks, 0, mask_sz * (size_t)n);
    if (ypost_seg_masks(pro, nm, ph, pw, coef, n, boxes, src_h, src_w, masks) != 0) {
        yfree(masks, mask_sz * (size_t)n);
        yfree(boxes, sizeof(float) * (size_t)n * 4);
        yfree(coef, sizeof(float) * (size_t)nm * SEG_MAX);
        yt_free(&out); yimg_free(&img);
        YL_Fail("掩码合成失败");
        fill_empty_ary(pRetData);
        return;
    }

    /* 逐目标打包，返回数组（格式与 fill_det_ary 一致） */
    {
        const int ELEM = 36;      /* 视觉_分割结果 9 个成员 */
        pRetData->m_pAryData = NULL;
        LPBYTE arr = (LPBYTE)MMalloc(8 + (n > 0 ? n : 1) * (INT)sizeof(void*));
        if (!arr) {
            yfree(masks, mask_sz * (size_t)n);
            yfree(boxes, sizeof(float) * (size_t)n * 4);
            yfree(coef, sizeof(float) * (size_t)nm * SEG_MAX);
            yt_free(&out); yimg_free(&img);
            YL_Fail("结果内存分配失败");
            fill_empty_ary(pRetData);
            return;
        }
        ((INT*)arr)[0] = 1;
        ((INT*)arr)[1] = n;
        void** slots = (void**)(arr + 8);

        /* 掩码 0/1 -> 0/255（与旧行为一致：每字节 0 或 255） */
        BYTE* binbuf = (BYTE*)yalloc(mask_sz);
        for (int i = 0; i < n; i++) {
            INT* e = (INT*)MMalloc(ELEM);
            if (!e) { ((INT*)arr)[1] = i; slots[i] = NULL; break; }
            memset(e, 0, ELEM);
            const float* b = boxes + (size_t)i * 4;
            int fx1 = (int)b[0]; if (fx1 < 0) fx1 = 0;
            int fy1 = (int)b[1]; if (fy1 < 0) fy1 = 0;
            int fx2 = (int)(b[2] + 0.5f); if (fx2 > src_w) fx2 = src_w;
            int fy2 = (int)(b[3] + 0.5f); if (fy2 > src_h) fy2 = src_h;

            e[0] = s_dets[i].cls;
            *((float*)(e + 1)) = s_dets[i].score;
            e[2] = fx1;
            e[3] = fy1;
            e[4] = fx2 - fx1;
            e[5] = fy2 - fy1;
            e[6] = src_w;          /* 掩码宽度 = 原图宽 */
            e[7] = src_h;          /* 掩码高度 = 原图高 */

            if (binbuf) {
                const unsigned char* src = masks + (size_t)i * mask_sz;
                for (size_t q = 0; q < mask_sz; q++)
                    binbuf[q] = src[q] ? 255 : 0;
                void* bin = CloneBinData(binbuf, (int)mask_sz);
                if (bin) *(void**)(e + 8) = bin;
                else     *(void**)(e + 8) = CloneBinData(NULL, 0);
            } else {
                *(void**)(e + 8) = CloneBinData(NULL, 0);
            }
            slots[i] = e;
        }
        if (binbuf) yfree(binbuf, mask_sz);
        pRetData->m_pAryData = arr;
    }

    yfree(masks, mask_sz * (size_t)n);
    yfree(boxes, sizeof(float) * (size_t)n * 4);
    yfree(coef, sizeof(float) * (size_t)nm * SEG_MAX);
    yt_free(&out);
    yimg_free(&img);
}
/* F2B_SEG_REWRITE */
static void YL_EstimatePose_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    BYTE* p = (BYTE*)empty_comp(32, -1, -1);
    pRetData->m_pCompoundData = p;
    YL_Trace("pose: enter p=%p", (void*)p);
    if (!p) return;

    const char* path = pArgInf[0].m_pText;
    float conf = clamp_f(arg_f(pArgInf, nArgCount, 1, 0.25f), 0.0f, 1.0f);
    float kpt_thr = clamp_f(arg_f(pArgInf, nArgCount, 3, 0.5f), 0.0f, 1.0f);

    YTensor out; YLetterbox lb;
    {
        int rc = run_forward_file(path, &out, &lb);
        YL_Trace("pose: fwd rc=%d ndim=%d dims=%d,%d,%d loaded=%d", rc, out.ndim,
                 out.ndim > 0 ? out.dims[0] : -1, out.ndim > 1 ? out.dims[1] : -1,
                 out.ndim > 2 ? out.dims[2] : -1, (int)g_loaded);
        if (rc != 0) return;
    }
    if (out.ndim != 3 || out.dims[1] < 8) {
        yt_free(&out);
        YL_Trace("pose: exit-not-pose dims1=%d", out.ndim > 1 ? out.dims[1] : -1);
        YL_Fail("当前模型不是姿态估计模型（请使用 -pose 模型）");
        return;
    }
    const int ch = out.dims[1], na = out.dims[2];
    const int nk = (ch - 5) / 3;             /* 4 框 + 1 置信度 + nk*3 关键点 */
    g_model_nc = 1;                          /* 姿态模型只有「人」这一类 */
    if (nk < 1 || nk > 40 || ch != 5 + nk * 3) {
        yt_free(&out);
        YL_Trace("pose: exit-badkpt ch=%d nk=%d", ch, nk);
        YL_Fail("姿态模型输出格式无法识别（关键点数不符）");
        return;
    }
    const float* det = (const float*)out.data;

    /*
     * 真 argmax（P0-3）。原实现带 break，取的是网格顺序第一个过阈值的人，
     * 多人照片里很可能返回画面左上角那个只露半个身子的人。
     * best_s 初值 0 表示"还没找到"；s >= conf && s > best_s 同时保证过阈值与最大值。
     */
    int found = -1; float best_s = 0.0f;
    float bx[4] = {0,0,0,0};
    for (int i = 0; i < na; i++) {
        float s = det[(size_t)4 * na + i];
        if (s >= conf && s > best_s) {
            best_s = s; found = i;
            float cx = det[i], cy = det[(size_t)1 * na + i];
            float w = det[(size_t)2 * na + i], h = det[(size_t)3 * na + i];
            bx[0] = cx - w * 0.5f; bx[1] = cy - h * 0.5f;
            bx[2] = cx + w * 0.5f; bx[3] = cy + h * 0.5f;
        }
    }
    if (found < 0) { YL_Trace("pose: exit-noperson best=%.4f thr=%.3f", best_s, conf); yt_free(&out); YL_Fail("未检出人体（可尝试调低置信度）"); return; }

    /* 关键点：模型空间 → 原图空间；存 INT 数组 [x,y,可见度0~255]*nk */
    INT* kpts = (INT*)yalloc((size_t)nk * 3 * sizeof(INT));
    if (!kpts) { yt_free(&out); YL_Fail("内存不足"); return; }
    for (int j = 0; j < nk; j++) {
        float kx = det[(size_t)(5 + j * 3 + 0) * na + found];
        float ky = det[(size_t)(5 + j * 3 + 1) * na + found];
        float kv = sgnf(det[(size_t)(5 + j * 3 + 2) * na + found]);
        kpts[j * 3 + 0] = (INT)((kx - lb.pad_x) / lb.scale);
        kpts[j * 3 + 1] = (INT)((ky - lb.pad_y) / lb.scale);
        kpts[j * 3 + 2] = (INT)(kv * 255.0f + 0.5f);
        if (kv < kpt_thr) kpts[j * 3 + 2] = 0;
    }
    yt_free(&out);

    void* karr = make_int_array(kpts, nk * 3);
    yfree(kpts, (size_t)nk * 3 * sizeof(INT));
    if (!karr) { YL_Fail("关键点数组分配失败"); return; }

    float fx1 = (bx[0] - lb.pad_x) / lb.scale, fy1 = (bx[1] - lb.pad_y) / lb.scale;
    float fx2 = (bx[2] - lb.pad_x) / lb.scale, fy2 = (bx[3] - lb.pad_y) / lb.scale;
    ((INT*)p)[0] = 0;                       /* 人 */
    *((float*)(p + 4)) = best_s;
    ((INT*)p)[2] = (int)fx1;
    ((INT*)p)[3] = (int)fy1;
    ((INT*)p)[4] = (int)(fx2 - fx1 + 0.5f);
    ((INT*)p)[5] = (int)(fy2 - fy1 + 0.5f);
    *(void**)(p + 24) = karr;
    ((INT*)p)[7] = nk;
    (void)kpt_thr;
    YL_Trace("pose: wrote nk=%d karr=%p box=%d,%d,%d,%d", nk, karr, (int)fx1, (int)fy1, (int)(fx2-fx1), (int)(fy2-fy1));
}
static void YL_DetectOriented_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    BYTE* p = (BYTE*)empty_comp(28, -1, -1);
    pRetData->m_pCompoundData = p;
    if (!p) return;

    const char* path = pArgInf[0].m_pText;
    float conf = clamp_f(arg_f(pArgInf, nArgCount, 1, 0.25f), 0.0f, 1.0f);

    YTensor out; YLetterbox lb;
    if (run_forward_file(path, &out, &lb) != 0) return;

    /* ---- 形状 + 数值双门（P0-2）----
     * 原实现只判 out.dims[1] >= 6，检测模型 [1,84,8400] 完全满足，
     * 于是第 83 通道被当角度、第 4~82 通道被当类别 -> 读到垃圾 ->
     * 中心点打出来是 -1.#IND，同一张图两次跑角度还不一样。
     * 实测证据：02_文档/项目审查分析报告_20261022.md §P0-2。
     */
    {
        char why[400];
        int nc_det = 0;
        if (!YL_LooksLikeObb(&out, &nc_det, why, (int)sizeof(why))) {
            yt_free(&out);
            YL_FailC(6, why);
            return;
        }
    }
    const int ch = out.dims[1], na = out.dims[2];
    const int nc = ch - 5;                  /* 4 框 + 类别 + 角度 */
    const float* det = (const float*)out.data;
    if (nc > 0) g_model_nc = nc;

    /*
     * 真 argmax（P0-3 的 OBB 部分）。
     * 原实现 `if (bs >= best_s) { ...; break; }` 取的是"网格顺序上第一个超过
     * 阈值的锚点"——而 YOLO 的锚点按 80x80 + 40x40 + 20x20 的空间顺序排列，
     * 与置信度无关，所以拿到的是左上角那个目标，常常只有半截。
     * 现在改成扫完全部锚点取最高分；best_s 初值 0 表示"还没找到"，
     * 用 bs >= conf && bs > best_s 同时保证"过阈值"和"是最大值"。
     */
    int found = -1; float best_s = 0.0f; int best_cls = 0;
    float bcx = 0, bcy = 0, bw = 0, bh = 0, bang = 0;
    for (int i = 0; i < na; i++) {
        float bs = -1.0f; int bc = 0;
        for (int c = 0; c < nc; c++) {
            float s = det[(size_t)(4 + c) * na + i];
            if (s > bs) { bs = s; bc = c; }
        }
        if (bs >= conf && bs > best_s) {
            best_s = bs; best_cls = bc; found = i;
            {
                /* OBB 输出布局：ultralytics 8.2/8.3/8.4 实测一致，给的是旋转框的
                 * 两个角点 —— ch0,ch1 = 角点1，ch2,ch3 = 角点2，不是 (cx,cy,w,h)。
                 * 原实现直接当中心/宽高用，所以即使补上 Cos/Sin，宽度也会变成角点坐标。
                 * 按旋转矩形几何还原：
                 *   cx=(x1+x2)/2, cy=(y1+y2)/2, dx=(x1-x2)/2, dy=(y1-y2)/2
                 *   w/2 =  dx*cos + dy*sin
                 *   h/2 = -dx*sin + dy*cos
                 */
                /* 走引擎里的 yobb_corners_to_wh，与 test_ops.c 的单测同源 */
                float x1 = det[i], y1 = det[(size_t)1 * na + i];
                float x2 = det[(size_t)2 * na + i], y2 = det[(size_t)3 * na + i];
                bang = det[(size_t)(ch - 1) * na + i];
                yobb_corners_to_wh(x1, y1, x2, y2, bang, &bcx, &bcy, &bw, &bh);
            }
        }
    }
    if (found < 0) { yt_free(&out); YL_Fail("未检出目标（可尝试调低置信度）"); return; }
    yt_free(&out);

    /* 中心点与尺寸还原到原图（尺寸乘缩放比例） */
    float cx = (bcx - lb.pad_x) / lb.scale;
    float cy = (bcy - lb.pad_y) / lb.scale;
    float w = bw / lb.scale, h = bh / lb.scale;

    /* ---- 数值门：NaN 自查（不用 isfinite，避开 math.h 在 VC98 静态链路的坑）----
     * 只要有一个值不是有限数，就说明模型输出不可用，绝不让 NaN 流到易语言侧。
     */
    if (!(best_s == best_s) || !(cx == cx) || !(cy == cy) ||
        !(w == w) || !(h == h) || !(bang == bang)) {
        YL_FailC(6, "定向框解码得到 NaN/Inf（模型输出含非有限数），该模型不适合做 OBB 检测");
        return;
    }
    /* 角度规范到 [-pi/2, pi/2]：YOLO OBB 的角度就定义在这个区间，
     * 越界说明解出来的不是角度（或模型导出时用了别的约定），统一折算，
     * 避免用户拿到 386 度这种没法用的值。 */
    {
        const float PI_F = 3.14159265f, TWO_PI_F = 6.28318531f, HALF_PI_F = 1.5707964f;
        while (bang > PI_F)  bang -= TWO_PI_F;
        while (bang < -PI_F) bang += TWO_PI_F;
        if (bang > HALF_PI_F)  bang -= PI_F;
        if (bang < -HALF_PI_F) bang += PI_F;
    }

    ((INT*)p)[0] = best_cls;
    *((float*)(p + 4)) = best_s;
    *((float*)(p + 8)) = cx;
    *((float*)(p + 12)) = cy;
    *((float*)(p + 16)) = w;
    *((float*)(p + 20)) = h;
    *((float*)(p + 24)) = bang;
}
static void YL_ClassifyImage_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    BYTE* p = (BYTE*)empty_comp(12, 4, -1);
    pRetData->m_pCompoundData = p;
    if (!p) return;

    const char* path = pArgInf[0].m_pText;
    YTensor out; YLetterbox lb;
    if (run_forward_file(path, &out, &lb) != 0) return;

    /* 分类模型输出：[1,类数] 或 [1,类数,1,1]；其余形状 = 不是分类模型 */
    long long numel = yt_numel_of(out.dims, out.ndim);
    int ncls = 0;
    if (out.ndim == 2) ncls = out.dims[1];
    else if (out.ndim == 4 && out.dims[2] == 1 && out.dims[3] == 1) ncls = out.dims[1];
    if (ncls < 2) {
        char e[200];
        sprintf(e, "当前模型不是图像分类模型（输出形状维度不符，期望 [1,类数]，实际 ndim=%d）", out.ndim);
        YL_Fail(e);
        yt_free(&out);
        return;
    }

    g_model_nc = ncls;                       /* ImageNet 是 1000 类，不是 COCO 的 80 */
    float* logits = (float*)yalloc((size_t)ncls * sizeof(float));
    if (!logits) { yt_free(&out); YL_Fail("内存不足"); return; }
    memcpy(logits, out.data, (size_t)ncls * sizeof(float));
    yt_free(&out);
    if (YL_TraceOn()) {
        int nn = 0;
        for (int i = 0; i < ncls; i++) if (!(logits[i] == logits[i])) nn++;
        YL_Trace("[cls] ncls=%d NaN=%d out.ptr=%p 前8:", ncls, nn, out.data
                 ? out.data : (void*)0);
        {   char b8[160]; int p8 = 0;
            for (int i = 0; i < 8 && i < ncls; i++)
                p8 += _snprintf(b8 + p8, sizeof(b8) - (size_t)p8, " %g", logits[i]);
            YL_Trace("[cls] logits:%s", b8);
        }
    }
    {
        float prob = 0.0f;
        int best = softmax_top1(logits, ncls, &prob);
        if (best < 0) { yfree(logits, (size_t)ncls * 4); YL_Fail("分类解码失败"); return; }

        ((INT*)p)[0] = best;
        *(void**)(p + 4) = CloneTextData(cls_name(best));
        *((float*)(p + 8)) = prob;               /* P1-8：真概率，不再是原始 logits */
        if (YL_TraceOn())
            YL_Trace("[cls done] best=%d name=%s logit=%g prob=%g  block=%p p0=%d p8float=%g",
                     best, cls_name(best), logits[best], (double)prob,
                     (void*)p, (int)((INT*)p)[0], *((float*)(p + 8)));
        yfree(logits, (size_t)ncls * 4);
    }
}
static void YL_EstimateDepth_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    BYTE* p = (BYTE*)empty_comp(20, -1, 16);
    pRetData->m_pCompoundData = p;
    if (!p) return;

    const char* path = pArgInf[0].m_pText;
    int norm = arg_i(pArgInf, nArgCount, 1, 0);
    YTensor out; YLetterbox lb;
    if (run_forward_file(path, &out, &lb) != 0) return;

    long long numel = yt_numel_of(out.dims, out.ndim);
    if (numel <= 0 || numel > 64 * 1024 * 1024) { yt_free(&out); YL_Fail("模型输出尺寸异常"); return; }

    /* ---- 严格形状门（P0-2）----
     * 原实现只判 ndim 就"按最后两维当宽高"，于是拿检测模型跑也能拼出一张
     * 6x300 的假深度图，还给出一堆假的最远/最近深度值，错误码却是 0。
     *
     * 深度模型（Depth-Anything / MiDaS / DPT 系列）的标准输出是 [1,1,H,W]：
     *   单通道 + 两个空间维都 >= 32。
     * 部分导出会把 batch/channel 省掉，变成 [1,H,W]，也接受。
     * 判完形状还要判"像不像一张图"：宽高比不能离谱（检测模型 [1,84,8400]
     * 的形状会被 84:8400 = 1:100 挡掉），像素数不能太少。
     */
    int w = 0, h = 0;
    if (out.ndim == 4 && out.dims[1] == 1 && out.dims[2] >= 32 && out.dims[3] >= 32) {
        h = out.dims[2]; w = out.dims[3];
    } else if (out.ndim == 3 && out.dims[1] >= 32 && out.dims[2] >= 32) {
        h = out.dims[1]; w = out.dims[2];
    }
    {
        char e[420];
        int off = 0;
        if (w <= 0 || h <= 0) {
            off += sprintf(e + off,
                "当前模型不是深度估计模型：期望输出 [1,1,H,W] 且 H、W 都 >= 32，实际是 ");
            off += sprintf(e + off, "%d 维", out.ndim);
            if (out.ndim >= 1) {
                off += sprintf(e + off, " [");
                for (int i = 0; i < out.ndim && off < 360; i++)
                    off += sprintf(e + off, (i ? ",%d" : "%d"), out.dims[i]);
                off += sprintf(e + off, "]");
            }
            sprintf(e + off, "；请换用 depth-anything / MiDaS 之类的深度模型");
            yt_free(&out);
            YL_FailC(6, e);
            return;
        }
        /* 宽高比合理性：真实深度图和输入图同比例；检测/分割头是 1:100 这种 */
        {
            float ar = (h > 0) ? ((float)w / (float)h) : 0.0f;
            long long px = (long long)w * (long long)h;
            if (!(ar >= 0.25f && ar <= 4.0f) || px < 32LL * 32LL) {
                sprintf(e,
                    "当前模型不是深度估计模型：输出 %dx%d（宽高比 %.2f，共 %lld 像素）不像一张深度图；"
                    "深度模型应输出 [1,1,H,W] 且与原图同比例",
                    w, h, ar, px);
                yt_free(&out);
                YL_FailC(6, e);
                return;
            }
        }
    }

    /* ---- 数值合理性门（P0-2）----
     * 深度图必须"有内容"：既不能一堆 NaN，也不能是一张常数图（说明模型没真正
     * 干活，或者输出被别的层覆盖了）。这两种情况都不该悄悄返回给用户。
     */
    float* src = (float*)out.data;
    float mx = 0.0f, mn = 0.0f;
    long long nan_cnt = 0, fin_cnt = 0;
    for (long long i = 0; i < numel; i++) {
        const float v = src[i];
        if (v == v) {
            if (fin_cnt == 0) { mx = v; mn = v; }
            else { if (v > mx) mx = v; if (v < mn) mn = v; }
            fin_cnt++;
        } else {
            nan_cnt++;
        }
    }
    if (fin_cnt <= 0) {
        yt_free(&out);
        YL_FailC(6, "深度输出全是 NaN/Inf，该模型不适合做深度估计");
        return;
    }
    if (nan_cnt * 2 >= numel) {
        char e[220];
        sprintf(e, "深度输出有 %lld/%lld 个 NaN/Inf（超过一半），模型输出不可用", nan_cnt, numel);
        yt_free(&out);
        YL_FailC(6, e);
        return;
    }
    if (!((mx - mn) > 1e-6f)) {
        char e[240];
        sprintf(e, "深度输出是常数图（所有值都是 %.6f），模型没有真正工作；请确认模型是深度模型", mx);
        yt_free(&out);
        YL_FailC(6, e);
        return;
    }

    /* 深度数据字节集：float 数组（可按要求归一化到 0~1） */
    float* dst = (float*)yalloc((size_t)numel * sizeof(float));
    if (!dst) { yt_free(&out); YL_Fail("内存不足"); return; }
    float range = (mx - mn) > 1e-12f ? (mx - mn) : 1.0f;
    for (long long i = 0; i < numel; i++)
        dst[i] = norm ? (src[i] - mn) / range : src[i];
    yt_free(&out);

    void* bin = CloneBinData(dst, (int)(numel * sizeof(float)));
    yfree(dst, (size_t)numel * sizeof(float));
    if (!bin) { YL_Fail("深度数据字节集分配失败"); return; }

    ((INT*)p)[0] = w;
    ((INT*)p)[1] = h;
    *((float*)(p + 8))  = mx;
    *((float*)(p + 12)) = mn;
    *(void**)(p + 16) = bin;
}
static void YL_GetMaxDepth_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    /* 参数是「深度估计」返回的深度结果对象；从成员偏移 8 读最远深度 */
    BYTE* obj = (BYTE*)(nArgCount > 0 ? pArgInf[0].m_pCompoundData : NULL);
    if (!obj) { YL_Fail("深度结果参数无效"); pRetData->m_double = 0; return; }
    pRetData->m_double = (double)*(float*)(obj + 8);
}
static void YL_GetMinDepth_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    BYTE* obj = (BYTE*)(nArgCount > 0 ? pArgInf[0].m_pCompoundData : NULL);
    if (!obj) { YL_Fail("深度结果参数无效"); pRetData->m_double = 0; return; }
    pRetData->m_double = (double)*(float*)(obj + 12);
}

/* 22 取目标中心：返回「关键点」{横坐标,纵坐标,可见度} */
static void YL_GetObjectCenter_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{ YL_ClearState(); YL_Begin(pArgInf, nArgCount, 2);
    INT* list = (INT*)pArgInf[0].m_pAryData;   /* 数组布局：[维数][长度][元素指针...] */
    int idx = arg_i(pArgInf, nArgCount, 1, 0);
    if (!list || list[1] <= 0) {
        YL_Fail("结果集为空，没有可取的目标");
        pRetData->m_pCompoundData = empty_comp(12, -1, -1);   /* 关键点：3 个 float */
        return;
    }
    if (idx < 0 || idx >= list[1]) {
        int c = clamp_i(idx, 0, list[1] - 1);
        YL_Note("目标索引 %d 超出 0~%d，已按 %d 处理", idx, list[1] - 1, c);
        idx = c;
    }
    INT* e = (INT*)((void**)((LPBYTE)list + 8))[idx];   /* 元素指针表，每元素 7 个 INT */
    float cx = (float)(e[2] + e[4] / 2.0);
    float cy = (float)(e[3] + e[5] / 2.0);
    INT* kp = (INT*)MMalloc(sizeof(INT) * 3);
    if (!kp) { YL_Fail("内存分配失败"); fill_empty_ary(pRetData); return; }
    *((float*)(kp + 0)) = cx;
    *((float*)(kp + 1)) = cy;
    *((float*)(kp + 2)) = 1.0f;
    pRetData->m_pCompoundData = kp;
}

/* 23 启用GPU加速 */
static void YL_EnableGpu_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    int idx = clamp_i(arg_i(pArgInf, nArgCount, 0, 0), 0, 7);
    char err[300];
    if (ygpu_enable(idx, err, sizeof(err))) {
        yb_set_backend(yb_dml_backend());  /* GPU 资源就绪后端：切换到 DML */
        char name[256];
        ygpu_active_name(name, sizeof(name));
        YL_Note("DirectML 后端已启用：%s", name);
        pRetData->m_bool = BL_TRUE;
    } else {
        YL_Fail(err);
        pRetData->m_bool = BL_FALSE;
    }
}

/* 24 禁用GPU加速 */
static void YL_DisableGpu_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    ygpu_disable();
    yb_set_backend(yb_cpu_backend());  /* 回到 CPU 后端 */
    pRetData->m_bool = BL_TRUE;
}

/* 25 取GPU设备列表 */
static void YL_GetGpuDevices_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    if (!ygpu_dll_ok()) {
        pRetData->m_pText = CloneTextData("");
        return;
    }
    char buf[2048]; int off = 0;
    int n = ygpu_adapter_count();
    for (int i = 0; i < n && off < 1900; i++) {
        char name[256]; name[0] = 0;
        ygpu_adapter_name(i, name, sizeof(name));
        off += _snprintf(buf + off, sizeof(buf) - off - 1,
                         "%d.%s%s", i, name, (i < n - 1) ? "\n" : "");
    }
    buf[off] = 0;
    pRetData->m_pText = CloneTextData(buf);
}

/* 26 读取图片：返回 BGRA 字节集 */
static void YL_LoadImage_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    const char* path = pArgInf[0].m_pText;
    YImage img;
    yimg_init(&img);
    if (!path || yimg_load_file(path, &img) != YOK) {
        char e[1100]; sprintf(e, "读取图片失败：%s", ylast_error());
        YL_Fail(e); pRetData->m_pBin = CloneBinData(NULL, 0)   /* 空字节集也必须给合法指针（SDK 约定） */; return;
    }
    /* 统一转成 32 位 BGRA（yimg 输出为 RGB/BGR 时在此扩展） */
    size_t need = (size_t)img.w * img.h * 4;
    unsigned char* bgra = (unsigned char*)MMalloc((INT)need);
    if (!bgra) { yimg_free(&img); YL_Fail("内存不足"); pRetData->m_pBin = CloneBinData(NULL, 0)   /* 空字节集也必须给合法指针（SDK 约定） */; return; }
    for (int i = 0; i < img.w * img.h; i++) {
        const unsigned char* s = img.data + (size_t)i * img.c;
        unsigned char* d = bgra + (size_t)i * 4;
        d[0] = s[2]; d[1] = s[1]; d[2] = s[0]; d[3] = 255;   /* RGB -> BGRA */
    }
    yimg_free(&img);
    pRetData->m_pBin = CloneBinData(bgra, (INT)need);
    MFree(bgra);
}

/* 27 取图片信息 */
static void YL_GetImageInfo_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    const char* path = pArgInf[0].m_pText;
    YImage img;
    yimg_init(&img);
    if (!path || yimg_load_file(path, &img) != YOK) {
        YL_Fail("读取图片失败"); pRetData->m_pText = NULL; return;
    }
    char buf[128];
    sprintf(buf, "宽度 %d，高度 %d，通道 %d", img.w, img.h, img.c);
    yimg_free(&img);
    pRetData->m_pText = CloneTextData(buf);
}

/* 28 图片缩放（双线性）：像素数据,原宽,原高,新宽,新高 -> BGRA 字节集 */
static void YL_ResizeImage_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    int sw = arg_i(pArgInf, nArgCount, 1, 0), sh = arg_i(pArgInf, nArgCount, 2, 0);
    int dw2 = arg_i(pArgInf, nArgCount, 3, 0), dh = arg_i(pArgInf, nArgCount, 4, 0);
    if (dw2 <= 0) dw2 = sw;
    if (dh <= 0) dh = sh;
    int nb = 0;
    const unsigned char* src = bin_data(&pArgInf[0], &nb);
    if (!src || sw <= 0 || sh <= 0 || dw2 <= 0 || dh <= 0 || nb < sw * sh * 4) {
        YL_Fail("缩放参数无效（像素数据需为 BGRA 格式）"); pRetData->m_pBin = CloneBinData(NULL, 0)   /* 空字节集也必须给合法指针（SDK 约定） */; return;
    }
    unsigned char* dst = (unsigned char*)MMalloc((INT)((size_t)dw2 * dh * 4));
    if (!dst) { YL_Fail("内存不足"); pRetData->m_pBin = CloneBinData(NULL, 0)   /* 空字节集也必须给合法指针（SDK 约定） */; return; }
    for (int y = 0; y < dh; y++) {
        float fy = (y + 0.5f) * sh / dh - 0.5f;
        if (fy < 0) fy = 0;
        int y0 = (int)fy; if (y0 >= sh - 1) y0 = sh - 2; if (y0 < 0) y0 = 0;
        float ty = fy - y0;
        for (int x = 0; x < dw2; x++) {
            float fx = (x + 0.5f) * sw / dw2 - 0.5f;
            if (fx < 0) fx = 0;
            int x0 = (int)fx; if (x0 >= sw - 1) x0 = sw - 2; if (x0 < 0) x0 = 0;
            float tx = fx - x0;
            const unsigned char* p00 = src + ((size_t)y0 * sw + x0) * 4;
            const unsigned char* p01 = p00 + 4;
            const unsigned char* p10 = p00 + (size_t)sw * 4;
            const unsigned char* p11 = p10 + 4;
            unsigned char* d = dst + ((size_t)y * dw2 + x) * 4;
            for (int c = 0; c < 4; c++) {
                float v = p00[c]*(1-tx)*(1-ty) + p01[c]*tx*(1-ty)
                        + p10[c]*(1-tx)*ty     + p11[c]*tx*ty;
                d[c] = (unsigned char)(v + 0.5f);
            }
        }
    }
    pRetData->m_pBin = CloneBinData(dst, dw2 * dh * 4);
    MFree(dst);
}

/* 29 保存图片（BMP 24位） */
static void YL_SaveImage_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    const char* path = pArgInf[0].m_pText;
    int w = pArgInf[2].m_int, h = pArgInf[3].m_int;
    int nb = 0;
    const unsigned char* px = bin_data(&pArgInf[1], &nb);
    if (!path || !path[0] || !px || w <= 0 || h <= 0 || nb < w * h * 4) {
        YL_Fail("保存参数无效"); pRetData->m_bool = BL_FALSE; return;
    }
    int stride = (w * 3 + 3) & ~3;
    int datasz = stride * h;
    int filesz = 54 + datasz;
    unsigned char* bmp = (unsigned char*)MMalloc((INT)filesz);
    if (!bmp) { YL_Fail("内存不足"); pRetData->m_bool = BL_FALSE; return; }
    memset(bmp, 0, 54);
    bmp[0]='B'; bmp[1]='M';
    *(int*)(bmp+2) = filesz; *(int*)(bmp+10) = 54;
    *(int*)(bmp+14) = 40; *(int*)(bmp+18) = w; *(int*)(bmp+22) = h;
    *(short*)(bmp+26) = 1; *(short*)(bmp+28) = 24;
    *(int*)(bmp+34) = datasz;
    for (int y = 0; y < h; y++) {
        unsigned char* row = bmp + 54 + (size_t)(h - 1 - y) * stride;
        const unsigned char* s = px + (size_t)y * w * 4;
        for (int x = 0; x < w; x++) {
            row[x*3+0] = s[x*4+0]; row[x*3+1] = s[x*4+1]; row[x*3+2] = s[x*4+2];
        }
    }
    FILE* f = fopen(path, "wb");
    if (!f) { MFree(bmp); YL_Fail("无法创建输出文件"); pRetData->m_bool = BL_FALSE; return; }
    fwrite(bmp, 1, filesz, f);
    fclose(f);
    MFree(bmp);
    pRetData->m_bool = BL_TRUE;
}

/* 30 设置线程数 */
static void YL_SetThreadCount_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    int n = arg_i(pArgInf, nArgCount, 0, 0);
    if (n < 0 || n > 32) {
        int c = clamp_i(n, 0, 32);
        YL_Note("线程数 %d 超出 0~32（0=自动），已按 %d 处理", n, c);
        n = c;
    }
    if (0) { YL_Fail(""); pRetData->m_bool = BL_FALSE; return; }
    pRetData->m_bool = (ypool_set_threads(n) == YOK) ? BL_TRUE : BL_FALSE;
}

/* 31 取线程数 */
static void YL_GetThreadCount_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    pRetData->m_int = ypool_threads();
}

/* 33 取结果数量 */
static void YL_GetDetCount_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    INT* list = (INT*)pArgInf[0].m_pAryData;
    if (!list) { pRetData->m_int = 0; return; }
    pRetData->m_int = list[1];
}

/* 34 结果转文本：逐行「类别,置信度,左,顶,宽,高」 */
static void YL_DetListToText_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    INT* list = (INT*)pArgInf[0].m_pAryData;
    if (!list || list[1] <= 0) { pRetData->m_pText = CloneTextData("(无检出)"); return; }
    char buf[4096]; int off = 0;
    int n = list[1];
    if (n > 50) n = 50;
    for (int i = 0; i < n; i++) {
        INT* e = (INT*)((void**)((LPBYTE)list + 8))[i];
        float score = *((float*)(e + 1));
        /* P1-6：原来这里硬编码 g_coco_cn，导致「取类别名称」和「结果转文本」
         * 对同一份结果给出两套名字（自定义类别表完全失效）。改用 cls_name。 */
        off += sprintf(buf + off, "%s %.2f  (%d,%d) %dx%d\r\n",
                       cls_name(e[0]),
                       (double)score, e[2], e[3], e[4], e[5]);
        if (off > 3800) break;
    }
    pRetData->m_pText = CloneTextData(buf);
}

/* 39 绘制标注图（F5）
 *
 * 一个必须说清的取舍：检测结果类型里虽然有「掩码」成员，但检测任务下它恒为空，
 * 而且结果里【没有掩码宽高】，光凭字节集长度推不出尺寸（猜就是静默错误）。
 * 所以这里只画框与标签；要画掩码请走「视觉_绘制分割图」，那边有明确的宽高成员。
 */
static void YL_DrawDetections_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    pRetData->m_int = -1;
    if (!pArgInf || nArgCount < 3) { YL_FailC(3, "「绘制标注图」缺少参数"); return; }

    const char* src = pArgInf[0].m_pText;
    const char* dst = pArgInf[2].m_pText;
    INT* list = (INT*)pArgInf[1].m_pAryData;
    if (!src || !src[0]) { YL_FailC(3, "「绘制标注图」的「图片路径」为空"); return; }
    if (!dst || !dst[0]) { YL_FailC(3, "「绘制标注图」的「输出路径」为空"); return; }
    if (!list)           { YL_FailC(3, "「绘制标注图」的「检测结果数组」为空：请先调用识别类命令"); return; }

    int lw = arg_i(pArgInf, nArgCount, 3, 2);
    int fh = arg_i(pArgInf, nArgCount, 4, 14);
    if (lw < 1 || lw > 8) {
        int c = (lw < 1) ? 1 : 8;
        YL_Note("线宽 %d 超出 1~8，已按 %d 处理", lw, c);
        lw = c;
    }
    if (fh < 0 || fh > 72) {
        int c = (fh < 0) ? 0 : 72;
        YL_Note("标签字号 %d 超出 0~72，已按 %d 处理", fh, c);
        fh = c;
    }

    /* 上限与识别命令一致（库常量「视觉_最大检测数量」= 300）。
     * 注意：yolo_lib.c 里并没有 MAX_DET 这个宏（它在探针程序里），别照抄名字。 */
    enum { DRAW_MAX = 300 };
    int n = list[1];
    if (n < 0) n = 0;
    if (n > DRAW_MAX) n = DRAW_MAX;

    YDrawItem* items = NULL;
    if (n > 0) {
        items = (YDrawItem*)MMalloc((INT)(sizeof(YDrawItem) * (size_t)n));
        if (!items) { YL_Fail("绘制：内存不足"); return; }
        memset(items, 0, sizeof(YDrawItem) * (size_t)n);
    }
    int m = 0;
    for (int i = 0; i < n; i++) {
        INT* e = (INT*)((void**)((LPBYTE)list + 8))[i];
        if (!e) continue;
        YDrawItem* it = items + m;
        memset(it, 0, sizeof(YDrawItem));
        it->cls   = e[0];
        it->score = *((float*)(e + 1));
        it->x1 = e[2];
        it->y1 = e[3];
        it->x2 = e[2] + e[4] - 1;
        it->y2 = e[3] + e[5] - 1;
        it->mask = NULL; it->mw = 0; it->mh = 0;
        /* cls_name 用的是环形缓冲（CLS_NAME_SLOTS 个槽轮转），
         * 直接存它返回的指针，目标数超过槽数就会被后面的覆盖 —— 必须逐个复制一份。 */
        const char* nm = cls_name(e[0]);
        if (nm && nm[0]) {
            size_t L = strlen(nm) + 1;
            char* cp = (char*)MMalloc((INT)L);
            if (cp) { memcpy(cp, nm, L); it->label = cp; }
        }
        m++;
    }

    YDrawOpt o;
    ydraw_opt_init(&o);
    o.line_w = lw;
    o.font_h = fh;
    int rc = ydraw_annotate(src, items, m, dst, &o);

    if (items) {
        for (int i = 0; i < m; i++)
            if (items[i].label) MFree((void*)items[i].label);
        MFree(items);
    }
    if (rc < 0) {
        const char* e2 = ylast_error();
        YL_Fail((e2 && e2[0]) ? e2 : "绘制失败");
        return;
    }
    if (fh > 0 && !ydraw_text_ready())
        YL_Note("文字渲染不可用（GDI 初始化失败）：标签已跳过，框与掩码照常绘制");
    pRetData->m_int = rc;
}

/* 40 绘制分割图（F5）：掩码 + 框 + 标签。
 * 分割结果有明确的「掩码宽度」「掩码高度」成员，所以这里能安全地把掩码叠上去；
 * 尺寸与原图不一致时由绘制层做最近邻缩放，绝不因为尺寸不匹配就整片不画。 */
static void YL_DrawMasks_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    pRetData->m_int = -1;
    if (!pArgInf || nArgCount < 3) { YL_FailC(3, "「绘制分割图」缺少参数"); return; }

    const char* src = pArgInf[0].m_pText;
    const char* dst = pArgInf[2].m_pText;
    INT* list = (INT*)pArgInf[1].m_pAryData;
    if (!src || !src[0]) { YL_FailC(3, "「绘制分割图」的「图片路径」为空"); return; }
    if (!dst || !dst[0]) { YL_FailC(3, "「绘制分割图」的「输出路径」为空"); return; }
    if (!list)           { YL_FailC(3, "「绘制分割图」的「分割结果数组」为空：请先调用「视觉_实例分割」"); return; }

    /* 不能用 arg_f：它把 <=0 一律当「没填」并返回默认值，
     * 于是用户显式填 0（想要完全不叠加掩码）会被悄悄改成 0.45
     * —— 参数显式传值与不传值无法区分，属于会误导人的静默行为。
     * 这里自己判 _SDT_NULL，把「没填」「填 0」「填了别的」分开处理。 */
    float alpha = 0.45f;
    if (nArgCount > 3 && pArgInf[3].m_dtDataType != _SDT_NULL) {
        alpha = pArgInf[3].m_float;
        if (alpha < 0.0f) {
            YL_Note("掩码不透明度 %.2f 小于 0，已按 0 处理（完全不叠加掩码）", (double)alpha);
            alpha = 0.0f;
        } else if (alpha > 1.0f) {
            YL_Note("掩码不透明度 %.2f 超出 0~1，已按 1.0 处理", (double)alpha);
            alpha = 1.0f;
        }
    }
    int fh = arg_i(pArgInf, nArgCount, 4, 14);
    if (fh < 0 || fh > 72) {
        int c = (fh < 0) ? 0 : 72;
        YL_Note("标签字号 %d 超出 0~72，已按 %d 处理", fh, c);
        fh = c;
    }

    /* 上限与识别命令一致（库常量「视觉_最大检测数量」= 300）。
     * 注意：yolo_lib.c 里并没有 MAX_DET 这个宏（它在探针程序里），别照抄名字。 */
    enum { DRAW_MAX = 300 };
    int n = list[1];
    if (n < 0) n = 0;
    if (n > DRAW_MAX) n = DRAW_MAX;

    YDrawItem* items = NULL;
    if (n > 0) {
        items = (YDrawItem*)MMalloc((INT)(sizeof(YDrawItem) * (size_t)n));
        if (!items) { YL_Fail("绘制：内存不足"); return; }
        memset(items, 0, sizeof(YDrawItem) * (size_t)n);
    }
    int m = 0;
    for (int i = 0; i < n; i++) {
        INT* e = (INT*)((void**)((LPBYTE)list + 8))[i];
        if (!e) continue;
        YDrawItem* it = items + m;
        memset(it, 0, sizeof(YDrawItem));
        it->cls   = e[0];
        it->score = *((float*)(e + 1));
        it->x1 = e[2];
        it->y1 = e[3];
        it->x2 = e[2] + e[4] - 1;
        it->y2 = e[3] + e[5] - 1;
        it->mw = e[6];
        it->mh = e[7];
        it->mask = NULL;
        void* bin = *(void**)(e + 8);
        if (bin && it->mw > 0 && it->mh > 0) {
            int nb = ((LPINT)bin)[1];
            if (nb >= it->mw * it->mh)
                it->mask = (const unsigned char*)bin + 8;
        }
        const char* nm = cls_name(e[0]);
        if (nm && nm[0]) {
            size_t L = strlen(nm) + 1;
            char* cp = (char*)MMalloc((INT)L);
            if (cp) { memcpy(cp, nm, L); it->label = cp; }
        }
        m++;
    }

    YDrawOpt o;
    ydraw_opt_init(&o);
    o.font_h = fh;
    o.mask_alpha = alpha;
    int rc = ydraw_annotate(src, items, m, dst, &o);

    if (items) {
        for (int i = 0; i < m; i++)
            if (items[i].label) MFree((void*)items[i].label);
        MFree(items);
    }
    if (rc < 0) {
        const char* e2 = ylast_error();
        YL_Fail((e2 && e2[0]) ? e2 : "绘制失败");
        return;
    }
    if (fh > 0 && !ydraw_text_ready())
        YL_Note("文字渲染不可用（GDI 初始化失败）：标签已跳过，框与掩码照常绘制");
    pRetData->m_int = rc;
}


/* 32 取性能统计 */
static void YL_GetPerfStat_impl(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    YL_ClearState();
    if (!g_loaded) { pRetData->m_pText = CloneTextData("尚未加载模型，也没有执行过推理"); return; }
    /* 三个 0.00 会被读成「推理不要时间」，必须区分「没跑过」和「跑得很快」 */
    if (ym_run_count(&g_graph) <= 0) {
        pRetData->m_pText = CloneTextData("模型已加载，但还没有执行过推理（已推理 0 次）");
        return;
    }
    char buf[512];
    /* 三个数分别对应引擎 stage_us[0..2]：输入张量 memcpy / 图节点执行 / 输出张量回读。
       注意「输出回读」≠「后处理」：NMS、解码、letterbox 还原都在封装层，目前不计时。 */
    /* C5b：解码与预处理也要报 —— 它们不在引擎里，但用户的一次调用包含它们。
       4K JPEG 解码实测 49 ms，比显卡推理还贵，不报等于让统计说谎。 */
    {
        const double ld = yimg_last_load_us() / 1000.0;
        const double pp = yimg_last_pre_us() / 1000.0;
        if (yb_is_gpu())
            sprintf(buf, "图片解码 %.2f ms，预处理 %.2f ms，前向计算 %.2f ms"
                         "（显卡后端：输入上传与输出回读在显卡侧完成，这两项不单独计时）"
                         "；解码路径：%s",
                    ld, pp, ym_stage_us(&g_graph, 1) / 1000.0, yimg_last_load_note());
        else
            sprintf(buf, "图片解码 %.2f ms，预处理 %.2f ms，输入拷贝 %.2f ms，前向计算 %.2f ms，输出回读 %.2f ms"
                         "；解码路径：%s",
                    ld, pp,
                    ym_stage_us(&g_graph, 0) / 1000.0,
                    ym_stage_us(&g_graph, 1) / 1000.0,
                    ym_stage_us(&g_graph, 2) / 1000.0,
                    yimg_last_load_note());
    }
    pRetData->m_pText = CloneTextData(buf);
}

// ---------------- 函数名表（静态编译按此链接） ----------------

void YL_GetVersion(PMDATA_INF, INT, PMDATA_INF);
void YL_GetLastError(PMDATA_INF, INT, PMDATA_INF);
void YL_GetAvailableBackends(PMDATA_INF, INT, PMDATA_INF);
void YL_GetMachineInfo(PMDATA_INF, INT, PMDATA_INF);
void YL_LoadModel(PMDATA_INF, INT, PMDATA_INF);
void YL_LoadModelFromMemory(PMDATA_INF, INT, PMDATA_INF);
void YL_ReleaseModel(PMDATA_INF, INT, PMDATA_INF);
void YL_GetModelInfo(PMDATA_INF, INT, PMDATA_INF);
void YL_GetClassName(PMDATA_INF, INT, PMDATA_INF);
void YL_GetAllClassNames(PMDATA_INF, INT, PMDATA_INF);
void YL_DetectFile(PMDATA_INF, INT, PMDATA_INF);
void YL_DetectMemory(PMDATA_INF, INT, PMDATA_INF);
void YL_DetectBitmap(PMDATA_INF, INT, PMDATA_INF);
void YL_DetectObjects(PMDATA_INF, INT, PMDATA_INF);
void YL_SegmentObjects(PMDATA_INF, INT, PMDATA_INF);
void YL_EstimatePose(PMDATA_INF, INT, PMDATA_INF);
void YL_DetectOriented(PMDATA_INF, INT, PMDATA_INF);
void YL_ClassifyImage(PMDATA_INF, INT, PMDATA_INF);
void YL_EstimateDepth(PMDATA_INF, INT, PMDATA_INF);
void YL_GetMaxDepth(PMDATA_INF, INT, PMDATA_INF);
void YL_GetMinDepth(PMDATA_INF, INT, PMDATA_INF);
void YL_GetObjectCenter(PMDATA_INF, INT, PMDATA_INF);
void YL_EnableGpu(PMDATA_INF, INT, PMDATA_INF);
void YL_DisableGpu(PMDATA_INF, INT, PMDATA_INF);
void YL_GetGpuDevices(PMDATA_INF, INT, PMDATA_INF);
void YL_LoadImage(PMDATA_INF, INT, PMDATA_INF);
void YL_GetImageInfo(PMDATA_INF, INT, PMDATA_INF);
void YL_ResizeImage(PMDATA_INF, INT, PMDATA_INF);
void YL_SaveImage(PMDATA_INF, INT, PMDATA_INF);
void YL_SetThreadCount(PMDATA_INF, INT, PMDATA_INF);
void YL_GetThreadCount(PMDATA_INF, INT, PMDATA_INF);
void YL_GetPerfStat(PMDATA_INF, INT, PMDATA_INF);
void YL_GetDetCount(PMDATA_INF, INT, PMDATA_INF);
void YL_DetListToText(PMDATA_INF, INT, PMDATA_INF);
void YL_DrawDetections(PMDATA_INF, INT, PMDATA_INF);
void YL_DrawMasks(PMDATA_INF, INT, PMDATA_INF);

static char* g_CmdNames[] = {
    "YL_GetVersion","YL_GetAvailableBackends","YL_GetMachineInfo","YL_LoadModel",
    "YL_LoadModelFromMemory","YL_ReleaseModel","YL_GetModelInfo","YL_GetClassName",
    "YL_GetAllClassNames","YL_GetLastCode","YL_TestClassArray","YL_TestDetArray",
    "YL_DetectFile","YL_DetectMemory","YL_DetectBitmap","YL_DetectObjects",
    "YL_SegmentObjects","YL_EstimatePose","YL_DetectOriented","YL_ClassifyImage",
    "YL_EstimateDepth","YL_GetMaxDepth","YL_GetMinDepth","YL_GetObjectCenter",
    "YL_EnableGpu","YL_DisableGpu","YL_GetGpuDevices","YL_LoadImage",
    "YL_GetImageInfo","YL_ResizeImage","YL_SaveImage","YL_SetThreadCount",
    "YL_GetThreadCount","YL_GetPerfStat","YL_GetDetCount","YL_DetListToText",
    "YL_GetLastError","YL_SetClassTable","YL_DrawDetections","YL_DrawMasks"
};

static PFN_EXECUTE_CMD g_CmdFuncs[] = {
    YL_GetVersion,YL_GetAvailableBackends,YL_GetMachineInfo,YL_LoadModel,
    YL_LoadModelFromMemory,YL_ReleaseModel,YL_GetModelInfo,YL_GetClassName,
    YL_GetAllClassNames,YL_GetLastCode,YL_TestClassArray,YL_TestDetArray,
    YL_DetectFile,YL_DetectMemory,YL_DetectBitmap,YL_DetectObjects,
    YL_SegmentObjects,YL_EstimatePose,YL_DetectOriented,YL_ClassifyImage,
    YL_EstimateDepth,YL_GetMaxDepth,YL_GetMinDepth,YL_GetObjectCenter,
    YL_EnableGpu,YL_DisableGpu,YL_GetGpuDevices,YL_LoadImage,
    YL_GetImageInfo,YL_ResizeImage,YL_SaveImage,YL_SetThreadCount,
    YL_GetThreadCount,YL_GetPerfStat,YL_GetDetCount,YL_DetListToText,
    YL_GetLastError,YL_SetClassTable,YL_DrawDetections,YL_DrawMasks
};

// ---------------- 参数表 ----------------

/* 本 elib 版本 ARG_INFO 为 7 字段：名称/解释/位图索引/位图数/类型/默认值/状态 */
#define ARG_NULL {NULL,NULL,0,0,_SDT_NULL,0,0}
#define ARG_INT(nm,eg,ex) {_T(nm),_T(ex),0,0,SDT_INT,0,0}
/* 可空参数：数值型直接给默认值（编辑器自动填）；浮点型默认“空”，由库内兜底 */
#define ARG_INT_OPT(nm,eg,ex,def)  {_T(nm),_T(ex),0,0,SDT_INT,(INT)(def),AS_HAS_DEFAULT_VALUE}
#define ARG_BOOL_OPT(nm,eg,ex,def) {_T(nm),_T(ex),0,0,SDT_BOOL,(INT)(def),AS_HAS_DEFAULT_VALUE}
#define ARG_FLOAT_OPT(nm,eg,ex)    {_T(nm),_T(ex),0,0,SDT_FLOAT,0,AS_DEFAULT_VALUE_IS_EMPTY}
/* 参考参数（传址）：易语言把变量地址传进来，库可直接写回；AS_RECEIVE_VAR */
#define ARG_INT_REF(nm,eg,ex) {_T(nm),_T(ex),0,0,SDT_INT,0,AS_RECEIVE_VAR}
#define ARG_FLOAT(nm,eg,ex) {_T(nm),_T(ex),0,0,SDT_FLOAT,0,0}
#define ARG_TEXT(nm,eg,ex) {_T(nm),_T(ex),0,0,SDT_TEXT,0,0}
#define ARG_BIN(nm,eg,ex) {_T(nm),_T(ex),0,0,SDT_BIN,0,0}
#define ARG_BOOL(nm,eg,ex) {_T(nm),_T(ex),0,0,SDT_BOOL,0,0}
/* 库自定义类型：MAKELONG(0, 本库类型序号1..8) */
#define ARG_LIBDT(nm,eg,ex,idx) {_T(nm),_T(ex),0,0,MAKELONG(idx, 0),0,0}
/* 库自定义类型的数组参数（阶段1.1 收口）：类型+DT_IS_ARY，接收数组数据。
   视觉_检测结果 = 库类型索引 1。调用方可以直接传识别命令的返回值，也可以传存下来的数组变量。 */
#define ARG_LIBDT_ARY_DET(nm,eg,ex) {_T(nm),_T(ex),0,0,MAKELONG(1, 0),0,AS_RECEIVE_ARRAY_DATA}
/* 分割结果（库类型索引 2）数组参数；与上面同机制，只是类型序号不同 */
#define ARG_LIBDT_ARY_SEG(nm,eg,ex) {_T(nm),_T(ex),0,0,MAKELONG(2, 0),0,AS_RECEIVE_ARRAY_DATA}

static ARG_INFO g_arg_none[] = { ARG_NULL };

static ARG_INFO g_arg_w_h[] = {
    ARG_INT_OPT("输入宽度","Width","【可空】模型输入宽度（像素）。不填或填 0 = 用模型自带尺寸（YOLO11 一般 640）",0),
    ARG_INT_OPT("输入高度","Height","【可空】模型输入高度（像素）。不填或填 0 = 用模型自带尺寸",0),
};

static ARG_INFO g_arg_model[] = {
    ARG_TEXT("模型路径","ModelPath","必填。onnx 模型文件完整路径，例如 D:\\models\\yolo11n.onnx"),
    ARG_INT_OPT("输入宽度","Width","【可空】强行指定输入宽度；不填 = 0 = 用模型自带尺寸",0),
    ARG_INT_OPT("输入高度","Height","【可空】强行指定输入高度；不填 = 0 = 用模型自带尺寸",0),
};
static ARG_INFO g_arg_modelmem[] = {
    ARG_BIN("模型数据","ModelData","必填。onnx 文件的原始字节集（读入文件 (\"模型.onnx\") 的结果，不是路径文本）"),
};
static ARG_INFO g_arg_path[] = {
    ARG_TEXT("模型路径","ModelPath","必填。onnx 模型文件完整路径"),
};
static ARG_INFO g_arg_conf_iou[] = {
    ARG_FLOAT_OPT("置信度","Confidence","【可空】检出阈值 0~1，越大越严格。不填 = 0.25（置信度低于 25% 的框丢掉）"),
    ARG_FLOAT_OPT("重叠阈值","IouThreshold","【可空】去重阈值 0~1，越小去得越狠。不填 = 0.45（两框重叠超 45% 视为同一目标）"),
};
static ARG_INFO g_arg_img_conf_iou[] = {
    ARG_TEXT("图片路径","ImagePath","必填。图片文件完整路径，支持 jpg / png / bmp"),
    ARG_FLOAT_OPT("置信度","Confidence","【可空】检出阈值 0~1，越大越严格。不填 = 0.25"),
    ARG_FLOAT_OPT("重叠阈值","IouThreshold","【可空】去重阈值 0~1，越小去得越狠。不填 = 0.45"),
};
static ARG_INFO g_arg_bin_conf_iou[] = {
    ARG_BIN("图片数据","ImageData","必填。图片文件的原始字节集（jpg/png/bmp 的「读入文件」结果）。注意：不是 BGRA 像素，也不是位图句柄"),
    ARG_FLOAT_OPT("置信度","Confidence","【可空】检出阈值 0~1。不填 = 0.25"),
    ARG_FLOAT_OPT("重叠阈值","IouThreshold","【可空】去重阈值 0~1。不填 = 0.45"),
};
static ARG_INFO g_arg_bitmap[] = {
    ARG_INT_OPT("图像宽度","Width","【可空】位图宽度（像素）。不填 = 0 = 由库自动识别（BMP/PNG/JPG 数据不用填）",0),
    ARG_INT_OPT("图像高度","Height","【可空】位图高度（像素）。不填 = 0 = 由库自动识别",0),
    ARG_BIN("像素数据","Pixels","必填。两种形态任选：① BMP/PNG/JPG 文件格式字节集（图片框.图片、读入文件(\"x.bmp\") 的结果），库内自动解码；② 原始像素（32 位 BGRA 或 24 位 BGR，按字节集长度自动识别；字节序按相机/DIB 惯例，库内自动转成 RGB）"),
    ARG_INT_OPT("扫描行距","Stride","【可空】每行字节数（含行尾填充）。相机/SDK 抓帧的行距常大于 宽×每像素字节数（行首按 4 字节对齐），按 SDK 报的实际值填即可；不填 = 紧凑 = 宽×每像素字节数。BMP/PNG/JPG 模式不用填",0),
    ARG_FLOAT_OPT("置信度","Confidence","【可空】检出阈值 0~1。不填 = 0.25"),
    ARG_FLOAT_OPT("重叠阈值","IouThreshold","【可空】去重阈值 0~1。不填 = 0.45"),
};
static ARG_INFO g_arg_cls[] = {
    ARG_INT_OPT("类别编号","ClassIndex","【可空】类别编号，从 0 开始。不填 = 0。类别表未自定义时 0~79（0=人、79=牙刷）；加载了 <模型名>.classes.txt 边车文件后按自定义表编号。编号越界自动夹紧到表尾，不会报错",0),
};

static ARG_INFO g_arg_mask_args[] = {
    ARG_TEXT("图片路径","ImagePath","必填。图片文件完整路径"),
    ARG_FLOAT_OPT("置信度","Confidence","【可空】检出阈值 0~1。不填 = 0.25"),
    ARG_FLOAT_OPT("重叠阈值","IouThreshold","【可空】去重阈值 0~1。不填 = 0.45"),
};
static ARG_INFO g_arg_pose_args[] = {
    ARG_TEXT("图片路径","ImagePath","必填。图片文件完整路径"),
    ARG_FLOAT_OPT("置信度","Confidence","【可空】检出阈值 0~1。不填 = 0.25"),
    ARG_FLOAT_OPT("重叠阈值","IouThreshold","【可空】去重阈值 0~1。不填 = 0.45"),
    ARG_FLOAT_OPT("关键点阈值","KptThreshold","【可空】关键点可见度阈值 0~1，不填 = 0.5。模型原始可见度低于它的关键点，「关键点集」里的可见度字节清 0"),
};
static ARG_INFO g_arg_topk[] = {
    ARG_TEXT("图片路径","ImagePath","必填。图片文件完整路径"),
    ARG_INT_OPT("取前几项","TopK","【可空】预留参数（1~1000，超出按 1000 处理）。不填 = 5。当前版本返回置信度最高的 1 项，此参数仅做范围校验",5),
};
static ARG_INFO g_arg_norm[] = {
    ARG_TEXT("图片路径","ImagePath","必填。图片文件完整路径"),
    ARG_BOOL_OPT("是否归一化","Normalize","【可空】真 = 深度值线性压缩到 0~1；不填 = 假（保留模型原始数值）。影响「深度数据」字节集里的数值，不影响最远/最近深度成员",0),
};
static ARG_INFO g_arg_det_idx[] = {
    ARG_LIBDT_ARY_DET("检测结果数组","Detections","必填。识别类命令（识别文件/识别图片数据/识别位图数据/目标检测）的返回值"),
    ARG_INT_OPT("索引","Index","【可空】第几个目标，从 0 开始。不填 = 0（第一个目标）",0),
};
static ARG_INFO g_arg_depth[] = {
    ARG_LIBDT("深度结果","DepthResult","必填。「视觉_深度估计」返回的深度结果对象。建议先存入 视觉_深度结果 类型变量再传入（直接嵌套也可以）",7),
};
static ARG_INFO g_arg_gpu[] = {
    ARG_INT_OPT("设备编号","DeviceIndex","【可空】显卡编号，从 0 开始，与「取GPU设备列表」的行号对应。不填 = 0（第一块显卡）。编号越界返回假并给出中文原因",0),
};
static ARG_INFO g_arg_imgpath[] = {
    ARG_TEXT("图片路径","ImagePath","必填。图片文件完整路径（jpg / png / bmp）"),
};
static ARG_INFO g_arg_resize[] = {
    ARG_BIN("像素数据","Pixels","必填。BGRA 像素字节集（「读取图片」的返回值），每像素 4 字节"),
    ARG_INT("原宽度","SrcWidth","必填。字节集当前的宽度（像素），长度应等于 宽×高×4"),
    ARG_INT("原高度","SrcHeight","必填。字节集当前的高度（像素）"),
    ARG_INT_OPT("新宽度","DstWidth","【可空】缩放后宽度。不填 = 0 = 保持原宽度",0),
    ARG_INT_OPT("新高度","DstHeight","【可空】缩放后高度。不填 = 0 = 保持原高度",0),
};
static ARG_INFO g_arg_save[] = {
    ARG_TEXT("文件路径","FilePath","必填。保存的 bmp 完整路径，例如 D:\\out\\a.bmp"),
    ARG_BIN("像素数据","Pixels","必填。BGRA 像素字节集（「读取图片」或「图片缩放」的返回值）"),
    ARG_INT("宽度","Width","必填。像素数据的宽度（像素）"),
    ARG_INT("高度","Height","必填。像素数据的高度（像素）"),
};
static ARG_INFO g_arg_threads[] = {
    ARG_INT_OPT("线程数","Threads","【可空】并行线程数 0~32。不填 = 0 = 自动（按物理核心数，推荐）",0),
};

static ARG_INFO g_arg_clstable[] = {
    ARG_TEXT("类别表","ClassTable","必填。类别名文本，逗号 / 分号 / 换行分隔，顺序=类别编号；传空文本 = 恢复默认类别表"),
};
static ARG_INFO g_arg_det_only[] = {
    ARG_LIBDT_ARY_DET("检测结果数组","Detections","必填。「识别文件」「识别图片数据」「识别位图数据」「目标检测」的返回值（可直接嵌套，也可先存变量再传入）"),
};
static ARG_INFO g_arg_draw_det[] = {
    ARG_TEXT("图片路径","ImagePath","必填。源图片文件完整路径（jpg / png / bmp）"),
    ARG_LIBDT_ARY_DET("检测结果数组","Detections","必填。「识别文件」「识别图片数据」「识别位图数据」「目标检测」的返回值"),
    ARG_TEXT("输出路径","OutputPath","必填。保存的标注图完整路径，扩展名决定格式：jpg / png / bmp（例如 D:\\out\\标注.jpg）"),
    ARG_INT_OPT("线宽","LineWidth","【可空】边框粗细（像素）1~8。不填 = 2",2),
    ARG_INT_OPT("标签字号","FontSize","【可空】标签文字高度（像素）6~72。不填 = 14；填 0 = 只画框不画标签",14),
};
static ARG_INFO g_arg_draw_seg[] = {
    ARG_TEXT("图片路径","ImagePath","必填。源图片文件完整路径（jpg / png / bmp）"),
    ARG_LIBDT_ARY_SEG("分割结果数组","Segments","必填。「视觉_实例分割」的返回值"),
    ARG_TEXT("输出路径","OutputPath","必填。保存的标注图完整路径，扩展名决定格式：jpg / png / bmp"),
    ARG_FLOAT_OPT("掩码不透明度","MaskAlpha","【可空】掩码叠加浓度 0~1，越大掩码颜色越实。不填 = 0.45"),
    ARG_INT_OPT("标签字号","FontSize","【可空】标签文字高度（像素）6~72。不填 = 14；填 0 = 只画框不画标签",14),
};


// ---------------- 命令表（40 条，与 g_CmdNames / g_CmdFuncs 严格同序，三处必须同步改） ----------------

static CMD_INFO g_Cmds[] = {
{"视觉_取版本","YL_GetVersion","返回支持库版本文本，形如「YOLO视觉检测支持库 1.0（自研AVX2推理内核 build 20261020）」。返回：文本型。",1,0,SDT_TEXT,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_取可用后端","YL_GetAvailableBackends","返回本机可用的计算后端位掩码，按位判断：位 0（值 1）=CPU 自研 AVX2 内核（始终可用）；位 1（值 2）=DirectML GPU 后端（本机装有 DirectML 组件且系统为 Win10 1903 以上时置位）。用法示例：位与 (掩码, 2) ＝ 2 即表示本机可用 GPU 加速。「启用GPU加速」只在位 2 置位时才可能成功。返回：整数型。",1,0,SDT_INT,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_取计算机信息","YL_GetMachineInfo","返回本机计算能力与后端状态，分号分隔两段。前段：逻辑核心数、物理核心数、CPU 指令集（AVX2+FMA / AVX2 / SSE2 / 无）。后段：DirectML 状态——可用时列出显卡数量与第一块显卡名，并注明当前是否已启用；不可用时显示「无 DirectML 组件」。典型用途：程序启动时展示运行环境。返回：文本型。",1,0,SDT_TEXT,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_加载模型","YL_LoadModel","从磁盘加载 onnx 模型，支持 YOLO v5~v26。参数：模型路径=onnx 文件全路径；输入宽度/高度=0 表示用模型自带尺寸。重复调用会先释放旧模型。返回：逻辑型，真=成功，假=失败（原因见「取错误信息」）。",2,0,SDT_BOOL,0,LVL_SIMPLE,0,0,3,g_arg_model},
{"视觉_加载模型数据","YL_LoadModelFromMemory","从内存 onnx 字节集加载模型，不写临时文件。参数：模型数据=onnx 文件的原始字节集（读入文件 得到的完整内容，不是路径）。返回：逻辑型。",2,0,SDT_BOOL,0,LVL_SIMPLE,0,0,1,g_arg_modelmem},
{"视觉_释放模型","YL_ReleaseModel","释放模型权重与中间缓冲，释放后可重新加载。返回：逻辑型，恒为真。",2,0,SDT_BOOL,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_取模型信息","YL_GetModelInfo","返回已加载模型的输入尺寸、节点数与输出名，形如「输入 640x640，节点 233（实际执行 233），输出 output0」。需先加载模型。返回：文本型；未加载时返回空文本并置错误信息。",2,0,SDT_TEXT,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_取类别名称","YL_GetClassName","按类别编号取类别中文名。类别表来源（自动选择）：① 模型同目录存在 <模型名>.classes.txt 时用自定义表（GBK 编码，逗号或换行分隔，顺序=类别编号）；② 其次环境变量 YOLO_CLASS_TABLE；③ 都没有用内置 COCO 80 类（0=人，79=牙刷）。编号越界自动夹紧到表尾，绝不报错打断程序。返回：文本型。",2,0,SDT_TEXT,0,LVL_SIMPLE,0,0,1,g_arg_cls},
{"视觉_取全部类别","YL_GetAllClassNames","返回当前类别表全部中文类名，逗号分隔（未自定义时为 80 个 COCO 类）。返回：文本型。",2,0,SDT_TEXT,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_取最后错误","YL_GetLastCode","返回最近一次失败的错误码（整数型，固定取值）：0=没有错误；1=内部失败（内存/推理异常）；2=未加载模型（或所加载的模型类型不适用于该命令，例如用分类模型做检测）；3=参数无效；4=图片解码失败；5=推理失败；6=模型输出结构与当前命令不匹配（拿错了模型类型，例如用姿态估计/实例分割/定向框模型做普通检测，或模型输出形状不在支持的解码白名单内）。失败的具体中文原因请用「视觉_取错误信息」查看。成功执行后会保持上一次的码，需要判断某次调用是否失败，请看该次命令自己的返回值或返回数组是否为空。",2,0,SDT_INT,0,LVL_SIMPLE,0,0,0,g_arg_none},{"视觉_测试类别数组","YL_TestClassArray","测试用：返回 80 个类名的「文本型 数组」（不是通用数组）。0 个成员＝失败。",2,CT_RETRUN_ARY_TYPE_DATA,SDT_TEXT,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_测试结果数组","YL_TestDetArray","测试用：返回 2 个假的「视觉_检测结果 数组」（不依赖模型）。用于验证数组返回值机制。返回：视觉_检测结果 数组。",2,CT_RETRUN_ARY_TYPE_DATA,MAKELONG(1, 0),0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_识别文件","YL_DetectFile","识别磁盘图片文件（jpg/png/bmp），整图推理并做 NMS。参数：图片路径=文件全路径；置信度/IoU 传 0 用默认 0.25/0.45。返回：视觉_检测结果 数组（注意是「视觉_检测结果」类型的数组，不是通用数组）。每个成员含 类别编号/置信度/左边/顶边/宽度/高度/掩码，可直接 框[i].置信度 取值。0 个成员＝失败：未加载模型、路径不存在、图片解码失败或推理失败，具体原因写入库内错误记录（可用「视觉_取最后错误」查看错误码）。",3,CT_RETRUN_ARY_TYPE_DATA,MAKELONG(1, 0),0,LVL_SIMPLE,0,0,3,g_arg_img_conf_iou},
{"视觉_识别图片数据","YL_DetectMemory","识别内存中的图片文件字节集。参数：图片数据=图片文件原始字节集（jpg/png/bmp 的 读入文件 结果）——不是 BGRA 像素数据，也不是 BMP 内存位图结构。返回：视觉_检测结果 数组（注意是「视觉_检测结果」类型的数组，不是通用数组）。每个成员含 类别编号/置信度/左边/顶边/宽度/高度/掩码，可直接 框[i].置信度 取值。0 个成员＝失败：未加载模型、路径不存在、图片解码失败或推理失败，具体原因写入库内错误记录（可用「视觉_取最后错误」查看错误码）。",3,CT_RETRUN_ARY_TYPE_DATA,MAKELONG(1, 0),0,LVL_SIMPLE,0,0,3,g_arg_bin_conf_iou},
{"视觉_识别位图数据","YL_DetectBitmap","识别内存位图，格式转换在库内完成。参数：图像宽度/高度/扫描行距 可全部传 0（自动识别）；像素数据支持两种形态——① BMP/PNG/JPG 文件格式字节集（图片框.图片、读入文件 的内容），库内解码，无需手工转 BGRA；② 原始像素（32 位 BGRA 或 24 位 BGR），此时要传宽度/高度；行距不填 = 紧凑，相机帧把 SDK 给的行距填进来即可（支持行尾填充）。返回：视觉_检测结果 数组（注意是「视觉_检测结果」类型的数组，不是通用数组）。每个成员含 类别编号/置信度/左边/顶边/宽度/高度/掩码，可直接 框[i].置信度 取值。0 个成员＝失败：未加载模型、路径不存在、图片解码失败或推理失败，具体原因写入库内错误记录（可用「视觉_取最后错误」查看错误码）。",3,CT_RETRUN_ARY_TYPE_DATA,MAKELONG(1, 0),0,LVL_SIMPLE,0,0,6,g_arg_bitmap},
{"视觉_目标检测","YL_DetectObjects","与「识别文件」完全等价，语义上强调只做检测。返回：视觉_检测结果 数组（注意是「视觉_检测结果」类型的数组，不是通用数组）。每个成员含 类别编号/置信度/左边/顶边/宽度/高度/掩码，可直接 框[i].置信度 取值。0 个成员＝失败：未加载模型、路径不存在、图片解码失败或推理失败，具体原因写入库内错误记录（可用「视觉_取最后错误」查看错误码）。",3,CT_RETRUN_ARY_TYPE_DATA,MAKELONG(1, 0),0,LVL_SIMPLE,0,0,3,g_arg_img_conf_iou},
{"视觉_实例分割","YL_SegmentObjects","对图片做实例分割：检出目标并生成每个目标的二值掩码。参数：图片路径=jpg/png/bmp 全路径；置信度=检出阈值 0~1 可空默认 0.25；重叠阈值=去重阈值 0~1 可空默认 0.45。必须使用分割专用模型（如 yolo11n-seg.onnx）——普通检测模型缺掩码 proto 输出，会报「当前模型不是实例分割模型」。返回：视觉_分割结果 数组（每个检出目标一项，含类别编号/置信度/框/掩码宽高/掩码数据字节集）。掩码尺寸 = 原图尺寸，可直接与原图对齐。未检出目标时返回空数组。",3,CT_RETRUN_ARY_TYPE_DATA,MAKELONG(2, 0),0,LVL_SIMPLE,0,0,3,g_arg_mask_args},
{"视觉_姿态估计","YL_EstimatePose","对图片做人体姿态估计：检出人体并给出关键点坐标。参数：图片路径=jpg/png/bmp 全路径；置信度=检出阈值 0~1 可空默认 0.25；重叠阈值=去重阈值 0~1 可空默认 0.45；关键点阈值=可见度阈值 0~1 可空默认 0.5（低于它的关键点可见度清 0）。必须使用姿态专用模型（如 yolo11n-pose.onnx，17 关键点）——普通检测模型会报「当前模型不是姿态估计模型」。返回：视觉_姿态结果（库类型，含框/关键点数组/关键点数量；关键点数组每 3 个元素为一个点：横坐标、纵坐标、可见度 0~255）。",3,0,MAKELONG(4, 0),0,LVL_SIMPLE,0,0,4,g_arg_pose_args},
{"视觉_定向框检测","YL_DetectOriented","对图片做带角度的旋转框检测（OBB），适合航拍/文档场景。参数：图片路径=jpg/png/bmp 全路径；置信度=检出阈值 0~1 可空默认 0.25；重叠阈值=去重阈值 0~1 可空默认 0.45。必须使用 OBB 专用模型（如 yolo11n-obb.onnx）——普通检测模型会报「当前模型不是定向框检测模型」。返回：视觉_定向框（库类型，含类别/置信度/中心横纵坐标/宽/高/旋转角度弧度，均为原图像素坐标）。",3,0,MAKELONG(5, 0),0,LVL_SIMPLE,0,0,3,g_arg_img_conf_iou},
{"视觉_图像分类","YL_ClassifyImage","对图片做整图分类：返回置信度最高的一个类别。参数：图片路径=jpg/png/bmp 全路径；取前几项=预留参数（1~1000，当前返回最高 1 项）。必须使用分类专用模型（如 yolo11n-cls.onnx，输出 [1,类数]）——普通检测模型会报「当前模型不是图像分类模型」。返回：视觉_分类结果（库类型，含类别编号/类别名称/归一化概率 0~1）。",3,0,MAKELONG(6, 0),0,LVL_SIMPLE,0,0,2,g_arg_topk},
{"视觉_深度估计","YL_EstimateDepth","对图片做单目深度估计：为每个像素预测一个深度值。参数：图片路径=jpg/png/bmp 全路径；是否归一化=逻辑型可空默认假（真 = 全部深度值线性压缩到 0~1；假 = 保留模型原始输出值）。推荐使用深度专用模型（如 depth-anything 类 onnx，输出 [1,1,H,W]）；其它模型也能算，按输出最后两维当作深度图宽高。返回：视觉_深度结果（库类型，含宽/高/最远深度/最近深度/深度数据字节集——float 数组，每像素 4 字节，共 宽×高 个）。",3,0,MAKELONG(7, 0),0,LVL_SIMPLE,0,0,2,g_arg_norm},
{"视觉_取最远深度值","YL_GetMaxDepth","读取深度结果里距离最远的深度值。参数：深度结果=「视觉_深度估计」的返回值（建议先存入 视觉_深度结果 类型变量再传入）。传入无效对象报「深度结果参数无效」并返回 0。返回：双精度小数型，等于深度结果的「最远深度」成员。",4,0,SDT_DOUBLE,0,LVL_SIMPLE,0,0,1,g_arg_depth},
{"视觉_取最近深度值","YL_GetMinDepth","读取深度结果里距离最近的深度值。参数：深度结果=「视觉_深度估计」的返回值（建议先存入 视觉_深度结果 类型变量再传入）。传入无效对象报「深度结果参数无效」并返回 0。返回：双精度小数型，等于深度结果的「最近深度」成员。",4,0,SDT_DOUBLE,0,LVL_SIMPLE,0,0,1,g_arg_depth},
{"视觉_取目标中心","YL_GetObjectCenter","取检测结果数组中第 N 个目标的中心点。参数：检测结果数组；索引从 0 开始（可空=0）。返回：关键点（库类型，X/Y 为原图像素坐标，可见度恒 1），可直接赋给变量后取 .横坐标/.纵坐标/.可见度。",4,0,MAKELONG(3, 0),0,LVL_SIMPLE,0,0,2,g_arg_det_idx},
{"视觉_启用GPU加速","YL_EnableGpu","尝试启用 DirectML 图形加速后端：真实创建 D3D12 与 DirectML 设备并校验可用性。参数：设备编号=显卡序号从 0 开始可空默认 0（第一块显卡），编号可从「取GPU设备列表」获得。成功返回真并记住设备（后续推理版本将自动走 GPU）；失败返回假，用「取最后错误」可查到中文原因（缺 DirectML 组件 / 显卡编号越界 / 驱动过旧等）。重复调用会先释放旧设备再启用新设备。返回：逻辑型。",5,0,SDT_BOOL,0,LVL_SIMPLE,0,0,1,g_arg_gpu},
{"视觉_禁用GPU加速","YL_DisableGpu","停用 DirectML 后端并释放 GPU 设备（显存随析构归还系统），后续推理走 CPU 内核。无参数。未启用时调用也返回真（幂等）。返回：逻辑型，恒为真。",5,0,SDT_BOOL,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_取GPU设备列表","YL_GetGpuDevices","返回本机所有支持 DirectML 的显卡清单，每行一个，格式「编号.显卡名」（自动跳过软件渲染器）。编号即「启用GPU加速」的设备编号参数。本机无 DirectML 组件或无可用显卡时返回空文本。返回：文本型。",5,0,SDT_TEXT,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_读取图片","YL_LoadImage","把图片文件解码成 32 位 BGRA 像素字节集（每像素 4 字节：蓝绿红透明），结果可交给「图片缩放」「保存图片」「识别位图数据」。返回：字节集（长度 宽×高×4）。",6,0,SDT_BIN,0,LVL_SIMPLE,0,0,1,g_arg_imgpath},
{"视觉_取图片信息","YL_GetImageInfo","返回图片尺寸信息，形如「宽度 640，高度 480，通道 3」。返回：文本型。",6,0,SDT_TEXT,0,LVL_SIMPLE,0,0,1,g_arg_imgpath},
{"视觉_图片缩放","YL_ResizeImage","对 BGRA 像素做双线性缩放。参数：像素数据=「读取图片」得到的 BGRA 字节集；原宽度/原高度必须与数据实际尺寸一致；新宽度/新高度=目标尺寸。返回：字节集（长度 新宽×新高×4）。",6,0,SDT_BIN,0,LVL_SIMPLE,0,0,5,g_arg_resize},
{"视觉_保存图片","YL_SaveImage","把 BGRA 像素保存成 24 位 BMP 文件。参数：文件路径=目标 bmp 路径；像素数据=BGRA 字节集；宽度/高度=数据实际尺寸。返回：逻辑型。",6,0,SDT_BOOL,0,LVL_SIMPLE,0,0,4,g_arg_save},
{"视觉_设置线程数","YL_SetThreadCount","设置推理并行线程数。参数：0 表示自动（物理核心数，推荐）。返回：逻辑型。",7,0,SDT_BOOL,0,LVL_SIMPLE,0,0,1,g_arg_threads},
{"视觉_取线程数","YL_GetThreadCount","返回当前推理实际使用的线程数。返回：整数型。",7,0,SDT_INT,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_取性能统计","YL_GetPerfStat","返回上次调用的各阶段耗时文本：图片解码、预处理（letterbox 与归一化）、输入拷贝（图输入张量）、前向计算（图节点执行）、输出回读（结果张量拷给调用方）；显卡后端合并为「图片解码 / 预处理 / 前向计算」三项。不含 NMS、结果解码、坐标还原等后处理（那部分在封装层，不计时）。返回：文本型。",7,0,SDT_TEXT,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_取结果数量","YL_GetDetCount","返回检测结果数组里的目标个数。参数：检测结果数组（「识别文件」等命令的返回值，可嵌套也可先存变量）。返回：整数型。",4,0,SDT_INT,0,LVL_SIMPLE,0,0,1,g_arg_det_only},
{"视觉_结果转文本","YL_DetListToText","把检测结果数组逐行转成文本（类别 置信度 左 上 宽 高），最多 50 行。参数：检测结果数组。返回：文本型。",4,0,SDT_TEXT,0,LVL_SIMPLE,0,0,1,g_arg_det_only},
{"视觉_取错误信息","YL_GetLastError","返回最近一次失败的具体中文原因，形如「模型输出形状 1x300x80 无法识别：既不是检测头也不是端到端输出」。与「视觉_取最后错误」的区别：那个只给 0~6 的数字错误码，这个给可以直接看懂、直接贴到论坛求助的完整说明。典型用法——某条命令返回空数组或假时，立刻调本命令把原因取出来显示或记日志。没发生过错误时返回「无错误」。返回：文本型。",1,0,SDT_TEXT,0,LVL_SIMPLE,0,0,0,g_arg_none},
{"视觉_设置类别表","YL_SetClassTable","设置类别名对照表，覆盖内置 COCO 80 类。参数：类别表=文本型，类别名用逗号 、分号或换行分隔（半角全角都认），第 1 个名字对应类别编号 0，依此类推。典型用法：视觉_设置类别表 (读入文本文件 (类别文件路径))，文件里一行一个类名即可。传空文本 = 清除自定义表，恢复「模型同目录 <模型名>.classes.txt → 环境变量 YOLO_CLASS_TABLE → 内置 COCO」自动选择。设置后不会被后续「加载模型」覆盖；类别数应与模型类别数一致，否则名字会错位。返回：整数型，本次生效的类别数（传空文本复位时返回 0）。",1,0,SDT_INT,0,LVL_SIMPLE,0,0,1,g_arg_clstable},
{"视觉_绘制标注图","YL_DrawDetections","把识别结果画到原图上并保存成图片文件：每个目标一个类别色边框，框上方一条标签写明类别名和置信度（类别名支持中文，库内用系统字体渲染）。参数：图片路径=源图全路径；检测结果数组=识别类命令的返回值（可直接嵌套，也可先存变量）；输出路径=目标文件全路径，扩展名决定格式（jpg / png / bmp，其它扩展名报错）；线宽=边框粗细 1~8 可空默认 2；标签字号=标签文字高度可空默认 14，填 0 表示只画框不画标签。注意：只画框和标签，不画掩码——检测结果里的掩码成员在检测任务下恒为空，要画掩码请用「视觉_绘制分割图」。返回：整数型，实际画上去的目标个数；失败返回 -1，原因用「视觉_取错误信息」查看（路径不存在、格式不支持、内存不足等）。源图只接受文件路径：相机帧请先落盘（可用「视觉_保存图片」）再来画。",6,0,SDT_INT,0,LVL_SIMPLE,0,0,5,g_arg_draw_det},
{"视觉_绘制分割图","YL_DrawMasks","把实例分割结果画到原图上并保存成图片文件：先按类别色半透明叠加每个目标的掩码，再画边框与标签（类别名 + 置信度，支持中文）。参数：图片路径=源图全路径；分割结果数组=「视觉_实例分割」的返回值；输出路径=目标文件全路径，扩展名决定格式（jpg / png / bmp）；掩码不透明度=0~1 可空默认 0.45，越大掩码颜色越实、越小越透；标签字号=可空默认 14，填 0 = 不画标签。返回：整数型，实际画上去的目标个数；失败返回 -1，原因用「视觉_取错误信息」查看。",6,0,SDT_INT,0,LVL_SIMPLE,0,0,5,g_arg_draw_seg},
};

// ---------------- 8 个数据类型 ----------------

#define LDT_ELEM(nm,eg,ex,dt,hide) {dt,NULL,_T(nm),_T(eg),_T(ex),hide,0}

static LIB_DATA_TYPE_ELEMENT g_el_detection[] = {
    LDT_ELEM("类别编号","ClassIndex","目标的类别编号，配合「取类别名称」得到中文名",SDT_INT,0),
    LDT_ELEM("置信度","Score","目标把握程度，0~1，越接近 1 越确定",SDT_FLOAT,0),
    LDT_ELEM("左边","Left","目标框左边缘的横坐标（原图坐标）",SDT_INT,0),
    LDT_ELEM("顶边","Top","目标框上边缘的纵坐标（原图坐标）",SDT_INT,0),
    LDT_ELEM("宽度","Width","目标框宽度（像素）",SDT_INT,0),
    LDT_ELEM("高度","Height","目标框高度（像素）",SDT_INT,0),
    LDT_ELEM("掩码","Mask","实例分割掩码字节集（检测任务为空字节集）",SDT_BIN,0),
};
static LIB_DATA_TYPE_ELEMENT g_el_seg[] = {
    LDT_ELEM("类别编号","ClassIndex","目标类别编号",SDT_INT,0),
    LDT_ELEM("置信度","Score","目标把握程度",SDT_FLOAT,0),
    LDT_ELEM("左边","Left","目标框左边缘横坐标",SDT_INT,0),
    LDT_ELEM("顶边","Top","目标框上边缘纵坐标",SDT_INT,0),
    LDT_ELEM("宽度","Width","目标框宽度",SDT_INT,0),
    LDT_ELEM("高度","Height","目标框高度",SDT_INT,0),
    LDT_ELEM("掩码宽度","MaskWidth","掩码图像宽度",SDT_INT,0),
    LDT_ELEM("掩码高度","MaskHeight","掩码图像高度",SDT_INT,0),
    LDT_ELEM("掩码数据","MaskData","二值掩码数据（每字节 0 或 255）",SDT_BIN,0),
};
static LIB_DATA_TYPE_ELEMENT g_el_kpt[] = {
    LDT_ELEM("横坐标","X","点的横坐标",SDT_FLOAT,0),
    LDT_ELEM("纵坐标","Y","点的纵坐标",SDT_FLOAT,0),
    LDT_ELEM("可见度","Visibility","关键点可见程度 0~1",SDT_FLOAT,0),
};
static LIB_DATA_TYPE_ELEMENT g_el_pose[] = {
    LDT_ELEM("类别编号","ClassIndex","人体类别编号",SDT_INT,0),
    LDT_ELEM("置信度","Score","目标把握程度",SDT_FLOAT,0),
    LDT_ELEM("左边","Left","目标框左边缘横坐标",SDT_INT,0),
    LDT_ELEM("顶边","Top","目标框上边缘纵坐标",SDT_INT,0),
    LDT_ELEM("宽度","Width","目标框宽度",SDT_INT,0),
    LDT_ELEM("高度","Height","目标框高度",SDT_INT,0),
    LDT_ELEM("关键点集","KeyPoints","17 个关键点数组",SDT_INT,0),
    LDT_ELEM("关键点数量","KeyPointCount","关键点个数（一般为 17）",SDT_INT,0),
};
static LIB_DATA_TYPE_ELEMENT g_el_obb[] = {
    LDT_ELEM("类别编号","ClassIndex","目标类别编号",SDT_INT,0),
    LDT_ELEM("置信度","Score","目标把握程度",SDT_FLOAT,0),
    LDT_ELEM("中心横坐标","CenterX","旋转框中心的横坐标",SDT_FLOAT,0),
    LDT_ELEM("中心纵坐标","CenterY","旋转框中心的纵坐标",SDT_FLOAT,0),
    LDT_ELEM("宽度","Width","旋转框宽度",SDT_FLOAT,0),
    LDT_ELEM("高度","Height","旋转框高度",SDT_FLOAT,0),
    LDT_ELEM("旋转角度","Angle","旋转角度（弧度）",SDT_FLOAT,0),
};
static LIB_DATA_TYPE_ELEMENT g_el_cls[] = {
    LDT_ELEM("类别编号","ClassIndex","类别编号",SDT_INT,0),
    LDT_ELEM("类别名称","ClassName","类别名称",SDT_TEXT,0),
    LDT_ELEM("置信度","Score","归一化后的概率",SDT_FLOAT,0),
};
static LIB_DATA_TYPE_ELEMENT g_el_depth[] = {
    LDT_ELEM("图像宽度","Width","深度图宽度",SDT_INT,0),
    LDT_ELEM("图像高度","Height","深度图高度",SDT_INT,0),
    LDT_ELEM("最远深度","MaxDepth","距离最远的深度值",SDT_FLOAT,0),
    LDT_ELEM("最近深度","MinDepth","距离最近的深度值",SDT_FLOAT,0),
    LDT_ELEM("深度数据","Data","逐像素深度值（float 数组形式的字节集）",SDT_BIN,0),
};
static LIB_DATA_TYPE_ELEMENT g_el_list[] = {
    LDT_ELEM("结果集","Items","检测结果数组（内部使用）",SDT_INT,LES_HIDED),
    LDT_ELEM("结果数量","Count","检出的目标个数",SDT_INT,0),
};

static LIB_DATA_TYPE_INFO g_DataTypes[] = {
    {"视觉_检测结果","YL_Detection","一个检出目标：类别、置信度、位置尺寸。由「识别文件」等命令返回。", 0,NULL, 0, 0, 0,NULL, 0,NULL, NULL, 7, g_el_detection},
    {"视觉_分割结果","YL_Segmentation","实例分割检出的一个目标：类别、置信度、边界框，以及该目标专属的二值掩码（掩码数据字节集每字节 0 或 255，共 掩码宽×掩码高 个字节；掩码宽高等于原图宽高，可直接与原图逐像素叠加）。「视觉_实例分割」返回**数组**，每个目标一项。", 0,NULL, 0, 0, 0,NULL, 0,NULL, NULL, 9, g_el_seg},
    {"视觉_关键点","YL_KeyPoint","一个坐标点：横坐标、纵坐标、可见度。", 0,NULL, 0, 0, 0,NULL, 0,NULL, NULL, 3, g_el_kpt},
    {"视觉_姿态结果","YL_PoseResult","姿态估计检出的一个人体：边界框 + 关键点集（每 3 个元素为一个关键点：横坐标、纵坐标、可见度 0~255）。由「视觉_姿态估计」返回。", 0,NULL, 0, 0, 0,NULL, 0,NULL, NULL, 8, g_el_pose},
    {"视觉_定向框","YL_OrientedBox","带旋转角度的检测框：中心坐标、宽高、旋转角度（弧度）。由「视觉_定向框检测」返回（该命令当前只返回最可信的一个，需 OBB 专用模型）。", 0,NULL, 0, 0, 0,NULL, 0,NULL, NULL, 7, g_el_obb},
    {"视觉_分类结果","YL_ClassResult","图像分类的一项结果：类别编号、类别名称、置信度（0~1 的概率）。由「视觉_图像分类」返回（当前返回置信度最高的一项，需分类专用模型）。", 0,NULL, 0, 0, 0,NULL, 0,NULL, NULL, 3, g_el_cls},
    {"视觉_深度结果","YL_DepthResult","单目深度估计结果：图像宽高、最远/最近深度、逐像素深度值（float 字节集，每像素 4 字节）。由「视觉_深度估计」返回，需深度专用模型。", 0,NULL, 0, 0, 0,NULL, 0,NULL, NULL, 5, g_el_depth},
    {"视觉_检测框集合","YL_DetectionList","一批检测结果：内部为数组 + 数量，由识别类命令返回。", 0,NULL, 0, 0, 0,NULL, 0,NULL, NULL, 2, g_el_list},
};

// ---------------- 库常量 ----------------

static LIB_CONST_INFO g_Consts[] = {
    {_WT("视觉_默认置信度"), _WT("视觉_默认置信度"), _WT("未指定置信度时使用的默认阈值。"), 0, CT_NUM, NULL, 0.25f},
    {_WT("视觉_默认重叠阈值"), _WT("视觉_默认重叠阈值"), _WT("未指定重叠阈值时使用的默认值。"), 0, CT_NUM, NULL, 0.45f},
    {_WT("视觉_最大检测数量"), _WT("视觉_最大检测数量"), _WT("单张图片最多返回的目标数量。"), 0, CT_NUM, NULL, 300},
    {_WT("视觉_默认输入边长"), _WT("视觉_默认输入边长"), _WT("模型默认的输入边长。"), 0, CT_NUM, NULL, 640},
    {_WT("视觉_端到端上限"), _WT("视觉_端到端上限"), _WT("端到端模型内置的检测行数上限。"), 0, CT_NUM, NULL, 300},
    {_WT("视觉_关键点数量"), _WT("视觉_关键点数量"), _WT("COCO 姿态模型的关键点个数。"), 0, CT_NUM, NULL, 17},
    {_WT("视觉_最大线程数"), _WT("视觉_最大线程数"), _WT("允许设置的线程数上限。"), 0, CT_NUM, NULL, 32},
    {_WT("视觉_CPU内核后端"), _WT("视觉_CPU内核后端"), _WT("CPU 自研内核后端标志。"), 0, CT_NUM, NULL, 1},
    {_WT("视觉_GPU加速后端"), _WT("视觉_GPU加速后端"), _WT("图形加速后端标志。"), 0, CT_NUM, NULL, 2},
};

// ---------------- 库信息与导出 ----------------

INT WINAPI YOLO_ProcessNotifyLib(INT nMsg, DWORD dwParam1, DWORD dwParam2)
{
    /* 程序/IDE 退出前，系统会发 NL_FREE_LIB_DATA：在这里把引擎资源收干净。
     * 不收的话，退出时还剩推理线程池和整张图的内存，宿主进程收尾期间容易踩到
     * 已经失效的堆（表现为「全部命令都跑完，退出码 0xC0000005」）。 */
    if (nMsg == NL_FREE_LIB_DATA) {
        if (g_loaded) { yb_free_model(&g_graph); g_loaded = 0; g_is_cls = 0; }
        ymem_pool_drain();      /* C2：复用池也要在库卸载时还给系统 */
        ypool_shutdown();
        return 0;
    }
    if (nMsg == NL_GET_CMD_FUNC_NAMES)
        return (INT)g_CmdNames;
    else if (nMsg == NL_GET_NOTIFY_LIB_FUNC_NAME)
        return (INT)"YOLO_ProcessNotifyLib";
    else if (nMsg == NL_GET_DEPENDENT_LIBS)
        return (INT)NULL;
    return ProcessNotifyLib(nMsg, dwParam1, dwParam2);
}

#ifndef __E_STATIC_LIB

static LIB_INFO LibInfo = {
    LIB_FORMAT_VER,
    _T(LIB_GUID_STR),
    LIB_MajorVersion, LIB_MinorVersion, LIB_BuildNumber,
    LIB_SysMajorVer, LIB_SysMinorVer, LIB_KrnlLibMajorVer, LIB_KrnlLibMinorVer,
    _T(LIB_NAME_STR),
    __GBK_LANG_VER,
    _WT(LIB_DESCRIPTION_STR),
    _LIB_OS(__OS_WIN),
    _WT(LIB_Author), _WT(LIB_ZipCode), _WT(LIB_Address), _WT(LIB_Phone),
    _WT(LIB_Fax), _WT(LIB_Email), _WT(LIB_HomePage), _WT(LIB_Other),
    8, g_DataTypes,
    _CMDS_COUNT(7), _WT(LIB_TYPE_STR),
    _CMDS_COUNT(40), _CMDS_PTR(g_Cmds), g_CmdFuncs,
    NULL, NULL,
    YOLO_ProcessNotifyLib,
    NULL, NULL,
    9, g_Consts,
    NULL
};

ELIB_DLLEXPORT PLIB_INFO GetNewInf(void)
{
    return (&LibInfo);
}

#endif

/* ============================================================
 * D1：命令包装 —— 唯一职责就是"拿锁 → 调 impl → 放锁"
 * 这些名字才是 g_CmdFuncs 里的条目，也是易语言看到的那 38 条命令。
 * ============================================================ */

void YL_GetVersion(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetVersion_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetLastError(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetLastError_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_SetClassTable(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_SetClassTable_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}
void YL_DrawDetections(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_DrawDetections_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_DrawMasks(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_DrawMasks_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}



void YL_GetAvailableBackends(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetAvailableBackends_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetMachineInfo(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetMachineInfo_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_LoadModel(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_LoadModel_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_LoadModelFromMemory(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_LoadModelFromMemory_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_ReleaseModel(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_ReleaseModel_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetModelInfo(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetModelInfo_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetClassName(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetClassName_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetAllClassNames(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetAllClassNames_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_TestDetArray(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_TestDetArray_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetLastCode(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetLastCode_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_TestClassArray(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_TestClassArray_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_DetectFile(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_DetectFile_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_DetectMemory(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_DetectMemory_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_DetectBitmap(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_DetectBitmap_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_DetectObjects(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_DetectObjects_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_SegmentObjects(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_SegmentObjects_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_EstimatePose(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_EstimatePose_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_DetectOriented(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_DetectOriented_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_ClassifyImage(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_ClassifyImage_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_EstimateDepth(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_EstimateDepth_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetMaxDepth(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetMaxDepth_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetMinDepth(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetMinDepth_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetObjectCenter(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetObjectCenter_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_EnableGpu(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_EnableGpu_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_DisableGpu(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_DisableGpu_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetGpuDevices(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetGpuDevices_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_LoadImage(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_LoadImage_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetImageInfo(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetImageInfo_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_ResizeImage(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_ResizeImage_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_SaveImage(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_SaveImage_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_SetThreadCount(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_SetThreadCount_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetThreadCount(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetThreadCount_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetDetCount(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetDetCount_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_DetListToText(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_DetListToText_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}

void YL_GetPerfStat(PMDATA_INF pRetData, INT nArgCount, PMDATA_INF pArgInf)
{
    ylib_lock();
    YL_GetPerfStat_impl(pRetData, nArgCount, pArgInf);
    ylib_unlock();
}
/* F2D_RETVAL_FIX */
/* F2E_DROP_UNUSED_ARG */


/* F2F_ARGCNT_FIX */

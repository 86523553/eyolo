/*
 * ygpu.c -- DirectML 后端设备管理（实现）
 *
 * 全动态加载：directml.dll（DMLCreateDevice）、d3d12.dll（D3D12CreateDevice）、
 * dxgi.dll（CreateDXGIFactory1）。接口方法通过 C++ vtable 调用（DirectML.h 提供
 * 编译期定义，不需要 directml.lib 导入库）。
 */
#include "ygpu.h"
#include <windows.h>
#include <dxgi.h>
#include <d3d12.h>
#include <DirectML.h>
#include <stdio.h>
#include <string.h>

/* ---- 动态函数指针 ---- */
typedef HRESULT(WINAPI* PFN_CreateDXGIFactory1)(REFIID, void**);
typedef HRESULT(WINAPI* PFN_D3D12CreateDevice)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
typedef HRESULT(WINAPI* PFN_DMLCreateDevice)(ID3D12Device*, DML_CREATE_DEVICE_FLAGS, REFIID, void**);
typedef HRESULT(WINAPI* PFN_DMLCreateDevice1)(ID3D12Device*, DML_CREATE_DEVICE_FLAGS, DML_FEATURE_LEVEL, REFIID, void**);

static HMODULE g_hdxgi, g_hd3d12, g_hdml;
static PFN_CreateDXGIFactory1  pCreateDXGIFactory1;
static PFN_D3D12CreateDevice   pD3D12CreateDevice;
static PFN_DMLCreateDevice     pDMLCreateDevice;
static PFN_DMLCreateDevice1    pDMLCreateDevice1;
static int g_loaded_tried = 0;

/* 启用后持有的设备与信息 */
static IDMLDevice*   g_dml   = NULL;
static ID3D12Device* g_d3d   = NULL;
static char  g_active_name[256];
static int   g_active_idx = -1;

/* ---- crash probe: record faulting address so a GUI-less exe can be diagnosed --- */
static LONG WINAPI ycrash_filter(EXCEPTION_POINTERS* ep)
{
    char buf[600]; int n;
    void* addr = (void*)ep->ExceptionRecord->ExceptionAddress;
    MEMORY_BASIC_INFORMATION mbi;
    char mod[260] = "?";
    void* base = NULL;
    if (VirtualQuery(addr, &mbi, sizeof(mbi))) {
        base = (void*)mbi.AllocationBase;
        GetModuleFileNameA((HMODULE)mbi.AllocationBase, mod, (DWORD)sizeof(mod) - 1);
    }
    n = _snprintf(buf, sizeof(buf) - 1,
        "EXCEPTION code=0x%08lX addr=%p base=%p off=0x%08lX module=%s\r\n",
        (unsigned long)ep->ExceptionRecord->ExceptionCode, addr, base,
        (unsigned long)((char*)addr - (char*)base), mod);
    if (n > 0) {
        HANDLE h = CreateFileA("YOLO_crash.txt", GENERIC_WRITE, FILE_SHARE_READ, NULL,
                               OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h != INVALID_HANDLE_VALUE) {
            DWORD w = 0;
            SetFilePointer(h, 0, NULL, FILE_END);
            WriteFile(h, buf, (DWORD)n, &w, NULL);
            CloseHandle(h);
        }
    }
    return EXCEPTION_EXECUTE_HANDLER;
}

static void ytrace(const char* msg)
{
    HANDLE h = CreateFileA("YOLO_gpu_trace.txt", GENERIC_WRITE, FILE_SHARE_READ, NULL,
                           OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h != INVALID_HANDLE_VALUE) {
        DWORD w = 0;
        SetFilePointer(h, 0, NULL, FILE_END);
        WriteFile(h, msg, (DWORD)strlen(msg), &w, NULL);
        WriteFile(h, "\r\n", 2, &w, NULL);
        CloseHandle(h);
    }
}

static LONG CALLBACK yveh(PEXCEPTION_POINTERS ep)
{
    DWORD c = ep->ExceptionRecord->ExceptionCode;
    if (c == 0xC0000005 || c == 0xC0000409 || c == 0xC0000374 ||
        c == 0xC00000FD || c == 0xC000001D || c == 0xC0000094)
        ycrash_filter(ep);
    return EXCEPTION_CONTINUE_SEARCH;
}

static void ygpu_load(void)
{
    if (g_loaded_tried) return;
    g_loaded_tried = 1;
    SetUnhandledExceptionFilter(ycrash_filter);
    {   /* VC98 kernel32.lib lacks AddVectoredExceptionHandler (XP SP1+): resolve dynamically */
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        if (k32) {
            typedef LONG (CALLBACK *YVEH_PROC)(struct _EXCEPTION_POINTERS*);
            typedef void* (WINAPI *YADDVEH)(unsigned long, YVEH_PROC);
            YADDVEH pAdd = (YADDVEH)GetProcAddress(k32, "AddVectoredExceptionHandler");
            if (pAdd) pAdd(1, (YVEH_PROC)yveh);
        }
    }
    ytrace("lib: ygpu_load done");
    g_hdxgi = LoadLibraryA("dxgi.dll");
    g_hd3d12 = LoadLibraryA("d3d12.dll");
    g_hdml  = LoadLibraryA("directml.dll");
    if (!g_hdxgi || !g_hd3d12 || !g_hdml) goto fail;
    pCreateDXGIFactory1 = (PFN_CreateDXGIFactory1)(void*)GetProcAddress(g_hdxgi, "CreateDXGIFactory1");
    pD3D12CreateDevice  = (PFN_D3D12CreateDevice)(void*)GetProcAddress(g_hd3d12, "D3D12CreateDevice");
    pDMLCreateDevice    = (PFN_DMLCreateDevice)(void*)GetProcAddress(g_hdml, "DMLCreateDevice");
    pDMLCreateDevice1   = (PFN_DMLCreateDevice1)(void*)GetProcAddress(g_hdml, "DMLCreateDevice1");
    if (pCreateDXGIFactory1 && pD3D12CreateDevice && pDMLCreateDevice) return;
fail:
    pCreateDXGIFactory1 = NULL; pD3D12CreateDevice = NULL; pDMLCreateDevice = NULL;
}

int ygpu_dll_ok(void)
{
    ygpu_load();
    return (pCreateDXGIFactory1 && pD3D12CreateDevice && pDMLCreateDevice) ? 1 : 0;
}

static IDXGIAdapter1* ygpu_get_adapter(int idx)
{
    if (!ygpu_dll_ok() || idx < 0) return NULL;
    IDXGIFactory1* f = NULL;
    if (FAILED(pCreateDXGIFactory1(IID_PPV_ARGS(&f)))) return NULL;
    IDXGIAdapter1* a = NULL;
    /* 遍历并跳过软件渲染器（Microsoft Basic Render Driver） */
    int hw = 0;
    for (UINT i = 0; ; i++) {
        IDXGIAdapter1* cur = NULL;
        if (f->EnumAdapters1(i, &cur) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d;
        if (SUCCEEDED(cur->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
            if (hw == idx) { a = cur; f->Release(); return a; }
            hw++;
        }
        cur->Release();
    }
    f->Release();
    return NULL;
}

int ygpu_adapter_count(void)
{
    if (!ygpu_dll_ok()) return 0;
    IDXGIFactory1* f = NULL;
    if (FAILED(pCreateDXGIFactory1(IID_PPV_ARGS(&f)))) return 0;
    int hw = 0;
    for (UINT i = 0; ; i++) {
        IDXGIAdapter1* cur = NULL;
        if (f->EnumAdapters1(i, &cur) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 d;
        if (SUCCEEDED(cur->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) hw++;
        cur->Release();
    }
    f->Release();
    return hw;
}

int ygpu_adapter_name(int idx, char* buf, int buf_len)
{
    if (!buf || buf_len <= 0) return 0;
    buf[0] = 0;
    IDXGIAdapter1* a = ygpu_get_adapter(idx);
    if (!a) return 0;
    DXGI_ADAPTER_DESC1 d;
    int ok = 0;
    if (SUCCEEDED(a->GetDesc1(&d))) {
        /* WCHAR 描述转 GBK（易语言 ANSI 环境） */
        int n = WideCharToMultiByte(936, 0, d.Description, -1, buf, buf_len - 1, NULL, NULL);
        ok = (n > 0);
        if (!ok) buf[0] = 0;
    }
    a->Release();
    return ok ? 1 : 0;
}

static int DedicatedVideoMemoryToMB(SIZE_T bytes) { return (int)(bytes / (1024 * 1024)); }

int ygpu_adapter_vram_mb(int idx)
{
    IDXGIAdapter1* a = ygpu_get_adapter(idx);
    if (!a) return 0;
    DXGI_ADAPTER_DESC1 d;
    int mb = 0;
    if (SUCCEEDED(a->GetDesc1(&d)))
        mb = (int)(DedicatedVideoMemoryToMB(d.DedicatedVideoMemory));
    a->Release();
    return mb;
}

int ygpu_enable(int adapter_index, char* err, int err_len)
{
    if (err && err_len > 0) err[0] = 0;
    ytrace("en1 begin");
    if (!ygpu_dll_ok()) {
        ytrace("en1 dll_missing");
        if (err) _snprintf(err, err_len - 1, "本机缺少 DirectML 组件（需要 Windows 10 1903 或更新）");
        return 0;
    }
    IDXGIAdapter1* a = ygpu_get_adapter(adapter_index);
    ytrace("en2 adapter_queried");
    if (!a) {
        ytrace("en2 adapter_null");
        if (err) _snprintf(err, err_len - 1, "找不到第 %d 块显卡（检测到 %d 块）",
                           adapter_index, ygpu_adapter_count());
        return 0;
    }
    DXGI_ADAPTER_DESC1 d;
    a->GetDesc1(&d);

    ID3D12Device* d3d = NULL;
    ytrace("en3 d3d12_creating");
    HRESULT hr = pD3D12CreateDevice(a, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d3d));
    ytrace("en3 d3d12_done");
    if (FAILED(hr)) {
        if (err) _snprintf(err, err_len - 1, "D3D12 设备创建失败 hr=0x%08lX（显卡驱动过旧？）", (unsigned long)hr);
        a->Release();
        return 0;
    }
    IDMLDevice* dml = NULL;
    /* 用 DMLCreateDevice1 指定高特性等级：无等级的 DMLCreateDevice 会按 1.0 校验算子，
     * 广播元素级运算（YOLO 必用）会被 E_INVALIDARG 拒绝 */
    DML_CREATE_DEVICE_FLAGS cf = DML_CREATE_DEVICE_FLAG_NONE;
    /* YDML_DEBUG=1：启用 DML 调试层（需 DirectML.Debug.dll），诊断输出经调试器/DBWin */
    {
        const char* dbg = getenv("YDML_DEBUG");
        if (dbg && dbg[0]) cf = (DML_CREATE_DEVICE_FLAGS)(cf | DML_CREATE_DEVICE_FLAG_DEBUG);
    }
    ytrace("en4 dml_creating");
    if (pDMLCreateDevice1)
        hr = pDMLCreateDevice1(d3d, cf, DML_FEATURE_LEVEL_5_2, IID_PPV_ARGS(&dml));
    else
        hr = pDMLCreateDevice(d3d, cf, IID_PPV_ARGS(&dml));
    ytrace("en4 dml_done");
    if (FAILED(hr)) {
        if (err) _snprintf(err, err_len - 1, "DirectML 设备创建失败 hr=0x%08lX", (unsigned long)hr);
        d3d->Release(); a->Release();
        return 0;
    }
    /* 成功：替换旧设备，持有新设备 */
    if (g_dml) g_dml->Release();
    if (g_d3d) g_d3d->Release();
    g_dml = dml; g_d3d = d3d; g_active_idx = adapter_index;
    ytrace("en5 enable_ok");
    WideCharToMultiByte(936, 0, d.Description, -1, g_active_name, sizeof(g_active_name) - 1, NULL, NULL);
    a->Release();
    return 1;
}

int ygpu_disable(void)
{
    if (g_dml) { g_dml->Release(); g_dml = NULL; }
    if (g_d3d) { g_d3d->Release(); g_d3d = NULL; }
    g_active_idx = -1;
    g_active_name[0] = 0;
    return 1;
}

void* ygpu_dml_device(void)  { return (void*)g_dml; }
void* ygpu_d3d_device(void)  { return (void*)g_d3d; }

int ygpu_ready(void)
{
    return (g_dml != NULL) ? 1 : 0;
}

int ygpu_active_name(char* buf, int buf_len)
{
    if (!ygpu_ready() || !buf || buf_len <= 0) return 0;
    _snprintf(buf, buf_len - 1, "%s", g_active_name);
    return 1;
}

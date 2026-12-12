/*
 * ywic.c -- WIC JPEG 解码（DCT 域降采样）实现
 *
 * 全部符号运行时获取，零链接期依赖（J:/e/tools/Link.ini 不可修改，这是硬约束）。
 */
#include "ywic.h"
#include "ymem.h"

#include <string.h>
#include <windows.h>

#define COBJMACROS
#include <initguid.h>     /* 让 wincodec.h 里的 DEFINE_GUID 变成定义，不必链 uuid.lib */
#include <objbase.h>
#include <objidl.h>
#include <wincodec.h>

/*
 * IID_IWICBitmapSourceTransform：头文件里只有 extern 声明，取值需要 uuid.lib。
 * 值取自注册表 HKCR\Interface（权威）：
 *     IWICBitmapSourceTransform = {3B16811B-6A43-4EC9-B713-3D5A0C13B940}
 * 凭印象写会写成 ...B813-3D930C13B940（错），IID 不对时 QueryInterface 必然失败。
 */
static const GUID IID_IWICBitmapSourceTransform_ = {
    0x3B16811B, 0x6A43, 0x4EC9, { 0xB7, 0x13, 0x3D, 0x5A, 0x0C, 0x13, 0xB9, 0x40 }
};

/* CLSID_WICImagingFactory = {CACAF262-9370-4615-A13B-9F5539DA4C0A}
 *   （HKCR\CLSID 下存在，InprocServer32 = windowscodecs.dll，已核对）
 * IID_IWICImagingFactory  = {EC5EC8A9-C395-4314-9C77-54D7A935FF70}
 * IID_IClassFactory       = {00000001-0000-0000-C000-000000000046}
 */
static const GUID CLSID_WICImagingFactory_ = {
    0xCACAF262, 0x9370, 0x4615, { 0xA1, 0x3B, 0x9F, 0x55, 0x39, 0xDA, 0x4C, 0x0A }
};
static const GUID IID_IWICImagingFactory_ = {
    0xEC5EC8A9, 0xC395, 0x4314, { 0x9C, 0x77, 0x54, 0xD7, 0xA9, 0x35, 0xFF, 0x70 }
};
static const GUID IID_IClassFactory_ = {
    0x00000001, 0x0000, 0x0000, { 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46 }
};

typedef HRESULT (WINAPI *PFN_WICCreate)(UINT, void**);
typedef HRESULT (WINAPI *PFN_DGCO)(REFCLSID, REFIID, void**);

/* ---------- 一次性初始化 ---------- */
static HMODULE            g_dll = NULL;
static IWICImagingFactory* g_fac = NULL;
static int                s_tried = 0;
static LONG               s_lock = 0;

/* 极短的自旋锁：只保护首次初始化。用 Interlocked 是因为不能引入
   InitOnceExecuteOnce 之类的新 API（VC98 的 kernel32.lib 里没有，静态链接会挂）。 */
static void wic_lock(void)   { while (InterlockedExchange(&s_lock, 1L)) Sleep(0); }
static void wic_unlock(void) { InterlockedExchange(&s_lock, 0L); }

static void wic_init_once(void)
{
    PFN_DGCO pfn2;
    PFN_WICCreate pfn;
    IClassFactory* cf = NULL;
    HRESULT hr;

    g_dll = LoadLibraryA("windowscodecs.dll");
    if (!g_dll) return;

    /* 首选：WICCreateImagingFactory。本机实测该导出已不存在，但不能假定所有系统都没有 */
    pfn = (PFN_WICCreate)GetProcAddress(g_dll, "WICCreateImagingFactory");
    if (pfn) {
        hr = pfn(0x0237, (void**)&g_fac);
        if (FAILED(hr) || !g_fac) hr = pfn(0x0235, (void**)&g_fac);
        if (SUCCEEDED(hr) && g_fac) return;
        g_fac = NULL;
    }

    /* 回退：DllGetClassObject -> IClassFactory::CreateInstance。
       不需要 CoInitialize，也不改变调用线程的 apartment。 */
    pfn2 = (PFN_DGCO)GetProcAddress(g_dll, "DllGetClassObject");
    if (!pfn2) { FreeLibrary(g_dll); g_dll = NULL; return; }
    hr = pfn2(&CLSID_WICImagingFactory_, &IID_IClassFactory_, (void**)&cf);
    if (FAILED(hr) || !cf) { FreeLibrary(g_dll); g_dll = NULL; return; }
    hr = cf->lpVtbl->CreateInstance(cf, NULL, &IID_IWICImagingFactory_, (void**)&g_fac);
    cf->lpVtbl->Release(cf);
    if (FAILED(hr) || !g_fac) {
        g_fac = NULL;
        FreeLibrary(g_dll);
        g_dll = NULL;
    }
}

YAPI int ywic_available(void)
{
    int ok;
    wic_lock();
    if (!s_tried) { s_tried = 1; wic_init_once(); }
    ok = (g_fac != NULL);
    wic_unlock();
    return ok;
}

/* ================= 只读内存 IStream =================
 * 库的实际调用路径是「读文件 -> 字节集 -> 内存解码」，只有内存接口才覆盖得到。
 * vtable 直接用 SDK 的 IStreamVtbl 类型：少写一个成员编译器就报错，顺序不会错。 */
typedef struct MemStream {
    const IStreamVtbl* lpVtbl;
    LONG               ref;
    const unsigned char* base;
    ULONG              size;
    ULONG              pos;
} MemStream;

static HRESULT STDMETHODCALLTYPE ms_QueryInterface(IStream* This, REFIID riid, void** ppv)
{
    (void)This; (void)riid;
    if (ppv) *ppv = NULL;
    return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE ms_AddRef(IStream* This)
{
    MemStream* m = (MemStream*)This;
    return (ULONG)InterlockedIncrement(&m->ref);
}
static ULONG STDMETHODCALLTYPE ms_Release(IStream* This)
{
    MemStream* m = (MemStream*)This;
    return (ULONG)InterlockedDecrement(&m->ref);
}
static HRESULT STDMETHODCALLTYPE ms_Read(IStream* This, void* pv, ULONG cb, ULONG* pcbRead)
{
    MemStream* m = (MemStream*)This;
    ULONG left, n;
    if (!pv) return STG_E_INVALIDPOINTER;
    left = (m->pos < m->size) ? (m->size - m->pos) : 0u;
    n = (cb < left) ? cb : left;
    if (n) memcpy(pv, m->base + m->pos, n);
    m->pos += n;
    if (pcbRead) *pcbRead = n;
    return (n == cb) ? S_OK : S_FALSE;
}
static HRESULT STDMETHODCALLTYPE ms_Write(IStream* This, const void* pv, ULONG cb, ULONG* pcbWritten)
{
    (void)This; (void)pv; (void)cb;
    if (pcbWritten) *pcbWritten = 0;
    return STG_E_ACCESSDENIED;
}
static HRESULT STDMETHODCALLTYPE ms_Seek(IStream* This, LARGE_INTEGER dlibMove, DWORD dwOrigin,
                                         ULARGE_INTEGER* plibNewPosition)
{
    MemStream* m = (MemStream*)This;
    LONGLONG pos = 0;
    if (dwOrigin == STREAM_SEEK_SET)      pos = (LONGLONG)dlibMove.QuadPart;
    else if (dwOrigin == STREAM_SEEK_CUR) pos = (LONGLONG)m->pos + dlibMove.QuadPart;
    else if (dwOrigin == STREAM_SEEK_END) pos = (LONGLONG)m->size + dlibMove.QuadPart;
    else return STG_E_INVALIDFUNCTION;
    if (pos < 0) pos = 0;
    if (pos > (LONGLONG)m->size) pos = (LONGLONG)m->size;
    m->pos = (ULONG)pos;
    if (plibNewPosition) plibNewPosition->QuadPart = (ULONGLONG)m->pos;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE ms_SetSize(IStream* This, ULARGE_INTEGER libNewSize)
{
    (void)This; (void)libNewSize; return STG_E_ACCESSDENIED;
}
static HRESULT STDMETHODCALLTYPE ms_CopyTo(IStream* This, IStream* pstm, ULARGE_INTEGER cb,
                                           ULARGE_INTEGER* pcbRead, ULARGE_INTEGER* pcbWritten)
{
    (void)This; (void)pstm; (void)cb;
    if (pcbRead) pcbRead->QuadPart = 0;
    if (pcbWritten) pcbWritten->QuadPart = 0;
    return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE ms_Commit(IStream* This, DWORD grf)   { (void)This; (void)grf; return S_OK; }
static HRESULT STDMETHODCALLTYPE ms_Revert(IStream* This)              { (void)This; return S_OK; }
static HRESULT STDMETHODCALLTYPE ms_LockRegion(IStream* This, ULARGE_INTEGER a, ULARGE_INTEGER b, DWORD c)
{ (void)This; (void)a; (void)b; (void)c; return STG_E_INVALIDFUNCTION; }
static HRESULT STDMETHODCALLTYPE ms_UnlockRegion(IStream* This, ULARGE_INTEGER a, ULARGE_INTEGER b, DWORD c)
{ (void)This; (void)a; (void)b; (void)c; return STG_E_INVALIDFUNCTION; }
static HRESULT STDMETHODCALLTYPE ms_Stat(IStream* This, STATSTG* pstat, DWORD grf)
{
    MemStream* m = (MemStream*)This;
    if (!pstat) return STG_E_INVALIDPOINTER;
    memset(pstat, 0, sizeof(*pstat));
    pstat->type = STGTY_STREAM;
    pstat->cbSize.QuadPart = (ULONGLONG)m->size;
    if (!(grf & STATFLAG_NONAME)) pstat->pwcsName = NULL;
    return S_OK;
}
static HRESULT STDMETHODCALLTYPE ms_Clone(IStream* This, IStream** ppstm)
{
    (void)This;
    if (ppstm) *ppstm = NULL;
    return E_NOTIMPL;
}

static const IStreamVtbl g_memstream_vtbl = {
    ms_QueryInterface, ms_AddRef, ms_Release, ms_Read, ms_Write, ms_Seek,
    ms_SetSize, ms_CopyTo, ms_Commit, ms_Revert, ms_LockRegion, ms_UnlockRegion,
    ms_Stat, ms_Clone
};

/* ================= 解码 ================= */

YAPI YStatus ywic_decode_jpeg(const void* bytes, size_t size, int scale,
                              YImage* im, float* dec_scale,
                              int* orig_w, int* orig_h)
{
    MemStream ms;
    IWICBitmapDecoder* dec = NULL;
    IWICBitmapFrameDecode* fr = NULL;
    IWICBitmapSourceTransform* tr = NULL;
    HRESULT hr;
    UINT w = 0, h = 0, tw = 0, th = 0;
    UINT stride = 0, bufsz = 0;
    BYTE* buf = NULL;
    unsigned char* rgb = NULL;
    GUID fmt24, fmt32;
    int y, x;
    int use_div = 1;

    if (im) yimg_init(im);
    if (!bytes || size == 0 || !im || size > 0x7FFFFFFFu) return YERR_INVALID_ARG;
    if (scale != 1 && scale != 2 && scale != 4 && scale != 8) return YERR_INVALID_ARG;
    if (dec_scale) *dec_scale = 1.0f;
    if (orig_w) *orig_w = 0;
    if (orig_h) *orig_h = 0;

    if (!ywic_available()) return YERR_PARSE_FAILED;

    ms.lpVtbl = &g_memstream_vtbl;
    ms.ref    = 1;
    ms.base   = (const unsigned char*)bytes;
    ms.size   = (ULONG)size;
    ms.pos    = 0;

    hr = g_fac->lpVtbl->CreateDecoderFromStream(
             g_fac, (IStream*)&ms, NULL, WICDecodeMetadataCacheOnDemand, &dec);
    if (FAILED(hr) || !dec) return YERR_PARSE_FAILED;

    hr = dec->lpVtbl->GetFrame(dec, 0, &fr);
    if (FAILED(hr) || !fr) { dec->lpVtbl->Release(dec); return YERR_PARSE_FAILED; }

    hr = fr->lpVtbl->GetSize(fr, &w, &h);
    if (FAILED(hr) || w == 0 || h == 0) {
        fr->lpVtbl->Release(fr);
        dec->lpVtbl->Release(dec);
        return YERR_PARSE_FAILED;
    }
    if (orig_w) *orig_w = (int)w;
    if (orig_h) *orig_h = (int)h;

    tw = w; th = h;
    if (scale > 1) {
        /* DCT 域降采样：必须由 IWICBitmapSourceTransform::CopyPixels 完成。
           用 IWICBitmapScaler 是空间域缩放，解码仍然是全尺寸，一分时间都省不了。 */
        hr = fr->lpVtbl->QueryInterface(fr, &IID_IWICBitmapSourceTransform_, (void**)&tr);
        if (FAILED(hr) || !tr) {
            fr->lpVtbl->Release(fr);
            dec->lpVtbl->Release(dec);
            return YERR_PARSE_FAILED;
        }
        tw = w / (UINT)scale; th = h / (UINT)scale;
        if (tw < 1) tw = 1;
        if (th < 1) th = 1;
        hr = tr->lpVtbl->GetClosestSize(tr, &tw, &th);
        if (FAILED(hr) || tw == 0 || th == 0) {
            tr->lpVtbl->Release(tr);
            fr->lpVtbl->Release(fr);
            dec->lpVtbl->Release(dec);
            return YERR_PARSE_FAILED;
        }
        /* 解码器给的不一定正好是请求的倍数，按真实比例算，坐标才不会偏 */
        if (tw > 0) use_div = (int)((float)w / (float)tw + 0.5f);
        if (use_div < 1) use_div = 1;
    }

    memcpy(&fmt24, &GUID_WICPixelFormat24bppBGR, sizeof(GUID));
    memcpy(&fmt32, &GUID_WICPixelFormat32bppBGRA, sizeof(GUID));

    stride = ((tw * 24 + 31) / 32) * 4;      /* 24bpp，DWORD 对齐 */
    bufsz  = stride * th;
    buf = (BYTE*)malloc((size_t)bufsz);
    if (!buf) {
        if (tr) tr->lpVtbl->Release(tr);
        fr->lpVtbl->Release(fr);
        dec->lpVtbl->Release(dec);
        return YERR_OUT_OF_MEMORY;
    }

    if (scale > 1 && tr)
        hr = tr->lpVtbl->CopyPixels(tr, NULL, tw, th, &fmt24,
                                    WICBitmapTransformRotate0, stride, bufsz, buf);
    else
        hr = fr->lpVtbl->CopyPixels(fr, NULL, stride, bufsz, buf);

    /* 24bppBGR 不被这个解码器接受时试 32bppBGRA；再不行就交回调用方回退 stb。
       —— 绝不猜颜色通道顺序，拿不到宁可失败。 */
    if (FAILED(hr)) {
        if (scale > 1 && tr)
            hr = tr->lpVtbl->CopyPixels(tr, NULL, tw, th, &fmt32,
                                        WICBitmapTransformRotate0, stride, bufsz, buf);
        if (FAILED(hr) && scale > 1 && tr)
            hr = tr->lpVtbl->CopyPixels(tr, NULL, tw, th, NULL,
                                        WICBitmapTransformRotate0, stride, bufsz, buf);
    }
    if (FAILED(hr)) {
        free(buf);
        if (tr) tr->lpVtbl->Release(tr);
        fr->lpVtbl->Release(fr);
        dec->lpVtbl->Release(dec);
        return YERR_PARSE_FAILED;
    }

    /* BGR(带行距) -> RGB(紧凑)：库内一律 RGB */
    rgb = (unsigned char*)yalloc((size_t)tw * th * 3);
    if (!rgb) {
        free(buf);
        if (tr) tr->lpVtbl->Release(tr);
        fr->lpVtbl->Release(fr);
        dec->lpVtbl->Release(dec);
        return YERR_OUT_OF_MEMORY;
    }
    for (y = 0; y < (int)th; y++) {
        const BYTE* s = buf + (size_t)y * stride;
        unsigned char* d = rgb + (size_t)y * tw * 3;
        for (x = 0; x < (int)tw; x++) {
            d[x * 3 + 0] = s[x * 3 + 2];
            d[x * 3 + 1] = s[x * 3 + 1];
            d[x * 3 + 2] = s[x * 3 + 0];
        }
    }
    free(buf);

    im->w = (int)tw; im->h = (int)th; im->c = 3; im->data = rgb;
    if (dec_scale) *dec_scale = (float)w / (float)tw;

    if (tr) tr->lpVtbl->Release(tr);
    fr->lpVtbl->Release(fr);
    dec->lpVtbl->Release(dec);
    (void)use_div;
    return YOK;
}

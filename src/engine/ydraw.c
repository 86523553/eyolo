/*
 * ydraw.c -- F5 标注图绘制的实现
 *
 * 三个必须写下来的设计决定（都是踩过或差点踩的坑）：
 *
 * 1) 文字走 GDI，但【运行时动态加载 gdi32.dll】（LoadLibraryA + GetProcAddress），
 *    不引入链接期依赖。
 *    理由：本库还要以静态库形式进易语言的静态编译（VC98 link.exe），
 *    而链接库清单由 J:/e/tools/Link.ini 决定且不可修改 —— 新增链接期依赖
 *    等于把「能不能静态编译」押在我改不了的配置上。动态加载零链接期依赖，
 *    且 gdi32.dll 在 Windows 上必定存在（user32 本身就依赖它）。
 *    代价是手写 11 个函数指针，换来不新增依赖。
 *
 * 2) 文字先渲染到独立 32 位 DIB（黑底白字），再把灰度当 alpha 合成到图上。
 *    不直接在图上 TextOut：GDI 的背景模式只有 OPAQUE / TRANSPARENT 两种，
 *    TRANSPARENT 只透背景、抗锯齿边缘照样糊成黑边；走独立 mask 能拿到
 *    逐像素 alpha，合成质量可控，也不必把整张图拷进 DIB。
 *    字体质量指定 ANTIALIASED_QUALITY（灰度抗锯齿），避免 ClearType 的
 *    彩色边缘让单通道取值偏色。
 *
 * 3) 输出格式只看扩展名，不猜。给了不认识的扩展名直接报错，
 *    绝不自作主张换个格式存 —— 用户拿到「名为 .jpg 的 BMP」比报错更难查。
 */
#include "ydraw.h"

#include "yimage.h"
#include "ymem.h"

#include <stdio.h>
#include <string.h>
#include <windows.h>

/* STBI_WRITE_NO_STDIO：不让 stb 自己碰 FILE。
 * 现代 MSVC 的 stdio.h 会把 fopen 引导到 fopen_s，而 VC98 的 CRT 里根本没有
 * fopen_s —— 易语言静态编译实测直接报
 *   YOLO视觉检测_static.lib(ydraw.obj) : error LNK2001: unresolved external symbol _fopen_s
 * 关掉 stdio 段、改用 *_to_func + 自己的写回调之后，库里只剩
 * fopen / fwrite / fclose 这三个 VC98 也有的符号。 */
#define STBI_WRITE_NO_STDIO
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "upstream/stb_image_write.h"

/* ---------------- 类别配色 ---------------- */
/* Ultralytics 常用配色（近似），前 20 类固定；超过则回绕 */
static const unsigned char g_pal[20][3] = {
    {255, 56, 56}, {255,157,151}, {255,112, 31}, {255,178, 29}, {207,210, 49},
    {181,255,102}, { 72,249, 10}, {146,204, 23}, { 61,219,134}, { 26,147, 52},
    {  0,212,187}, { 44,153,168}, {  0,235,219}, {  0,194,255}, { 52, 69,147},
    {100,115,255}, {  0, 24,236}, {132, 56,255}, {181, 32,255}, {255, 56,151}
};

YAPI void ydraw_color(int cls, unsigned char rgb[3])
{
    int i = (cls < 0 ? -cls : cls) % 20;
    rgb[0] = g_pal[i][0];
    rgb[1] = g_pal[i][1];
    rgb[2] = g_pal[i][2];
}

YAPI void ydraw_opt_init(YDrawOpt* o)
{
    if (!o) return;
    o->line_w     = 2;
    o->font_h     = 14;
    o->mask_alpha = 0.45f;
    o->show_score = 1;
    o->quality    = 90;
}

/* ---------------- GDI 动态绑定 ---------------- */
/* 全部经函数指针调用，编译期不产生任何 __imp_ 导入符号 */
typedef struct YGdi {
    HMODULE  dll;
    HDC      (WINAPI *CreateCompatibleDC)(HDC);
    HBITMAP  (WINAPI *CreateDIBSection)(HDC, const BITMAPINFO*, UINT, void**, HANDLE, DWORD);
    HGDIOBJ  (WINAPI *SelectObject)(HDC, HGDIOBJ);
    BOOL     (WINAPI *DeleteObject)(HGDIOBJ);
    BOOL     (WINAPI *DeleteDC)(HDC);
    HFONT    (WINAPI *CreateFontIndirectW)(const LOGFONTW*);
    BOOL     (WINAPI *TextOutW)(HDC, int, int, const WCHAR*, int);
    COLORREF (WINAPI *SetTextColor)(HDC, COLORREF);
    COLORREF (WINAPI *SetBkColor)(HDC, COLORREF);
    int      (WINAPI *SetBkMode)(HDC, int);
    BOOL     (WINAPI *GetTextExtentPoint32W)(HDC, const WCHAR*, int, LPSIZE);
} YGdi;

static YGdi g_gdi;
static int  g_gdi_state = -1;      /* -1 未试过 / 0 失败 / 1 可用 */

static int gdi_ready(void)
{
    if (g_gdi_state >= 0) return g_gdi_state;
    g_gdi_state = 0;
    memset(&g_gdi, 0, sizeof(g_gdi));

    g_gdi.dll = LoadLibraryA("gdi32.dll");
    if (!g_gdi.dll) return 0;

    struct { const char* name; void** slot; } tab[] = {
        { "CreateCompatibleDC",      (void**)&g_gdi.CreateCompatibleDC },
        { "CreateDIBSection",        (void**)&g_gdi.CreateDIBSection },
        { "SelectObject",            (void**)&g_gdi.SelectObject },
        { "DeleteObject",            (void**)&g_gdi.DeleteObject },
        { "DeleteDC",                (void**)&g_gdi.DeleteDC },
        { "CreateFontIndirectW",     (void**)&g_gdi.CreateFontIndirectW },
        { "TextOutW",                (void**)&g_gdi.TextOutW },
        { "SetTextColor",            (void**)&g_gdi.SetTextColor },
        { "SetBkColor",              (void**)&g_gdi.SetBkColor },
        { "SetBkMode",               (void**)&g_gdi.SetBkMode },
        { "GetTextExtentPoint32W",   (void**)&g_gdi.GetTextExtentPoint32W }
    };
    const int n = (int)(sizeof(tab) / sizeof(tab[0]));
    for (int i = 0; i < n; i++) {
        *tab[i].slot = (void*)GetProcAddress(g_gdi.dll, tab[i].name);
        if (!*tab[i].slot) return 0;      /* 少一个都不能算可用：宁可不画字，不要画错的 */
    }
    g_gdi_state = 1;
    return 1;
}

YAPI int ydraw_text_ready(void)
{
    return gdi_ready();
}

/* ---------------- 像素级绘制原语 ---------------- */

static void put_px(unsigned char* img, int w, int h, int x, int y,
                   const unsigned char* c)
{
    if (!img || x < 0 || y < 0 || x >= w || y >= h) return;
    unsigned char* p = img + ((size_t)y * (size_t)w + (size_t)x) * 3;
    p[0] = c[0]; p[1] = c[1]; p[2] = c[2];
}

static void blend_px(unsigned char* img, int w, int h, int x, int y,
                     const unsigned char* c, int a255)
{
    if (!img || x < 0 || y < 0 || x >= w || y >= h || a255 <= 0) return;
    unsigned char* p = img + ((size_t)y * (size_t)w + (size_t)x) * 3;
    const int a = (a255 > 255) ? 255 : a255;
    const int ia = 255 - a;
    p[0] = (unsigned char)((p[0] * ia + c[0] * a) / 255);
    p[1] = (unsigned char)((p[1] * ia + c[1] * a) / 255);
    p[2] = (unsigned char)((p[2] * ia + c[2] * a) / 255);
}

static void fill_rect(unsigned char* img, int w, int h,
                      int x1, int y1, int x2, int y2, const unsigned char* c)
{
    if (!img) return;
    int xa = x1 < 0 ? 0 : x1, xb = x2 >= w ? w - 1 : x2;
    int ya = y1 < 0 ? 0 : y1, yb = y2 >= h ? h - 1 : y2;
    for (int y = ya; y <= yb; y++) {
        unsigned char* row = img + ((size_t)y * (size_t)w + (size_t)xa) * 3;
        for (int x = xa; x <= xb; x++) {
            row[0] = c[0]; row[1] = c[1]; row[2] = c[2];
            row += 3;
        }
    }
}

/* 矩形描边：从外向内画 line_w 圈，越界的边直接裁掉（不整框放弃） */
static void stroke_rect(unsigned char* img, int w, int h,
                        int x1, int y1, int x2, int y2,
                        const unsigned char* c, int lw)
{
    if (!img) return;
    if (x1 > x2) { int t = x1; x1 = x2; x2 = t; }
    if (y1 > y2) { int t = y1; y1 = y2; y2 = t; }
    for (int k = 0; k < lw; k++) {
        int xa = x1 + k, xb = x2 - k, ya = y1 + k, yb = y2 - k;
        if (xa > xb || ya > yb) break;
        for (int x = xa; x <= xb; x++) { put_px(img, w, h, x, ya, c); put_px(img, w, h, x, yb, c); }
        for (int y = ya; y <= yb; y++) { put_px(img, w, h, xa, y, c); put_px(img, w, h, xb, y, c); }
    }
}

/* 掩码叠加。掩码尺寸通常等于原图（F2 保证）；不等时按最近邻缩放，
   绝不因为尺寸不匹配就整片不画 —— 那才是静默丢失信息。 */
static void draw_mask(unsigned char* img, int w, int h,
                      const unsigned char* mask, int mw, int mh,
                      const unsigned char* c, float alpha)
{
    if (!img || !mask || mw <= 0 || mh <= 0 || alpha <= 0.0f) return;
    int a = (int)(alpha * 255.0f + 0.5f);
    if (a <= 0) return;
    if (a > 255) a = 255;
    if (mw == w && mh == h) {
        for (int y = 0; y < h; y++) {
            const unsigned char* s = mask + (size_t)y * (size_t)mw;
            unsigned char* d = img + (size_t)y * (size_t)w * 3;
            for (int x = 0; x < w; x++) {
                if (s[x]) {
                    const int ia = 255 - a;
                    d[0] = (unsigned char)((d[0] * ia + c[0] * a) / 255);
                    d[1] = (unsigned char)((d[1] * ia + c[1] * a) / 255);
                    d[2] = (unsigned char)((d[2] * ia + c[2] * a) / 255);
                }
                d += 3;
            }
        }
        return;
    }
    for (int y = 0; y < h; y++) {
        int sy = y * mh / h;
        const unsigned char* s = mask + (size_t)sy * (size_t)mw;
        unsigned char* d = img + (size_t)y * (size_t)w * 3;
        for (int x = 0; x < w; x++) {
            int sx = x * mw / w;
            if (s[sx]) {
                const int ia = 255 - a;
                d[0] = (unsigned char)((d[0] * ia + c[0] * a) / 255);
                d[1] = (unsigned char)((d[1] * ia + c[1] * a) / 255);
                d[2] = (unsigned char)((d[2] * ia + c[2] * a) / 255);
            }
            d += 3;
        }
    }
}

/* ---------------- 文字：渲染成 alpha mask ---------------- */

/* 返回 0 成功。mask 由 yalloc 分配，调用方负责 yfree。 */
static int text_mask(const char* text, int font_h,
                     unsigned char** out_mask, int* out_w, int* out_h)
{
    *out_mask = NULL; *out_w = 0; *out_h = 0;
    if (!text || !text[0] || font_h <= 0) return -1;
    if (!gdi_ready()) return -1;

    int nw = MultiByteToWideChar(CP_ACP, 0, text, -1, NULL, 0);
    if (nw <= 1) return -1;
    const size_t wbytes = (size_t)nw * sizeof(WCHAR);
    WCHAR* ws = (WCHAR*)yalloc(wbytes);
    if (!ws) return -1;
    if (MultiByteToWideChar(CP_ACP, 0, text, -1, ws, nw) <= 0) {
        yfree(ws, wbytes);
        return -1;
    }
    const int len = nw - 1;

    HDC hdc = g_gdi.CreateCompatibleDC(NULL);
    if (!hdc) { yfree(ws, wbytes); return -1; }

    LOGFONTW lf;
    memset(&lf, 0, sizeof(lf));
    lf.lfHeight  = -font_h;
    lf.lfWeight  = 700;                 /* FW_BOLD：小字在复杂背景上才看得清 */
    lf.lfCharSet = DEFAULT_CHARSET;
    lf.lfQuality = 4;                   /* ANTIALIASED_QUALITY：灰度抗锯齿 */
    /* 字体名用 ASCII 写死：源文件是 GBK，宽字符串里塞中文要赌编译器执行字符集 */
    {
        const char* nm = "Microsoft YaHei";
        int i = 0;
        for (; nm[i] && i < 31; i++) lf.lfFaceName[i] = (WCHAR)nm[i];
        lf.lfFaceName[i] = 0;
    }
    HFONT hf = g_gdi.CreateFontIndirectW(&lf);
    if (!hf) { g_gdi.DeleteDC(hdc); yfree(ws, wbytes); return -1; }
    HGDIOBJ oldf = g_gdi.SelectObject(hdc, hf);

    SIZE sz;
    sz.cx = 0; sz.cy = 0;
    g_gdi.GetTextExtentPoint32W(hdc, ws, len, &sz);
    int tw = sz.cx + 4;
    int th = sz.cy + 4;
    if (tw <= 4 || th <= 4 || tw > 4096 || th > 256) {
        g_gdi.SelectObject(hdc, oldf);
        g_gdi.DeleteObject(hf);
        g_gdi.DeleteDC(hdc);
        yfree(ws, wbytes);
        return -1;
    }

    BITMAPINFO bmi;
    memset(&bmi, 0, sizeof(bmi));
    bmi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth       = tw;
    bmi.bmiHeader.biHeight      = -th;      /* 负值 = top-down，第 0 行是顶部 */
    bmi.bmiHeader.biPlanes      = 1;
    bmi.bmiHeader.biBitCount    = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void* bits = NULL;
    HBITMAP hbm = g_gdi.CreateDIBSection(hdc, &bmi, 0 /*DIB_RGB_COLORS*/, &bits, NULL, 0);
    if (!hbm || !bits) {
        g_gdi.SelectObject(hdc, oldf);
        g_gdi.DeleteObject(hf);
        g_gdi.DeleteDC(hdc);
        yfree(ws, wbytes);
        return -1;
    }
    memset(bits, 0, (size_t)tw * (size_t)th * 4);
    HGDIOBJ oldb = g_gdi.SelectObject(hdc, hbm);
    g_gdi.SetBkColor(hdc, RGB(0, 0, 0));
    g_gdi.SetBkMode(hdc, 2 /*OPAQUE*/);
    g_gdi.SetTextColor(hdc, RGB(255, 255, 255));
    g_gdi.TextOutW(hdc, 2, 2, ws, len);

    unsigned char* m = (unsigned char*)yalloc((size_t)tw * (size_t)th);
    if (m) {
        for (int y = 0; y < th; y++) {
            const unsigned char* p = (const unsigned char*)bits + (size_t)y * (size_t)tw * 4;
            unsigned char* q = m + (size_t)y * (size_t)tw;
            for (int x = 0; x < tw; x++) {
                int v = ((int)p[0] + (int)p[1] + (int)p[2]) / 3;   /* 灰度抗锯齿下三通道相等 */
                q[x] = (unsigned char)(v > 255 ? 255 : v);
                p += 4;
            }
        }
    }

    g_gdi.SelectObject(hdc, oldb);
    g_gdi.DeleteObject(hbm);
    g_gdi.SelectObject(hdc, oldf);
    g_gdi.DeleteObject(hf);
    g_gdi.DeleteDC(hdc);
    yfree(ws, wbytes);

    if (!m) return -1;
    *out_mask = m; *out_w = tw; *out_h = th;
    return 0;
}

/* 画一条标签：类别色底 + 反色文字。位置优先放框上方，放不下就压在框内侧顶部。 */
static void draw_label(unsigned char* img, int w, int h,
                       int x1, int y1, const unsigned char* c,
                       int cls, const char* label, float score, const YDrawOpt* o)
{
    char buf[160];
    if (label && label[0]) {
        if (o->show_score) sprintf(buf, "%s %.2f", label, (double)score);
        else               sprintf(buf, "%s", label);
    } else {
        /* 没有类名也不能画个空白条：至少把类别编号标出来，用户还能对得上 */
        if (o->show_score) sprintf(buf, "#%d %.2f", cls, (double)score);
        else               sprintf(buf, "#%d", cls);
    }

    unsigned char* mask = NULL;
    int mw = 0, mh = 0;
    if (text_mask(buf, o->font_h, &mask, &mw, &mh) != 0) return;   /* 画不出就别画 */
    if (!mask || mw <= 0 || mh <= 0) { if (mask) yfree(mask, (size_t)mw * mh); return; }

    const int pad = 2;
    const int bw = mw + pad * 2;
    const int bh = mh + pad * 2;
    int bx = x1;
    int by = y1 - bh;
    if (by < 0) by = y1 + 1;                 /* 顶部放不下 -> 压在框内 */
    if (bx + bw > w) bx = w - bw;
    if (bx < 0) bx = 0;
    if (by + bh > h) by = h - bh;
    if (by < 0) by = 0;

    fill_rect(img, w, h, bx, by, bx + bw - 1, by + bh - 1, c);

    /* 文字颜色按底色亮度选黑/白：绿、黄这类亮色底上白字会看不见 */
    int lum = ((int)c[0] * 299 + (int)c[1] * 587 + (int)c[2] * 114) / 1000;
    unsigned char tc[3];
    tc[0] = tc[1] = tc[2] = (lum > 150) ? (unsigned char)0 : (unsigned char)255;

    for (int y = 0; y < mh; y++) {
        for (int x = 0; x < mw; x++) {
            int a = mask[(size_t)y * mw + x];
            if (a) blend_px(img, w, h, bx + pad + x, by + pad + y, tc, a);
        }
    }
    yfree(mask, (size_t)mw * mh);
}

/* ---------------- 输出：按扩展名 ---------------- */

static int ext_is(const char* path, const char* ext)
{
    const char* dot = strrchr(path, '.');
    if (!dot) return 0;
    const char* a = dot + 1;
    const char* b = ext;
    for (; *a && *b; a++, b++) {
        char ca = *a; if (ca >= 'A' && ca <= 'Z') ca = (char)(ca + 32);
        if (ca != *b) return 0;
    }
    return (*a == 0 && *b == 0);
}

/* 写文件回调：把 stb 产出的字节直接 fwrite 出去。
 * 不用 stb 自带的 stbi_write_xxx(文件名) 版本，就是为了避免 fopen_s（见上方注释）。 */
static void ydraw_wfunc(void* context, void* data, int size)
{
    FILE* f = (FILE*)context;
    if (f && data && size > 0) fwrite(data, 1, (size_t)size, f);
}

static int write_rgb_file(const char* path, const unsigned char* rgb,
                          int w, int h, int quality)
{
    const int is_jpg = ext_is(path, "jpg") || ext_is(path, "jpeg");
    const int is_png = ext_is(path, "png");
    const int is_bmp = ext_is(path, "bmp");
    if (!is_jpg && !is_png && !is_bmp) {
        yerr_set("绘制：不支持的输出格式（只认 .jpg / .png / .bmp），请改扩展名后重试");
        return -1;
    }

    FILE* f = fopen(path, "wb");
    if (!f) { yerr_set("绘制：无法创建输出文件（%s）", path); return -1; }

    int ok;
    if (is_jpg) {
        int q = quality < 1 ? 1 : (quality > 100 ? 100 : quality);
        ok = stbi_write_jpg_to_func(ydraw_wfunc, f, w, h, 3, rgb, q);
    } else if (is_png) {
        ok = stbi_write_png_to_func(ydraw_wfunc, f, w, h, 3, rgb, w * 3);
    } else {
        ok = stbi_write_bmp_to_func(ydraw_wfunc, f, w, h, 3, rgb);
    }
    fclose(f);

    if (!ok) { yerr_set("绘制：写文件失败（%s）", path); return -1; }
    return 0;
}

/* ---------------- 主入口 ---------------- */

YAPI int ydraw_annotate(const char* src_path, const YDrawItem* items, int n,
                        const char* dst_path, const YDrawOpt* opt)
{
    YDrawOpt o;
    ydraw_opt_init(&o);
    if (opt) o = *opt;

    if (!src_path || !src_path[0]) { yerr_set("绘制：源图片路径为空"); return -1; }
    if (!dst_path || !dst_path[0]) { yerr_set("绘制：输出图片路径为空"); return -1; }
    if (n < 0) n = 0;
    if (n > 0 && !items) { yerr_set("绘制：结果数组为空"); return -1; }
    if (o.line_w < 1) o.line_w = 1;
    if (o.line_w > 8) o.line_w = 8;
    if (o.font_h < 0) o.font_h = 0;
    if (o.font_h > 72) o.font_h = 72;
    if (!(o.mask_alpha > 0.0f)) o.mask_alpha = 0.0f;
    if (o.mask_alpha > 1.0f) o.mask_alpha = 1.0f;

    YImage im;
    yimg_init(&im);
    if (yimg_load_file(src_path, &im) != YOK) {
        yerr_set("绘制：读取源图片失败（%s）", ylast_error());
        return -1;
    }
    if (im.w <= 0 || im.h <= 0 || !im.data) {
        yimg_free(&im);
        yerr_set("绘制：源图片内容为空");
        return -1;
    }

    const int w = im.w, h = im.h;
    const size_t n3 = (size_t)w * (size_t)h * 3;
    unsigned char* rgb = (unsigned char*)yalloc(n3);
    if (!rgb) {
        yimg_free(&im);
        yerr_set("绘制：内存不足（需要 %d x %d x 3 字节）", w, h);
        return -1;
    }

    /* 统一到 RGB 三通道紧凑缓冲：灰度扩展三份，4 通道取前三个 */
    if (im.c == 1) {
        for (size_t i = 0; i < (size_t)w * h; i++) {
            unsigned char v = im.data[i];
            rgb[i * 3 + 0] = v; rgb[i * 3 + 1] = v; rgb[i * 3 + 2] = v;
        }
    } else if (im.c >= 3) {
        for (size_t i = 0; i < (size_t)w * h; i++) {
            const unsigned char* s = im.data + i * (size_t)im.c;
            rgb[i * 3 + 0] = s[0]; rgb[i * 3 + 1] = s[1]; rgb[i * 3 + 2] = s[2];
        }
    } else {
        yfree(rgb, n3);
        yimg_free(&im);
        yerr_set("绘制：源图片通道数异常（%d）", im.c);
        return -1;
    }
    yimg_free(&im);

    unsigned char col[3];
    for (int i = 0; i < n; i++) {
        const YDrawItem* it = items + i;
        ydraw_color(it->cls, col);

        if (it->mask && it->mw > 0 && it->mh > 0 && o.mask_alpha > 0.0f)
            draw_mask(rgb, w, h, it->mask, it->mw, it->mh, col, o.mask_alpha);

        stroke_rect(rgb, w, h, it->x1, it->y1, it->x2, it->y2, col, o.line_w);

        if (o.font_h > 0)
            draw_label(rgb, w, h, it->x1, it->y1, col,
                       it->cls, it->label, it->score, &o);
    }

    int rc = write_rgb_file(dst_path, rgb, w, h, o.quality);
    yfree(rgb, n3);
    if (rc != 0) {
        if (!ylast_error() || !ylast_error()[0])
            yerr_set("绘制：写文件失败（%s）", dst_path);
        return -1;
    }
    return n;
}

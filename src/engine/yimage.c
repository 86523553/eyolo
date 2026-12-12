/*
 * yimage.c -- 图像解码 + letterbox + 归一化
 *
 * 关键点：
 *   1. stb_image 的堆分配全部转到 ymem，避免两套堆
 *   2. letterbox 用「等比缩放 + 居中灰底(114)」，与 ultralytics 训练时一致
 *   3. 归一化直接产出 CHW，省掉一次转置遍历（写入时按 channel-major 定位）
 *   4. 双线性插值手写，保证边界处理与 Python 侧一致（stb 的 resize 语义不同）
 */
#include "yimage.h"
#include "ymem.h"
#include "ythread.h"      /* C5：预处理按行并行 */

/* C5b：最近一次「解码」「预处理」的耗时（微秒）。
 * 用模块级静态量而不是往 YImage 里塞字段 —— YImage 是对外结构，
 * 加字段要动接口；而且这两个数本来就是「上一次调用」的语义。 */
static YInt64 s_img_load_us = 0;

static YInt64 s_img_pre_us  = 0;

/* C5c：上次解码走的是哪条路（"stb 全分辨率" / "WIC 降采样 1/4 ..."）。
   光看耗时分不清「降采样没生效」和「生效了但计时没跟上」，必须把路径说出来。 */
static char   s_img_load_note[96] = "未知";

YAPI YInt64 yimg_last_load_us(void) { return s_img_load_us; }

YAPI YInt64 yimg_last_pre_us(void)  { return s_img_pre_us; }

YAPI const char* yimg_last_load_note(void) { return s_img_load_note; }

#include <string.h>
#include <stdio.h>
#include <stdlib.h>       /* getenv：YOLO_NO_WIC 开关 */
#include "ywic.h"         /* C5c：WIC DCT 域降采样 */

/* ---------- stb_image 配置：JPEG/PNG/BMP，走我们的内存分配器 ----------
 * F5：补回 BMP。原来只开了 JPEG/PNG，于是「视觉_保存图片」写出来的 24 位 BMP
 * 库自己读不回来 —— 能写不能读，功能自相矛盾。BMP 解码器很小，且只有探测到
 * 文件头 BM 时才会进入，对 jpg/png 路径零影响。 */
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_MALLOC(sz)        yalloc(sz)
#define STBI_REALLOC(p, sz)    yrealloc(p, sz)
#define STBI_FREE(p)           yfree(p, 0)
#define STBI_FAILURE_USERMSG
/* 关键：stb 默认用 __declspec(thread) 存"失败原因/翻转标志"。静态链接进易语言程序后
 * 这些变量会并入宿主 exe 的 .tls 段，退出时由易语言的 CRT 清理 → 实测退出码 0xC0000005。
 * 关掉线程局部，改成普通静态变量（本库用法不会并发设置这些开关）。 */
#define STBI_NO_THREAD_LOCALS

#include "upstream/stb_image.h"

void yimg_init(YImage* im)
{
    if (!im) return;
    im->w = im->h = im->c = 0;
    im->data = NULL;
}

void yimg_free(YImage* im)
{
    if (!im) return;
    if (im->data) {
        yfree(im->data, (size_t)im->w * im->h * im->c);
        im->data = NULL;
    }
    im->w = im->h = im->c = 0;
}

static YStatus yimg_load_memory_impl(const void* bytes, size_t size, YImage* im)
{
    if (!bytes || !size || !im) return YERR_INVALID_ARG;
    yimg_init(im);

    int w = 0, h = 0, n = 0;
    /* 强制 3 通道：YOLO 统一按 RGB 处理，灰度/带 alpha 的图这里一并转换 */
    unsigned char* p = stbi_load_from_memory((const stbi_uc*)bytes, (int)size, &w, &h, &n, 3);
    if (!p) {
        yerr_set("图像解码失败：%s", stbi_failure_reason());
        return YERR_PARSE_FAILED;
    }
    if (w <= 0 || h <= 0) {
        stbi_image_free(p);
        yerr_set("图像尺寸非法：%dx%d", w, h);
        return YERR_PARSE_FAILED;
    }

    im->w = w; im->h = h; im->c = 3; im->data = p;
    return YOK;
}

static YStatus yimg_load_file_impl(const char* path, YImage* im)
{
    if (!path || !im) return YERR_INVALID_ARG;

    /* 用 CreateFile 读全程，不依赖 CRT 的 FILE* */
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        yerr_set("打开图像失败（错误码 %lu）", (unsigned long)GetLastError());
        return YERR_INVALID_ARG;
    }

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart <= 0 || sz.QuadPart > (64LL << 20)) {
        CloseHandle(h);
        yerr_set("图像文件大小异常");
        return YERR_INVALID_ARG;
    }

    void* buf = yalloc((size_t)sz.QuadPart);
    if (!buf) { CloseHandle(h); return YERR_OUT_OF_MEMORY; }

    DWORD read = 0;
    BOOL ok = ReadFile(h, buf, (DWORD)sz.QuadPart, &read, NULL);
    CloseHandle(h);
    if (!ok || read != (DWORD)sz.QuadPart) {
        yfree(buf, (size_t)sz.QuadPart);
        yerr_set("读取图像数据不完整");
        return YERR_INVALID_ARG;
    }

    YStatus st = yimg_load_memory(buf, (size_t)sz.QuadPart, im);
    yfree(buf, (size_t)sz.QuadPart);
    return st;
}

/* ============ F4：原始像素（带行距）→ 引擎内部 RGB 紧凑缓冲 ============ */

/*
 * 每像素字节数推断。纯函数、无分配，才能被人造数据穷举边界。
 *
 * 关键：字节数由【行距】决定，长度只用来校验，**不参与降级猜测**。
 * 早期写法是"先试 4bpp，长度不够再试 3bpp"，单元测试 9e 直接把它否了：
 * 一段 stride=1952 的 32 位相机帧少 1 个字节，就会落进 3bpp 分支
 * （1952 >= 3*480 且 3bpp 所需长度更小，条件成立），于是整幅图被当成 24 位读，
 * 每行少读 512 字节 → 图像逐行斜切。不报错、不崩溃、框看着还在，实际全歪。
 * 所以：长度不够就是"数据不足"，必须报错，绝不在两种字节数之间猜。
 *
 * 返回 0 表示"参数不匹配"，调用方必须报错。
 */
int yimg_pick_bpp(int w, int h, int* stride, size_t nb)
{
    size_t row4, row3, need;
    int s;

    if (w <= 0 || h <= 0 || !stride || nb == 0) return 0;

    row4 = (size_t)w * 4u;
    row3 = (size_t)w * 3u;
    s = *stride;

    if (s <= 0) {
        /* 未报行距：按总长度反推紧凑布局。
           这里同样是"先看长度能不能装下 4 字节/像素"，但因为 stride 由本函数
           回填成对应值，不存在"用别的字节数去读用户缓冲"的错位风险。 */
        if (nb >= (size_t)w * (size_t)h * 4u) { *stride = (int)row4; return 4; }
        if (nb >= (size_t)w * (size_t)h * 3u) { *stride = (int)row3; return 3; }
        return 0;
    }

    if ((size_t)s < row3) return 0;      /* 连 24 位一行都装不下，一定是填错了 */

    if ((size_t)s < row4) {
        /*
         * 行距说是 24 位，但长度够 32 位的最后一行 → 自相矛盾。
         * 典型场景：用户手里是 32 位 BGRA，行距却填成 宽×4 - 4。
         * 按 24 位读会得到逐行斜切的图，不报错但框全歪 → 宁可报错，不猜。
         * 真正的 24 位帧不会命中：长度 = (h-1)*s + 3w < (h-1)*s + 4w。
         */
        if (nb >= (size_t)(h - 1) * (size_t)s + row4) return 0;
        need = (size_t)(h - 1) * (size_t)s + row3;
        return (nb >= need) ? 3 : 0;
    }

    /* 行距 >= 4w 只能是 32 位（24 位帧不会有这么大的行距；真有也区分不出来，
       当 32 位是唯一合理默认）。 */
    need = (size_t)(h - 1) * (size_t)s + row4;
    return (nb >= need) ? 4 : 0;
}

/*
 * 输入字节序按 Windows DIB / 相机 SDK 的惯例：4 字节 = B,G,R,A；3 字节 = B,G,R。
 * 输出一律 RGB（与 conv_rows_fn 的约定一致），c = 3。
 * 四条硬规则：
 *   1. stride < 一行所需 → 报错（说明用户把行距填小了，继续按 stride 走会读到错行）
 *   2. nb 不够读完最后一行 → 报错（越界读不崩，只会出垃圾检测框，极难定位）
 *   3. 最后一行允许不带行尾 padding（有些 SDK 的最后一帧是「截断」的）
 *   4. 通道序必须在这里换成 RGB：相机 24 位帧是 BGR，引擎内部是 RGB，
 *      不换就是 R/B 反读 —— 不崩不报错，只能靠对拍才能发现
 */
static YStatus yimg_raw_to_rgb_impl(const unsigned char* px, int w, int h, int bpp,
                                    int stride, size_t nb, YImage* out)
{
    if (!px || !out) {
        yerr_set("位图参数无效：像素指针为空");
        return YERR_INVALID_ARG;
    }
    if (w <= 0 || h <= 0) {
        yerr_set("位图宽高非法：%dx%d", w, h);
        return YERR_INVALID_ARG;
    }
    if (bpp != 3 && bpp != 4) {
        yerr_set("位图每像素字节数只支持 3（BGR）或 4（BGRA），收到 %d", bpp);
        return YERR_INVALID_ARG;
    }

    const size_t row = (size_t)w * (size_t)bpp;
    if (stride <= 0) stride = (int)row;
    if ((size_t)stride < row) {
        yerr_set("扫描行距 %d 小于一行所需 %u 字节（宽 %d x 每像素 %d 字节）",
                 stride, (unsigned)row, w, bpp);
        return YERR_INVALID_ARG;
    }
    const size_t need = (size_t)(h - 1) * (size_t)stride + row;
    if (nb > 0 && nb < need) {
        yerr_set("位图像素数据不足：宽 %d 高 %d 每像素 %d 字节、行距 %d，"
                 "至少需要 %u 字节，实际 %u 字节",
                 w, h, bpp, stride, (unsigned)need, (unsigned)nb);
        return YERR_INVALID_ARG;
    }

    yimg_init(out);
    /* 输出恒为 RGB 3 字节：32 位输入的 alpha 与行距 padding 在这里一起被丢掉，
       顺带省掉旧实现「先拷 w*h*4、再整图 BGRA->RGB」那一遍读写。 */
    unsigned char* dst = (unsigned char*)yalloc((size_t)w * (size_t)h * 3);
    if (!dst) {
        yerr_set("位图缓冲分配失败（%d x %d x 3 字节）", w, h);
        return YERR_OUT_OF_MEMORY;
    }

    {
        const int sbpp = bpp;
        int y;
        for (y = 0; y < h; y++) {
            const unsigned char* s = px + (size_t)y * (size_t)stride;
            unsigned char*       d = dst + (size_t)y * (size_t)w * 3;
            int x;
            if (sbpp == 4) {
                for (x = 0; x < w; x++) {
                    /* 源 B,G,R,A -> 目标 R,G,B */
                    d[x * 3 + 0] = s[x * 4 + 2];
                    d[x * 3 + 1] = s[x * 4 + 1];
                    d[x * 3 + 2] = s[x * 4 + 0];
                }
            } else {
                for (x = 0; x < w; x++) {
                    /* 源 B,G,R -> 目标 R,G,B */
                    d[x * 3 + 0] = s[x * 3 + 2];
                    d[x * 3 + 1] = s[x * 3 + 1];
                    d[x * 3 + 2] = s[x * 3 + 0];
                }
            }
        }
    }

    out->w = w; out->h = h; out->c = 3; out->data = dst;
    return YOK;
}

YStatus yimg_raw_to_rgb(const unsigned char* px, int w, int h, int bpp,
                        int stride, size_t nb, YImage* out)
{
    return yimg_raw_to_rgb_impl(px, w, h, bpp, stride, nb, out);
}
/* ---------- 双线性缩放 ---------- */

/*
 * 把 src 缩放成 dst（都是 RGB 紧凑排列）。
 * 采用「像素中心对齐」的坐标映射：src_x = (dx + 0.5) * sw / dw - 0.5，
 * 与 OpenCV INTER_LINEAR 一致；这是 YOLO 预处理的标准做法。
 */
/*
 * 列索引/权重表：x 方向的 (x0, x1, wx) 与行无关，原来每个像素都重算一次
 * 浮点乘除 + 两次分支（640x640 每帧约 41 万次），实测是预处理的主要开销。
 * 这里先建表，内层循环只做查表 + 3 次乘加。
 *
 * 数值必须与旧实现逐位一致：wx 仍按 (x+0.5)*fx-0.5 计算，只是提前算好。
 */
/* ---- C5：预处理四段的并行 worker ----
 * 全部按「行」切块，每块只写自己的输出行，无跨行依赖。
 * 上一版整段单线程：4K BGRA 输入预处理实测 9.33 ms，其中 BGRA->RGB 一段
 * 就占约 6.6 ms（同尺寸 3 通道只有 2.68 ms，差值就是它）。 */

/* 1) 32 位 BGRA -> 24 位 RGB（按源行切） */
typedef struct {
    const unsigned char* src;
    unsigned char*       dst;
    int                  w;
} ConvRows;

static void conv_rows_fn(void* p, int begin, int end)
{
    ConvRows* k = (ConvRows*)p;
    int y;
    for (y = begin; y < end; y++) {
        const unsigned char* s = k->src + (size_t)y * k->w * 4;
        unsigned char*       d = k->dst + (size_t)y * k->w * 3;
        int x;
        for (x = 0; x < k->w; x++) {
            /* 源字节序 B,G,R,A（易语言位图/摄像头 DIB）；引擎内部一律 RGB */
            d[x * 3 + 0] = s[x * 4 + 2];
            d[x * 3 + 1] = s[x * 4 + 1];
            d[x * 3 + 2] = s[x * 4 + 0];
        }
    }
}

/* 2) 双线性 resize（按输出行切） */
typedef struct {
    const unsigned char* src;
    unsigned char*       dst;
    int                  sw, sh, dw;
    float                fy;
    const int*           tx0;
    const int*           tx1;
    const float*         twx;
} ResizeRows;

static void resize_rows_fn(void* p, int begin, int end)
{
    ResizeRows* k = (ResizeRows*)p;
    int y;
    for (y = begin; y < end; y++) {
        float sy = (y + 0.5f) * k->fy - 0.5f;
        int y0, y1, x;
        float wy;
        const unsigned char *row0, *row1;
        unsigned char* drow;
        if (sy < 0) sy = 0;
        y0 = (int)sy;
        y1 = (y0 + 1 < k->sh) ? y0 + 1 : k->sh - 1;
        wy = sy - (float)y0;

        row0 = k->src + (size_t)y0 * k->sw * 3;
        row1 = k->src + (size_t)y1 * k->sw * 3;
        drow = k->dst + (size_t)y * k->dw * 3;

        for (x = 0; x < k->dw; x++) {
            const int x0 = k->tx0[x], x1 = k->tx1[x];
            const float wx = k->twx[x];
            const unsigned char* p00 = row0 + x0 * 3;
            const unsigned char* p01 = row0 + x1 * 3;
            const unsigned char* p10 = row1 + x0 * 3;
            const unsigned char* p11 = row1 + x1 * 3;
            unsigned char* d = drow + x * 3;
            int c;
            for (c = 0; c < 3; c++) {
                float v0 = p00[c] + (p01[c] - p00[c]) * wx;
                float v1 = p10[c] + (p11[c] - p10[c]) * wx;
                float v = v0 + (v1 - v0) * wy;
                /* 四舍五入，与 OpenCV 的 saturate_cast 行为最接近 */
                int iv = (int)(v + 0.5f);
                if (iv < 0) iv = 0;
                if (iv > 255) iv = 255;
                d[c] = (unsigned char)iv;
            }
        }
    }
}

/* 3) CHW 灰底填充：三个平面各自连续，摊平成 in_h*3 个任务 */
typedef struct {
    float* chw;
    int    plane;
    int    plane_w;
    int    rows;
    float  pad_v;
} PadRows;

static void pad_rows_fn(void* p, int begin, int end)
{
    PadRows* k = (PadRows*)p;
    int t;
    for (t = begin; t < end; t++) {
        int pl = t / k->rows;
        int r  = t - pl * k->rows;
        float* d = k->chw + (size_t)pl * k->plane + (size_t)r * k->plane_w;
        int i;
        for (i = 0; i < k->plane_w; i++) d[i] = k->pad_v;
    }
}

/* 4) 缩放结果写进 CHW（按缩放后行切） */
typedef struct {
    const unsigned char* tmp;
    float*               chw;
    const float*         lut;
    int                  nw;
    int                  dx0, dy0;
    int                  in_w, plane;
} ChwRows;

static void chw_rows_fn(void* p, int begin, int end)
{
    ChwRows* k = (ChwRows*)p;
    int y;
    for (y = begin; y < end; y++) {
        const unsigned char* row = k->tmp + (size_t)y * k->nw * 3;
        const int dy = y + k->dy0;
        int x;
        for (x = 0; x < k->nw; x++) {
            const int dx = x + k->dx0;
            const size_t o = (size_t)dy * k->in_w + dx;
            k->chw[o]                = k->lut[row[x * 3 + 0]];
            k->chw[k->plane + o]     = k->lut[row[x * 3 + 1]];
            k->chw[2 * k->plane + o] = k->lut[row[x * 3 + 2]];
        }
    }
}

/* 串行版双线性缩放：保留下来给 yimg_to_chw 的单线程回退路径和对照用。
 * 并行版见 resize_rows_fn（C5 起默认走并行）。 */
static void resize_bilinear_rgb(const unsigned char* src, int sw, int sh,
                                unsigned char* dst, int dw, int dh)
{
    const float fx = (float)sw / (float)dw;
    const float fy = (float)sh / (float)dh;
    int*   tx0;
    int*   tx1;
    float* twx;
    int x, y;

    tx0 = (int*)yalloc((size_t)dw * sizeof(int) * 2 + (size_t)dw * sizeof(float));
    if (!tx0) return;
    tx1 = tx0 + dw;
    twx = (float*)(tx1 + dw);

    for (x = 0; x < dw; x++) {
        float sx = (x + 0.5f) * fx - 0.5f;
        int x0;
        if (sx < 0) sx = 0;
        x0 = (int)sx;
        tx0[x] = x0;
        tx1[x] = (x0 + 1 < sw) ? x0 + 1 : sw - 1;
        twx[x] = sx - (float)x0;
    }
    for (y = 0; y < dh; y++) {
        float sy = (y + 0.5f) * fy - 0.5f;
        int y0, y1, c;
        float wy;
        const unsigned char *row0, *row1;
        unsigned char* drow;
        if (sy < 0) sy = 0;
        y0 = (int)sy;
        y1 = (y0 + 1 < sh) ? y0 + 1 : sh - 1;
        wy = sy - (float)y0;
        row0 = src + (size_t)y0 * sw * 3;
        row1 = src + (size_t)y1 * sw * 3;
        drow = dst + (size_t)y * dw * 3;
        for (x = 0; x < dw; x++) {
            const int x0 = tx0[x], x1 = tx1[x];
            const float wx = twx[x];
            const unsigned char* p00 = row0 + x0 * 3;
            const unsigned char* p01 = row0 + x1 * 3;
            const unsigned char* p10 = row1 + x0 * 3;
            const unsigned char* p11 = row1 + x1 * 3;
            unsigned char* d = drow + x * 3;
            for (c = 0; c < 3; c++) {
                float v0 = p00[c] + (p01[c] - p00[c]) * wx;
                float v1 = p10[c] + (p11[c] - p10[c]) * wx;
                float v = v0 + (v1 - v0) * wy;
                int iv = (int)(v + 0.5f);
                if (iv < 0) iv = 0;
                if (iv > 255) iv = 255;
                d[c] = (unsigned char)iv;
            }
        }
    }
    yfree(tx0, (size_t)dw * sizeof(int) * 2 + (size_t)dw * sizeof(float));
}

static YStatus yimg_to_chw_impl(const YImage* im, int in_w, int in_h, float* chw, YLetterbox* lb)
{
    if (!im || !im->data || !chw || !lb) return YERR_INVALID_ARG;
    if (in_w <= 0 || in_h <= 0) return YERR_INVALID_ARG;

    /* 等比缩放比例：取能完整放下的那一维 */
    float s = (float)in_w / (float)im->w;
    float sy = (float)in_h / (float)im->h;
    if (sy < s) s = sy;

    int nw = (int)(im->w * s + 0.5f);
    int nh = (int)(im->h * s + 0.5f);
    if (nw < 1) nw = 1;
    if (nh < 1) nh = 1;
    if (nw > in_w) nw = in_w;
    if (nh > in_h) nh = in_h;

    const int padx = (in_w - nw) / 2;
    const int pady = (in_h - nh) / 2;

    /* 先缩放到临时缓冲，再贴到画布。
     * 引擎内部像素一律 RGB 3 字节；易语言「读取图片」给的是 32 位 BGRA。
     * 不转换的话 resize 会按 3 字节步长去读 4 字节数据，得到错位花屏，
     * 表现为「识别位图数据」永远 0 个结果。 */
    unsigned char* conv = NULL;
    const unsigned char* src = im->data;
    if (im->c == 4) {
        size_t np = (size_t)im->w * (size_t)im->h;
        ConvRows ck;
        conv = (unsigned char*)yalloc(np * 3);
        if (!conv) return YERR_OUT_OF_MEMORY;
        /* C5：按行并行。4K BGRA 下这段约 6.6 ms，是除解码外最贵的一步。 */
        ck.src = im->data; ck.dst = conv; ck.w = im->w;
        yparallel_for(im->h, 16, conv_rows_fn, &ck);
        src = conv;
    }
    unsigned char* tmp = (unsigned char*)yalloc((size_t)nw * nh * 3);
    if (!tmp) { if (conv) yfree(conv, (size_t)im->w * (size_t)im->h * 3); return YERR_OUT_OF_MEMORY; }
    {
        /* C5：缩放按输出行并行；平移量表在并行前一次算好，worker 只读。 */
        const float fx = (float)im->w / (float)nw;
        const float fy = (float)im->h / (float)nh;
        size_t tsz = (size_t)nw * sizeof(int) * 2 + (size_t)nw * sizeof(float);
        int* tx0 = (int*)yalloc(tsz);
        if (tx0) {
            int*   tx1 = tx0 + nw;
            float* twx = (float*)(tx1 + nw);
            ResizeRows rk;
            int x;
            for (x = 0; x < nw; x++) {
                float sx = (x + 0.5f) * fx - 0.5f;
                int x0;
                if (sx < 0) sx = 0;
                x0 = (int)sx;
                tx0[x] = x0;
                tx1[x] = (x0 + 1 < im->w) ? x0 + 1 : im->w - 1;
                twx[x] = sx - (float)x0;
            }
            rk.fy = fy; rk.tx0 = tx0; rk.tx1 = tx1; rk.twx = twx;
            rk.src = src; rk.dst = tmp;
            rk.sw = im->w; rk.sh = im->h; rk.dw = nw;
            yparallel_for(nh, 16, resize_rows_fn, &rk);
            yfree(tx0, tsz);
        } else {
            resize_bilinear_rgb(src, im->w, im->h, tmp, nw, nh);
        }
    }
    if (conv) yfree(conv, (size_t)im->w * (size_t)im->h * 3);

    /*
     * 直接按 CHW 写入，等价于「先填灰底再归一化」但少一遍遍历。
     * 灰色取 114/255（ultralytics 的默认 pad 值）。
     */
    /* 1/255 查表：直接 (float)v/255.0f 每像素一次浮点除法，实测占预处理 1/3。
       表由同一表达式生成，结果与除法逐位一致。 */
    static float s_lut[256];
    static int   s_lut_ready = 0;
    if (!s_lut_ready) {
        for (int i = 0; i < 256; i++) s_lut[i] = (float)i / 255.0f;
        s_lut_ready = 1;
    }
    const float pad_v = 114.0f / 255.0f;
    const int plane = in_w * in_h;
    {
        /* C5：640x640 要写 4.9 MB 灰底，按 平面×行 并行。 */
        PadRows pk;
        pk.chw = chw; pk.plane = plane; pk.plane_w = in_w; pk.rows = in_h; pk.pad_v = pad_v;
        yparallel_for(in_h * 3, 32, pad_rows_fn, &pk);
    }

    {
        ChwRows wk;
        wk.tmp = tmp; wk.chw = chw; wk.lut = s_lut;
        wk.nw = nw; wk.dx0 = padx; wk.dy0 = pady;
        wk.in_w = in_w; wk.plane = plane;
        yparallel_for(nh, 16, chw_rows_fn, &wk);
    }
    yfree(tmp, (size_t)nw * nh * 3);

    lb->scale = s;
    lb->pad_x = padx;
    lb->pad_y = pady;
    lb->in_w  = in_w;
    lb->in_h  = in_h;
    lb->src_w = im->w;
    lb->src_h = im->h;
    lb->dec_scale = 1.0f;   /* C5c：默认未降采样；走降采样时由 yimg_to_chw_scaled 覆盖 */
    return YOK;
}

/* ================= C5c：大图 DCT 域降采样 ================= */

/*
 * 选最大的降采样倍数，使降采样后的长边仍不小于模型输入长边。返回 1 = 不降采样。
 */
static int yimg_pick_scale(int w, int h, int in_w, int in_h)
{
    int lim = (in_w > in_h) ? in_w : in_h;
    int mx  = (w > h) ? w : h;
    if (lim <= 0 || mx <= 0) return 1;
    if (mx / 8 >= lim) return 8;
    if (mx / 4 >= lim) return 4;
    if (mx / 2 >= lim) return 2;
    return 1;
}

static YStatus yimg_load_memory_fit_impl(const void* bytes, size_t size, int in_w, int in_h,
                                          YImage* im, float* dec_scale, int* orig_w, int* orig_h)
{
    YStatus st;
    int w = 0, h = 0, comp = 0;
    int sc = 1;
    int try_wic = 0;

    if (dec_scale) *dec_scale = 1.0f;
    if (orig_w) *orig_w = 0;
    if (orig_h) *orig_h = 0;
    if (!bytes || !size || !im) return YERR_INVALID_ARG;

    /* 只有 JPEG 才有 DCT 域降采样：PNG/BMP 就算走 WIC 也要全量解码，省不了时间 */
    {
        const char* dis = getenv("YOLO_NO_WIC");
        int off = (dis && dis[0] == '1');
        if (!off && size >= 2) {
            const unsigned char* b = (const unsigned char*)bytes;
            if (b[0] == 0xFF && b[1] == 0xD8) {          /* JPEG SOI */
                /* 只读头拿尺寸，不做全量解码 —— 判断要不要降采样不该先付解码的钱 */
                if (stbi_info_from_memory((const stbi_uc*)bytes, (int)size, &w, &h, &comp)
                    && w > 0 && h > 0) {
                    sc = yimg_pick_scale(w, h, in_w, in_h);
                    if (sc > 1 && ywic_available()) try_wic = 1;
                }
            }
        }
    }

    if (try_wic) {
        YImage t;
        float ds = 1.0f;
        int ow = 0, oh = 0;
        yimg_init(&t);
        if (ywic_decode_jpeg(bytes, size, sc, &t, &ds, &ow, &oh) == YOK && t.data) {
            *im = t;
            if (dec_scale) *dec_scale = ds;
            if (orig_w) *orig_w = (ow > 0) ? ow : w;
            if (orig_h) *orig_h = (oh > 0) ? oh : h;
            sprintf(s_img_load_note, "WIC 降采样 1/%d（%dx%d，原图 %dx%d）",
                    sc, t.w, t.h, (ow > 0) ? ow : w, (oh > 0) ? oh : h);
            return YOK;
        }
        yimg_free(&t);
        /* WIC 失败就回退：加速没生效不能变成「读不出图」 */
    }

    st = yimg_load_memory(bytes, size, im);
    if (st == YOK) {
        if (dec_scale) *dec_scale = 1.0f;
        if (orig_w) *orig_w = im->w;
        if (orig_h) *orig_h = im->h;
    }
    return st;
}

/*
 * 公开包装：只负责计时。
 *
 * 计时必须包在这里而不是放在 impl 的某条分支上 —— WIC 降采样成功时根本不走
 * yimg_load_memory，若只在 stb 分支计时，「图片解码」会一直报上一次的陈旧值。
 * 实测就踩到了：4K 降采样后框和检出全对，性能统计却仍写 51.45 ms（那是前一步
 * 「视觉_读取图片」留下的），差点被误判成"加速没生效"。
 */
YStatus yimg_load_memory_fit(const void* bytes, size_t size, int in_w, int in_h,
                             YImage* im, float* dec_scale, int* orig_w, int* orig_h)
{
    YInt64 t = yqpc_ticks();
    YStatus st = yimg_load_memory_fit_impl(bytes, size, in_w, in_h, im, dec_scale, orig_w, orig_h);
    s_img_load_us = yqpc_us_since(t);
    return st;
}

YStatus yimg_to_chw_scaled(const YImage* im, int in_w, int in_h, float* chw,
                           YLetterbox* lb, float dec_scale, int src_w, int src_h)
{
    /* 计时不能漏：yimg_to_chw 的包装里除了转发还记了 s_img_pre_us，
       这里若直接调 impl 而不计时，「预处理」就会一直报上一次的陈旧值。 */
    YInt64 t = yqpc_ticks();
    YStatus st = yimg_to_chw_impl(im, in_w, in_h, chw, lb);
    s_img_pre_us = yqpc_us_since(t);
    if (st != YOK) return st;
    lb->dec_scale = (dec_scale > 0.0f) ? dec_scale : 1.0f;
    if (src_w > 0) lb->src_w = src_w;
    if (src_h > 0) lb->src_h = src_h;
    return YOK;
}

/* ---- C5b：公开包装，只负责计时 ---- */

YStatus yimg_load_memory(const void* bytes, size_t size, YImage* im)
{
    YInt64 t = yqpc_ticks();
    YStatus st = yimg_load_memory_impl(bytes, size, im);
    s_img_load_us = yqpc_us_since(t);
    strcpy(s_img_load_note, "stb 全分辨率");
    return st;
}

YStatus yimg_load_file(const char* path, YImage* im)
{
    YInt64 t = yqpc_ticks();
    YStatus st = yimg_load_file_impl(path, im);
    s_img_load_us = yqpc_us_since(t);
    return st;
}

YStatus yimg_to_chw(const YImage* im, int in_w, int in_h, float* chw, YLetterbox* lb)
{
    YInt64 t = yqpc_ticks();
    YStatus st = yimg_to_chw_impl(im, in_w, in_h, chw, lb);
    s_img_pre_us = yqpc_us_since(t);
    return st;
}

void yimg_unletterbox(float* xyxy, int n, const YLetterbox* lb)
{
    if (!xyxy || !lb) return;
    /* C5c：ds 是解码降采样比例。框坐标必须先还原到「送进 letterbox 的那张图」，
       再按 ds 放大回用户看到的原图坐标系，否则大图降采样后框会整体缩小。 */
    const float ds  = (lb->dec_scale > 0.0f) ? lb->dec_scale : 1.0f;
    const float inv = ((lb->scale > 0.0f) ? (1.0f / lb->scale) : 1.0f) * ds;

    for (int i = 0; i < n; i++) {
        float* b = xyxy + (size_t)i * 4;
        b[0] = (b[0] - (float)lb->pad_x) * inv;
        b[1] = (b[1] - (float)lb->pad_y) * inv;
        b[2] = (b[2] - (float)lb->pad_x) * inv;
        b[3] = (b[3] - (float)lb->pad_y) * inv;

        /* 裁到原图范围内 */
        if (b[0] < 0) b[0] = 0;
        if (b[1] < 0) b[1] = 0;
        if (b[2] > (float)lb->src_w) b[2] = (float)lb->src_w;
        if (b[3] > (float)lb->src_h) b[3] = (float)lb->src_h;
    }
}

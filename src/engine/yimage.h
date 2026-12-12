/*
 * yimage.h -- 图像载入与预处理（零外部依赖）
 *
 * 解码用 stb_image（公有领域，单头文件），内存分配全部转接到 ymem，
 * 避免引入第二套堆管理。
 */
#ifndef YOLO_YIMAGE_H
#define YOLO_YIMAGE_H

#include "ycommon.h"

/* RGB 三通道位图，data 紧凑排列，行优先 */
typedef struct YImage {
    int w, h, c;
    unsigned char* data;
} YImage;

YAPI void     yimg_init(YImage* im);
YAPI YStatus  yimg_load_memory(const void* bytes, size_t size, YImage* im);
YAPI YStatus  yimg_load_file(const char* path, YImage* im);

/*
 * C5c：按模型输入尺寸自动决定要不要走 WIC 的 DCT 域降采样。
 *
 * bytes,size    图片字节流（文件读进来的、或易语言给的字节集，两条路径都覆盖）
 * in_w,in_h     模型输入尺寸（用来判断「降到多少不算过度」）
 * im            输出图像（可能是降采样后的尺寸！）
 * dec_scale     出参：原图边长 / 输出边长的真实比例（1.0 = 未降采样）
 * orig_w/orig_h 出参：文件的原始全分辨率尺寸（降采样后依然要给，坐标靠它 clamp）
 *
 * 选档规则：取最大的降采样倍数，使【降采样后的长边仍不小于模型输入长边】。
 *   3840x2160 -> 640：1/4（960x540，长边 960 >= 640）
 *   1920x1080 -> 640：1/2（960x540）
 *    480x270  -> 640：不降（长边已经小于 640，降了只会更差）
 * 这样 letterbox 永远是在缩小，不会出现「先降采样再放大」的二次插值。
 *
 * 只有 JPEG 有 DCT 域降采样；PNG/BMP 走 WIC 也要全量解码，省不了时间，一律回退 stb。
 * WIC 不可用或解码失败时**静默回退 stb**：加速没生效绝不能让图片读不出来。
 * 环境变量 YOLO_NO_WIC=1 可强制关闭（排查问题时用）。
 */
YAPI YStatus  yimg_load_memory_fit(const void* bytes, size_t size, int in_w, int in_h,
                                   YImage* im, float* dec_scale, int* orig_w, int* orig_h);
/*
 * F4：原始像素（带行距 padding）+ 通道序 → 引擎内部 RGB 紧凑缓冲。
 *
 * 两件事一起做，因为都是「相机帧直接喂进模型」必须过的关：
 *   1. 行距规整：工业相机（DirectShow / Basler / 海康）抓到的帧，行首常按 4 字节
 *      对齐，或 SDK 在行尾留复用余量，于是「每行字节数 stride」大于 宽×每像素字节数。
 *      易语言没有指针，用户手里只有一整个字节集 + SDK 告诉他的 stride。
 *   2. 通道序统一：Windows DIB / 相机 SDK 的原始字节序是 BGR(A)，
 *      而引擎内部一律 RGB（与 yimage.c 的 conv_rows_fn 注释一致）。
 *      不在这里换，下游就会把 R/B 当反了读 —— 不崩不报错，只是结果悄悄变差。
 *
 * px      原始像素首地址
 * w, h    图像宽高（像素）
 * bpp     每像素字节数：4 = BGRA/BGRX，3 = BGR（都是 Windows DIB / 相机 SDK 的字节序）
 * stride  每行字节数（含行尾 padding）；<=0 表示紧凑 = w*bpp
 * nb      调用方保证 px 可读的字节数；>0 时校验够不够读，0 表示不校验
 *         （0 只给「长度已知安全」的内部调用方用）
 *
 * 成功时 out->c 恒为 3（RGB），out->data 是新分配的 w*h*3 紧凑缓冲，
 * 用 yimg_free 释放。
 * 行距 < 一行所需、或 nb 不足以读完最后一行时返回 YERR_INVALID_ARG 并写 yerr
 * —— 宁可报「数据不足」，绝不越界读用户缓冲（越界读不会崩，只会出垃圾框）。
 */
YAPI YStatus  yimg_raw_to_rgb(const unsigned char* px, int w, int h, int bpp,
                              int stride, size_t nb, YImage* out);

/*
 * F4：判断一段原始像素是 32 位 BGRA 还是 24 位 BGR，并把实际行距算出来。
 *
 * w, h    图像宽高（像素）
 * stride  入：调用方报的行距（<=0 表示紧凑）；出：成功时写回实际使用的行距
 * nb      调用方手里的字节数
 * 返回    4 / 3（每像素字节数），或 0 = 参数不匹配（调用方必须报错，不许猜）
 *
 * 判定顺序：先由【行距】定 4 还是 3（stride >= 宽×4 即 32 位，否则 24 位），
 * 再用【长度】校验。长度不够返回 0（报"数据不足"），**绝不在两种字节数之间降级猜** ——
 * 拿 24 位的算法去读一段 32 位缓冲，图像会逐行斜切，不报错但框全歪。
 * 另外：行距说是 24 位、长度却够 32 位的最后一行（典型是 32 位数据把行距填小了），
 * 判为矛盾，返回 0 而不是挑一个读。
 * 最后一行允许不带行尾 padding（部分 SDK 的末帧是截断的）。
 */
YAPI int      yimg_pick_bpp(int w, int h, int* stride, size_t nb);

YAPI void     yimg_free(YImage* im);

/*
 * C5b：最近一次「解码」与「预处理」耗时（微秒）。
 * 存在的理由：一次识别里解码 + letterbox 常常比推理还贵（4K JPEG 解码实测 49 ms），
 * 但「取性能统计」原来只报引擎内部三步，用户看不到这块。
 */
YAPI YInt64   yimg_last_load_us(void);
YAPI YInt64   yimg_last_pre_us(void);

/*
 * C5c：上次解码实际走的路径（"stb 全分辨率" 或 "WIC 降采样 1/4（960x540，原图 3840x2160）"）。
 * 只看耗时无法判断降采样有没有生效 —— 必须能直接问「这次走的哪条路」。
 */
YAPI const char* yimg_last_load_note(void);

/*
 * letterbox 参数：原图按等比缩放后居中贴到 in_w x in_h 的灰底画布上。
 * 后处理时用同一组参数把框还原回原图坐标。
 */
typedef struct YLetterbox {
    float scale;      /* 缩放比例 */
    int   pad_x;      /* 左侧填充像素 */
    int   pad_y;      /* 顶部填充像素 */
    int   in_w, in_h; /* 画布尺寸 */
    int   src_w, src_h;
    /*
     * C5c：解码阶段的降采样比例（原图边长 / 实际解出的边长），1.0 表示没降采样。
     *
     * 为什么必须有它：大图走 WIC 的 DCT 域降采样后，喂给模型的是 960x540 而不是
     * 3840x2160。不记录下来的话，yimg_unletterbox 会把框还原到 960x540 坐标系 ——
     * 类别和置信度都对，框却只有原来的 1/4，用户按框在原图上画出来是错的。
     * 有这个字段，坐标一律还原到「用户看到的原图」坐标系，降采样对外不可见。
     */
    float dec_scale;
} YLetterbox;

/*
 * 载入 → letterbox → 归一化 → CHW float
 * chw 需调用方提供 in_w*in_h*3 个 float 的空间。
 */
YAPI YStatus yimg_to_chw(const YImage* im, int in_w, int in_h,
                         float* chw, YLetterbox* lb);

/*
 * C5c：与 yimg_to_chw 相同，但显式给出「降采样比例」和「用户视角的原图尺寸」。
 * 只要走了 yimg_load_memory_fit 且 dec_scale != 1.0，就必须用它替代 yimg_to_chw，
 * 否则 unletterbox 出来的坐标会停在降采样后的坐标系里。
 */
YAPI YStatus yimg_to_chw_scaled(const YImage* im, int in_w, int in_h,
                                float* chw, YLetterbox* lb,
                                float dec_scale, int src_w, int src_h);

/* 把检测框从画布坐标还原到原图坐标（原地修改） */
YAPI void yimg_unletterbox(float* xyxy, int n, const YLetterbox* lb);

#endif /* YOLO_YIMAGE_H */

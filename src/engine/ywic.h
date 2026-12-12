/*
 * ywic.h -- Windows Imaging Component JPEG 解码封装（C5c）
 *
 * 为什么需要它：C5b 实测 4K JPEG 解码 50 ms，而显卡前向只要 10.6 ms —— 解码是推理的 4.7 倍。
 * C5 已证明 stb 并行化不了（Huffman 串行码流）。剩下的唯一办法是「少解点像素」：
 * JPEG 的 DCT 域降采样在 1/2、1/4、1/8 上只解低频系数，是唯一真能省时间的路子。
 * 实测（3840x2160）：stb 49.06 ms -> 1/4 20.10 ms（2.44x）。
 *
 * 为什么是 WIC 而不是 libjpeg-turbo：WIC 是 Windows 系统组件，不必引入第三方源码，
 * 也不必往「不可修改」的 J:/e/tools/Link.ini 里加任何链接库 —— 全部运行时动态加载。
 *
 * WIC 拿不到时（老系统 / 被裁剪过的系统）一律返回失败，由调用方回退 stb 全解码，
 * 绝不因为「加速没生效」就让图片读不出来。
 */
#ifndef YOLO_YWIC_H
#define YOLO_YWIC_H

#include "ycommon.h"
#include "yimage.h"

/*
 * 本模块是否可用（惰性初始化，失败后不再重试）。
 * 只表示「windowscodecs.dll 能用」，不代表某张具体图片一定能降采样。
 */
YAPI int ywic_available(void);

/*
 * 解码一张 JPEG（内存字节流），可选 DCT 域降采样。
 *
 * bytes,size  JPEG 字节流（含 SOI 0xFFD8）
 * scale       请求的降采样倍数：1 = 原尺寸，2/4/8 = DCT 域降采样。
 *             实际倍数由解码器决定（GetClosestSize），通过 dec_scale 返回真实值。
 * im          输出图像（RGB 3 通道紧凑排列，data 由 yalloc 分配，须用 yimg_free 释放）
 * dec_scale   出参：原图边长 / 输出边长的真实比例（1.0 表示未降采样）。
 *             坐标还原必须用它，否则框会落在降采样后的小坐标系里。
 * orig_w/orig_h 出参：文件里记录的原始全分辨率尺寸（降采样后依然能拿到）。
 *
 * 返回 YOK 成功；其余失败（调用方应回退 stb）。
 */
YAPI YStatus ywic_decode_jpeg(const void* bytes, size_t size, int scale,
                              YImage* im, float* dec_scale,
                              int* orig_w, int* orig_h);

#endif /* YOLO_YWIC_H */

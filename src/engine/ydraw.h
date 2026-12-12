/*
 * ydraw.h -- F5 标注图绘制（检测框 / 分割掩码 / 类别标签 + 存盘）
 *
 * 为什么要有它：
 *   审查报告 §4.3 把「画框 / 存标注图」列为功能缺口 —— 库只给坐标，
 *   每个用户都要自己接一遍 GDI 才能看见结果。绘制本身与模型无关，
 *   放进库里比每家各写一遍省事，也避免各家画出来的坐标系不一致。
 *
 * 边界（明写，不做静默降级）：
 *   1. 只画 检测框 / 分割掩码 / 类别标签。关键点要有「姿态结果数组」才谈得上画，
 *      而姿态命令当前仍返回单个复合体（F1 未完成），故本轮不做。
 *   2. 源图只接受文件路径。相机帧请先落盘（可用「视觉_保存图片」）再来画。
 *   3. 标签文字走 GDI，能画中文；GDI 初始化失败时【明确告知并跳过标签】，
 *      框与掩码照常画 —— 绝不用一堆方块冒充文字。
 */
#ifndef YOLO_YDRAW_H
#define YOLO_YDRAW_H

#include "ycommon.h"

/* 一个待绘制目标。坐标是【原图像素、闭区间】：x1<=x<=x2, y1<=y<=y2。
   mask 为 NULL 表示不画掩码；非 NULL 时每像素一个字节，0=背景、非 0=前景。
   label 为 NULL 时退化成「类别 N」这种不含类名的标签。 */
typedef struct YDrawItem {
    int                   cls;
    float                 score;
    int                   x1, y1, x2, y2;
    const unsigned char*  mask;
    int                   mw, mh;
    const char*           label;      /* GBK 类名，可 NULL */
} YDrawItem;

typedef struct YDrawOpt {
    int   line_w;        /* 框线宽（像素）1~8，越界夹紧，默认 2    */
    int   font_h;        /* 标签字高（像素）6~72；0 = 不画标签，默认 14 */
    float mask_alpha;    /* 掩码不透明度 0~1，默认 0.45           */
    int   show_score;    /* 标签里带置信度，默认 1                */
    int   quality;       /* JPEG 质量 1~100，默认 90（PNG/BMP 不用） */
} YDrawOpt;

YAPI void ydraw_opt_init(YDrawOpt* o);

/* 类别配色：前 20 类取固定调色板，之后按哈希回绕，保证同一类别每次同色 */
YAPI void ydraw_color(int cls, unsigned char rgb[3]);

/* 文字渲染是否可用（GDI 动态加载结果）。0 = 不可用，标签会被跳过。
   封装层拿到 0 应当给用户一条提示，而不是假装画过了。 */
YAPI int  ydraw_text_ready(void);

/* 主入口：读 src_path -> 逐个绘制 -> 写 dst_path。
   返回 绘制的目标数（>=0，0 表示结果为空但图照样写出）；失败返回 -1，
   原因由 ylast_error() 给出。 */
YAPI int  ydraw_annotate(const char* src_path, const YDrawItem* items, int n,
                         const char* dst_path, const YDrawOpt* opt);

#endif /* YOLO_YDRAW_H */

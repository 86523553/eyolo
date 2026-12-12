/*
 * ypost.h -- 检测结果解码与 NMS
 *
 * 两种输出格式都要支持：
 *   v5/v8/v10/v11/v12  → [1, 4+类别数, 锚点数]  需解码 + NMS
 *   v26                → [1, 300, 6]            端到端，已含 NMS
 */
#ifndef YOLO_YPOST_H
#define YOLO_YPOST_H

#include "ycommon.h"
#include "ytensor.h"

typedef struct YDet {
    float x1, y1, x2, y2;
    float score;
    int   cls;
} YDet;

/* COCO 80 类英文名（与 ultralytics 顺序完全一致） */
const char* ypost_coco_name(int cls);
int ypost_coco_count(void);

/*
 * 解码 [1, C, N] 布局（C = 4 + 类别数，N = 锚点数）。
 * 后处理：按阈值过滤 → 逐类 NMS → 按分数取前 max_out。
 * 返回实际检测数（<0 表示参数错误）。
 */
YAPI int ypost_decode_chw(const float* out, int channels, int anchors,
                          int num_classes, float conf_thr, float iou_thr,
                          int max_out, YDet* dets);

/*
 * 扩展解码器：支持 [1, 4 + nc + extra, N] 布局（F1a，2026-10-22 新增）
 *
 * 分割/姿态/OBB 的检测头在类别分数之后还有附加维：
 *     分割  4+80+32   extra=32（掩码系数）
 *     姿态  4+1+17    extra=17（关键点）
 *     OBB   4+80+1    extra=1 （旋转角）
 * 原 ypost_decode_chw 只接受通道数精确等于 4+nc 的纯检测布局，
 * 于是分割模型按 ch-4 解会把掩码系数当类别分数（置信度 >1 的垃圾），
 * 按真实 nc 解则被直接拒绝（静默 0 检出）。
 *
 * extra_dims  类别分数之后的附加维数；纯检测传 0
 * extra_out   可选，容量 max_out*extra_dims，按 NMS 后最终顺序存放每个
 *             检出框的附加系数（排序与 NMS 时与 dets 同步搬运）。
 *
 * 返回实际检测数（<0 表示参数错误）。
 */
YAPI int ypost_decode_chw_ex(const float* out, int channels, int anchors,
                             int num_classes, int extra_dims,
                             float conf_thr, float iou_thr,
                             int max_out, YDet* dets, float* extra_out);

/*
 * 解码 [rows, 6] 端到端布局（x1,y1,x2,y2,score,cls）。
 */
YAPI int ypost_decode_e2e(const float* out, int rows, float conf_thr,
                          int max_out, YDet* dets);

/*
 * 解码「双输出端到端」布局（2026-10-22 新增）。
 *
 * 适用：yolo26s / yolo26m 这类导出器把结果拆成两个图输出
 *     logits [nq, nc]  逐类原始 logits（未过 sigmoid）
 *     boxes  [nq, 4]   归一化 cx,cy,w,h（相对 letterbox 画布）
 *
 * 每个 query 对 nc 个 logits 逐个 sigmoid 后取最高分那一类；
 * 超过 conf_thr 才输出。NMS-free 结构，本函数不做 NMS。
 * 坐标乘 canvas_w / canvas_h 还原为画布像素；画布→原图的
 * unletterbox 由调用方统一处理。
 *
 * 返回写入 dets 的个数（<= max_out，按分数降序）；参数错误返回 -1。
 */
YAPI int ypost_decode_e2e_logits(const float* logits, const float* boxes,
                                 int nq, int nc, float conf_thr,
                                 int max_out, float canvas_w, float canvas_h,
                                 YDet* dets);

/*
 * 实例掩码合成（F2，2026-10-22 新增）
 *
 * 严格对齐 Ultralytics process_mask_native 的语义：
 *   1) proto 与掩码系数做【点积】（proto 不再过 sigmoid）
 *   2) 按 letterbox 参数裁掉 padding 区域，再双线性缩放到原图尺寸
 *   3) 阈值判定用 logit > 0（等价于概率 > 0.5）
 *   4) 按原图坐标系的框裁剪，框外清零
 *
 * proto      [nm][ph][pw]    原型掩码（ONNX 导出为 SiLU 输出，非概率）
 * coef       [n][nm]         每个检出的掩码系数
 * boxes      [n][4]          框，原图坐标系 xyxy
 * out        [n][out_h][out_w]  二值掩码（0/1），调用方提供缓冲
 *
 * out_h/out_w 必须是【原图】尺寸，不是 letterbox 输入尺寸。
 * 返回 0 成功，-1 参数错误。
 */
YAPI int ypost_seg_masks(const float* proto, int nm, int ph, int pw,
                          const float* coef, int n,
                          const float* boxes,
                          int out_h, int out_w,
                          unsigned char* out);

/*
 * 计算实例掩码在原图尺寸下的 scale_masks 裁剪窗口（供调用方预分配）。
 * 语义与 ypost_seg_masks 内部完全一致，只是把窗口算出来。
 * top/left/bottom/right 为 proto*f 尺度下的裁剪边界（右开区间）。
 */
YAPI int ypost_seg_mask_window(int ph, int pw, int out_h, int out_w,
                                int* top, int* left, int* bottom, int* right);

/* IoU 计算，供 NMS 与自测使用 */
YAPI float ypost_iou(const float* a, const float* b);

#endif /* YOLO_YPOST_H */

/*
 * ypost.c -- 检测后处理
 *
 * 性能要点：
 *   NMS 之前先按置信度过一遍，只对幸存框做 IoU 比较。
 *   v8/v11 在 640x640 上通常只有几十个框过 0.25 阈值，
 *   所以 NMS 本身不是瓶颈，真正的成本在解码遍历（8400 x 84）。
 *   解码用「先扫描类别分支找最大值」的单遍写法，避免 84 次重复读框坐标。
 */
#include "ypost.h"
#include "ymem.h"
#include "yfastmath.h"      /* yf_sigmoid：纯算术，不依赖 libm exp */

#include <string.h>

static const char* k_coco80[] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};

const char* ypost_coco_name(int cls)
{
    if (cls < 0 || cls >= 80) return "?";
    return k_coco80[cls];
}

int ypost_coco_count(void)
{
    return 80;
}

/*
 * 实例掩码合成 —— 见 ypost.h 的完整说明。
 *
 * 严格对应 Ultralytics process_mask_native：
 *   1) 点积：logit[i][y][x] = sum_k coef[i][k] * proto[k][y][x]
 *      【proto 不再过 sigmoid】—— ONNX 里 output1 = SiLU(conv3)，
 *      是已激活值；官方在点积后用 logit>0 判定（等价 prob>0.5）。
 *   2) letterbox-aware 缩放：按官方 scale_masks 的算法算出裁剪窗口，
 *      裁掉 padding 后双线性缩放到原图尺寸。
 *   3) 阈值：logit > 0
 *   4) 按原图系框裁剪
 *
 * 双线性与官方 F.interpolate(mode="bilinear") 对齐（align_corners=False）。
 */
static int yseg_gcd(int a, int b)
{
    while (b) { int t = a % b; a = b; b = t; }
    return a ? a : 1;
}

/* 官方 scale_masks（ratio_pad=None, padding=True）的裁剪窗口。
   im1 是上采样 f 倍后的 proto 分辨率，im0 是原图尺寸。
   返回 f（整数倍上采样倍数）。 */
static int yseg_window(int ph, int pw, int out_h, int out_w,
                       int* top, int* left, int* bottom, int* right)
{
    const int im1_h = ph * 4, im1_w = pw * 4;
    const double gain_h = (double)im1_h / (double)out_h;
    const double gain_w = (double)im1_w / (double)out_w;
    const double gain = (gain_h < gain_w) ? gain_h : gain_w;
    int r_h = (int)((double)out_h * gain + 0.5);
    int r_w = (int)((double)out_w * gain + 0.5);
    if (r_h < 1) r_h = 1;
    if (r_w < 1) r_w = 1;
    const int pad = (im1_h - r_h) | (im1_w - r_w);
    const int f = 4 / yseg_gcd(4, pad | (pad >> 1));

    const int mh = ph * f, mw = pw * f;
    const double g_h = (double)mh / (double)out_h;
    const double g_w = (double)mw / (double)out_w;
    const double g = (g_h < g_w) ? g_h : g_w;
    const int pad_h = (int)((mh - (int)((double)out_h * g + 0.5)) / 2);
    const int pad_w = (int)((mw - (int)((double)out_w * g + 0.5)) / 2);

    int t = (int)((double)pad_h - 0.1 + 0.5);
    int l = (int)((double)pad_w - 0.1 + 0.5);
    if (t < 0) t = 0;
    if (l < 0) l = 0;
    int b2 = t + (int)((double)out_h * g + 0.5);
    int r2 = l + (int)((double)out_w * g + 0.5);
    if (b2 > mh) b2 = mh;
    if (r2 > mw) r2 = mw;

    *top = t; *left = l; *bottom = b2; *right = r2;
    return f;   /* 返回 f，供调用方知道上采样倍数 */
}

int ypost_seg_mask_window(int ph, int pw, int out_h, int out_w,
                          int* top, int* left, int* bottom, int* right)
{
    if (!top || !left || !bottom || !right) return -1;
    if (ph <= 0 || pw <= 0 || out_h <= 0 || out_w <= 0) return -1;
    yseg_window(ph, pw, out_h, out_w, top, left, bottom, right);
    return 0;
}

/* 双线性重采样 src[sh][sw] -> dst[dh][dw]，align_corners=False 语义 */
static void yseg_resize_bilinear(const float* src, int sh, int sw,
                                 float* dst, int dh, int dw)
{
    if (sh == dh && sw == dw) {
        memcpy(dst, src, (size_t)dh * dw * sizeof(float));
        return;
    }
    const float ry = (float)sh / (float)dh;
    const float rx = (float)sw / (float)dw;
    for (int y = 0; y < dh; y++) {
        float sy = ((float)y + 0.5f) * ry - 0.5f;
        if (sy < 0.0f) sy = 0.0f;
        int y0 = (int)sy;
        if (y0 > sh - 2) y0 = sh - 2;
        if (y0 < 0) y0 = 0;
        const float fy = sy - (float)y0;
        const int y1 = (y0 + 1 < sh) ? (y0 + 1) : y0;
        const float* r0 = src + (size_t)y0 * sw;
        const float* r1 = src + (size_t)y1 * sw;
        float* d = dst + (size_t)y * dw;
        for (int x = 0; x < dw; x++) {
            float sx = ((float)x + 0.5f) * rx - 0.5f;
            if (sx < 0.0f) sx = 0.0f;
            int x0 = (int)sx;
            if (x0 > sw - 2) x0 = sw - 2;
            if (x0 < 0) x0 = 0;
            const float fx = sx - (float)x0;
            const int x1 = (x0 + 1 < sw) ? (x0 + 1) : x0;
            const float a = r0[x0] + (r0[x1] - r0[x0]) * fx;
            const float b = r1[x0] + (r1[x1] - r1[x0]) * fx;
            d[x] = a + (b - a) * fy;
        }
    }
}

int ypost_seg_masks(const float* proto, int nm, int ph, int pw,
                    const float* coef, int n,
                    const float* boxes,
                    int out_h, int out_w,
                    unsigned char* out)
{
    if (!proto || !coef || !boxes || !out) return -1;
    if (nm <= 0 || ph <= 0 || pw <= 0 || n <= 0 || out_h <= 0 || out_w <= 0) return -1;

    int top = 0, left = 0, bottom = 0, right = 0;
    const int f = yseg_window(ph, pw, out_h, out_w, &top, &left, &bottom, &right);
    if (f <= 0) return -1;
    const int cw = right - left, chh = bottom - top;
    if (cw <= 0 || chh <= 0) return -1;

    const size_t proto_sz = (size_t)ph * pw;
    const size_t out_sz  = (size_t)out_h * out_w;

    float* logit = (float*)yalloc(proto_sz * sizeof(float));
    if (!logit) return -1;
    float* up = NULL;
    const size_t up_sz = (size_t)(ph * f) * (pw * f);
    if (f > 1) {
        up = (float*)yalloc(up_sz * sizeof(float));
        if (!up) { yfree(logit, proto_sz * sizeof(float)); return -1; }
    }
    float* full = (float*)yalloc(out_sz * sizeof(float));
    if (!full) {
        yfree(logit, proto_sz * sizeof(float));
        if (up) yfree(up, up_sz * sizeof(float));
        return -1;
    }

    for (int i = 0; i < n; i++) {
        const float* cf = coef + (size_t)i * nm;

        /* 1) 点积 */
        for (size_t p = 0; p < proto_sz; p++) logit[p] = 0.0f;
        for (int k = 0; k < nm; k++) {
            const float c = cf[k];
            if (c == 0.0f) continue;
            const float* pr = proto + (size_t)k * proto_sz;
            for (size_t p = 0; p < proto_sz; p++) logit[p] += c * pr[p];
        }

        /* 2) 上采样 f 倍（官方 F.interpolate(scale_factor=f)），
              再按窗口裁掉 letterbox padding */
        const float* src = logit;
        int sw = pw;
        if (f > 1) {
            yseg_resize_bilinear(logit, ph, pw, up, ph * f, pw * f);
            src = up; sw = pw * f;
        }

        /* 3) 只缩放裁剪窗口内的内容，双线性到原图尺寸 */
        {
            const float* win = src + (size_t)top * sw + left;
            yseg_resize_bilinear(win, chh, cw, full, out_h, out_w);
        }

        /* 4) 阈值 logit > 0 + 按原图系框裁剪 */
        {
            const float* bx = boxes + (size_t)i * 4;
            int x1 = (int)bx[0];
            int y1 = (int)bx[1];
            int x2 = (int)(bx[2] + 0.5f);
            int y2 = (int)(bx[3] + 0.5f);
            if (x1 < 0) x1 = 0;
            if (y1 < 0) y1 = 0;
            if (x2 > out_w) x2 = out_w;
            if (y2 > out_h) y2 = out_h;
            unsigned char* m = out + (size_t)i * out_sz;
            for (int y = 0; y < out_h; y++) {
                unsigned char* row = m + (size_t)y * out_w;
                const float* frow = full + (size_t)y * out_w;
                const int inrow = (y >= y1 && y < y2);
                for (int x = 0; x < out_w; x++) {
                    row[x] = (inrow && x >= x1 && x < x2 && frow[x] > 0.0f) ? 1 : 0;
                }
            }
        }
    }

    yfree(logit, proto_sz * sizeof(float));
    if (up) yfree(up, up_sz * sizeof(float));
    yfree(full, out_sz * sizeof(float));
    return 0;
}

float ypost_iou(const float* a, const float* b)
{
    const float x1 = (a[0] > b[0]) ? a[0] : b[0];
    const float y1 = (a[1] > b[1]) ? a[1] : b[1];
    const float x2 = (a[2] < b[2]) ? a[2] : b[2];
    const float y2 = (a[3] < b[3]) ? a[3] : b[3];

    const float iw = x2 - x1;
    const float ih = y2 - y1;
    if (iw <= 0.0f || ih <= 0.0f) return 0.0f;

    const float inter = iw * ih;
    const float aa = (a[2] - a[0]) * (a[3] - a[1]);
    const float bb = (b[2] - b[0]) * (b[3] - b[1]);
    const float uni = aa + bb - inter;
    return (uni > 0.0f) ? (inter / uni) : 0.0f;
}

/* 按分数降序的插入排序前 n 个（n 通常 <= 300，插入排序更快且无额外内存） */
static void sort_desc(YDet* d, int n)
{
    for (int i = 1; i < n; i++) {
        YDet key = d[i];
        int j = i - 1;
        while (j >= 0 && d[j].score < key.score) {
            d[j + 1] = d[j];
            j--;
        }
        d[j + 1] = key;
    }
}

/*
 * 扩展解码器：支持 [4 + nc + extra, N] 布局（F1a，2026-10-22 新增）
 *
 * 为什么需要：
 *   分割/姿态/OBB 的检测头在类别分数之后还有附加维：
 *     分割  [1, 4+80+32, N]  extra=32（掩码系数）
 *     姿态  [1, 4+1+17,  N]  extra=17（关键点）
 *     OBB   [1, 4+80+1,  N]  extra=1 （旋转角）
 *   原 ypost_decode_chw 只接受通道数【精确等于 4+nc】的纯检测布局，于是：
 *     - 按 ch-4 解 → 4+nc 恰好等于 channels，检查通过，但把 extra 当成类别分数
 *       -> 实测 yolo11n-seg 解出 50 个垃圾检出（cls 全 94、置信度 1.7~2.0
 *          非法、框 y=731 而原图只有 270 高）
 *     - 按真实 nc 解 → 4+nc != channels 被直接拒绝 → 静默 0 检出
 *
 * 布局与纯检测完全一致（前 4 框、中间 nc 类别、后 extra 附加），
 * 所以只需把【类别区间】与【附加区间】分开：类别 argmax 绝不能越过 nc。
 *
 * extra_out：可选。容量 max_out * extra_dims，按 NMS 后最终顺序存放每个
 *             检出框的附加系数（F2 的掩码加权直接用它）。
 *             排序与 NMS 时必须与 dets 同步搬运 —— 本实现已处理。
 *
 * 返回实际检测数（<0 表示参数错误）。
 */
int ypost_decode_chw_ex(const float* out, int channels, int anchors,
                        int num_classes, int extra_dims,
                        float conf_thr, float iou_thr,
                        int max_out, YDet* dets, float* extra_out)
{
    if (!out || !dets || channels <= 4 || anchors <= 0 || max_out <= 0)
        return -1;
    if (num_classes <= 0 || extra_dims < 0) return -1;
    /* 通道数必须精确等于 4 + nc + extra —— 与纯检测时同一个检查，只是更宽 */
    if (4 + num_classes + extra_dims != channels) return -1;

    const int nc = num_classes;
    const int ed = extra_dims;
    const int has_extra = (extra_out && ed > 0) ? 1 : 0;

    int kept = 0;
    for (int i = 0; i < anchors; i++) {
        float best = -1.0f;
        int best_c = -1;
        /* 类别 argmax 只在 [0, nc) 区间内，绝不越过到 extra 区间。
           这一条就是修复的全部要害：原来 nc 取 ch-4，把掩码系数也算进来了。 */
        for (int c = 0; c < nc; c++) {
            const float v = out[(size_t)(4 + c) * anchors + i];
            if (v > best) { best = v; best_c = c; }
        }
        if (best < conf_thr || best_c < 0) continue;

        /* 框坐标：cx,cy,w,h（letterbox 画布坐标系，由调用方反变换） */
        const float cx = out[0 * (size_t)anchors + i];
        const float cy = out[1 * (size_t)anchors + i];
        const float w  = out[2 * (size_t)anchors + i];
        const float h  = out[3 * (size_t)anchors + i];

        YDet d;
        d.x1 = cx - w * 0.5f;
        d.y1 = cy - h * 0.5f;
        d.x2 = cx + w * 0.5f;
        d.y2 = cy + h * 0.5f;
        d.score = best;
        d.cls = best_c;

        if (kept < max_out) {
            dets[kept] = d;
            if (has_extra) {
                /* YP_EXTRA_STRIDE_FIXED: 张量是 [channels, anchors] 通道主序，
                   同一锚点的 extra 各通道相隔 anchors 个 float，
                   这里【必须】按通道逐个取，绝不能用 memcpy 连续拷贝
                   （连续拷贝读到的是同通道的相邻锚点）。 */
                for (int k = 0; k < ed; k++)
                    extra_out[(size_t)kept * ed + k] =
                        out[(size_t)(4 + nc + k) * anchors + i];
            }
            kept++;
        } else {
            int worst = 0;
            for (int k = 1; k < kept; k++)
                if (dets[k].score < dets[worst].score) worst = k;
            if (d.score > dets[worst].score) {
                dets[worst] = d;
                if (has_extra) {
                    /* YP_EXTRA_STRIDE_FIXED: 同上，按通道步长取值 */
                    for (int k = 0; k < ed; k++)
                        extra_out[(size_t)worst * ed + k] =
                            out[(size_t)(4 + nc + k) * anchors + i];
                }
            }
        }
    }

    if (kept <= 0) return 0;

    /* 排序：extra 必须跟着 dets 一起换位。
       用临时缓冲暂存 key 的附加系数（ed 通常很小，但仍然走堆分配，避免 VLA）。 */
    float* keye = NULL;
    if (has_extra) {
        keye = (float*)yalloc((size_t)ed * sizeof(float));
        if (!keye) return -1;
    }
    for (int i = 1; i < kept; i++) {
        YDet key = dets[i];
        if (has_extra)
            memcpy(keye, extra_out + (size_t)i * ed, (size_t)ed * sizeof(float));
        int j = i - 1;
        while (j >= 0 && dets[j].score < key.score) {
            dets[j + 1] = dets[j];
            if (has_extra)
                memcpy(extra_out + (size_t)(j + 1) * ed,
                       extra_out + (size_t)j * ed, (size_t)ed * sizeof(float));
            j--;
        }
        dets[j + 1] = key;
        if (has_extra)
            memcpy(extra_out + (size_t)(j + 1) * ed, keye, (size_t)ed * sizeof(float));
    }
    if (keye) yfree(keye, (size_t)ed * sizeof(float));

    /* 类内 NMS */
    unsigned char* removed = (unsigned char*)yalloc((size_t)kept);
    if (!removed) return kept;   /* 没有内存就退化为不做 NMS */

    memset(removed, 0, (size_t)kept);

    int w = 0;
    for (int i = 0; i < kept; i++) {
        if (removed[i]) continue;
        dets[w] = dets[i];
        if (has_extra)
            memcpy(extra_out + (size_t)w * ed,
                   extra_out + (size_t)i * ed, (size_t)ed * sizeof(float));
        w++;
        for (int j = i + 1; j < kept; j++) {
            if (removed[j] || dets[j].cls != dets[i].cls) continue;
            if (ypost_iou((const float*)&dets[i], (const float*)&dets[j]) > iou_thr)
                removed[j] = 1;
        }
    }

    yfree(removed, (size_t)kept);
    return w;
}

/* 纯检测布局的入口，转发到扩展版（extra_dims=0，行为与原先完全一致） */
int ypost_decode_chw(const float* out, int channels, int anchors,
                     int num_classes, float conf_thr, float iou_thr,
                     int max_out, YDet* dets)
{
    return ypost_decode_chw_ex(out, channels, anchors, num_classes, 0,
                               conf_thr, iou_thr, max_out, dets, NULL);
}

int ypost_decode_e2e(const float* out, int rows, float conf_thr,
                     int max_out, YDet* dets)
{
    if (!out || !dets || rows <= 0 || max_out <= 0) return -1;

    int kept = 0;
    for (int i = 0; i < rows; i++) {
        const float* r = out + (size_t)i * 6;
        const float score = r[4];
        if (score < conf_thr) continue;
        if (kept >= max_out) break;

        dets[kept].x1 = r[0];
        dets[kept].y1 = r[1];
        dets[kept].x2 = r[2];
        dets[kept].y2 = r[3];
        dets[kept].score = score;
        dets[kept].cls = (int)r[5];
        kept++;
    }
    return kept;
}

/*
 * sigmoid：直接用工程自研的 yf_sigmoid（yfastmath.h）。
 *
 * 为什么不用 libm exp —— 实测证据链：
 *   在静态库（VC98 CRT）路径下 exp() 返回了负值，导致 sigmoid 得到 12.6，
 *   而同一组 logit 在现代 CRT 下算出 0.9461（test_sigmoid.exe 实测）。
 *   yf_sigmoid 是纯算术实现（2^y 分解 + 6 阶多项式 + 指数位拼装），
 *   误差 ~1e-7，零 CRT 依赖 —— 模型内部的 SiLU/Sigmoid 算子一直用它，
 *   所以 11n/26n 的分数从来没出过问题。
 */
static float ypost_sigmoid(float x)
{
    return yf_sigmoid(x);
}

int ypost_decode_e2e_logits(const float* logits, const float* boxes,
                            int nq, int nc, float conf_thr,
                            int max_out, float canvas_w, float canvas_h,
                            YDet* dets)
{
    if (!logits || !boxes || !dets) return -1;
    if (nq <= 0 || nc <= 0 || max_out <= 0) return -1;
    if (!(canvas_w > 0.0f) || !(canvas_h > 0.0f)) return -1;

    int kept = 0;
    for (int q = 0; q < nq; q++) {
        const float* row = logits + (size_t)q * (size_t)nc;

        /* 逐类 sigmoid 取最高分（多标签独立，不是 softmax） */
        float best = -1.0f;
        int   best_c = -1;
        for (int c = 0; c < nc; c++) {
            const float v = row[c];
            if (v != v) continue;               /* NaN 跳过 */
            const float s = ypost_sigmoid(v);
            if (s > best) { best = s; best_c = c; }
        }
        if (best_c < 0 || best < conf_thr) continue;

        float cx = boxes[(size_t)q * 4 + 0];
        float cy = boxes[(size_t)q * 4 + 1];
        float bw = boxes[(size_t)q * 4 + 2];
        float bh = boxes[(size_t)q * 4 + 3];
        if (cx != cx || cy != cy || bw != bw || bh != bh) continue;   /* NaN */
        if (bw <= 0.0f || bh <= 0.0f) continue;

        YDet d;
        d.x1 = (cx - bw * 0.5f) * canvas_w;
        d.y1 = (cy - bh * 0.5f) * canvas_h;
        d.x2 = (cx + bw * 0.5f) * canvas_w;
        d.y2 = (cy + bh * 0.5f) * canvas_h;
        d.score = best;
        d.cls = best_c;

        /* 只保留分数最高的 max_out 个：先存满，再替换最小者 */
        if (kept < max_out) {
            dets[kept++] = d;
        } else {
            int worst = 0;
            for (int k = 1; k < kept; k++)
                if (dets[k].score < dets[worst].score) worst = k;
            if (d.score > dets[worst].score) dets[worst] = d;
        }
    }

    if (kept > 1) sort_desc(dets, kept);
    return kept;      /* NMS-free：该格式的查询之间已互不重叠，不再抑制 */
}

/*
 * yops.h -- ONNX 算子实现（纯 C）
 *
 * 覆盖 yolo11n + yolo26n 用到的全部 28 个算子（实测导出，非猜测）：
 *   Conv Mul Sigmoid Concat Add Sub Div Mod MatMul MaxPool Softmax Resize
 *   Slice Split Reshape Transpose Unsqueeze Flatten Gather GatherElements
 *   Shape Range Expand Tile Cast ConstantOfShape TopK ReduceMax
 *
 * 设计约定：
 *   - 输入只读，输出由调用方预先 yt_alloc（形状由 yop_*_shape 推断）
 *   - 所有函数返回 YStatus，不抛异常
 *   - 广播遵循 ONNX/NumPy 规则（右对齐补 1）
 */
#ifndef YOLO_YOPS_H
#define YOLO_YOPS_H

#include "ycommon.h"
#include "ytensor.h"

/* ================= 通用：广播形状推断 ================= */
/* 返回 0 成功；不兼容返回 -1 */
YAPI int yop_broadcast_shape(const int* a, int and_, const int* b, int bnd,
                             int* out, int* out_nd);

/* ================= 元素级 ================= */
/* 二元运算，支持广播。relu6 等由 clip 单独处理 */
YAPI YStatus yop_add(const YTensor* a, const YTensor* b, YTensor* y);
YAPI YStatus yop_sub(const YTensor* a, const YTensor* b, YTensor* y);
YAPI YStatus yop_mul(const YTensor* a, const YTensor* b, YTensor* y);
YAPI YStatus yop_pow(const YTensor* a, const YTensor* b, YTensor* y);
YAPI YStatus yop_equal(const YTensor* a, const YTensor* b, YTensor* y);
YAPI YStatus yop_sqrt(const YTensor* x, YTensor* y);
YAPI YStatus yop_erf(const YTensor* x, YTensor* y);
YAPI YStatus yop_cos(const YTensor* x, YTensor* y);
YAPI YStatus yop_sin(const YTensor* x, YTensor* y);
/* OBB：把 ultralytics 给的两个「旋转框角点」还原成 (中心, 宽高)。
 * cx/cy/w/h 均可传 NULL 表示不取。w/h 取绝对值（角点顺序不保证）。
 * 抽成函数是为了让单测能直接测它，而不是在测试里抄一份公式。 */
YAPI void yobb_corners_to_wh(float x1, float y1, float x2, float y2, float ang,
                             float* cx, float* cy, float* w, float* h);
YAPI YStatus yop_where(const YTensor* c, const YTensor* x, const YTensor* y, YTensor* o);
YAPI YStatus yop_div(const YTensor* a, const YTensor* b, YTensor* y);
YAPI YStatus yop_mod(const YTensor* a, const YTensor* b, YTensor* y);

/* 一元 */
/* SiLU: y = x * sigmoid(x)，用于把 Sigmoid+Mul 两个节点融合成一个 */
YAPI YStatus yop_silu(const YTensor* x, YTensor* y);

/* H3：YOLO_EWSTAT=1 时输出元素级算子的并行/串行统计 */
YAPI void    yew_stat_dump(void);

YAPI YStatus yop_sigmoid(const YTensor* x, YTensor* y);
YAPI YStatus yop_relu(const YTensor* x, YTensor* y);
YAPI YStatus yop_leaky_relu(const YTensor* x, YTensor* y, float alpha);
YAPI YStatus yop_clip(const YTensor* x, YTensor* y, float lo, float hi);

/* 逐行 Softmax（沿末维） */
YAPI YStatus yop_softmax(const YTensor* x, YTensor* y, int axis);

/* 类型转换 */
YAPI YStatus yop_cast(const YTensor* x, YTensor* y, int dst_dtype);

/* ================= 形状变换（零拷贝） ================= */
YAPI YStatus yop_reshape(const YTensor* x, YTensor* y, const int* dims, int nd);
YAPI YStatus yop_transpose(const YTensor* x, YTensor* y, const int* perm, int nd);
YAPI YStatus yop_unsqueeze(const YTensor* x, YTensor* y, int axis);
YAPI YStatus yop_flatten(const YTensor* x, YTensor* y, int axis);

/* 拼接：沿 axis 把多个张量首尾相接（y 需预先分配） */
YAPI YStatus yop_concat(const YTensor** xs, int n, YTensor* y, int axis);

/* 切片：starts/ends/axes/steps 长度均为 n */
YAPI YStatus yop_slice(const YTensor* x, YTensor* y,
                       const int64_t* starts, const int64_t* ends,
                       const int64_t* axes, const int64_t* steps, int n);

/* 沿 axis 把 x 切成 n 份，写入 outs（形状需预分配） */
YAPI YStatus yop_split(const YTensor* x, YTensor** outs, int n, int axis);

/*
 * int64 元素级二元运算（形状算术专用）。
 * op 取 'a' '+' 's' '-' 'm' '*' 'd' '/' 'o' '%'。
 * 支持同形与「一方为单元素」两种广播——形状计算只会用到这两种情况。
 */
YAPI YStatus yop_i64_binop(char op, const YTensor* a, const YTensor* b, YTensor* y);

/*
 * 混合 dtype 的二元运算（输出 float）。
 * 用于「int64 张量与 float 常量」的运算，例如 arange(int64) + 0.5(float)：
 * 直接把 int64 缓冲按 float 解读会得到完全错误的值。
 * op 同 yop_i64_binop。
 */
YAPI YStatus yop_mixed_binop(char op, const YTensor* a, const YTensor* b, YTensor* y);
/* 带显式尺寸：sizes 为 NULL 时等分 */
YAPI YStatus yop_split_sizes(const YTensor* x, YTensor** outs, const int* sizes,
                             int n, int axis);

/* 索引 */
YAPI YStatus yop_gather(const YTensor* x, const YTensor* idx, YTensor* y, int axis);
YAPI YStatus yop_gather_elements(const YTensor* x, const YTensor* idx, YTensor* y, int axis);

/* Shape：输出一维 int64 张量 */
YAPI YStatus yop_shape(const YTensor* x, YTensor* y);

/* Range：start/limit/delta 均为标量 */
YAPI YStatus yop_range(double start, double limit, double delta, YTensor* y);

/* Expand：按目标形状广播（目标形状可含 -1 表示沿用原维） */
YAPI YStatus yop_expand(const YTensor* x, YTensor* y, const int* target, int nd);

/* Tile：沿各维重复 reps 次 */
YAPI YStatus yop_tile(const YTensor* x, YTensor* y, const int64_t* reps, int n);

/* ConstantOfShape：按给定形状填充标量 */
YAPI YStatus yop_constant_of_shape(YTensor* y, float value);

/* ================= 卷积与池化 ================= */
/*
 * Conv（支持 group / stride / pad / dilation）
 * x: [N,Cin,H,W]  w: [K, Cin/group, kh, kw]  b: [K] 或 NULL
 * y: [N,K,OH,OW]
 */
YAPI void yconv_release_workspace(void);

YAPI YStatus yop_conv(const YTensor* x, const YTensor* w, const YTensor* b,
                      YTensor* y, int group,
                      int pad_h, int pad_w, int stride_h, int stride_w,
                      int dil_h, int dil_w);

/* epi=1：输出写出时做 SiLU（Conv->SiLU 融合）。yop_conv 等价于 epi=0。 */
YAPI YStatus yop_conv_ex(const YTensor* x, const YTensor* w, const YTensor* b,
                         YTensor* y, int group,
                         int pad_h, int pad_w, int stride_h, int stride_w,
                         int dil_h, int dil_w, int epi, int in_act);


/* ConvTranspose: 权重 [C_in, C_out/group, kH, kW]；pads=[top,left,bottom,right] */
YAPI YStatus yop_conv_transpose(const YTensor* x, const YTensor* w, const YTensor* b,
                                YTensor* y, int group,
                                int ph0, int pw0, int ph1, int pw1,
                                int sh, int sw, int dh, int dw);

/* MaxPool */
YAPI YStatus yop_maxpool(const YTensor* x, YTensor* y,
                         int kh, int kw, int sh, int sw, int ph, int pw);

/* ---- E2：Resize 枚举与配置 ----
 * 以前 yop_resize 只有一个 bilinear 开关，坐标一律按 half_pixel 算。
 * 实测 models/ 下 22 个 Resize 节点里 **0 个** 是 half_pixel
 * （15 个 asymmetric、5 个 align_corners、1 个 cubic+half_pixel），
 * 等于全部算错；而且 "cubic" 不含 "linear" 子串，被当成 nearest 兜底。
 */
#define YRZ_NEAREST 0
#define YRZ_LINEAR  1
#define YRZ_CUBIC   2

#define YRZCTM_HALF     0   /* half_pixel（规范默认） */
#define YRZCTM_PYTORCH  1   /* pytorch_half_pixel */
#define YRZCTM_ALIGN    2   /* align_corners */
#define YRZCTM_ASYM     3   /* asymmetric */
#define YRZCTM_TFCR     4   /* tf_crop_and_resize */

#define YRZNM_RPF    0   /* round_prefer_floor（规范默认） */
#define YRZNM_RPC    1   /* round_prefer_ceil */
#define YRZNM_FLOOR  2
#define YRZNM_CEIL   3

typedef struct YResizeCfg {
    int          mode;   /* YRZ_NEAREST / YRZ_LINEAR / YRZ_CUBIC */
    int          ctm;    /* YRZCTM_* */
    int          nm;     /* YRZNM_*，只在 mode=nearest 时生效 */
    int          aa;     /* antialias 0/1 */
    int          eo;     /* exclude_outside 0/1，只在 aa=1 时生效 */
    float        ca;     /* cubic_coeff_a（默认 -0.75） */
    const float* roi;    /* tf_crop_and_resize 的 roi；NULL 时按全图 [0,1] */
} YResizeCfg;

/* Resize：最近邻 / 双线性 / 双三次，坐标按 ctm 计算 */
YAPI YStatus yop_resize_ex(const YTensor* x, YTensor* y, const YResizeCfg* cfg);
/* 兼容旧签名：等价于 mode=linear?bilinear:nearest、ctm=half_pixel */
YAPI YStatus yop_resize(const YTensor* x, YTensor* y, int bilinear);

/* ================= 矩阵乘 ================= */
/* MatMul：支持 2D 与带 batch 的高维（末两维做矩阵乘，其余广播） */
YAPI YStatus yop_matmul(const YTensor* a, const YTensor* b, YTensor* y);

/* ================= 归约与选择 ================= */
/* ReduceMax：沿 axes 求最大；keepdims 控制是否保留维度 */
YAPI YStatus yop_reduce_mean(const YTensor* x, YTensor* y,
                             const int64_t* axes, int naxes, int keepdims);
YAPI YStatus yop_squeeze(const YTensor* x, YTensor* y);
YAPI YStatus yop_reduce_max(const YTensor* x, YTensor* y,
                            const int64_t* axes, int naxes, int keepdims);

/* TopK：沿末维取前 K 个（只输出值，索引可选） */
YAPI YStatus yop_topk(const YTensor* x, YTensor* values, YTensor* indices, int k);

/* ================= 内部：GEMM 核心 ================= */
/*
 * C[MxN] = A[MxK] * B[KxN]（行主序）
 * 已加 __restrict 标注：让编译器确认指针不重叠后才能向量化
 */
YAPI void ygemm(int M, int N, int K,
                const float* YRESTRICT A, const float* YRESTRICT B,
                float* YRESTRICT C);

/* 转置版：C = A * B^T，B 为 [N,K]（卷积权重常用布局） */
YAPI void ygemm_nt(int M, int N, int K,
                   const float* YRESTRICT A, const float* YRESTRICT B,
                   float* YRESTRICT C);

/* ================= 名称映射 ================= */
/* 算子名 → 内部枚举；未支持返回 -1 */
YAPI int yop_lookup(const char* name);

/* 算子名表（剖析输出用），以 NULL 结尾 */
extern const char* k_op_names[];

#endif /* YOLO_YOPS_H */

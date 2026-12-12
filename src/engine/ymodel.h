/*
 * ymodel.h -- 计算图执行引擎
 *
 * 结构：
 *   ONNX 解析结果 → 建图（节点 + 值表 + 常量折叠）→ 逐节点执行
 *
 * 两个关键设计：
 *
 * 1) 常量折叠（compile-time folding）
 *    ONNX 的 Shape/Range/Expand/Tile/Reshape 参数常由一串纯形状运算得出。
 *    在加载期把这些「输入全是常量」的节点直接算掉，运行时就不用再执行，
 *    既省时间又省内存。YOLO 的动态导出特别依赖这个。
 *
 * 2) 中间张量缓冲复用
 *    统计每个值「最后一次被谁使用」，用完立即回收进空闲池，
 *    下次分配优先复用。避免 32 位地址空间下反复 VirtualAlloc。
 */
#ifndef YOLO_YMODEL_H
#define YOLO_YMODEL_H

#include "ycommon.h"
#include "ytensor.h"
#include "yonnx.h"

/* Resize 的枚举常量（YRZ_* / YRZCTM_* / YRZNM_*）定义在下层的 yops.h，
   这里不重复定义，避免两处不同步。 */
#include "yops.h"

/* 值表容量上限（YOLO 模型约 400~600 个值，给足余量） */
#define YM_MAX_VALUES 2048
#define YM_MAX_NODES  1024
#define YM_NAME_MAX   128

/* 一个计算节点的运行期描述 */
typedef struct YMNode {
    char  op[32];            /* 算子名（内部统一小写无关，用原样比较） */
    int   n_in;
    int   in_idx[6];         /* 输入在值表中的下标；-1 表示可选输入缺失 */
    int   n_out;
    int   out_idx[4];        /* 输出下标（Split 多个、TopK 两个） */
    int   op_code;           /* yop_lookup 的返回值，用于快速分发 */

    /* 常用属性（按需解析，未给出的保持默认） */
    int   axis;
    int   keepdims;
    int   group;
    int   kernel[2];
    int   stride[2];
    int   pads[4];           /* top,left,bottom,right */
    int   dil[2];
    int   trans_a;           /* Gemm: 转置 A */
    int   trans_b;           /* Gemm: 转置 B */
    int   n_split;           /* Split: attribute 形式的 split 数（0=无） */
    int64_t split_vals[8];   /* Split: 各份长度 */
    int   bilinear;          /* Resize 用（= resize_mode==YRZ_LINEAR，保留兼容） */

    /* ---- E2：Resize 全套属性（ONNX Resize-18） ----
     * 以前只解析了 mode，坐标一律按 half_pixel 算。
     * 实测 models/ 下 22 个 Resize 里 0 个是 half_pixel：
     * 15 个 asymmetric、5 个 align_corners、1 个 cubic+half_pixel，
     * 全都算错了（不崩不报 NaN，只是每个像素都偏一点）。
     */
    int   resize_mode;       /* 0=nearest 1=linear 2=cubic */
    int   resize_ctm;        /* coordinate_transformation_mode */
    int   resize_nm;         /* nearest_mode */
    int   resize_aa;         /* antialias 0/1 */
    int   resize_eo;         /* exclude_outside 0/1 */
    float resize_ca;         /* cubic_coeff_a（默认 -0.75） */
    int   have_roi;          /* 1=roi 输入是常量且已取到 */
    float roi[8];            /* roi（仅 tf_crop_and_resize 用，[start*rank, end*rank]） */
    int   cast_to;
    int   n_axes;
    int64_t axes[8];

    /* epilogue：0=无 1=SiLU（Conv->SiLU 融合，fuse_conv_silu 设置） */
    int   epi;
    /* 输入侧激活：1=读输入时顺带 SiLU（Silu->Conv 输入侧融合） */
    int   in_act;
} YMNode;

/* 值表项 */
typedef struct YMValue {
    char    name[YM_NAME_MAX];
    YTensor t;
    int     is_const;        /* 1=常量（权重/折叠结果），不参与回收 */
    int     last_use;        /* 最后一次被使用的节点序号；-1 表示图输出 */
    int     is_output;
    /* E1b：1=逻辑上是 ONNX rank-0 标量。
       本引擎的 YTensor 不支持 ndim=0，标量一律存成形状 [1]，
       与真正的「长度为 1 的一维向量」内存布局完全一样、只有逻辑秩不同。
       靠这一位才能还原，Unsqueeze 这类改秩算子必须按逻辑秩算。 */
    int     is_scalar;
} YMValue;

typedef struct YGraph {
    /*
     * 持有 ONNX 解析结果：权重通过 yt_reference 零拷贝引用其 float_data，
     * 因此模型必须存活到图释放为止（省掉 20MB 的权重副本）。
     */
    YOnnxModel onnx;

    YMValue  values[YM_MAX_VALUES];
    int      n_values;
    YMNode   nodes[YM_MAX_NODES];
    int      n_nodes;

    /* 图输入输出在值表中的下标 */
    int      in_idx[4];
    int      n_inputs;
    int      out_idx[8];
    int      n_outputs;

    /* 输入尺寸（动态导出时由调用方指定；固定导出时取自模型） */
    int      input_w, input_h;
    int      input_dynamic;

    /* F3 批量推理：
       n_batch      当前图的批量维大小（>=1），由 ym_set_input_size_n 设定；
       batch_fixed1 模型导出时把 N 维写成固定 1（yolo26n / yolo11n-cls / midas 都是），
                    这种模型 N>1 在原理上不可能，必须明确报错而不是静默按 1 跑。*/
    int      n_batch;
    int      batch_fixed1;

    /* 线程数（0=自动） */
    int      threads;

    int      built;          /* 1=建图完成 */

    /* 分段计时（微秒） */
    YInt64   stage_us[3];

    /* 已执行推理次数：用来区分「还没跑过」和「跑得很快」 */
    int      n_runs;

    /* ---- C1 内存复用 ----
       lazy_alloc=1：中间张量不在建图时分配，执行到节点时才按形状分配。
       rel_off[i]..rel_off[i+1]：节点 i 执行完后可以立刻释放的值下标区间（CSR）。 */
    int      lazy_alloc;
    int      n_rel;
    int      rel_off[YM_MAX_NODES + 1];
    int      rel_val[YM_MAX_VALUES];
} YGraph;

/* ---------- 生命周期 ---------- */
YAPI YStatus ym_load(const char* model_path, YGraph* g);
YAPI YStatus ym_load_memory(const void* data, size_t size, YGraph* g);
YAPI void    ym_free(YGraph* g);

/* 设置输入尺寸（仅动态模型需要；固定模型调用会被忽略并返回提示） */
YAPI YStatus ym_set_input_size(YGraph* g, int w, int h);

/* F3：设定输入尺寸 **并** 指定批量 N。
   n<=1 时等价于 ym_set_input_size。
   模型 N 维被导出成固定 1 时返回 YERR_UNSUPPORTED 并给出中文原因。*/
YAPI YStatus ym_set_input_size_n(YGraph* g, int w, int h, int n);

/* 该模型能否以 N>1 建图（N 维是动态的才可能）。不建图就能问，供命令层提前报错。*/
YAPI int     ym_batch_capable(const YGraph* g);

/* ---------- 推理 ---------- */
/*
 * 输入为预处理好的 NCHW float 数据（长度 3*H*W）。
 * out 由调用方提供，函数内按输出形状分配。
 * 语义：只取图的第 0 个输出（旧行为，保持不变）。
 */
YAPI YStatus ym_forward(YGraph* g, const float* input_chw, YTensor* out);

/*
 * 多输出前向（2026-10-22 新增）。
 *
 * 为什么必须有它：yolo26s / yolo26m 的导出器把端到端结果拆成两个图输出
 *     logits     [1,300,80]  逐类原始 logits（需自己 sigmoid）
 *     pred_boxes [1,300,4]   归一化 cx,cy,w,h（相对 letterbox 画布）
 * 只取第 0 个 → 框被整块丢弃 → 上层永远解不出框，
 * 表现为「能加载、能前向、检出 0、错误码 0」，与「图里真没东西」不可区分。
 *
 * 语义：按 out_idx 顺序把前 max_outs 个输出依次拷到 outs[0..]，每个张量由
 *       本函数按形状分配；*n_out 返回实际写入个数。
 *       outs 传 NULL 时只执行推理、不拷贝（用于纯测速），此时 *n_out 返回
 *       图里真实可用的输出总数，不受 max_outs 限制。
 */
YAPI YStatus ym_forward_multi(YGraph* g, const float* input_chw,
                              YTensor* outs, int max_outs, int* n_out);

/* ---------- 诊断 ---------- */
YAPI void ym_print_info(const YGraph* g);

/* 按算子打印累计耗时（需环境变量 YOLO_PROF=1） */
YAPI void ym_print_profile(void);
YAPI int  ym_node_count(const YGraph* g);
YAPI const char* ym_input_name(const YGraph* g);
YAPI const char* ym_output_name(const YGraph* g);

/* 分段计时（微秒）：0=预处理 1=推理 2=后处理 */
YAPI YInt64 ym_stage_us(const YGraph* g, int stage);
YAPI int    ym_run_count(const YGraph* g);
YAPI YStatus ym_ensure_all_alloc(YGraph* g);

#endif /* YOLO_YMODEL_H */

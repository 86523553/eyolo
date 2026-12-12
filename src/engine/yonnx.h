/*
 * yonnx.h -- 极简 ONNX 解析器（纯 C）
 *
 * 移植自 tiny-yolo-cpp 的 onnx_lite.h（MIT），改造点：
 *   - 去掉 std::vector / std::string / 异常 / unordered_map
 *   - 改用 yvec / ystr / ymem
 *   - 解析失败返回 YStatus，不抛异常
 *   - 增加 protobuf 越界防护（上游多处 p += len 未校验 len 合法性）
 *
 * 只解析 YOLO 推理必需的字段：
 *   ModelProto.graph(7)
 *     → GraphProto.node(1) / initializer(5) / input(11) / output(12) / value_info(13)
 *       → NodeProto: input(1) output(2) name(3) op_type(4) attribute(5)
 *         → AttributeProto: name(1) f(2) i(3) s(4) t(5) floats(7) ints(8) type(20)
 *           → TensorProto: dims(1) data_type(2) float_data(4) int64_data(7) name(8) raw_data(9)
 *             → ValueInfoProto: name(1) type(2) → tensor_type(1) → elem_type(1) shape(2)
 */
#ifndef YOLO_YONNX_H
#define YOLO_YONNX_H

#include "ycommon.h"
#include "yvec.h"
#include "ystr.h"

/* ONNX TensorProto 数据类型 */
typedef enum {
    YTENSOR_UNDEFINED = 0,
    YTENSOR_FLOAT     = 1,
    YTENSOR_UINT8     = 2,
    YTENSOR_INT8      = 3,
    YTENSOR_UINT16    = 4,
    YTENSOR_INT16     = 5,
    YTENSOR_INT32     = 6,
    YTENSOR_INT64     = 7,
    YTENSOR_STRING    = 8,
    YTENSOR_BOOL      = 9,
    YTENSOR_FLOAT16   = 10,
    YTENSOR_DOUBLE    = 11
} YTensorType;

/* 张量（权重或常量） */
typedef struct YOnnxTensor {
    YStr   name;
    YVec   dims;          /* int64_t */
    int32_t data_type;
    YVec   float_data;    /* float */
    YVec   int64_data;    /* int64_t */
    YVec   raw_data;      /* uint8_t 原始字节 */
} YOnnxTensor;

/* 算子属性 */
typedef struct YOnnxAttr {
    YStr   name;
    int32_t type;
    YVec   ints;          /* int64_t */
    YVec   floats;        /* float */
    YStr   s;             /* 字符串/字节串 */
    YOnnxTensor t;        /* 内嵌张量 */
    int    has_t;
} YOnnxAttr;

/* 计算图节点 */
typedef struct YOnnxNode {
    YStr   op_type;
    YStr   name;
    YVec   inputs;        /* YStr */
    YVec   outputs;       /* YStr */
    YVec   attributes;    /* YOnnxAttr */
} YOnnxNode;

/* 输入/输出/中间张量的形状信息 */
typedef struct YOnnxValueInfo {
    YStr   name;
    YVec   dims;          /* int64_t，只记具体值；动态维见 has_dynamic_dim */
    int32_t data_type;
    /*
     * 是否存在动态维（dim_param）。
     * yolo11n 这类按 dynamic=True 导出的模型，H/W 是符号维，
     * 解析后 dims 只剩 [3]（通道）。加载器据此决定是否回落默认 640。
     */
    int     has_dynamic_dim;
} YOnnxValueInfo;

/* 完整模型 */
typedef struct YOnnxModel {
    YVec   nodes;         /* YOnnxNode */
    YVec   initializers;  /* YOnnxTensor */
    YVec   inputs;        /* YOnnxValueInfo */
    YVec   outputs;       /* YOnnxValueInfo */
    YVec   value_info;    /* YOnnxValueInfo */
} YOnnxModel;

/* ---------- 生命周期 ---------- */
YAPI void    yonnx_model_init(YOnnxModel* m);
YAPI void    yonnx_model_free(YOnnxModel* m);

/* ---------- 解析 ---------- */
/* 从内存缓冲解析（不复制缓冲，解析完成后可释放原缓冲） */
YAPI YStatus yonnx_parse_memory(const void* data, size_t size, YOnnxModel* out);
/* 从文件解析（内部读文件后转 parse_memory） */
YAPI YStatus yonnx_parse_file(const char* path, YOnnxModel* out);

/* ---------- 查询 ---------- */
/* 按名字查权重；未找到返回 NULL */
YAPI const YOnnxTensor* yonnx_find_initializer(const YOnnxModel* m, const char* name);
/* 按名字查中间张量形状；未找到返回 NULL */
YAPI const YOnnxValueInfo* yonnx_find_value_info(const YOnnxModel* m, const char* name);

/* ---------- 统计（诊断/日志用） ---------- */
YAPI int    yonnx_node_count(const YOnnxModel* m);
YAPI size_t yonnx_weight_bytes(const YOnnxModel* m);   /* 全部权重字节数 */

#endif /* YOLO_YONNX_H */

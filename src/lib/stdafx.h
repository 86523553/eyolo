#pragma once
#include "targetver.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <tchar.h>
#include <wtypes.h>   /* DOUBLE / DATE：lib2.h 依赖 */

/*
    MSVC 下沿用 deffile 导出 GetNewInf（不加修饰），易语言用
    GetProcAddress 按名字取。静态链接模式（__E_STATIC_LIB）下
    不需要 GetNewInf/LibInfo，由生成代码按符号名直接调用命令函数。
*/
#define ELIB_DLLEXPORT

/* 静态库 GUID 与动态库 GUID 必须不同，否则易语言会混淆两种库 */
#define LIB_GUID_STR "7C31A4E2-9B0D-4F5A-8C63-1D2E5F6A8B90"

#ifndef __E_STATIC_LIB
#undef LIB_GUID_STR
#define LIB_GUID_STR "3F8D5A61-2E9C-4B47-A0D8-95C2E7F14B36"

#define LIB_MajorVersion    1
#define LIB_MinorVersion    0
#define LIB_BuildNumber     20261020
#define LIB_SysMajorVer     3
#define LIB_SysMinorVer     0
#define LIB_KrnlLibMajorVer 3
#define LIB_KrnlLibMinorVer 0
#define LIB_NAME_STR        "YOLO视觉检测"
#define LIB_DESCRIPTION_STR "基于自研AVX2推理内核的YOLO视觉检测支持库，支持YOLO v5~v26全系列目标检测，纯C实现零第三方依赖，兼容32位静态编译。"
#define LIB_Author          "YOLO视觉检测开发组"
#define LIB_ZipCode         "000000"
#define LIB_Address         ""
#define LIB_Phone           ""
#define LIB_Fax             ""
#define LIB_Email           ""
#define LIB_HomePage        "https://github.com/QiuMr/tiny-yolo-cpp"
#define LIB_Other           "推理引擎移植自 tiny-yolo-cpp（MIT许可）。模型权重遵循各自许可，官方模型为AGPL-3.0，商用请自行取得授权。"
#define LIB_TYPE_COUNT      7
#define LIB_TYPE_STR        "0000基本命令\0""1000模型管理\0""2000识别推理\0""3000结果处理\0""4000后端与设备\0""5000图像工具\0""6000全局设置\0""\0"

#else

#define LIB_MajorVersion    1
#define LIB_MinorVersion    0
#define LIB_BuildNumber     20261020
#define LIB_SysMajorVer     3
#define LIB_SysMinorVer     0
#define LIB_KrnlLibMajorVer 3
#define LIB_KrnlLibMinorVer 0
#define LIB_NAME_STR        "YOLO视觉检测"
#define LIB_DESCRIPTION_STR "基于自研AVX2推理内核的YOLO视觉检测支持库，支持YOLO v5~v26全系列目标检测，纯C实现零第三方依赖，兼容32位静态编译。"
#define LIB_Author          "YOLO视觉检测开发组"
#define LIB_ZipCode         "000000"
#define LIB_Address         ""
#define LIB_Phone           ""
#define LIB_Fax             ""
#define LIB_Email           ""
#define LIB_HomePage        "https://github.com/QiuMr/tiny-yolo-cpp"
#define LIB_Other           "推理引擎移植自 tiny-yolo-cpp（MIT许可）。模型权重遵循各自许可，官方模型为AGPL-3.0，商用请自行取得授权。"
#define LIB_TYPE_COUNT      7
#define LIB_TYPE_STR        "0000基本命令\0""1000模型管理\0""2000识别推理\0""3000结果处理\0""4000后端与设备\0""5000图像工具\0""6000全局设置\0""\0"

#endif

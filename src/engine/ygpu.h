/*
 * ygpu.h -- DirectML 后端设备管理（阶段 2）
 *
 * 设计：
 *   - 全动态加载 directml.dll / d3d12.dll / dxgi.dll（系统组件，Win10 1903+ 自带），
 *     加载期零依赖：缺 DLL（老系统）时 ygpu_dll_ok()=0，所有入口优雅回退。
 *   - ygpu_enable() 真正创建 D3D12 + IDMLDevice 验证可用性，成功后持有设备。
 *   - 线程安全性：设备创建/释放只从易语言主线程调用（支持库惯例），不加锁。
 */
#ifndef YOLO_YGPU_H
#define YOLO_YGPU_H

#ifdef __cplusplus
extern "C" {
#endif

/* directml.dll / d3d12.dll / dxgi.dll 是否全部可加载（决定"支持后端"位掩码） */
int ygpu_dll_ok(void);

/* 枚举 DXGI 适配器（跳过软件渲染器），返回显卡数量 */
int ygpu_adapter_count(void);

/* 取第 idx 块显卡名（UTF-8/GBK 由调用方定：这里输出 ANSI/GBK），失败返回 0 */
int ygpu_adapter_name(int idx, char* buf, int buf_len);

/* 取显卡专用内存（MB），失败返回 0 */
int ygpu_adapter_vram_mb(int idx);

/* 启用：真建 D3D12+DML 设备验证。成功返回 1（设备被持有），失败返回 0 并填错误 */
int ygpu_enable(int adapter_index, char* err, int err_len);

/* 禁用并释放设备。返回 1 */
int ygpu_disable(void);

/* 当前是否已启用（持有可用 DML 设备） */
int ygpu_ready(void);

/* 当前启用设备的适配器名，未启用返回 0 */
int ygpu_active_name(char* buf, int buf_len);

/* ---- backend_dml 专用：取内部设备指针（未启用返回 NULL；不得 Release）---- */
void* ygpu_dml_device(void);     /* IDMLDevice*  */
void* ygpu_d3d_device(void);     /* ID3D12Device* */


#ifdef __cplusplus
}
#endif

#endif /* YOLO_YGPU_H */

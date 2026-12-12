/*
 * e_crt_exp.c -- VC98 CRT 缺失的 SSE2 数学符号（exp / log）
 *
 * ==========================================================================
 * 【2026-10-22 二次修正】本文件上一版的修复方案是错的，现予推翻
 * ==========================================================================
 * 上一版的假设：
 *     "用 /arch:SSE2 编译，return 就会生成 movsd xmm0,[r]，约定就正确"
 * 实测证明这个假设不成立。obj/e_crt_exp.obj 反汇编：
 *     __libm_sse2_exp_precise:
 *         sub  esp,8
 *         fld  qword ptr [esp+0Ch]   <-- 从【栈】读参数
 *         ...
 *         fld  qword ptr [esp]       <-- 返回值放【ST(0)】
 *         ret
 * 即：x86 的 __cdecl 返回 double 【永远】走 x87 的 ST(0)，
 *     /arch:SSE2 只改变运算指令的选取，改变不了返回约定。
 *
 * 而真实调用点（pt3.obj / yops_ew.obj 反汇编）是：
 *     cvtps2pd  xmm0, xmm0
 *     call      __libm_sse2_exp_precise
 *     cvtsd2ss  xmm0, xmm0            <-- 参数走 XMM0，返回值也从 XMM0 取
 * 于是【入参和返回值双向全错】：函数去栈上读垃圾参数，
 * 调用方从 XMM0 读到上一轮的残留值。
 *
 * 实测后果（pt3.exe，链接本 obj 后）：
 *     exp(1)          -> 1          （应为 2.718281828）
 *     exp(-1)         -> -1         （应为 0.367879441）
 *     log(100)        -> 0          （应为 4.605170186）
 *     sigmoid(2.8653) -> -0.536107  （应为 0.946104）
 *
 * 引擎之所以长期没暴露：yops_ew.c 里 #define expf(x) yf_exp(x) 把 expf
 * 绕开 CRT 走了自定义实现，Sigmoid/SiLU 用的是那条路径。
 * 但 log() 及其它任何直接调用 exp/log 的地方一直是坏的。
 *
 * 正确修法（与 v98_math.c 统一）：用 __declspec(naked) 手写 ABI 桥接，
 * 显式 xmm0 收参、xmm0 返回，不依赖任何编译开关。
 *
 * ==========================================================================
 * 【2026-10-22 附带发现】__asm 块内严禁中文注释
 * ==========================================================================
 * 修完 ABI 后 exp 仍算成 2^trunc(x)。反汇编发现 x87 序列里【frndint 整条
 * 消失】。根因：本文件原为 UTF-8，而 MSVC 按代码页 936（GBK）逐字节解析，
 * `fld st(0) ; 复制一份` 的 UTF-8 汉字字节被按 GBK 拆字后，末端孤立字节
 * 吞掉了紧随的换行符，导致下一行 `frndint` 被并入注释。编译零报错。
 * 对策：__asm 块内注释一律 ASCII；本文件整体存为 GBK。
 * 检测脚本：构建/工具/scan_asm_utf8.py
 *
 * 约束：
 *   - 只用于 32 位 x86（本项目唯一目标）
 *   - 不 include 任何 CRT 头，零依赖
 */
#if defined(_M_IX86)

/* ---- 特殊值构造：不依赖 CRT 宏 ---- */
static double ex_inf(void)
{
    union { unsigned long long u; double d; } v;
    v.u = 0x7FF0000000000000ull;
    return v.d;
}

static double ex_nan(void)
{
    union { unsigned long long u; double d; } v;
    v.u = 0x7FF8000000000000ull;
    return v.d;
}

/* ------------------------------------------------------------------ *
 * exp 内核：e^x = 2^(x * log2(e))，全程 x87
 * ------------------------------------------------------------------ */
static double __declspec(noinline) ex_exp_impl(double x)
{
    double r = 0.0;
    /* 极端输入直接按 C 语义返回，避免 x87 溢出干扰 */
    if (x != x) return ex_nan();                 /* NaN */
    if (x >  709.782712893384) return ex_inf();  /* 上溢 */
    if (x < -745.133219101941) return 0.0;       /* 下溢 */
    __asm {
        fld   qword ptr [x]      ; st0 = x
        fldl2e                   ; st0 = log2(e), st1 = x
        fmulp st(1), st          ; st0 = x * log2(e)
        fld   st(0)              ; st0 = v,  st1 = v
        frndint                  ; st0 = n,  st1 = v
        fsub  st(1), st(0)       ; st1 = v - n = f, |f| <= 0.5
        fxch  st(1)              ; st0 = f,  st1 = n
        f2xm1                    ; st0 = 2^f - 1
        fld1                     ; st0 = 1
        fadd                     ; st0 = 2^f  (FADD no-operand: st0+=st1 then pop)
        fscale                   ; st0 = 2^f * 2^n
        fstp  st(1)              ; pop n, st0 = result
        fstp  qword ptr [r]
    }
    return r;
}

/* ------------------------------------------------------------------ *
 * log 内核：ln(x) = ln2 * log2(x)，fyl2x 正好算 st1 * log2(st0)
 * ------------------------------------------------------------------ */
static double __declspec(noinline) ex_log_impl(double x)
{
    double r = 0.0;
    /* 非正数：按 C 语义返回 -inf / NaN，不让 x87 异常标志干扰后续运算 */
    if (!(x > 0.0)) {
        if (x == 0.0) return -ex_inf();
        return ex_nan();
    }
    if (x != x) return ex_nan();
    __asm {
        fldln2                   ; st0 = ln2
        fld   qword ptr [x]      ; st0 = x, st1 = ln2
        fyl2x                    ; st0 = ln2 * log2(x) = ln(x)
        fstp  qword ptr [r]
    }
    return r;
}

/* ================================================================== *
 * ABI 桥接层：xmm0 进，xmm0 出（与 v98_math.c 同一套写法）
 * ================================================================== */
__declspec(naked) void __cdecl _libm_sse2_exp_precise(void)
{
    __asm {
        sub     esp, 8
        movsd   qword ptr [esp], xmm0      ; arg1 = x
        call    ex_exp_impl                ; __cdecl, result in ST(0)
        fstp    qword ptr [esp]
        movsd   xmm0, qword ptr [esp]      ; return via XMM0
        add     esp, 8
        ret
    }
}

__declspec(naked) void __cdecl _libm_sse2_log_precise(void)
{
    __asm {
        sub     esp, 8
        movsd   qword ptr [esp], xmm0      ; arg1 = x
        call    ex_log_impl                ; __cdecl, result in ST(0)
        fstp    qword ptr [esp]
        movsd   xmm0, qword ptr [esp]      ; return via XMM0
        add     esp, 8
        ret
    }
}

#endif /* _M_IX86 */

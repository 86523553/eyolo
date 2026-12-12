#pragma once

/* SDKDDKVer.h 是 MSVC/Windows SDK 的头文件，tcc 自带头文件里没有，
   因此仅在 MSVC 下包含。tcc 的 windows.h 自带版本默认值。 */
#if defined(_MSC_VER)
#include <SDKDDKVer.h>
#endif

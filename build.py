"""Build the original Win32 Easy Language library with MSVC x86."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
ENGINE = SRC / 'engine'
LIBSRC = SRC / 'lib'
BUILD = ROOT / 'build'
EDK = BUILD / 'edk' / 'elib'
OUTPUT = ROOT / 'output'
NAME = 'YOLO\u89c6\u89c9\u68c0\u6d4b'
SOURCES = ('ycommon.c ymem.c yvec.c ystr.c ythread.c yonnx.c ytensor.c yops_ew.c '
           'yops_shape.c yops_conv.c ymodel.c yimage.c ywic.c ypost.c ydraw.c '
           'v98_math.c ybackend.c ygpu.cpp ybackend_dml.cpp yavx2.c').split()
WINLIBS = ['kernel32.lib', 'user32.lib', 'gdi32.lib']
CFLAGS = ['/nologo', '/c', '/O2', '/MT', '/GS-', '/EHs-c-', '/GR-', '/W3',
          '/D_CRT_SECURE_NO_WARNINGS', '/DNDEBUG', '/source-charset:.936', '/execution-charset:.936']
STAGES = ('prepare', 'dynamic-a', 'dynamic-b', 'dynamic-c', 'fne',
          'static-a', 'static-b', 'static-c', 'libs', 'tests')


def edk_prepare(edk_root):
    if edk_root is None:
        raise ValueError('Set --edk to your Easy Language sdk/cpp/elib directory')
    EDK.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / 'tools' / 'edk-compat.json').read_text(encoding='utf8'))
    for dest, spec in manifest.items():
        source = edk_root / spec['input']
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != spec['input_sha256']:
            raise ValueError(f'Unsupported EDK revision: {source}; use the stock Easy Language 5.95 EDK')
        lines = data.splitlines(keepends=True)
        for i, j, replacement in reversed(spec['edits']):
            lines[i:j] = [line.encode('gbk') for line in replacement]
        result = b''.join(lines)
        if hashlib.sha256(result).hexdigest() != spec['output_sha256']:
            raise ValueError(f'EDK adaptation mismatch: {dest}')
        (EDK / dest).write_bytes(result)


def make_runner(args):
    env = dict(os.environ)
    for name in ('CL', '_CL_', 'LINK', '_LINK_'):
        env.pop(name, None)
    if args.msvc:
        if not args.sdk or not args.sdk_version:
            raise ValueError('--msvc requires --sdk and --sdk-version')
        vc = args.msvc.resolve()
        sdk = args.sdk.resolve()
        inc = sdk / 'Include' / args.sdk_version
        libs = sdk / 'Lib' / args.sdk_version
        bin_dir = vc / 'bin' / 'Hostx64' / 'x86'
        env['INCLUDE'] = ';'.join(map(str, [vc / 'include', inc / 'ucrt', inc / 'um', inc / 'shared']))
        env['LIB'] = ';'.join(map(str, [vc / 'lib' / 'x86', libs / 'ucrt' / 'x86', libs / 'um' / 'x86']))
        env['PATH'] = str(bin_dir) + os.pathsep + env['PATH']
    else:
        if env.get('VSCMD_ARG_TGT_ARCH') != 'x86':
            raise ValueError('Use an x86 Visual Studio Native Tools prompt, or specify --msvc/--sdk/--sdk-version')
        bin_dir = Path(shutil.which('cl.exe') or '.').parent
    tools = {name: bin_dir / (name + '.exe') for name in ('cl', 'link', 'lib')}
    if not all(path.is_file() for path in tools.values()):
        raise ValueError('cl.exe, link.exe and lib.exe must be available in the same MSVC x86 directory')

    def run(tool, params, *, libpath=None):
        child_env = env if libpath is None else {**env, 'LIB': str(libpath)}
        def relative(param):
            text = str(param)
            prefixes = ('/Fo', '/I', '/OUT:', '/IMPLIB:', '/DEF:', '')
            for prefix in prefixes:
                if text.startswith(prefix + str(ROOT) + os.sep):
                    return prefix + os.path.relpath(text[len(prefix):], ROOT)
            return text
        completed = subprocess.run([str(tools.get(tool, tool)), *map(relative, params)], cwd=ROOT, env=child_env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=8)
        if completed.stdout:
            print(completed.stdout.decode('mbcs', errors='replace'), end='', flush=True)
        completed.check_returncode()
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=(*STAGES, 'all', 'smoke'))
    parser.add_argument('--vc98', type=Path, help='Optional Easy Language VC98linker directory for smoke')
    parser.add_argument('--edk', type=Path, default=os.environ.get('EPL_EDK'))
    parser.add_argument('--msvc', type=Path, help='MSVC vctools directory (optional in an x86 developer prompt)')
    parser.add_argument('--sdk', type=Path, help='Windows Kits/10 root; DirectML.h must be in its UM headers')
    parser.add_argument('--sdk-version')
    args = parser.parse_args()
    run = None if args.stage == 'prepare' else make_runner(args)
    stage_list = STAGES[:-1] if args.stage == 'all' else (args.stage,)
    for stage in stage_list:
        print(f'== {stage} ==', flush=True)
        if stage == 'prepare':
            edk_prepare(args.edk)
            continue
        OUTPUT.mkdir(exist_ok=True)
        if not (EDK / 'lib2.h').is_file():
            raise ValueError('Run prepare first')

        def comp(source, dest, flags=()):
            dest.parent.mkdir(parents=True, exist_ok=True)
            run('cl', [*CFLAGS, *flags, '/I' + str(LIBSRC), '/I' + str(ENGINE),
                       '/I' + str(EDK), '/I' + str(EDK.parent), source, '/Fo' + str(dest)])

        if stage.startswith(('dynamic-', 'static-')):
            flavor, group = stage.split('-')
            static = (flavor == 'static')
            groups = {'a': SOURCES[:10], 'b': SOURCES[10:16], 'c': SOURCES[16:]}
            for name in groups[group]:
                flags = ['/DYOLO_ENGINE_DLL', '/Zl'] if static else ['/DYOLO_STATIC']
                if name == 'yavx2.c':
                    flags.append('/arch:AVX2')
                comp(ENGINE / name, BUILD / flavor / Path(name).with_suffix('.obj'), flags)
        elif stage == 'fne':
            d = BUILD / 'dynamic'
            comp(LIBSRC / 'yolo_lib.c', d / 'yolo_lib.obj', ['/DYOLO_STATIC'])
            comp(LIBSRC / 'dllmain.c', d / 'dllmain.obj')
            comp(EDK / 'fnshare.c', d / 'fnshare.obj', ['/D_YOLO_BUILD_FNE'])
            run('link', ['/nologo', '/DLL', '/MACHINE:X86', '/OPT:REF', '/OPT:ICF',
                         '/DEF:' + str(LIBSRC / 'deffile'), '/OUT:' + str(OUTPUT / (NAME + '.fne')),
                         '/IMPLIB:' + str(d / 'fne-import.lib'), d / 'yolo_lib.obj', d / 'dllmain.obj',
                         d / 'fnshare.obj', *[d / Path(n).with_suffix('.obj') for n in SOURCES if n != 'v98_math.c'], *WINLIBS])
        elif stage == 'libs':
            d = BUILD / 'static'
            for source in (LIBSRC / 'yolo_lib.c', EDK / 'fnshare.c'):
                comp(source, d / (source.stem + '_s.obj'), ['/D__E_STATIC_LIB', '/DYOLO_ENGINE_DLL', '/Zl'])
            comp(ENGINE / 'e_crt_compat.cpp', d / 'e_crt_compat.obj', ['/arch:IA32', '/Zl'])
            comp(ENGINE / 'e_crt_compat.cpp', d / 'e_crt_min.obj', ['/arch:IA32', '/Zl', '/DE_CRT_MIN'])
            comp(ENGINE / 'e_crt_ultof.c', d / 'e_crt_ultof.obj', ['/arch:IA32', '/Zl'])
            comp(ENGINE / 'e_crt_exp.c', d / 'e_crt_exp.obj', ['/arch:SSE2', '/Zl'])
            common = [d / 'yolo_lib_s.obj', d / 'fnshare_s.obj', d / 'e_crt_exp.obj',
                      *[d / Path(n).with_suffix('.obj') for n in SOURCES]]
            run('lib', ['/nologo', '/MACHINE:X86', '/OUT:' + str(OUTPUT / (NAME + '_static.lib')),
                        *common, d / 'e_crt_compat.obj', d / 'e_crt_ultof.obj'])
            run('lib', ['/nologo', '/MACHINE:X86', '/OUT:' + str(OUTPUT / (NAME + '_static_modern.lib')),
                        *common, d / 'e_crt_min.obj'])
        elif stage == 'smoke':
            d = BUILD / 'smoke'
            test = ROOT / 'tests' / 'fne_smoke.c'
            dynamic = d / 'dynamic.obj'
            comp(test, dynamic)
            run('link', ['/nologo', '/MACHINE:X86', '/OUT:' + str(dynamic.with_suffix('.exe')), dynamic, *WINLIBS])
            shutil.copyfile(OUTPUT / (NAME + '.fne'), d / 'verify.fne')
            run(dynamic.with_suffix('.exe'), ['build/smoke/verify.fne'])
            static = d / 'static.obj'
            comp(test, static, ['/DSMOKE_STATIC', '/Zl'])
            modern = d / 'modern.exe'
            run('link', ['/nologo', '/MACHINE:X86', '/OUT:' + str(modern), static,
                         OUTPUT / (NAME + '_static_modern.lib'), 'libcmt.lib', *WINLIBS])
            run(modern, [])
            if args.vc98:
                old = d / 'legacy.exe'
                run(args.vc98 / 'Bin' / 'link.exe', ['/nologo', '/MACHINE:IX86', '/OUT:' + str(old), static,
                    OUTPUT / (NAME + '_static.lib'), 'libcmt.lib', *WINLIBS], libpath=args.vc98 / 'Lib')
                run(old, [])
        elif stage == 'tests':
            d = BUILD / 'dynamic'
            for name in ('test_ops', 'test_post_decode', 'test_detect'):
                obj = BUILD / 'tests' / (name + '.obj')
                comp(ENGINE / (name + '.c'), obj, ['/DYOLO_STATIC'])
                run('link', ['/nologo', '/MACHINE:X86', '/OUT:' + str(obj.with_suffix('.exe')), obj,
                             *[d / Path(n).with_suffix('.obj') for n in SOURCES], *WINLIBS])


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(str(error))

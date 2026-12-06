# ==============================================================================================
# llama-native-tools/wrapper/CMakeLists.txt - the codebrix_llama shared library
# ==============================================================================================
#
# WHAT THIS IS
#   Our own CMake project (never part of the vendored tree) that builds the vendored llama.cpp
#   as STATIC archives and links every one of them, whole-archive, into ONE shared library:
#
#       libcodebrix_llama.so / libcodebrix_llama.dylib / codebrix_llama.dll
#
#   plus the three small C programs this folder's verification gate uses (smoke-test,
#   generate-test-model, conformance-check). CodeBrix.Audio does the same thing with a wrapper
#   project around vendored miniaudio; the point is that the vendored tree in ../llama.cpp/
#   is NEVER edited - everything CodeBrix-specific lives here.
#
# WHY ONE LIBRARY
#   Built the upstream way (BUILD_SHARED_LIBS=ON) llama.cpp produces six shared libraries
#   (libllama, libggml, libggml-base, libggml-cpu, libggml-blas, libggml-metal) chained by
#   @rpath / RPATH. Six files means six export lists, six smoke loads and a resolver that
#   loads them in order. One file means the package, the gate and the managed resolver look
#   exactly like the family's other native packages (dav1d, pdfium, miniaudio). Proven on
#   2026-09-15 on the Intel Mac mini: static build + whole-archive link + dlopen probe.
#
# HOW IT IS DRIVEN
#   The platform scripts configure it like this (values from ../linux/pins.env):
#
#       cmake -S <this folder> -B <build dir> -G Ninja \
#             -DLLAMA_SOURCE_DIR=<scratch copy of ../llama.cpp with patches applied> \
#             -DCODEBRIX_LLAMA_RID=<rid> -DCODEBRIX_LLAMA_BUILD_INFO="<text>" \
#             $LLAMA_CMAKE_OPTIONS $LLAMA_CMAKE_OPTIONS_<ARCH>
#       cmake --build <build dir>
#
#   A hand-run configure works too (LLAMA_SOURCE_DIR may point straight at ../llama.cpp for an
#   experiment), but the settings that the gate depends on are FORCED below so they cannot be
#   forgotten: static archives, PIC, no OpenMP (and no OpenMP download), no KleidiAI download,
#   no HTTP client, libmtmd built, mtmd's ffmpeg video helper left out.
#
# LIBMTMD (from 2026-11-30)
#   The library also carries upstream's libmtmd (tools/mtmd): multimodal input - images and audio
#   turned into embeddings - and audio OUTPUT, i.e. text-to-speech such as Qwen3-TTS. Its public C
#   API (mtmd.h, mtmd-helper.h; every function is mtmd_* or mtmd_helper_*) is exported beside
#   llama_* / ggml_* / gguf_*. It is built through upstream's own switch for exactly this case,
#   LLAMA_BUILD_MTMD ("build tools/mtmd library standalone" - the rest of tools/ and common/ are
#   neither vendored nor built), and folded in whole-archive like everything else. It needs the
#   header-only vendor/ libraries (miniaudio, stb_image, sheredom) and the small static
#   vendor-hash archive (xxhash, sha1, sha256); all of them are in the vendored snapshot, and
#   none of their symbols is exported.
# ==============================================================================================

cmake_minimum_required(VERSION 3.24)   # $<LINK_LIBRARY:WHOLE_ARCHIVE,...> arrived in 3.24

project(codebrix_llama LANGUAGES C CXX)

# ----------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------
set(LLAMA_SOURCE_DIR "" CACHE PATH
    "The llama.cpp tree to build: normally the scratch copy of ../llama.cpp that the platform script made.")
set(CODEBRIX_LLAMA_RID "" CACHE STRING
    "The .NET runtime identifier this build is for (win-x64, osx-arm64, linux-riscv64, ...). Baked into codebrix_llama_build_info().")
set(CODEBRIX_LLAMA_BUILD_INFO "" CACHE STRING
    "Free text baked into codebrix_llama_build_info(): upstream commit/tag, RID, build date. Set by the platform scripts from pins.env.")

if (NOT LLAMA_SOURCE_DIR OR NOT EXISTS "${LLAMA_SOURCE_DIR}/CMakeLists.txt" OR NOT EXISTS "${LLAMA_SOURCE_DIR}/ggml/CMakeLists.txt")
    message(FATAL_ERROR
        "LLAMA_SOURCE_DIR must point at a llama.cpp source tree (it is '${LLAMA_SOURCE_DIR}').\n"
        "The platform scripts set it to a scratch copy of llama-native-tools/llama.cpp/; for a "
        "hand-run configure pass -DLLAMA_SOURCE_DIR=<path to llama-native-tools/llama.cpp>.")
endif()
if (NOT CODEBRIX_LLAMA_RID)
    message(WARNING "CODEBRIX_LLAMA_RID is not set; codebrix_llama_build_info() will say 'unknown-rid'. The platform scripts always set it.")
    set(CODEBRIX_LLAMA_RID "unknown-rid")
endif()
if (NOT CODEBRIX_LLAMA_BUILD_INFO)
    set(CODEBRIX_LLAMA_BUILD_INFO "hand-run build, no build info recorded")
endif()

# ----------------------------------------------------------------------------------------------
# Settings the gate depends on, FORCED so they survive a hand-run configure. Everything else
# (baseline flags, Metal, BLAS, build type) comes from pins.env on the command line.
# ----------------------------------------------------------------------------------------------
set(BUILD_SHARED_LIBS OFF CACHE BOOL "codebrix_llama: llama and ggml are built as static archives and folded into one shared library" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(GGML_OPENMP OFF CACHE BOOL "codebrix_llama: no OpenMP - it would add a libgomp/vcomp dependency" FORCE)
set(GGML_OPENMP_FETCH OFF CACHE BOOL "codebrix_llama: ON would make CMake download LLVM's OpenMP installer from GitHub" FORCE)
set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "codebrix_llama: ON would make CMake download KleidiAI from GitHub" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "codebrix_llama: backends are compiled in" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "codebrix_llama: no HTTPS client" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "codebrix_llama: no HTTPS client" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
# libmtmd, without the rest of tools/ (see LIBMTMD above). MTMD_VIDEO is upstream's ffmpeg video
# helper: it would compile mtmd-helper-video-ffmpeg.cpp, which SPAWNS an ffmpeg/ffprobe binary found
# on PATH to decode video. A library loaded into someone else's process must not start programs it
# finds on PATH, and video input is not what this package uses libmtmd for, so it is left out; the
# mtmd_helper_video_* entry points still exist and simply report that no decoder is available
# unless the caller supplies its own (mtmd_helper_video_decoder).
set(LLAMA_BUILD_MTMD ON CACHE BOOL "codebrix_llama: build libmtmd (tools/mtmd) and fold it into the library" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "codebrix_llama: no ffmpeg subprocess video helper" FORCE)
set(LLAMA_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(GGML_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ----------------------------------------------------------------------------------------------
# Debug information in a RELEASE build. Release optimisation (-O3 / /O2) is unchanged; this only
# adds the symbol tables and line tables. The platform scripts STRIP the shipped library, so the
# package carries none of it - but the pre-strip twin kept under ../unstripped/ (and the .dSYM
# on macOS, the .pdb on Windows) can then symbolise a crash dump from the field. Without this
# the twins would be as useless as the stripped file (found on the first osx-x64 run:
# "dsymutil: no debug symbols in executable"). Code generation is not affected.
# ----------------------------------------------------------------------------------------------
if (MSVC)
    add_compile_options("$<$<CONFIG:Release>:/Zi>")
    add_link_options("$<$<CONFIG:Release>:/DEBUG>")
else()
    add_compile_options("$<$<CONFIG:Release>:-g>")
endif()

# ----------------------------------------------------------------------------------------------
# Windows: NOTHING is marked __declspec(dllexport) in the vendored code. The public API macros
# (LLAMA_API / GGML_API) expand to dllexport only when the *_SHARED and *_BUILD symbols are
# defined, and we deliberately leave them undefined, so the vendored objects carry no export
# directives at all. The export surface is instead a module-definition file GENERATED from the
# static archives after they are built (see the WIN32 block below and exports-windows.cmake) -
# the same rule the version script / symbol list apply on ELF and Mach-O.
#
# The first design defined all four macros globally. The first real win-x64 run (2026-09-15)
# showed why that is wrong: upstream also marks INTERNAL C++ functions with LLAMA_API / GGML_API
# (src/llama-ext.h, ggml/src/ggml-impl.h), and on Windows a dllexport cannot be taken back by a
# .def file - the linker merges the two - so 22 C++-mangled names leaked out of the DLL. Without
# the macros, nothing leaks and the .def is the single source of truth.
# ----------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------
# macOS: the deployment target is only an honest floor if no code path calls an API that is
# newer than it. Clang knows the availability of every SDK symbol and warns on an unguarded use
# newer than the target; the linker would otherwise turn such a symbol into a WEAK import that
# loads fine on an older Mac and then crashes on a null pointer when first called. Promoting the
# warning to an error makes the floor in pins.env something the build proves, not just stamps.
# Found on 2026-09-15: at an 11.0 target, Accelerate's cblas_sgemm$NEWLAPACK$ILP64 (13.3+) was
# weak-imported by both macOS slices. Uses guarded with @available (ggml-metal's macOS-15
# residency sets) do not trigger it. Applies to C, C++ and Objective-C alike.
# ----------------------------------------------------------------------------------------------
if (APPLE)
    add_compile_options(-Werror=unguarded-availability-new)
endif()

# ----------------------------------------------------------------------------------------------
# Windows: the STATIC CRT, set as a VARIABLE here - BEFORE the vendored tree is added - so that
# EVERY target that tree defines is created with it, not only the archives folded in
# whole-archive below. Those also get the property set on them one by one (the WIN32 block
# further down), which is all this build did until 2026-12-06; at b12891 that stopped being
# enough. libmtmd links a small private archive, vendor-hash (xxhash, sha1, sha256), which is
# deliberately NOT in the whole-archive list - only the objects mtmd references are wanted - so
# nothing set its runtime library, it compiled /MD, and the first b12891 win-x64 link failed:
#   vendor-hash.lib(hash.cpp.obj) : error LNK2038: mismatch detected for 'RuntimeLibrary':
#   value 'MD_DynamicRelease' doesn't match value 'MT_StaticRelease' in mtmd.lib(...)
#   codebrix_llama.dll : fatal error LNK1319: 1 mismatches detected
# CMP0091 is NEW here (cmake_minimum_required 3.24), so this variable initialises
# MSVC_RUNTIME_LIBRARY on every target created after it, named in this file or not - which is
# also why a private archive upstream adds in some future snapshot needs no change here. The
# per-target loop below is left in place: it is what the gate's troubleshooting notes point at,
# and setting the same value twice costs nothing.
# ----------------------------------------------------------------------------------------------
if (MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# ----------------------------------------------------------------------------------------------
# The vendored tree, as a subdirectory. EXCLUDE_FROM_ALL so only what codebrix_llama pulls in
# gets built. Its targets are the static archives: mtmd, llama, ggml, ggml-base, ggml-cpu, and
# the optional ggml-blas / ggml-metal on macOS. (vendor-hash, the one static archive mtmd links
# privately, comes in as an ordinary link dependency of mtmd - only the objects mtmd references
# are pulled from it, and none of its symbols is exported.)
# ----------------------------------------------------------------------------------------------
add_subdirectory("${LLAMA_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)

if (NOT TARGET mtmd)
    message(FATAL_ERROR
        "codebrix_llama: the vendored tree did not define the mtmd target. LLAMA_BUILD_MTMD is forced ON above; "
        "check that llama.cpp/tools/mtmd/ is present in the vendored snapshot (see llama.cpp/UPSTREAM.txt).")
endif()

set(_codebrix_llama_archives "")
foreach (_t IN ITEMS mtmd llama ggml ggml-base ggml-cpu ggml-blas ggml-metal)
    if (TARGET ${_t})
        list(APPEND _codebrix_llama_archives ${_t})
    endif()
endforeach()
message(STATUS "codebrix_llama: folding these static archives whole-archive into the shared library: ${_codebrix_llama_archives}")

# ----------------------------------------------------------------------------------------------
# The shared library
# ----------------------------------------------------------------------------------------------
add_library(codebrix_llama SHARED codebrix_llama.c)

target_compile_definitions(codebrix_llama PRIVATE
    "CODEBRIX_LLAMA_RID=\"${CODEBRIX_LLAMA_RID}\""
    "CODEBRIX_LLAMA_BUILD_INFO=\"${CODEBRIX_LLAMA_BUILD_INFO}\"")

# Whole-archive: every object of every archive goes in, including the backend registrations
# that nothing references by name. $<LINK_LIBRARY:WHOLE_ARCHIVE,...> becomes -force_load on
# Apple ld, --whole-archive/--no-whole-archive on GNU ld / lld, and /WHOLEARCHIVE: on MSVC.
# The archives' own usage requirements (Accelerate, Metal, Threads, ...) propagate as usual.
target_link_libraries(codebrix_llama PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,${_codebrix_llama_archives}>")

# Unversioned, package-unique file names - the managed LibraryImport("codebrix_llama") probes
# exactly libcodebrix_llama.so / libcodebrix_llama.dylib / codebrix_llama.dll and follows no soname.
set_target_properties(codebrix_llama PROPERTIES
    OUTPUT_NAME "codebrix_llama"
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

if (APPLE)
    # Install name @rpath/libcodebrix_llama.dylib - .NET's resolver loads by absolute path, but a
    # dylib whose install name is an absolute build-machine path is wrong in every other context.
    set_target_properties(codebrix_llama PROPERTIES
        MACOSX_RPATH ON
        INSTALL_NAME_DIR "@rpath"
        BUILD_WITH_INSTALL_NAME_DIR ON)
    # Export ONLY the public C API. The vendored objects were not compiled with hidden
    # visibility (they are upstream's own flags), so without this every internal C++ symbol of
    # llama and ggml would be exported too - ~thousands of them. (Windows: exports-windows.cmake.)
    target_link_options(codebrix_llama PRIVATE
        "-Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/exports-macos.txt")
elseif (UNIX)
    # Same export restriction, expressed as a GNU ld / lld version script; plus:
    #   -static-libstdc++ -static-libgcc   the C++ runtime is INSIDE the .so, so the only
    #                                      dynamic dependencies are glibc's own (the allowed list
    #                                      in pins.env) - a user's distro libstdc++ is never a
    #                                      compatibility question
    #   -Wl,-z,defs                        an undefined symbol fails the link here, not at dlopen
    # NOT -Wl,--exclude-libs,ALL. It looked like belt and braces with the version script, but on
    # ELF that option marks every symbol coming from a static archive as HIDDEN, and hidden
    # visibility beats a version script's `global:` list - the first linux-x64 run (2026-09-15)
    # produced a library that exported only the two codebrix_llama_* functions, and the gate
    # tools failed to link against it. The version script alone gives the exact surface wanted.
    target_link_options(codebrix_llama PRIVATE
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports-linux.map"
        -static-libstdc++ -static-libgcc
        -Wl,-z,defs)
    target_link_libraries(codebrix_llama PRIVATE m pthread dl)
elseif (WIN32)
    # The static CRT keeps the DLL free of any Visual C++ Redistributable dependency, so
    # KERNEL32 (and the other in-box system DLLs) are all `dumpbin /dependents` may list.
    set_property(TARGET codebrix_llama PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    foreach (_t IN LISTS _codebrix_llama_archives)
        set_property(TARGET ${_t} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    endforeach()

    # The export surface: a .def file generated from the static archives once they exist, by
    # exports-windows.cmake (read its header). dumpbin ships with the MSVC toolset, beside the
    # linker, whichever host/target combination vcvarsall selected - including the x64-hosted
    # ARM64 tools of the cross route - so it is looked for there first.
    get_filename_component(_codebrix_linker_dir "${CMAKE_LINKER}" DIRECTORY)
    find_program(CODEBRIX_LLAMA_DUMPBIN NAMES dumpbin HINTS "${_codebrix_linker_dir}"
                 DOC "dumpbin.exe, used to read the static archives' symbol tables for the export list")
    if (NOT CODEBRIX_LLAMA_DUMPBIN)
        message(FATAL_ERROR
            "codebrix_llama: dumpbin.exe was not found (looked beside the linker, ${_codebrix_linker_dir}, and on PATH). "
            "It ships with the MSVC C++ toolset; run from a developer environment (the platform scripts do this).")
    endif()
    set(_codebrix_def "${CMAKE_BINARY_DIR}/codebrix_llama-exports.def")
    set(_codebrix_archive_args "")
    set(_i 0)
    foreach (_t IN LISTS _codebrix_llama_archives)
        list(APPEND _codebrix_archive_args "-DARCHIVE_${_i}=$<TARGET_FILE:${_t}>")
        math(EXPR _i "${_i} + 1")
    endforeach()
    add_custom_command(
        OUTPUT "${_codebrix_def}"
        COMMAND "${CMAKE_COMMAND}"
                "-DDUMPBIN=${CODEBRIX_LLAMA_DUMPBIN}"
                "-DOUTPUT=${_codebrix_def}"
                "-DARCHIVE_COUNT=${_i}"
                ${_codebrix_archive_args}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/exports-windows.cmake"
        DEPENDS ${_codebrix_llama_archives} "${CMAKE_CURRENT_SOURCE_DIR}/exports-windows.cmake"
        COMMENT "codebrix_llama: generating the export list (.def) from the static archives"
        VERBATIM)
    # A .def among a target's sources is passed to the MSVC-style linker as /DEF:.
    target_sources(codebrix_llama PRIVATE "${_codebrix_def}")
endif()

# ----------------------------------------------------------------------------------------------
# The gate's own programs. They are NOT shipped. They link against the vendored headers only
# where they must (the model generator and the conformance checker use gguf.h / llama.h); the
# smoke test deliberately uses NO llama.cpp header - it loads the finished library the way .NET
# does and resolves every entry point by name.
# ----------------------------------------------------------------------------------------------
set(_tools_dir "${CMAKE_CURRENT_SOURCE_DIR}/..")

add_executable(smoke-test "${_tools_dir}/smoke-test.c")
if (UNIX AND NOT APPLE)
    target_link_libraries(smoke-test PRIVATE dl)
endif()

add_executable(generate-test-model "${_tools_dir}/test-vectors/generate-test-model.c")
target_include_directories(generate-test-model PRIVATE "${LLAMA_SOURCE_DIR}/ggml/include")
target_link_libraries(generate-test-model PRIVATE codebrix_llama)
if (UNIX)
    target_link_libraries(generate-test-model PRIVATE m)
endif()

add_executable(conformance-check "${_tools_dir}/test-vectors/conformance-check.c")
target_include_directories(conformance-check PRIVATE "${LLAMA_SOURCE_DIR}/include" "${LLAMA_SOURCE_DIR}/ggml/include")
target_link_libraries(conformance-check PRIVATE codebrix_llama)
if (UNIX)
    target_link_libraries(conformance-check PRIVATE m)
endif()

# On Windows the two tools link against the import library and need the DLL beside them at
# run time; the platform script copies it. On Unix they carry an rpath to the build tree.
# The Windows tools also get the static CRT: a cross-built win-arm64 ships them in a zip to be
# run on an ARM64 machine that may have no Visual Studio, and a tool that fails to start for
# want of VCRUNTIME140.dll would look exactly like a gate failure.
if (WIN32)
    set_property(TARGET smoke-test generate-test-model conformance-check
                 PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
if (APPLE)
    set_target_properties(generate-test-model conformance-check PROPERTIES
        BUILD_RPATH "@loader_path")
elseif (UNIX)
    set_target_properties(generate-test-model conformance-check PROPERTIES
        BUILD_RPATH "$ORIGIN")
endif()

================================================================================
llama-native-tools/unstripped - the durable home for pre-strip binaries
================================================================================

UNLIKE output/, THIS FOLDER IS COMMITTED. It exists so the unstripped mate of
every binary shipped in the package survives the machine it was built on
(../output/ is git-ignored and disposable). These files are needed for crash
triage: a stripped release binary in a crash dump can only be symbolised from
its unstripped twin. Nothing here is shipped, and nothing here is an input to
any build or pack step.

One folder per runtime identifier, mirroring runtimes/<rid>/native/ in the
package tree:

  <rid>/libcodebrix_llama.so.xz    the pre-strip ELF (Linux), xz-compressed -
                                   see THE LINUX TWINS ARE COMPRESSED below
  <rid>/libcodebrix_llama.dylib    the pre-strip Mach-O (macOS)
  <rid>/libcodebrix_llama.dylib.dSYM/
                                   the macOS debug-symbol bundle
  <rid>/codebrix_llama.pdb         Windows debug symbols (the wrapper builds
                                   Release with /Zi and /DEBUG, so one is always
                                   produced). A Windows DLL carries no debug
                                   info itself and there is no strip step; the
                                   .pdb IS the twin, and a debugger matches it to
                                   the DLL by the GUID+age in the DLL's RSDS
                                   record (dumpbin /headers, "Format: RSDS")

Verify any file two ways:

  1. sha256. SHA256SUMS beside this file lists every file AS STORED HERE (so
     `sha256sum -c SHA256SUMS` runs as-is; for the Linux twins that is the .xz
     archive). The "SHA256 unstripped" line of each RID's entry in
     ../BUILD-PROVENANCE.txt is the hash of the UNCOMPRESSED binary; for Linux
     check it with
        xz -dc <rid>/libcodebrix_llama.so.xz | sha256sum
  2. Linux: the GNU build-id equals the shipped binary's -
        xz -dk <rid>/libcodebrix_llama.so.xz      (writes the .so beside it)
        readelf -n <rid>/libcodebrix_llama.so
        readelf -n ../../src/CodeBrix.Ollama.ModelRunner/runtimes/<rid>/native/libcodebrix_llama.so
     (delete the decompressed .so afterwards; only the .xz is committed)
     macOS: the LC_UUID equals the shipped dylib's (dwarfdump --uuid).
     Windows: with the .pdb beside a copy of the shipped DLL,
        dumpbin /pdbpath:verbose codebrix_llama.dll
     must say "PDB file found" (it checks the GUID and age, not the name).

  A WINDOWS CHECKOUT CAVEAT: `sha256sum -c SHA256SUMS` on Windows reports the
  dSYM bundles' Info.plist and Relocations .yml files as FAILED. Those are
  text files, and git's autocrlf rewrites their line endings on checkout (it
  also gives SHA256SUMS itself CRLF endings, so strip them first:
  `sed 's/\r$//' SHA256SUMS | sha256sum -c`). The binaries - the dylibs, the
  DWARF files, the .xz archives, the .pdb - verify fine everywhere. Verify the
  text files on macOS or Linux, or in a checkout with core.autocrlf=false.

THE LINUX TWINS ARE COMPRESSED
--------------------------------------------------------------------------------
An unstripped llama.cpp ELF carries full DWARF and is 80-115 MB - two of the
three were over GitHub's 100 MB per-file limit and could not be pushed at all.
Jeremy decided on 2026-09-15 to store the Linux twins xz-compressed instead
(`xz -T0 -9e -k`, 14-18 MB each; the raw .so is then deleted). This changes
nothing about their purpose: `xz -dk` restores the byte-identical binary, and
the sha256 and build-id checks above are done on that. The macOS twins and
their dSYM bundles are small enough to stay uncompressed; a Windows .pdb
follows whichever rule its size needs - both of the stored ones are
uncompressed today, and win-x64's is close enough to the limit that the rule
may change (STORED SO FAR, 2026-12-05).

STORED SO FAR
--------------------------------------------------------------------------------
  2026-12-05 - BOTH WINDOWS .pdb FILES REPLACED (llama.cpp b12891, with
             libmtmd, built with ../patches/001 and 002), which brings this
             folder into step with all seven shipped natives. The 2026-09-15
             win-x64 and win-arm64 entries further down describe the b10221
             twins, which were REPLACED, not kept. Both from the Windows 11 x64
             machine's output/ tree, both stored uncompressed:
  win-x64    codebrix_llama.pdb, 97,210,368 bytes (92.7 MiB - under GitHub's
             100 MB per-file limit, over its 50 MB warning; it was 58,265,600
             bytes at b10221, and libmtmd and the larger b12891 sources are the
             difference). sha256 1aa50faa.... RSDS
             {694EB8F0-98D2-45B2-9DA2-D7D4672D3B4D} age 1, verified with
             `dumpbin /pdbpath:verbose` against the shipped DLL at adoption.
  win-arm64  the CROSS-BUILT slice's codebrix_llama.pdb, 64,131,072 bytes
             (61.2 MiB), sha256 c673a1b4.... RSDS
             {14BC6D7A-1EDD-B9D0-4C4C-44205044422E} age 1, verified the same
             way. Its DLL has never been executed (../BUILD-PROVENANCE.txt);
             if a native ARM64 build ever replaces it, this .pdb goes with it.
             THE SIZE RULE, now that it matters: a Windows .pdb is stored
             uncompressed while it fits under 100 MB. win-x64's is within
             8 MB of that, so the next growth in the vendored source likely
             sends the Windows twins the way of the Linux ones, xz-compressed.

  2026-12-05 - ALL THREE LINUX TWINS REPLACED (llama.cpp b12891, with libmtmd,
             built with ../patches/001 and 002). The 2026-09-15 linux-x64,
             linux-arm64 and linux-riscv64 entries further down describe the
             b10221 twins, which were REPLACED, not kept. Now stored, all from
             this laptop's output/ tree (container route; arm64 and riscv64
             under qemu-user), each as libcodebrix_llama.so.xz (xz -9e):
  linux-x64  30,301,620 bytes; decompresses to the 162,972,424-byte
             unstripped ELF, sha256 b3c9babd.... Build-id
             2194c7a6ca0278e9cc97ae0a8a9a3cd310cd18b6, verified equal on the
             shipped file at adoption and after the xz round trip.
  linux-arm64 28,764,748 bytes; decompresses to the 157,739,568-byte
             unstripped ELF, sha256 b88ae90f.... Build-id
             e915e5ab13180f7a50d7171e887673f9326dc2b9, verified equal on the
             shipped file at adoption and after the xz round trip.
  linux-riscv64 22,757,904 bytes; decompresses to the 97,688,336-byte
             unstripped ELF, sha256 226660a4.... Build-id
             da790d9aecee904e9081d11557c0cbc01504d0fb, verified equal on the
             shipped file at adoption and after the xz round trip.

  2026-12-01 - BOTH macOS TWINS REPLACED AGAIN (llama.cpp b12891, with libmtmd,
             built with ../patches/001 and 002). The 2026-11-30 entry below
             describes the unpatched b12891 twins, which were REPLACED, not
             kept. Now stored, from the Apple Silicon Mac mini's output/ tree:
  osx-arm64  the 14,653,560-byte unstripped dylib (sha256 f13cb03b...) plus its
             .dSYM bundle (DWARF 72,056,844 bytes). LC_UUID
             BA5E67B1-0116-3FC2-8205-3117A0B2A25B, verified equal on the
             shipped file, the unstripped twin and the dSYM at adoption.
  osx-x64    the 9,763,408-byte unstripped dylib (sha256 8d288c86...) plus its
             .dSYM bundle (DWARF 73,062,189 bytes), from the CROSS route.
             LC_UUID 57152F66-CB63-34A4-BE4C-129C94120BB4, verified equal on the
             shipped file, the unstripped twin and the dSYM at adoption.

  2026-11-30 - BOTH macOS TWINS REPLACED (llama.cpp b12891, with libmtmd). The
             osx-x64 and osx-arm64 entries further down describe the b10221
             twins of 2026-09-15, which were REPLACED, not kept, under the rule
             below. Now stored, both from the Apple Silicon Mac mini's output/
             tree:
  osx-arm64  the 14,653,416-byte unstripped dylib (sha256 8d805637...) plus its
             .dSYM bundle (DWARF 72,055,752 bytes). LC_UUID
             120C9515-49F5-3533-A0B7-1FBF33AF91AD, verified equal on the
             shipped file, the unstripped twin and the dSYM at adoption.
  osx-x64    the 9,763,280-byte unstripped dylib (sha256 95cf5376...) plus its
             .dSYM bundle (DWARF 73,061,015 bytes), from the CROSS route
             (built on Apple Silicon, verified under Rosetta 2). LC_UUID
             BA26D270-C6E1-336B-8866-5E036A26D244, verified equal on the
             shipped file, the unstripped twin and the dSYM at adoption.
             The five Linux and Windows twins below are still the b10221 ones,
             matching the b10221 natives still in the package; they are
             replaced when those RIDs are rebuilt at b12891.

  osx-x64    (b10221, replaced 2026-11-30) stored 2026-09-15 from the Intel Mac mini's output/ tree - the
             5,195,632-byte unstripped dylib plus its 57 MB .dSYM bundle, from
             the REBUILD at the 13.3 floor (the 11.0-floor twin, LC_UUID
             5830F46C-EFA7-3F60-840C-45833A3F0831, was replaced, not kept).
             LC_UUID E98A82F7-4F50-3E3E-955F-96CC1242669A, verified equal on
             the shipped file, the unstripped twin and the dSYM at adoption.
             IMPORTANT: this build is not UUID-reproducible (see
             ../BUILD-PROVENANCE.txt), so a fresh rebuild's twin would carry
             a different UUID, would not match the shipped binary, and must
             never be substituted for the file stored here.
  linux-x64  (b10221, replaced 2026-12-05) stored 2026-09-15 from this laptop's output/ tree (container route,
             native x86_64) as libcodebrix_llama.so.xz, 17,829,980 bytes; it
             decompresses to the 114,326,288-byte unstripped ELF, full DWARF,
             sha256 40c32e86... (the BUILD-PROVENANCE "SHA256 unstripped" line).
             Build-id fd7e8b30909507f14bf523c03c402c40e1ae4f98, verified equal
             on the shipped file at adoption and again after the round trip
             through xz.
  linux-arm64 (b10221, replaced 2026-12-05) stored 2026-09-15 from this laptop's output/ tree (container
             route under qemu-user emulation) as libcodebrix_llama.so.xz,
             16,999,208 bytes; decompresses to the 112,111,304-byte unstripped
             ELF, sha256 321c65e1.... Build-id
             ed211a6aa0b77d2c5d13bf07eed093d6b448de27, verified equal on the
             shipped file at adoption and after the xz round trip.
  linux-riscv64 (b10221, replaced 2026-12-05) stored 2026-09-15 from this laptop's output/ tree (container
             route under qemu-user emulation) as libcodebrix_llama.so.xz,
             14,022,316 bytes; decompresses to the 79,725,640-byte unstripped
             ELF, sha256 2ff7bf71.... Build-id
             a85df2912e3d3a1c44d86cdb550fb6b38348eb8e, verified equal on the
             shipped file at adoption and after the xz round trip.
  osx-arm64  (b10221, replaced 2026-11-30) stored 2026-09-15 from the Apple Silicon Mac mini's output/ tree -
             the 5,524,600-byte unstripped dylib plus its 57 MB .dSYM bundle.
             LC_UUID 88DBABCC-377F-3BBB-A943-F3E67AD56808, verified equal on
             the shipped file, the unstripped twin and the dSYM at adoption.
             Same UUID caveat as osx-x64: a rebuild's twin is a different file.
  win-x64    stored 2026-09-15 from the Windows 11 x64 machine's output/ tree -
             codebrix_llama.pdb, 58,265,600 bytes (uncompressed; under the
             100 MB limit), sha256 b14d2269.... RSDS
             {0AD07C07-2F4B-48CC-A03C-C7EF14AF342B} age 1, verified with
             `dumpbin /pdbpath:verbose` against the shipped DLL at adoption.
             Same caveat as the others: a rebuild's .pdb carries a different
             GUID and is a different file.
  win-arm64  stored 2026-09-15 from the same x64 machine's output/ tree - the
             CROSS-BUILT slice's codebrix_llama.pdb, 40,366,080 bytes, sha256
             bbcb8c26.... RSDS {5CC5FCFE-D2A5-4BE0-4C4C-44205044422E} age 1,
             verified with `dumpbin /pdbpath:verbose` against the shipped DLL.
             Adopted by Jeremy's decision with the gate incomplete (the DLL has
             never been executed) - ../BUILD-PROVENANCE.txt. If it is ever
             replaced by a native ARM64 build, this .pdb goes with it.

THE RULE
--------------------------------------------------------------------------------
Whenever a newly built binary is adopted into runtimes/<rid>/native/, its
unstripped mate from the same build lands here in the same commit (Linux:
xz-compressed, raw .so deleted), and SHA256SUMS is extended with the file as
stored. A binary here that no longer matches the shipped one's
build-id/LC_UUID is stale and must be replaced, never kept alongside.

SIZE NOTE. These twins are several times the size of the shipped library
(the shipped osx-x64 dylib is about 4.2 MB; its unstripped mate plus dSYM is
larger still). Seven RIDs put on the order of 150-200 MB into git history
(the Linux twins counted compressed). Jeremy accepted that on 2026-09-15 for
the crash-triage value; the compression rule above is what keeps every single
file under GitHub's 100 MB limit.

At b12891 (2026-11-30) the macOS twins grew with libmtmd: the shipped dylibs
are 12.6 MB (arm64) and 7.8 MB (x64), and each dSYM's DWARF file is 72-73 MB -
still under the 100 MB limit, but over the 50 MB size at which GitHub prints a
warning on push. Expect that warning; it is not an error. The Linux twins will
grow the same way when they are rebuilt - check the compressed size against the
limit then.
================================================================================

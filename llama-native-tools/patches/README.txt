================================================================================
llama-native-tools/patches - local changes to the vendored llama.cpp source
================================================================================

FROM 2026-12-01 THIS FOLDER HOLDS TWO PATCHES, both for the Qwen3-TTS
VoiceDesign driver in CodeBrix.Ollama.ModelRunner (Jeremy's decision,
2026-11-30: if VoiceDesign needs a llama.cpp patch, "write it and keep
rolling"). Each file's header says what it fixes, where it applies, and when it
can be dropped.

  001-export-tok-embd-rows.patch
      src/llama-ext.h: extern "C" around llama_model_get_tok_embd() and
      llama_model_get_tok_embd_rows(). Upstream declares them LLAMA_API in a
      C++ header, so their symbols were mangled and no export list took them.
      The driver builds the talker's prompt rows - the reference's VoiceDesign
      layout, which upstream's helper cannot build - from rows of the
      token-embedding table, and reads them with _rows. Linkage only.

  002-qwen3tts-subtalker-temperature.patch
      tools/mtmd (models/models.h, models/qwen3tts-gen.cpp, mtmd-graph.cpp, and
      a comment in mtmd.cpp): the Qwen3-TTS code predictor divides its logits
      by mtmd_gen_inp::temp before top-k/top-p, as the reference's
      subtalker_temperature (0.9) does. Upstream passed the value down and then
      dropped it ("TODO: handle this on graph"), so every acoustic code was
      drawn at 1.0.

Both are applied by every platform's build. On 2026-12-01 they were applied
and gated on osx-arm64 and osx-x64, and on 2026-12-05 on linux-x64,
linux-arm64, linux-riscv64, win-x64 and win-arm64 - so every one of the seven
shipped natives carries both patches (../BUILD-PROVENANCE.txt; win-arm64 is a
cross build whose executing checks are unrun, as its entry there says). The
shared smoke test (../smoke-test.c) requires the two exported getters, so a
build without patch 001 fails its gate. Before this, all seven RIDs were built
from the b10221 snapshot (2026-09-15) and both macOS slices from the b12891
snapshot (2026-11-30) without any patch.

WHY THE FOLDER EXISTS ANYWAY
--------------------------------------------------------------------------------
The vendored source in ../llama.cpp/ is an unmodified upstream snapshot and must
stay that way - that is what makes it verifiable against upstream (see
../llama.cpp/UPSTREAM.txt). If a build ever does need a source change, it
belongs here as a patch file, never as an edit in ../llama.cpp/.

Note that most things that LOOK like they need a source change do not: the
whole build configuration is CMake options in ../linux/pins.env, and everything
CodeBrix-specific (the single-library link, the export lists, the identity
functions, the gate tools) lives in ../wrapper/ and ../test-vectors/, outside
the vendored tree. A patch is the last resort, for an actual upstream bug.

HOW A PATCH WOULD BE USED
--------------------------------------------------------------------------------
  1. Name it NNN-short-description.patch (e.g. 001-riscv-scalar-fallback.patch),
     produced with `git diff` or `diff -u` against the vendored tree, with paths
     relative to ../llama.cpp/ (i.e. -p1 applies from inside llama.cpp/).

  2. Head the file with a comment block: what it fixes, which platforms it
     applies to, the upstream issue or pull-request link if there is one, and
     the date it can be dropped (normally: when the vendored snapshot is next
     bumped to a commit that contains the fix).

  3. The build scripts copy ../llama.cpp/ into a scratch directory, apply every
     patch in this folder in filename order with `patch -p1` (Linux, macOS) or
     `git apply -p1` (Windows), and build there. If a patch fails to apply the
     build stops - patches are never applied "best effort".

  4. Record it in ../BUILD-PROVENANCE.txt (the "Patches applied" line of every
     affected RID) and in ../../THIRD-PARTY-NOTICES.txt (the "Modifications"
     line of the llama.cpp entry), because a patched binary is no longer plain
     upstream llama.cpp and the licence requires the change to be stated.

     DONE: ../../THIRD-PARTY-NOTICES.txt describes the b12891 snapshot, its
     WHAT WAS MODIFIED section names both patches and what each one changes,
     and entry 21 covers the vendor/ libraries libmtmd compiles with their
     licences. Checked file by file on 2026-12-05, when the two Windows
     natives were rebuilt and the last "when they are rebuilt" sentences in it
     were replaced by what is now true.
================================================================================

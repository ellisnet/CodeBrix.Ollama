================================================================================
EXTRAS-README: CodeBrix.Ollama
Samples, tools and other non-package content in this repository
================================================================================

  src/CodeBrix.Ollama.Core/
      A THIRD LIBRARY PROJECT THAT IS NOT A THIRD NUGET PACKAGE. It holds the
      code both libraries need - the hand-written ONNX codec with its protocol
      buffer reader and writer, and the tokenizer primitives - and is never
      packed on its own: each of the two packable projects references it and
      packs its DLL inside its own package, so neither package gains a
      dependency and neither library depends on the other. Everything in it is
      internal, so it is invisible to a consuming application even though the
      assembly sits beside the one it is using. MAINTAINER-README.txt, "THE
      Core PROJECT", has the whole of the decision, the compatibility guard
      that turns a mixture of package versions into one clear message, and the
      two-package release check.

  tests/CodeBrix.Ollama.Core.Tests/
      The shared project's own suite: the codec's round trip over its checked-in
      fixtures, the merge-table reading, the cap on sub-graph nesting (on the
      way in and on the way out), the compatibility guard, and the fence
      that hashes the shared project's whole non-private surface against a
      recorded value so that a change to it cannot ship without the guard's
      revision being bumped. Entirely offline and gated by nothing.

  llama-native-tools/
      Everything needed to build the native llama.cpp libraries shipped inside
      the ModelRunner package: the vendored llama.cpp source subset, the build
      scripts for every supported RID, the smoke test, the conformance test
      vectors, and the build provenance record. Nothing in this folder is
      compiled by a `dotnet build`; see its README.txt.

  tests/CodeBrix.Ollama.ModelManager.Probe/
      A console application, not a test project and not packed. It makes the
      observations that only a whole process can make: whether a full import,
      list, resolve and materialize cycle ever loads the CodeBrix.Python
      assembly (it must not), whether a whole pass-through export to ONNX
      loads it either (it must not), whether a whole reduction through the
      MANAGED engine loads it either (it must not - that is the fence for
      making a graph smaller with nothing installed), whether a process that
      has quantized a real graph through the Python engine still ends by
      itself (it must), and
      what happens to a process that starts a Python interpreter - one that
      ends it, one whose host already had one, one that never ends it at all,
      and one whose host named its own library in code. Both ModelManager test
      projects run it as a child process; it prints one "key: value" line per
      fact.

  tests/CodeBrix.Ollama.ModelManager.Python.Tests/
      A second test executable, beside the offline one, for the tests that need
      a real CPython: exporting and reducing real published models, and the
      comparison that requires this library's own managed reduction engine and
      ONNX Runtime's own tools to write the same bytes. It is separate because
      an interpreter belongs to a process, is started once and cannot be
      restarted. Every test in it is gated; with the gate shut the run starts
      nothing. MAINTAINER-README.txt has the recipe.

  tests/CodeBrix.Ollama.EndToEnd.Tests/
      A third test executable, and THE ONLY PROJECT IN THIS REPOSITORY THAT
      REFERENCES BOTH LIBRARIES. The two packages must not depend on each
      other, so the one place where a model the store made is loaded and run by
      the runner is a test project: it pulls a real checkpoint, converts it to
      GGUF, hands the resolved path to the runner and compares what the model
      generates with what the checkpoint's own framework generates. It is also
      where the store's quantization meets the runner's - the store takes the
      quantizer as a delegate, and the lambda that fills it is written here,
      because that is where a consumer writes it too. Every test
      in it is gated; with the gate shut the whole assembly skips and nothing
      is downloaded, converted or loaded. MAINTAINER-README.txt has the recipe
      and the measurements. The speech classes are the one exception to the
      pulling: they read a store a maintainer has already filled - see SPEECH
      MODEL LIVE TESTS below.

  samples/ModelQueryTool - a sample application, work in progress.

  samples/SpeechModelTester/
      A console application, not packed, that tests the three text-to-speech
      models END TO END, from the publishers' original files to a WAV file:
      Maya1 (with the SNAC 24 kHz decoder), Qwen3-TTS 1.7B VoiceDesign and
      VoxCPM2. It is how the speech features of the two packages are tested
      together, as an application uses them: one run pulls each publisher's
      repository at a pinned commit into a model store (only when the
      settings allow downloading), runs the one-time ModelManager setup that
      has not been done yet (the GGUF conversion, the SNAC decoder export, the
      int8 VoxCPM2 export), loads the model with ModelRunner, synthesizes,
      writes the WAV with ModelRunner's WaveFile and prints a summary that
      includes the seed, so that the run can be repeated. Like the two
      packages, its two libraries do not reference each other: the only
      project that references ModelManager hands plain paths to the only one
      that references ModelRunner. Nothing is installed and no Python is
      started at any step.

        dotnet build -c Release \
            samples/SpeechModelTester/src/SpeechModelTester
        samples/SpeechModelTester/src/SpeechModelTester/bin/Release/net10.0/SpeechModelTester \
            samples/SpeechModelTester/examples/maya1-pcm16.json

      THE SETTINGS FILE is one JSON object - comments and a trailing comma
      allowed, keys case-sensitive, an unknown or repeated key an error, every
      problem reported at once - naming the model (maya1,
      qwen3-tts-voicedesign or voxcpm2), the text, the voice description,
      whether downloading is allowed, the store folder and the output .wav,
      and optionally a language (Qwen3-TTS only), a seed, the WAV format
      (pcm16 or float32) and generation overrides. Relative paths resolve
      against the settings file's folder, a leading "~" is refused, and a
      store folder whose parent does not exist is refused, so that a store on
      an unmounted /Volumes/<name>/ is never created on the boot drive. While a
      setup runs, TMPDIR points at a scratch folder inside the store.
      examples/ holds one settings file per model and the live-run files;
      the WAVs they write go to output/, which git ignores (the rule is
      anchored, /output/, so that it does not also ignore the source folder
      src/SpeechModelTester/Output/ on a case-insensitive disk).

      EXIT CODES: 0 speech written; 1 usage; 2 settings, including an override
      or a language the model refuses (checked before anything is
      downloaded); 3 files missing and downloading not allowed; 4 a step not
      implemented (none of the three today); 5 download failed; 6 anything
      else (--verbose adds the stack trace); 130 cancelled with Ctrl+C.

      Measured on the Apple-silicon Mac mini (M2 Pro, Release, 2026-12-01),
      generation time against the audio's length: Maya1 about 4 x real time;
      Qwen3-TTS VoiceDesign FASTER than real time (about 20 frames a second
      against 12.5 per second of audio; loads in 6-6.5 s cold, about 1 s
      warm); VoxCPM2 about 20 x (1 min 42 s for a 4.96 s sentence, 48 kHz; its
      int8 export is 18 files, 3.27 GB). All three repeat bit for bit per
      seed, across processes. The sample's own tests (its tests/ folder) reach
      no network and load no model. samples/SpeechModelTester/README.txt is
      the whole story: the pins, the setups, the overrides, the seams, and how
      to add a model.


SPEECH MODEL LIVE TESTS
=======================
Four classes in CodeBrix.Ollama.EndToEnd.Tests run the speech models on their
real weights, out of a model store a maintainer has ALREADY FILLED; they
download and convert nothing themselves.

  Maya1SpeechLiveTests       the model card's prompt against the real
                             tokenizer; one sentence twice with one seed
                             (identical samples) and a shorter one
  Qwen3TtsSpeechLiveTests    VoiceDesign: the reference's prompt slicing
                             against the real tokenizer; two described voices,
                             repeatable; the code predictor's temperature
                             reaching the projector (llama-native-tools patch
                             002); a refused concurrent call and a
                             cancellation that leaves the model usable; and
                             the Base checkpoint without a description, when
                             the store holds it (skipped otherwise)
  VoxCpm2SpeechLiveTests     one sentence in two designed voices, ended by the
                             stop head, 48 kHz, a seed repeating itself
  SnacDecoderReferenceTests  the store's managed SNAC decoder graph, run by
                             the runner, against a double-precision C#
                             reference written from the publisher's layers.py:
                             two small synthetic checkpoints made in the test
                             (the live gate alone), and the published weights
                             out of the store

What they check is what can be checked without a listener - length, level,
pitch, the stop and repeatability - and every one leaves its WAV files behind
so that a person can LISTEN.

  CODEBRIX_OLLAMA_RUN_LIVE_TESTS=1     the gate every one of them carries
  CODEBRIX_OLLAMA_SPEECH_STORE         the filled store; unset, every test
                                       that needs it skips
  CODEBRIX_OLLAMA_SPEECH_OUTPUT_DIR    optional: where the WAVs go; unset, the
                                       store's tmp/maya1-live,
                                       tmp/qwen3tts-live or tmp/voxcpm2-live

The names the classes expect in the store (Infrastructure/SpeechStore.cs and
VoxCpm2SpeechLiveTests, which pin the commits):

  hf.co/maya-research/maya1:gguf
  hf.co/hubertsiuzdak/snac_24khz and hf.co/hubertsiuzdak/snac_24khz:onnx
  hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign:<commit>-gguf
  hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base:<commit>-gguf      (optional)
  hf.co/openbmb/VoxCPM2:<commit>-onnx

A store samples/SpeechModelTester filled holds the Qwen3-TTS VoiceDesign and
VoxCPM2 names (its pins are the same commits) but not the Maya1 and SNAC ones,
which are the store's DEFAULT names: convert the stored Maya1 checkpoint once
more with no OutputName, and run the ModelManager suite's SnacDecoderLiveTests
against the same store, which pulls snac_24khz at its pinned commit (about
80 MB) and exports hf.co/hubertsiuzdak/snac_24khz:onnx. That test carries its
own gates: CODEBRIX_OLLAMA_RUN_LIVE_TESTS=1, CODEBRIX_OLLAMA_RUN_SNAC_TESTS=1
and CODEBRIX_OLLAMA_SNAC_STORE naming the store.

Build Release, point TMPDIR at the store's volume, and run ONE CLASS AT A TIME -
Maya1 is 6.6 GB at BF16, the Qwen3-TTS talker and projector 4.2 GB, VoxCPM2's
graphs 3.3 GB, and VoxCPM2 takes minutes:

  dotnet build tests/CodeBrix.Ollama.EndToEnd.Tests/CodeBrix.Ollama.EndToEnd.Tests.csproj -c Release -p:GeneratePackageOnBuild=false
  CODEBRIX_OLLAMA_RUN_LIVE_TESTS=1 CODEBRIX_OLLAMA_SPEECH_STORE=<the store> \
    dotnet tests/CodeBrix.Ollama.EndToEnd.Tests/bin/Release/net10.0/CodeBrix.Ollama.EndToEnd.Tests.dll -class '*Qwen3TtsSpeechLiveTests' -showLiveOutput

Two more gated members sit in CodeBrix.Ollama.ModelRunner.Tests. One
VoxCpm2TokenizerTests member checks the whole published VoxCPM2 tokenizer out
of the same store (the live gate and CODEBRIX_OLLAMA_SPEECH_STORE). And
OnnxConvolutionPerformanceTests, gated by
CODEBRIX_OLLAMA_RUN_PERFORMANCE_TESTS=1, times the convolution shapes a SNAC
decoder spends its time in and prints what it measured; it holds the result to
nothing but a correct answer, and its numbers mean something only in a Release
build. MAINTAINER-README.txt, TEXT TO SPEECH (maintainer), has the
measurements.

Every native library in this working tree is now the current llama.cpp build
(the Linux three on 2026-12-05, the Windows two the same day), so nothing stops
the GGUF speech tests (Maya1 and Qwen3-TTS) from loading a native on Linux or
Windows. They have only ever been RUN on macOS, though: MAINTAINER-README.txt,
WHAT HAS NOT BEEN VALIDATED, is what to read before trusting a first run
elsewhere.


MUSECOCO FIXTURES AND LOCAL-CHECKPOINT TEST
==========================================
MUSECOCO-README.txt is the staging/consumer guide. The ordinary Runner suite
contains tiny synthetic music/BERT bundles under Drivers/MuseCoco/Fixtures.
Its generator is a maintainer tool requiring Python, onnx and transformers;
the test suite only reads the checked-in files and does not execute Python.
The fixture README records provenance and regeneration arguments. Standard
Elu/Erf/Tanh/LayerNormalization oracle fixtures are produced by the existing
Onnx/Fixtures/generate_fixtures.py tool using ONNX Runtime.

MuseCocoStreamingTests runs the synthetic recurrent graph through both output
APIs, checks early event delivery before token generation completes, token-limit
cleanup, fixed-seed repetition, stream lifetime, cancellation and early disposal.
Remigen2StreamDecoderTests checks cutoff parity including incomplete chords,
stable channels, percussion, timestamp ordering, long notes, tempo/signature
changes and the 15-channel melodic limit. These tests need no external models.
MuseCocoGrammarTests checks filtering before top-k/top-p, invalid note ordering,
bar metadata, prompt-token exclusion, EOS gating and incomplete final notes.
MuseCocoContinuationTests checks the experimental rolling prompt through the
synthetic graph: advancing inference positions, bounded retained bars, inherited
metadata, no replayed MIDI, stable channels/timeline, capacity and interruption.

MuseCocoLiveTests in CodeBrix.Ollama.ModelRunner.Tests is a separate, local-bundle
regression for integration issue U1: both APIs must finish 512 generated tokens
with seed 20260921, top-k 15, top-p 1, temperature 1 and piano/moderate attributes.
It compares the complete and streamed music, checks early ordered delivery and
reads the resulting MIDI. It neither stages models nor requires Python. Set
CODEBRIX_OLLAMA_RUN_LIVE_TESTS=1, CODEBRIX_OLLAMA_RUN_MUSECOCO_TESTS=1, and
CODEBRIX_OLLAMA_MUSECOCO_MUSIC_BUNDLE to the existing music-int4 bundle. After a
Release build, select only that test (so other live models are not downloaded):
  dotnet tests/CodeBrix.Ollama.ModelRunner.Tests/bin/Release/net10.0/CodeBrix.Ollama.ModelRunner.Tests.dll -class CodeBrix.Ollama.ModelRunner.Tests.MuseCocoLiveTests -showLiveOutput
That class also exercises two experimental continuation sections using the same
local INT4 bundle with a four-bar context and natural EOS allowed. It checks
inference and event continuity; it is not a listening test of musical quality.

MuseCocoLiveTests in CodeBrix.Ollama.EndToEnd.Tests exercises the actual local
checkpoints: stages both FP32 bundles, quantizes each independently to INT8 and
INT4, runs text predictions and MIDI generation at each precision, combines
INT8 BERT with INT4 music, checks repeatability, and writes MIDI artifacts.
It downloads nothing. Set all three gates to 1:
  CODEBRIX_OLLAMA_RUN_LIVE_TESTS
  CODEBRIX_OLLAMA_RUN_PYTHON_TESTS
  CODEBRIX_OLLAMA_RUN_MUSECOCO_TESTS
Also set these directory variables:
  CODEBRIX_OLLAMA_PYTHON_VENV                 torch/numpy/onnx environment
  CODEBRIX_OLLAMA_MUSECOCO_MUSIC_SOURCE       folder with one music .pt
  CODEBRIX_OLLAMA_MUSECOCO_TEXT_SOURCE        custom BERT checkpoint folder
  CODEBRIX_OLLAMA_MUSECOCO_TEST_DIRECTORY     persistent test output/store folder

Allow at least 30 GiB free disk space and sufficient RAM for FP32 staging and
inference. The source checkpoints are large; ImportOptions.Link=true shares
source data on the same filesystem. The test keeps generated bundles for
inspection and reuse. Set OMP_NUM_THREADS=4 and MKL_NUM_THREADS=4 for the recorded
staging measurements. The Runner test uses four inference threads.

Build, then invoke the xUnit executable directly to select only this class:
  dotnet build tests/CodeBrix.Ollama.EndToEnd.Tests/CodeBrix.Ollama.EndToEnd.Tests.csproj -c Release -p:GeneratePackageOnBuild=false
  dotnet tests/CodeBrix.Ollama.EndToEnd.Tests/bin/Release/net10.0/CodeBrix.Ollama.EndToEnd.Tests.dll -class '*MuseCocoLiveTests' -showLiveOutput

The assembly fixture calls PythonSupport.Shutdown after all tests finish. This
explicit lifetime step is necessary for reliable exit after the torch exporter
in the tested environment. A closed-gate run starts no Python interpreter.
Portable execution can be exercised on Intel by setting COMPlus_EnableHWIntrinsic=0
and running the ordinary Runner executable with -class '*MuseCoco*'. This checks
fallback correctness; it is not an ARM performance measurement.

================================================================================
SpeechModelTester
A console application that tests text-to-speech models end to end
================================================================================

    SpeechModelTester <path-to-settings.json>
    SpeechModelTester [--verbose] <path-to-settings.json>
    SpeechModelTester --help

It reads one settings file, makes sure the model's ORIGINAL files are in the
model store (downloading them from the publisher's own Hugging Face repository
when that is allowed), runs the model's one-time setup when it has not been
done, generates the speech, writes a WAV file, prints a summary and exits.

Models: maya1 (maya-research/maya1 + hubertsiuzdak/snac_24khz),
qwen3-tts-voicedesign (Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) and voxcpm2
(openbmb/VoxCPM2). Every file comes from the publisher's own repository; no
community conversion is used anywhere.

STATUS:
    maya1                   works end to end: obtain, one-time setup (GGUF
                            conversion + SNAC export), load, generate, WAV.
    qwen3-tts-voicedesign   works end to end: obtain, one-time setup (GGUF
                            conversion into a talker and a projector), load,
                            generate, WAV.
    voxcpm2                 works end to end: obtain, one-time setup (the
                            int8 ONNX export), load, generate, WAV - about
                            20 x slower than real time, so keep its text to a
                            sentence or two.
The WAV is written by CodeBrix.Ollama.ModelRunner's own WaveFile writer.


LAYOUT
======
    SpeechModelTester.slnx
    src/SpeechModelTester/                     the console application
    src/libs/SpeechModelTester.ModelManagement the ONLY project that references
                                               src/CodeBrix.Ollama.ModelManager
    src/libs/SpeechModelTester.ModelRunning    the ONLY project that references
                                               src/CodeBrix.Ollama.ModelRunner
    tests/SpeechModelTester.Tests              settings, orchestration, exit
                                               codes, progress and summary
    tests/libs/SpeechModelTester.ModelManagement.Tests
    tests/libs/SpeechModelTester.ModelRunning.Tests
    examples/                                  one settings file per model,
                                               and the maya1-*.json,
                                               qwen3-tts-*.json and
                                               voxcpm2-*.json live runs
    output/                                    where the examples write WAVs
                                               (ignored by git; the rule is
                                               anchored, /output/, so that it
                                               does not also ignore
                                               src/SpeechModelTester/Output/
                                               on a case-insensitive disk)

The two libraries do not reference each other, exactly as the two packages do
not: SpeechTestRun in the application hands what ModelManagement prepared to
ModelRunning as plain paths.


BUILDING, RUNNING AND TESTING
=============================
From the repository root:

    dotnet build samples/SpeechModelTester/SpeechModelTester.slnx
    dotnet test --solution samples/SpeechModelTester/SpeechModelTester.slnx
    dotnet run --project samples/SpeechModelTester/src/SpeechModelTester -- \
        samples/SpeechModelTester/examples/maya1.json

For real runs build Release and run the built application. The SNAC decoder is
managed code, and its speed depends on the build: in Release on an Apple-silicon
Mac mini it decoded 8.53 s of Maya1 audio in 2.5-2.7 s (0.3 x real time), where
an earlier Debug test build took 7.1 s for 6.4 s (1.1 x). Generating Maya1's
tokens is the slow part either way: about 21-24 tokens/s on that machine,
against the ~82 tokens per second of audio, so a run takes about 4 x the audio's
length.

On the same Mac mini (Release, 2026-12-01), per model, the model's own
generation time against the audio's length (the real-time factor):
    maya1                   ~4 x real time (21-24 tokens/s; 82 per second)
    qwen3-tts-voicedesign   0.79-0.94 x - FASTER than real time: ~20 frames/s
                            against 12.5 per second of audio; code2wav decode
                            0.18-0.27 x; load 0.6-1.3 s warm, 6-6.5 s cold
    voxcpm2                 19.6-21.6 x (about 3 s per 0.16 s patch on the
                            managed interpreter): 1 min 42 s for 4.96 s of
                            audio; load 1.2-4.3 s; peak memory 3.4-4.0 GB

    dotnet build -c Release samples/SpeechModelTester/src/SpeechModelTester
    samples/SpeechModelTester/src/SpeechModelTester/bin/Release/net10.0/SpeechModelTester \
        samples/SpeechModelTester/examples/maya1-pcm16.json

The tests are xUnit v3 on Microsoft.Testing.Platform with SilverAssertions.
None of them reaches the network or loads a model: obtaining a model is
tested against a fake behind the IBundleStore seam and against the real store
with a Hugging Face Hub that exists only in memory (a few hundred bytes of fake
model), and a GGUF model of a talker and a projector (two GGUF files of a few
dozen bytes) is created in a temporary real store to show that its projector
path comes back; the setups run against a recording IModelStore (a
DispatchProxy) that converts nothing; the loaders run against a fake ModelRunner
ISpeechModel (and against files that are not there, which ModelRunner refuses
before it loads anything); the WAV writer writes real files into a temporary
folder and reads them back.


THE SETTINGS FILE
=================
One JSON object. KEYS ARE CASE-SENSITIVE and an unknown key is an error ("did
you mean 'model'?" when only the case is wrong). The file is JSON WITH TWO
CONCESSIONS TO BEING EDITED BY HAND: comments (// and /* */) and a trailing
comma after the last member of an object are allowed. Anything else that is not
JSON is refused, a key written twice included. Every problem in a file is
reported at once, each naming its key.

    model          required  maya1 | qwen3-tts-voicedesign | voxcpm2 (exact)
    text           required  the text to speak; not empty
    voice          required  the voice description; not empty (all three
                             models design the voice from a description)
    language       optional  only qwen3-tts-voicedesign uses it: "auto" or
                             one of en, de, es, zh, ja, fr, ko, ru, it, pt -
                             the code or the English name ("English"), in any
                             case; "en-US" is read as "en"; left out, the
                             model decides. Anything else is refused (exit
                             code 2) before anything is downloaded. The
                             others ignore it and a note says so
    allowDownload  required  true or false
    modelStore     required  the store folder; created when missing, but the
                             folder it would be created in must exist
    output         required  the WAV file; must end in .wav; its folder is
                             created when missing
    wavFormat      optional  "pcm16" (default) | "float32"
    seed           optional  a whole number from 0 to 4294967294 (4294967295
                             is the native engine's "random"); left out, one is
                             chosen at random and printed in the header and the
                             summary so that the run can be repeated
    generation     optional  an object of name -> number overrides, for
                             example {"temperature": 0.4}; see GENERATION
                             OVERRIDES below

RELATIVE PATHS ("modelStore", "output") RESOLVE AGAINST THE SETTINGS FILE'S
FOLDER, not the folder the application is started from. A leading "~" is not
expanded and is refused. A null for an optional key is the same as leaving it
out; a null for a required key is an error.

GENERATION OVERRIDES: the names are the same for every model ModelRunner runs
through its ISpeechModel contract, and each maps onto one member of
ModelRunner's SpeechGenerationOptions:

    temperature          float, finite, at least 0
    top_p                float, above 0 and at most 1
    top_k                whole number, at least 0 (0 keeps every token)
    repetition_penalty   float, finite, above 0 (1 applies none)
    max_new_tokens       whole number, at least 1 (the longest audio one call
                         can write)
    min_new_tokens       whole number, at least 0 and at most max_new_tokens

Left out, the model's own published value is used. A name that is not one of
these (with "did you mean 'top_p'?" for topP, Top-P and the like), a fraction
where a whole number goes, or a value out of range is a settings error, exit
code 2 - CHECKED BEFORE ANYTHING IS DOWNLOADED, SET UP OR LOADED, every
problem in one message, together with a "language" the model does not take
and what the model's own check adds (qwen3-tts-voicedesign: max_new_tokens of
4096 or more, which its context cannot hold beside a prompt, and
min_new_tokens above its default maximum of 2048 when max_new_tokens is left
out). A value the model itself then refuses while generating (Maya1's
min_new_tokens above its own default maximum, say, or a Qwen3-TTS prompt that
leaves too little of the context for max_new_tokens) is exit code 2 as well,
named in the settings file's words ('generation.min_new_tokens').

All six apply to both Maya1 and Qwen3-TTS (for Qwen3-TTS, to the talker: a
token is one 80 ms frame). Qwen3-TTS's code predictor ("subtalker") samples
with the checkpoint's own settings, fixed when the model is loaded, and is not
an override: "subtalker_temperature" and the like are refused by name.
VoxCPM2 takes ONLY max_new_tokens and min_new_tokens, counted in patches of
0.16 s (defaults 4096 and 4): it samples no tokens - each patch is drawn from
seeded noise by a flow-matching sampler - so temperature, top_p, top_k and
repetition_penalty mean nothing to it and are refused (exit code 2) before
anything is downloaded.

THE STORE FOLDER GUARD: a "modelStore" that does not exist is refused when the
folder it would be created in does not exist either. On macOS a store under
/Volumes/<name>/ on an unmounted volume would otherwise be created, gigabytes
and all, on the boot drive.


EXIT CODES
==========
    0    speech generated, WAV written, summary printed
    1    usage: no settings file, more than one, an unknown option, or a
         settings file that does not exist (or is a folder)
    2    the settings file is not valid, a generation override is unknown or
         out of range, or a language the model does not take (all checked
         before anything is downloaded), or the model refused the request
         while generating (a text too long for its context)
    3    the model needs files that are not in the store and "allowDownload"
         is false; the message names every missing repository, its commit and
         its store name
    4    a step this model needs is not implemented yet (a model whose setup
         or runner is a pending stand-in; none of the three is today)
    5    downloading failed: the Hub, the network, a digest or the disk
    6    anything else - a setup that failed, a model that would not load or
         failed while generating, a WAV that could not be written; --verbose
         adds the stack trace
    130  cancelled with Ctrl+C (a second Ctrl+C stops at once)

They are defined once, in src/SpeechModelTester/ExitCodes.cs.


THE MODEL CATALOGUE AND THE PINS
================================
src/libs/SpeechModelTester.ModelManagement/Catalog/SpeechModelCatalog.cs.
Each repository is pinned to the commit that was the head of its main branch
on 2026-11-30, as https://huggingface.co/api/models/<repository> reported it
(the "sha" member):

    maya-research/maya1                    b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572
        apache-2.0, 19 files, 6,658,527,228 bytes
    hubertsiuzdak/snac_24khz               d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec
        mit, 4 files, 79,492,441 bytes
    Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign   5ecdb67327fd37bb2e042aab12ff7391903235d3
        apache-2.0, 13 files, 4,520,163,832 bytes (speech_tokenizer/ inside)
    openbmb/VoxCPM2                        7936080b41163874f38610f46f438e2c0757f9fd
        apache-2.0, 9 files, 4,960,731,830 bytes (audiovae.pth inside; the
        repository's tokenization_voxcpm2.py is stored and never run)

A pinned repository is stored under hf.co/<namespace>/<repository>:<commit> -
the commit IS the tag - and pulled with the store's Hugging Face bundle pull
with that commit as the revision, so the same settings file always gets the
same bytes. Moving a pin is a new name in the store; the old files stay until
they are deleted. A repository counts as present when its manifest exists, its
record names the pinned commit, and every file it names is on disk at the size
it states (nothing is re-hashed on every run).

The licence the Hub states is printed with each repository and compared with
the one recorded at pin time; a difference is a note, never a refusal.


WHAT A RUN DOES
===============
    [1/5] acquire   look every repository up first (so a refusal names all
                    that is missing); download what is missing when allowed:
                    one listing request (files, bytes, licence), then the pull,
                    printed as a line per file and a progress line at most
                    once a second - plain lines, nothing redrawn, so it reads
                    the same through a pipe
    [2/5] setup     skipped when every derived model the setup plans is
                    already in the store; otherwise run, and only the steps
                    whose output is missing (a conversion that finished before
                    an export failed is not done again)
    [3/5] load      the model's loader, handed every file by role (each
                    listed: "GGUF", "GGUF + 1 projector" or "N files")
    [4/5] generate  text, voice, language, seed and overrides in; float
                    samples, sample rate and statistics out; one line about
                    the audio, and a WARNING when it was cut off by a limit
    [5/5] write     the WAV, through the IAudioFileWriter seam (ModelRunner's
                    WaveFile); an existing file is REPLACED, so running the
                    same settings file again overwrites its WAV

The summary gives the model, every repository and commit, the text length, the
language (the code the model was handed, with what the settings file wrote when
that differs: 'en (written "English")'; "auto (the model decides)"), the
output path and size, the WAV format, the sample rate, the audio duration;
what the model reported - tokens (generated, how many became audio, how many
were discarded, the prompt), what one generated token is for this model
("token unit": a SNAC code, an 80 ms frame, a 0.16 s patch), retries (attempts
the model threw away and ran again with the next seed - VoxCPM2's
retry_badcase; always 0 for the other two), codec frames, why it finished,
and its own timings (prompt, tokens with tokens/s, codec decode with its ratio
to the audio duration, total); a WARNING line when the audio is truncated (the
token limit or a full context stopped it before the model ended the speech:
split the text or raise max_new_tokens); the time of each phase and the total,
the real-time factor (generation time divided by audio duration; below 1 is
faster than real time) and the seed.


MAYA1
=====
Setup (src/libs/SpeechModelTester.ModelManagement/Setup, the maya1 entry in
ModelSetupRegistry.CreateDefault) - a DerivedModelSetup of two steps, nothing
installed and no Python started:
    1. GgufConversionStep: IModelStore.ConvertToGgufAsync on
       hf.co/maya-research/maya1:<commit> with
       OutputName hf.co/maya-research/maya1:<commit>-gguf (every other option
       left at its default: the checkpoint's own type, BF16; the architecture
       read from config.json, Llama). About 6.6 GB.
    2. OnnxExportStep: IModelStore.ExportToOnnxAsync on
       hf.co/hubertsiuzdak/snac_24khz:<commit> with Route = SnacDecoder and
       OutputName hf.co/hubertsiuzdak/snac_24khz:<commit>-onnx: the bundle
       snac_decoder.onnx (52.6 MB) + snac_decoder.json.
A step whose output is already in the store is skipped; a broken copy under
the name (a file missing) is replaced (Overwrite is set only then).

Loading and generating (src/libs/SpeechModelTester.ModelRunning) -
SpeechModelLoader over Maya1SynthesizerFactory.LoadAsync, which hands
Maya1SpeechModel.LoadFromFilesAsync the GGUF's weights file and the SNAC
bundle's (publisher's name -> blob path) pairs, with Maya1Options' defaults
(a 4096-token context). The request: "text" as written (inline tags such as
<laugh>, <sigh>, <whisper>, <giggle>, <gasp>, <chuckle>, <cry>, <excited>,
<angry>, <sing> ... written in place with spaces around them); "voice" as the
voice description; "seed"; the overrides above. "language" is NOT passed:
Maya1 speaks English only, and the settings file documents it as ignored.
Defaults (the model card's): temperature 0.4, top_p 0.9, top_k 50,
repetition_penalty 1.1, max_new_tokens 2048 (about 24.8 s of audio, 7 tokens
per 85.3 ms frame), min_new_tokens 28. Output: mono float samples at
24,000 Hz. Long text: split it at sentence boundaries into pieces of about
thirty words; one call that reaches max_new_tokens comes back truncated, with
a WARNING.

The live-run settings files: examples/maya1-pcm16.json (first run,
allowDownload true), maya1-float32.json (same text, voice and seed, 32-bit
float), maya1-narrator.json (another voice and seed), maya1-offline.json
(maya1-pcm16.json with allowDownload false; writes the same samples).


QWEN3-TTS VOICEDESIGN
=====================
Setup (the qwen3-tts-voicedesign entry in ModelSetupRegistry.CreateDefault) -
a DerivedModelSetup of ONE step, nothing installed and no Python started:
    GgufConversionStep: IModelStore.ConvertToGgufAsync on
    hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign:<commit> with
    OutputName hf.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign:<commit>-gguf, every
    other option at its default (the architecture read from config.json,
    Qwen3Tts; the checkpoint's own type, BF16). The checkpoint - talker, code
    predictor and the 12 Hz speech tokenizer in speech_tokenizer/ - becomes
    ONE stored model of TWO files: the qwen3tts talker as its weights file
    (3,472,594,112 bytes) and the projector, the code predictor and the
    code2wav decoder (676,507,776 bytes), as its projector layer. The setup's
    report names both: "N tensors, BF16, 3.47 GB; projector M tensors,
    676.5 MB (read as Qwen3Tts)". Skipped when that name is in the store,
    exactly as Maya1's steps are.

Loading and generating (Qwen3TtsSynthesizerFactory) - SpeechModelLoader over
LoadAsync, which hands Qwen3TtsSpeechModel.LoadFromFilesAsync the GGUF's
weights file (ResolvedModel.ModelPath) and its first projector file
(ResolvedModel.ProjectorPaths[0]), with Qwen3TtsOptions' defaults (a
4096-position context shared by the prompt and the frames; the code
predictor's sampling as the checkpoint ships it: temperature 0.9, top-k 50,
top-p 1.0). A GGUF with no projector is refused before anything is opened
(exit 6), with how to repair it: delete the -gguf model and run again, and
the setup converts again. A model that loads but takes no voice description
(a Base checkpoint) is refused too, because "voice" would be ignored.
The request: "text" as written (no inline tags); "voice" as the voice
description; "language" through Qwen3TtsSynthesizerFactory.Languages - "auto"
or a code is handed on as it is, an English name or a code with a region
becomes the code; left out, nothing is handed on and the model decides,
exactly as with "auto"; "seed" decides both of the model's random streams
(the talker's and the code predictor's); the six overrides apply to the
talker. Defaults (generation_config.json's): temperature 0.9, top_p 1.0,
top_k 50, repetition_penalty 1.05, max_new_tokens 2048 frames (163.8 s of
audio, 12.5 frames a second), min_new_tokens 2. Output: mono float samples at
24,000 Hz, 1,920 per frame. The summary's "tokens" are frames: generated =
audio = codec frames, nothing discarded, and "prompt" is the prompt's rows.
Long text: split it at sentence boundaries; one call that reaches
max_new_tokens comes back truncated, with a WARNING.

LANGUAGE NAMES: Qwen's own examples write the language as an English name
(generate_voice_design(language="Chinese")), and ModelRunner wants a code
("zh"). The tester takes both, so a settings file written from the model card
works; the summary prints what the model was handed: 'en (written
"English")'. The list is the ten the 1.7B checkpoints' vocabulary carries, in
the order of their codec tokens, which is the order ModelRunner's
Metadata.Languages lists them in: en, de, es, zh, ja, fr, ko, ru, it, pt.

The live-run settings files: examples/qwen3-tts-pcm16.json (first run,
allowDownload true, language "en", seed 1234), qwen3-tts-float32.json (same
text, voice, language and seed, 32-bit float), qwen3-tts-older-man.json
(another voice, language "auto", seed 42), qwen3-tts-offline.json
(qwen3-tts-pcm16.json with allowDownload false; writes the same samples).


VOXCPM2
=======
Setup (the voxcpm2 entry in ModelSetupRegistry.CreateDefault) - a
DerivedModelSetup of ONE step, nothing installed and no Python started:
    OnnxExportStep: IModelStore.ExportToOnnxAsync on
    hf.co/openbmb/VoxCPM2:<commit> with Route = VoxCpm2, Precision = "int8"
    (ModelSetupRegistry.VoxCpm2Precision) and
    OutputName hf.co/openbmb/VoxCPM2:<commit>-onnx, under the role
    "speech-model-onnx": seven graphs with their .onnx.data side files,
    voxcpm2.json and the tokenizer files (special_tokens_map.json,
    tokenizer.json, tokenizer_config.json), 18 files, 3.27 GB. int8 is the
    transformer stacks' linear layers as 8-bit block-quantized weights,
    everything else single precision. THE PRECISION MUST BE int8: the route's
    default, fp32, is a 9.2 GB bundle that will not run on a 16 GB machine.
    The store name does not say int8; the bundle's recorded settings do
    ("precision": "int8"), and the setup checks only the name, so a bundle
    exported at another precision under that name would be used as it is.

Loading and generating (VoxCpm2SynthesizerFactory) - SpeechModelLoader over
LoadAsync, which hands VoxCpm2SpeechModel.LoadFromFilesAsync EVERY file of the
"-onnx" bundle as (export's name -> blob path) pairs (voxcpm2.json must be
among them, or the load is refused before anything is opened), with
VoxCpm2Options' defaults - the publisher's: 10 Euler steps per patch,
classifier-free guidance 2.0, a run the stop head never ended retried with the
next seed, 3 attempts at most. It runs on the managed interpreter and holds
about 3.3 GB (3.4-4.0 GB peak for the whole process here).
The request: "text" as written; "voice" as the voice description (the model
reads "(description)text"); "seed" decides the noise, so it reproduces the
samples, retries and all; "language" is NOT handed on - VoxCPM2 takes no
language, it reads the language from the text (ModelRunner would only check
one against its list of thirty), so the catalogue says it uses none and a
note says the setting is ignored; overrides: max_new_tokens and
min_new_tokens only (see GENERATION OVERRIDES). Output: mono float samples at
48,000 Hz, 7,680 per patch. The summary's "tokens" are patches; "prompt" is
the text's tokens with the audio-start token; "codec frames" are the latent
frames, four per patch; "retries" are attempts thrown away (their patches are
the discarded ones). One call writes at most int(6 x text tokens + 10)
patches: split long text at sentence boundaries.

The live-run settings files: examples/voxcpm2-pcm16.json (allowDownload true,
seed 1234), voxcpm2-float32.json (same text, voice and seed, 32-bit float),
voxcpm2-middle-aged-man.json (another voice, seed 42).

THE SEAMS
=========
ONE-TIME SETUP - IModelSetup (SpeechModelTester.ModelManagement/Setup):
    PlanOutputs(model) names the derived models a setup writes;
    RunAsync(context, token) writes them. ModelPreparer runs a setup only when
    one of its planned outputs is missing, which is what makes the step
    idempotent. The context carries the acquired files, the planned outputs,
    what the store held under each output's name before the setup started
    (FindExisting), the IModelStore (ConvertToGgufAsync, ExportToOnnxAsync
    ...), a progress sink for the store's own reports (CreateStoreProgress)
    and a scratch folder inside the store. WHILE A SETUP RUNS, TMPDIR (TMP and
    TEMP on Windows) POINTS AT THAT SCRATCH FOLDER, because the store's
    conversions lay the checkpoint out under the temporary directory first:
    on the store's own volume that is hard links, on the boot drive it would
    be a copy. Nothing needs to be set before running the application.
    Derived names keep the pinned commit (DerivedModelNames):
        hf.co/<namespace>/<repository>:<commit>-gguf
        hf.co/<namespace>/<repository>:<commit>-onnx
    DerivedModelSetup runs a list of ISetupStep - GgufConversionStep (an
    optional configure callback sets the architecture, added special tokens
    ...) and OnnxExportStep (a route, and an optional configure callback) -
    in order, skipping a step whose output is present. A model with no setup
    written is a PendingModelSetup (exit code 4). A GGUF model's inspection,
    and so its PreparedComponent, carries ModelPath AND ProjectorPaths (the
    store's ResolvedModel.ProjectorPaths): a Qwen3-TTS conversion is one
    stored model with a projector layer.

LOADING AND GENERATING - ISpeechSynthesizerLoader and ISpeechSynthesizer
    (SpeechModelTester.ModelRunning): CheckRequest(SpeechRequest) before
    anything else, then LoadAsync(SpeechModelFiles) ->
    SynthesizeAsync(SpeechRequest) -> SpeechResult (float samples, sample
    rate, channels, SpeechGenerationStats). SpeechModelFiles gives each part
    by role ("speech-model", "audio-codec", "speech-model-gguf",
    "speech-model-onnx", "audio-codec-onnx"): a GGUF model's weights file
    and its projector files, or a bundle's (publisher's name -> path) pairs,
    which are what ModelRunner's ONNX load methods take. SpeechModelLoader is
    the loader of EVERY model ModelRunner runs through ISpeechModel: it maps
    the request (voice -> voice description; language only for a model that
    takes one - as written with passesLanguage: true, or through a
    SpeechLanguageSet, which checks it and turns "English" into "en"; seed;
    overrides -> SpeechGenerationOptions) and the result (with the language
    the model was handed) and statistics back. Its CheckRequest reports, in
    one message, the overrides' problems, a language the set does not hold,
    and whatever the model's own check adds (a delegate given the request
    and the parsed options, asked only when the overrides are valid; a model
    that takes no language may have one too). It turns
    failures into SpeechRunningException: a factory's missing part is
    MissingFiles; any other load failure LoadFailed; an ArgumentException,
    ArgumentOutOfRangeException or NotSupportedException from SynthesizeAsync
    InvalidSetting (exit code 2); anything else GenerationFailed (exit 6).
    A model with no runner written is a PendingSpeechSynthesizerLoader
    (exit code 4), which may say why ("...not implemented yet: <reason>").

WRITING THE WAV - IAudioFileWriter: WaveAudioFileWriter, which hands the
    samples, the sample rate and the channel count to ModelRunner's
    WaveFile.WriteAsync with AudioSampleFormat mapped onto WaveSampleFormat
    (pcm16 -> Pcm16: clamped to [-1, 1], times 32,767, rounded, a tie away
    from zero; float32 -> Float32: every sample exactly as generated, with
    the fact chunk). A file that cannot be written is WriteFailed (exit 6)
    and leaves no file behind. This application never encodes audio itself.


ADDING A MODEL
==============
For a model ModelRunner runs through ISpeechModel, two entries:
    ModelSetupRegistry.CreateDefault: replace its PendingModelSetup with
        new DerivedModelSetup("<name>", new GgufConversionStep(...),
                              new OnnxExportStep(...), ...)
    SpeechSynthesizerRegistry.CreateDefault: replace its
        PendingSpeechSynthesizerLoader with
        new SpeechModelLoader("<name>", <factory>, passesLanguage: <bool>)
        or, for a model that takes a language from a known list,
        new SpeechModelLoader("<name>", <factory>, <SpeechLanguageSet>,
                              <check>)
        where <factory> turns SpeechModelFiles into a loaded ISpeechModel
        (Maya1SynthesizerFactory.LoadAsync,
        Qwen3TtsSynthesizerFactory.LoadAsync and
        VoxCpm2SynthesizerFactory.LoadAsync are the examples).
A model that takes no language but refuses more than the overrides' ranges
uses new SpeechModelLoader("<name>", <factory>, <check>) - VoxCPM2's, whose
check refuses the four sampling overrides. All three models have both entries
today; PendingModelSetup and PendingSpeechSynthesizerLoader (which may carry a
reason) remain for the next model.

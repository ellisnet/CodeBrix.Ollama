using System;
using System.Collections.Generic;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The talker vocabulary check: every control token found by its text and held to the checkpoint's codec ids,
/// the languages read from it, the speaker tokens that mark CustomVoice, and the variant rule.
/// </summary>
public sealed class Qwen3TtsVocabularyTests
{
    /// <summary>The real layout resolves to the spec's ids.</summary>
    [Fact]
    public void The_real_layout_resolves_to_the_specs_ids()
    {
        //Act
        Qwen3TtsVocabulary vocabulary = Qwen3TtsFixtures.Vocabulary();

        //Assert
        vocabulary.CodecBase.Should().Be(151936);
        vocabulary.FirstSpecial.Should().Be(151643);
        vocabulary.ImStart.Should().Be(151644);
        vocabulary.ImEnd.Should().Be(151645);
        vocabulary.TtsPad.Should().Be(151671);
        vocabulary.TtsBos.Should().Be(151672);
        vocabulary.TtsEos.Should().Be(151673);
        vocabulary.Codec(Qwen3TtsVocabulary.CodecPadCode).Should().Be(154084);
        vocabulary.Codec(Qwen3TtsVocabulary.CodecBosCode).Should().Be(154085);
        vocabulary.Codec(Qwen3TtsVocabulary.CodecEosCode).Should().Be(154086);
        vocabulary.Codec(Qwen3TtsVocabulary.ThinkCode).Should().Be(154090);
        vocabulary.Codec(Qwen3TtsVocabulary.NoThinkCode).Should().Be(154091);
        vocabulary.Codec(Qwen3TtsVocabulary.ThinkBosCode).Should().Be(154092);
        vocabulary.Codec(Qwen3TtsVocabulary.ThinkEosCode).Should().Be(154093);
        vocabulary.Languages.Should().HaveCount(10);
        vocabulary.Languages["english"].Should().Be(153986);
        vocabulary.Languages["portuguese"].Should().Be(154007);
        vocabulary.HasSpeakers.Should().BeFalse();
    }

    /// <summary>A control token where the checkpoint does not put it is refused, naming it.</summary>
    [Fact]
    public void A_misplaced_codec_token_is_refused()
    {
        //Arrange
        Dictionary<string, int> tokens = Qwen3TtsFixtures.Tokens();
        tokens["<|codec_eos_token|>"] = Qwen3TtsFixtures.CodecEos + 1;

        //Act
        Action act = () => Qwen3TtsVocabulary.Resolve(tokens, Qwen3TtsFixtures.VocabularySize, "x.gguf");

        //Assert
        act.Should().Throw<ModelLoadException>().Which.Message.Should().Contain("<|codec_eos_token|>");
    }

    /// <summary>A missing control token is refused, naming it.</summary>
    [Theory]
    [InlineData("<tts_pad>")]
    [InlineData("<|codec_nothink|>")]
    [InlineData("<|codec_0|>")]
    [InlineData("<|im_start|>")]
    public void A_missing_control_token_is_refused(string text)
    {
        //Arrange
        Dictionary<string, int> tokens = Qwen3TtsFixtures.Tokens();
        tokens.Remove(text);

        //Act
        Action act = () => Qwen3TtsVocabulary.Resolve(tokens, Qwen3TtsFixtures.VocabularySize, "x.gguf");

        //Assert
        act.Should().Throw<ModelLoadException>().Which.Message.Should().Contain(text);
    }

    /// <summary>A vocabulary whose codec block does not end the table is refused: the talker's logits would be misread.</summary>
    [Fact]
    public void A_vocabulary_not_ending_with_the_codecs_is_refused()
    {
        //Act
        Action act = () => Qwen3TtsVocabulary.Resolve(Qwen3TtsFixtures.Tokens(), Qwen3TtsFixtures.VocabularySize + 1, "x.gguf");

        //Assert
        act.Should().Throw<ModelLoadException>();
    }

    /// <summary>Speaker tokens mark a CustomVoice vocabulary.</summary>
    [Fact]
    public void Speaker_tokens_are_noticed()
    {
        //Arrange
        Dictionary<string, int> tokens = Qwen3TtsFixtures.Tokens();
        tokens["<|spk_id_vivian|>"] = 154100;

        //Act
        Qwen3TtsVocabulary vocabulary = Qwen3TtsVocabulary.Resolve(tokens, Qwen3TtsFixtures.VocabularySize, "x.gguf");

        //Assert
        vocabulary.HasSpeakers.Should().BeTrue();
    }

    /// <summary>The variant: a speaker encoder is Base; a gen-only projector is VoiceDesign unless the name says Base; CustomVoice is refused.</summary>
    [Fact]
    public void The_variant_rule()
    {
        //Arrange
        Dictionary<string, string> voiceDesign = new Dictionary<string, string>
        {
            ["general.name"] = "Qwen3 TTS 12Hz 1.7B VoiceDesign",
            ["general.finetune"] = "12Hz-VoiceDesign",
        };
        Dictionary<string, string> baseNames = new Dictionary<string, string>
        {
            ["general.name"] = "Qwen3 TTS 12Hz 1.7B Base",
            ["general.finetune"] = "12Hz-Base",
        };
        Dictionary<string, string> customVoice = new Dictionary<string, string> { ["general.finetune"] = "12Hz-CustomVoice" };

        //Act and assert
        Qwen3TtsVariants.Detect(false, false, voiceDesign, "x").Should().Be(Qwen3TtsVariant.VoiceDesign);
        Qwen3TtsVariants.Detect(false, false, null, "x").Should().Be(Qwen3TtsVariant.VoiceDesign);
        Qwen3TtsVariants.Detect(true, false, voiceDesign, "x").Should().Be(Qwen3TtsVariant.Base);
        Qwen3TtsVariants.Detect(true, false, baseNames, "x").Should().Be(Qwen3TtsVariant.Base);
        Qwen3TtsVariants.Detect(false, false, baseNames, "x").Should().Be(Qwen3TtsVariant.Base);

        Action named = () => Qwen3TtsVariants.Detect(false, false, customVoice, "x");
        Action speakers = () => Qwen3TtsVariants.Detect(false, true, voiceDesign, "x");
        named.Should().Throw<ModelLoadException>().Which.Message.Should().Contain("CustomVoice");
        speakers.Should().Throw<ModelLoadException>();
    }

    /// <summary>The languages: the vocabulary's, as BCP-47 tags in codec-id order; null and "auto" leave it to the model.</summary>
    [Fact]
    public void Languages_are_read_from_the_vocabulary_and_selected_by_tag()
    {
        //Arrange
        SpeechModelMetadata metadata = Qwen3TtsFixtures.Metadata();
        IReadOnlyDictionary<string, int> languages = Qwen3TtsFixtures.LanguageTokens;

        //Act and assert
        metadata.Languages.Should().Equal("en", "de", "es", "zh", "ja", "fr", "ko", "ru", "it", "pt");
        Qwen3TtsLanguages.Select(null, languages, metadata).Should().BeNull();
        Qwen3TtsLanguages.Select("auto", languages, metadata).Should().BeNull();
        Qwen3TtsLanguages.Select(" AUTO ", languages, metadata).Should().BeNull();
        Qwen3TtsLanguages.Select("en", languages, metadata).Should().Be(153986);
        Qwen3TtsLanguages.Select("en-GB", languages, metadata).Should().Be(153986);
        Qwen3TtsLanguages.Select("zh_CN", languages, metadata).Should().Be(153991);
        Qwen3TtsLanguages.Select("PT", languages, metadata).Should().Be(154007);

        Action unknown = () => Qwen3TtsLanguages.Select("nl", languages, metadata);
        Action blank = () => Qwen3TtsLanguages.Select(" ", languages, metadata);
        unknown.Should().Throw<ArgumentException>().Which.ParamName.Should().Be(nameof(SpeechRequest.Language));
        blank.Should().Throw<ArgumentException>();
    }

    /// <summary>A language token with no BCP-47 tag in upstream's table is not listed, and the order follows the codec ids.</summary>
    [Fact]
    public void A_language_without_a_tag_is_not_listed()
    {
        //Arrange
        Dictionary<string, int> languages = new Dictionary<string, int>
        {
            ["german"] = 153989,
            ["beijing_dialect"] = 154010,
            ["english"] = 153986,
        };

        //Act
        IReadOnlyList<string> tags = Qwen3TtsLanguages.Tags(languages);

        //Assert
        tags.Should().Equal("en", "de");
    }
}

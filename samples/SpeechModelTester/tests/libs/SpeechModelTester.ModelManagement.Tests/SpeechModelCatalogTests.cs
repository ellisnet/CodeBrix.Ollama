using System;
using System.Collections.Generic;
using CodeBrix.Ollama.ModelManager;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// The three models, written down once: their names, the publishers' own repositories, and the commits
/// they are pinned to. The values are what the Hub's API reported when the pins were taken; nothing here
/// asks the Hub.
/// </summary>
public class SpeechModelCatalogTests
{
    /// <summary>Every pin in the catalogue, for the checks that hold for all of them.</summary>
    public static TheoryData<string> AllStoreNames()
    {
        var data = new TheoryData<string>();
        foreach (SpeechModelDefinition model in SpeechModelCatalog.All)
        {
            foreach (PinnedRepository repository in model.Repositories)
            {
                data.Add(repository.StoreName);
            }
        }
        return data;
    }

    /// <summary>The three names a settings file uses, in the order a person is shown them.</summary>
    [Fact]
    public void Names_are_the_three_models_in_order() =>
        SpeechModelCatalog.Names.Should().Equal("maya1", "qwen3-tts-voicedesign", "voxcpm2");

    /// <summary>Every definition is found under its own name, and only under it.</summary>
    [Fact]
    public void All_holds_one_definition_per_name()
    {
        //Assert
        SpeechModelCatalog.All.Should().HaveCount(3);
        for (int index = 0; index < SpeechModelCatalog.All.Count; index++)
        {
            SpeechModelCatalog.All[index].Name.Should().Be(SpeechModelCatalog.Names[index]);
            SpeechModelCatalog.TryFind(SpeechModelCatalog.Names[index], out SpeechModelDefinition found).Should().BeTrue();
            found.Should().BeSameAs(SpeechModelCatalog.All[index]);
        }
    }

    /// <summary>Maya1 is the publisher's speech model plus the SNAC 24 kHz codec, at their pinned commits.</summary>
    [Fact]
    public void Maya1_is_the_publishers_model_and_the_snac_codec()
    {
        //Arrange
        SpeechModelDefinition model = SpeechModelCatalog.Maya1;

        //Assert
        model.Name.Should().Be("maya1");
        model.UsesLanguage.Should().BeFalse();
        model.Repositories.Should().HaveCount(2);

        model.Repositories[0].Repository.Should().Be("maya-research/maya1");
        model.Repositories[0].Revision.Should().Be("b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572");
        model.Repositories[0].Role.Should().Be(ComponentRoles.SpeechModel);
        model.Repositories[0].LicenseId.Should().Be("apache-2.0");

        model.Repositories[1].Repository.Should().Be("hubertsiuzdak/snac_24khz");
        model.Repositories[1].Revision.Should().Be("d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec");
        model.Repositories[1].Role.Should().Be(ComponentRoles.AudioCodec);
        model.Repositories[1].LicenseId.Should().Be("mit");
    }

    /// <summary>Qwen3-TTS VoiceDesign is one repository, with its speech tokenizer inside, and takes a language.</summary>
    [Fact]
    public void Qwen3TtsVoiceDesign_is_one_repository_and_takes_a_language()
    {
        //Arrange
        SpeechModelDefinition model = SpeechModelCatalog.Qwen3TtsVoiceDesign;

        //Assert
        model.Name.Should().Be("qwen3-tts-voicedesign");
        model.UsesLanguage.Should().BeTrue();
        model.Repositories.Should().HaveCount(1);
        model.Repositories[0].Repository.Should().Be("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign");
        model.Repositories[0].Revision.Should().Be("5ecdb67327fd37bb2e042aab12ff7391903235d3");
        model.Repositories[0].Role.Should().Be(ComponentRoles.SpeechModel);
        model.Repositories[0].LicenseId.Should().Be("apache-2.0");
    }

    /// <summary>VoxCPM2 is one repository, with its audio VAE inside.</summary>
    [Fact]
    public void VoxCpm2_is_one_repository()
    {
        //Arrange
        SpeechModelDefinition model = SpeechModelCatalog.VoxCpm2;

        //Assert
        model.Name.Should().Be("voxcpm2");
        model.UsesLanguage.Should().BeFalse();
        model.Repositories.Should().HaveCount(1);
        model.Repositories[0].Repository.Should().Be("openbmb/VoxCPM2");
        model.Repositories[0].Revision.Should().Be("7936080b41163874f38610f46f438e2c0757f9fd");
        model.Repositories[0].Role.Should().Be(ComponentRoles.SpeechModel);
        model.Repositories[0].LicenseId.Should().Be("apache-2.0");
    }

    /// <summary>
    /// Every pin is a full forty-character commit in lower-case hexadecimal - never a branch name - and the
    /// store name carries it as the tag.
    /// </summary>
    [Theory]
    [MemberData(nameof(AllStoreNames))]
    public void Every_pin_is_a_full_commit_carried_in_the_store_name(string storeName)
    {
        //Arrange
        PinnedRepository repository = FindByStoreName(storeName);

        //Act
        bool parsed = ModelName.TryParse(storeName, out ModelName name);

        //Assert
        PinnedRepository.IsFullCommit(repository.Revision).Should().BeTrue();
        repository.Revision.Should().HaveLength(40);
        parsed.Should().BeTrue();
        name.IsFullyQualified.Should().BeTrue();
        name.Host.Should().Be("hf.co");
        (name.Namespace + "/" + name.Model).Should().Be(repository.Repository);
        name.Tag.Should().Be(repository.Revision);
        storeName.Should().Be("hf.co/" + repository.Repository + ":" + repository.Revision);
    }

    /// <summary>Every pin records what the Hub listed: a size, a file count and a licence.</summary>
    [Theory]
    [MemberData(nameof(AllStoreNames))]
    public void Every_pin_records_its_size_file_count_and_licence(string storeName)
    {
        //Arrange
        PinnedRepository repository = FindByStoreName(storeName);

        //Assert
        repository.ExpectedTotalBytes.Should().BeGreaterThan(0L);
        repository.ExpectedFileCount.Should().BeGreaterThan(0);
        repository.LicenseId.Should().NotBeNullOrWhiteSpace();
        repository.Description.Should().NotBeNullOrWhiteSpace();
        repository.PageUrl.Should().Be("https://huggingface.co/" + repository.Repository);
    }

    /// <summary>The recorded sizes are the ones the Hub listed for the pinned commits.</summary>
    [Fact]
    public void Expected_sizes_are_the_ones_the_hub_listed()
    {
        //Assert
        SpeechModelCatalog.Maya1SpeechModel.ExpectedTotalBytes.Should().Be(6_658_527_228L);
        SpeechModelCatalog.Snac24Khz.ExpectedTotalBytes.Should().Be(79_492_441L);
        SpeechModelCatalog.Qwen3TtsVoiceDesignSpeechModel.ExpectedTotalBytes.Should().Be(4_520_163_832L);
        SpeechModelCatalog.VoxCpm2SpeechModel.ExpectedTotalBytes.Should().Be(4_960_731_830L);
        SpeechModelCatalog.Maya1.ExpectedTotalBytes.Should().Be(6_658_527_228L + 79_492_441L);
    }

    /// <summary>Model names are compared exactly, case and all.</summary>
    [Theory]
    [InlineData("Maya1")]
    [InlineData("MAYA1")]
    [InlineData("maya")]
    [InlineData(" maya1")]
    [InlineData("")]
    [InlineData(null)]
    public void TryFind_matches_names_exactly(string name)
    {
        //Act
        bool found = SpeechModelCatalog.TryFind(name, out SpeechModelDefinition model);

        //Assert
        found.Should().BeFalse();
        model.Should().BeNull();
    }

    /// <summary>Find names every model when the one asked for is not there.</summary>
    [Fact]
    public void Find_lists_the_models_when_the_name_is_unknown()
    {
        //Act
        Action act = () => SpeechModelCatalog.Find("Maya1");

        //Assert
        act.Should().Throw<ArgumentException>()
            .Which.Message.Should().Contain("maya1, qwen3-tts-voicedesign, voxcpm2");
    }

    /// <summary>A pin describes itself in the store's own vocabulary: a Hugging Face bundle at its commit.</summary>
    [Fact]
    public void ToBundleDefinition_asks_for_the_pinned_commit_of_the_publishers_repository()
    {
        //Act
        BundleDefinition definition = SpeechModelCatalog.Maya1SpeechModel.ToBundleDefinition();
        PullOptions options = definition.ToPullOptions();

        //Assert
        definition.Name.Should().Be("hf.co/maya-research/maya1:b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572");
        definition.Source.Should().Be(PullSource.HuggingFaceFiles);
        definition.License.LicenseId.Should().Be("apache-2.0");
        options.Source.Should().Be(PullSource.HuggingFaceFiles);
        options.Repository.Should().Be("maya-research/maya1");
        options.Revision.Should().Be("b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572");
        options.Filter.KeepsEverything.Should().BeTrue();
    }

    /// <summary>
    /// Finds a pin by its store name.
    /// </summary>
    /// <param name="storeName">The store name.</param>
    /// <returns>The pin.</returns>
    private static PinnedRepository FindByStoreName(string storeName)
    {
        var all = new List<PinnedRepository>();
        foreach (SpeechModelDefinition model in SpeechModelCatalog.All)
        {
            all.AddRange(model.Repositories);
        }
        return all.Find(repository => repository.StoreName == storeName);
    }
}

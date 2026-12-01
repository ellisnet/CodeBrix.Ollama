using System;
using CodeBrix.Ollama.ModelManager;
using SilverAssertions;
using Xunit;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>What a pin, a definition and a derived name accept, and the names they make.</summary>
public class PinnedRepositoryTests
{
    private const string Commit = "0123456789abcdef0123456789abcdef01234567";

    /// <summary>A branch, a short commit, an upper-case commit and nothing at all are not pins.</summary>
    [Theory]
    [InlineData("main")]
    [InlineData("0123456789ab")]
    [InlineData("0123456789ABCDEF0123456789ABCDEF01234567")]
    [InlineData("0123456789abcdef0123456789abcdef0123456g")]
    [InlineData("")]
    [InlineData(null)]
    public void Constructor_refuses_a_revision_that_is_not_a_full_commit(string revision)
    {
        //Act
        Action act = () => new PinnedRepository("org/repo", revision, ComponentRoles.SpeechModel, "x", null, 0L, 0);

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>A repository is exactly a namespace and a name.</summary>
    [Theory]
    [InlineData("repo")]
    [InlineData("org/repo/extra")]
    [InlineData("/repo")]
    [InlineData("org/")]
    [InlineData("")]
    [InlineData(null)]
    public void Constructor_refuses_a_repository_that_is_not_namespace_and_name(string repository)
    {
        //Act
        Action act = () => new PinnedRepository(repository, Commit, ComponentRoles.SpeechModel, "x", null, 0L, 0);

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>A namespace with a dot cannot be a store name, and is refused when the pin is made.</summary>
    [Fact]
    public void Constructor_refuses_a_repository_the_store_cannot_name()
    {
        //Act
        Action act = () => new PinnedRepository("my.org/repo", Commit, ComponentRoles.SpeechModel, "x", null, 0L, 0);

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>The store name, the short commit and the page are made from the repository and the commit.</summary>
    [Fact]
    public void Names_are_made_from_the_repository_and_the_commit()
    {
        //Act
        var pin = new PinnedRepository("org/repo", Commit, ComponentRoles.AudioCodec, "codec", "mit", 5L, 1);

        //Assert
        pin.StoreName.Should().Be("hf.co/org/repo:" + Commit);
        pin.ShortRevision.Should().Be("0123456789ab");
        pin.PageUrl.Should().Be("https://huggingface.co/org/repo");
        pin.ToString().Should().Be("org/repo@" + Commit);
    }

    /// <summary>A pin with no licence describes a bundle that states none.</summary>
    [Fact]
    public void ToBundleDefinition_states_no_licence_when_the_pin_records_none()
    {
        //Act
        var pin = new PinnedRepository("org/repo", Commit, ComponentRoles.SpeechModel, "x", " ", 0L, 0);

        //Assert
        pin.LicenseId.Should().BeNull();
        pin.ToBundleDefinition().License.IsStated.Should().BeFalse();
    }

    /// <summary>
    /// A derived name keeps the commit and adds what was done, which is also what the store's GGUF
    /// conversion chooses by itself - and it is still a name the store parses.
    /// </summary>
    [Fact]
    public void DerivedModelNames_keep_the_commit_and_add_the_suffix()
    {
        //Arrange
        PinnedRepository maya1 = SpeechModelCatalog.Maya1SpeechModel;

        //Act
        string gguf = DerivedModelNames.Gguf(maya1);
        string onnx = DerivedModelNames.Onnx(SpeechModelCatalog.Snac24Khz);
        bool parsed = ModelName.TryParse(gguf, out ModelName name);

        //Assert
        gguf.Should().Be("hf.co/maya-research/maya1:b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572-gguf");
        onnx.Should().Be("hf.co/hubertsiuzdak/snac_24khz:d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec-onnx");
        parsed.Should().BeTrue();
        name.IsFullyQualified.Should().BeTrue();
        name.Tag.Should().Be("b1b9b38ca9decbfcfd6c98ea93dd502bfd0f9572-gguf");
    }

    /// <summary>A suffix is lower-case letters, digits and hyphens, so the name stays one the store accepts.</summary>
    [Theory]
    [InlineData("")]
    [InlineData("GGUF")]
    [InlineData("onnx:int8")]
    [InlineData("onnx/int8")]
    [InlineData("onnx int8")]
    public void DerivedModelNames_refuse_a_suffix_that_is_not_lower_case_letters_digits_and_hyphens(string suffix)
    {
        //Act
        Action act = () => DerivedModelNames.For(SpeechModelCatalog.Maya1SpeechModel, suffix);

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>A model name is what a settings file can spell: lower-case letters, digits and hyphens.</summary>
    [Theory]
    [InlineData("Maya1")]
    [InlineData("-maya")]
    [InlineData("maya 1")]
    [InlineData("maya_1")]
    [InlineData("")]
    public void Definition_refuses_a_name_a_settings_file_could_not_spell(string name)
    {
        //Act
        Action act = () => new SpeechModelDefinition(
            name, "Display", "Publisher", false, new[] { SpeechModelCatalog.VoxCpm2SpeechModel });

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>Two repositories in one role would leave the setup and the runner guessing.</summary>
    [Fact]
    public void Definition_refuses_two_repositories_in_one_role()
    {
        //Act
        Action act = () => new SpeechModelDefinition(
            "twin", "Twin", "Publisher", false,
            new[] { SpeechModelCatalog.VoxCpm2SpeechModel, SpeechModelCatalog.Qwen3TtsVoiceDesignSpeechModel });

        //Assert
        act.Should().Throw<ArgumentException>();
    }

    /// <summary>A definition finds its repositories by role.</summary>
    [Fact]
    public void Definition_finds_a_repository_by_role()
    {
        //Assert
        SpeechModelCatalog.Maya1.FindRepository(ComponentRoles.AudioCodec).Should().BeSameAs(SpeechModelCatalog.Snac24Khz);
        SpeechModelCatalog.VoxCpm2.FindRepository(ComponentRoles.AudioCodec).Should().BeNull();
    }
}

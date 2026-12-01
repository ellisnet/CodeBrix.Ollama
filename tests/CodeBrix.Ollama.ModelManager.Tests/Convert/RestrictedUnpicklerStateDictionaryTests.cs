using System;
using System.Collections.Generic;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelManager.Tests;

/// <summary>
/// Covers the one shape of BUILD the restricted pickle interpreter accepts: the <c>_metadata</c> attribute
/// <c>torch.save(module.state_dict())</c> writes on the state dictionary after its last item. It is checked and
/// dropped, never merged into the tensors, and every other use of BUILD is still refused by name.
/// </summary>
public sealed class RestrictedUnpicklerStateDictionaryTests
{
    [Fact]
    public void Load_drops_the_metadata_attribute_a_state_dictionary_carries()
    {
        //Arrange - OrderedDict() with one item, then BUILD with {"_metadata": OrderedDict({"": {"version": 1}})}.
        PickleBuilder pickle = StateDictionary();
        pickle.EmptyDict()
            .Mark()
            .Unicode("_metadata")
            .Global("collections", "OrderedDict").EmptyTuple().Reduce()
            .Mark()
            .Unicode(string.Empty)
            .EmptyDict().Mark().Unicode("version").Int(1).SetItems()
            .SetItems()
            .SetItems()
            .Opcode((byte)'b');

        //Act
        object result = RestrictedUnpickler.Load(pickle.Stop());

        //Assert
        var state = result as OrderedDictionary<string, object>;
        state.Should().NotBeNull();
        state.Keys.Should().Equal("weight");
        state["weight"].Should().BeOfType<PickleTensor>();
    }

    [Fact]
    public void Load_accepts_a_build_with_no_attributes_at_all()
    {
        //Arrange
        PickleBuilder pickle = StateDictionary().EmptyDict().Opcode((byte)'b');

        //Act
        object result = RestrictedUnpickler.Load(pickle.Stop());

        //Assert
        ((OrderedDictionary<string, object>)result).Count.Should().Be(1);
    }

    [Fact]
    public void Load_refuses_a_build_that_sets_any_other_attribute()
    {
        //Arrange
        PickleBuilder pickle = StateDictionary()
            .EmptyDict().Mark().Unicode("__class__").Unicode("os.system").SetItems()
            .Opcode((byte)'b');

        //Act
        Action act = () => RestrictedUnpickler.Load(pickle.Stop());

        //Assert
        act.Should().Throw<PickleRefusedException>().Which.Construct.Should().Be("BUILD");
    }

    [Fact]
    public void Load_refuses_a_build_whose_state_is_not_a_dictionary()
    {
        //Arrange
        PickleBuilder pickle = StateDictionary().Mark().Int(1).Tuple().Opcode((byte)'b');

        //Act
        Action act = () => RestrictedUnpickler.Load(pickle.Stop());

        //Assert
        act.Should().Throw<PickleRefusedException>().Which.Construct.Should().Be("BUILD");
    }

    [Fact]
    public void Load_refuses_a_build_on_something_that_is_not_a_dictionary()
    {
        //Arrange
        byte[] pickle = new PickleBuilder()
            .Protocol()
            .Mark().Int(1).Tuple()
            .EmptyDict()
            .Opcode((byte)'b')
            .Stop();

        //Act
        Action act = () => RestrictedUnpickler.Load(pickle);

        //Assert
        act.Should().Throw<PickleRefusedException>().Which.Message.Should().Contain("not a dictionary");
    }

    /// <summary>A protocol 2 stream that has built an ordered dictionary of one tensor and not yet stopped.</summary>
    private static PickleBuilder StateDictionary()
    {
        return new PickleBuilder()
            .Protocol()
            .Global("collections", "OrderedDict")
            .EmptyTuple()
            .Reduce()
            .Mark()
            .Unicode("weight")
            .Global("torch._utils", "_rebuild_tensor_v2")
            .Mark()
            .Mark()
            .Unicode("storage")
            .Global("torch", "FloatStorage")
            .Unicode("0")
            .Unicode("cpu")
            .Int(6)
            .Tuple()
            .PersistentId()
            .Int(0)
            .Mark().Int(2).Int(3).Tuple()
            .Mark().Int(3).Int(1).Tuple()
            .Opcode(0x89)
            .Global("collections", "OrderedDict")
            .EmptyTuple()
            .Reduce()
            .Tuple()
            .Reduce()
            .SetItems();
    }
}

using System;
using System.IO;
using System.Linq;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.Core.Tests;

/// <summary>
/// Covers the cap on sub-graph nesting: a graph that nests control-flow bodies within reach of any real model
/// reads, walks and writes as before, and one nested deeper is refused with the codec's ordinary format
/// exception instead of recursing until the stack overflows and the process dies. The cap is on the way out
/// as well as on the way in, so a graph assembled in memory past the cap is refused by the size and write
/// passes too; bytes nested past the cap therefore have to be assembled here rather than serialized.
/// </summary>
public sealed class OnnxGraphProtoTests
{
    //The cap the codec enforces: the main graph plus this many levels of sub-graph below it.
    private const int Cap = 64;

    [Theory]
    [InlineData(1, false)]
    [InlineData(3, true)]
    [InlineData(Cap, false)]
    [InlineData(Cap, true)]
    public void Parse_reads_sub_graphs_nested_up_to_the_cap(int depth, bool repeated)
    {
        //Arrange
        byte[] bytes = OnnxModel.FromProto(BuildNestedModel(depth, repeated), null).Serialize();

        //Act
        OnnxModel model = OnnxModel.Parse(bytes, null);

        //Assert
        model.EnumerateTensors().Select(tensor => tensor.Name)
            .Should().ContainSingle().Which.Should().Be("innermost");
        model.Serialize().Should().BeEquivalentTo(bytes);
    }

    [Theory]
    [InlineData(Cap + 1, false)]
    [InlineData(Cap + 1, true)]
    [InlineData(2000, false)]
    public void Parse_refuses_sub_graphs_nested_past_the_cap(int depth, bool repeated)
    {
        //Arrange
        byte[] bytes = BuildNestedBytes(depth, repeated);

        //Act
        Action act = () => OnnxModel.Parse(bytes, null);

        //Assert
        act.Should().Throw<InvalidDataException>().Which.Message.Should().Contain("nests sub-graphs");
    }

    [Fact]
    public void Parse_counts_depth_afresh_after_a_refusal()
    {
        //Arrange
        byte[] tooDeep = BuildNestedBytes(Cap + 1, false);
        byte[] atCap = OnnxModel.FromProto(BuildNestedModel(Cap, false), null).Serialize();

        //Act
        Action refused = () => OnnxModel.Parse(tooDeep, null);
        refused.Should().Throw<InvalidDataException>();
        OnnxModel model = OnnxModel.Parse(atCap, null);

        //Assert
        model.EnumerateTensors().Should().ContainSingle();
    }

    [Fact]
    public void EnumerateTensors_refuses_an_in_memory_graph_nested_past_the_cap()
    {
        //Arrange
        OnnxModel model = OnnxModel.FromProto(BuildNestedModel(Cap + 1, false), null);

        //Act
        Action act = () => model.EnumerateTensors().ToList();

        //Assert
        act.Should().Throw<InvalidDataException>();
    }

    //The write side recurses exactly as the read side does, so it is capped exactly as the read side is: a
    //graph assembled in memory past the cap is refused instead of measured and written. The deep case is the
    //one that used to end the process, in this very file's arrange step.
    [Theory]
    [InlineData(Cap + 1, false)]
    [InlineData(Cap + 1, true)]
    [InlineData(2000, false)]
    public void Serialize_refuses_an_in_memory_graph_nested_past_the_cap(int depth, bool repeated)
    {
        //Arrange
        OnnxModel model = OnnxModel.FromProto(BuildNestedModel(depth, repeated), null);

        //Act
        Action act = () => model.Serialize();

        //Assert
        act.Should().Throw<InvalidDataException>().Which.Message.Should().Contain("nests sub-graphs");
    }

    //A main graph whose one node carries a sub-graph, whose one node carries a sub-graph, and so on, depth
    //levels down; the innermost graph holds one initializer so a walk has something to find. The sub-graph
    //sits in the single "g" field of an If-style attribute, or in the repeated "graphs" field.
    private static OnnxModelProto BuildNestedModel(int depth, bool repeated)
    {
        OnnxGraphProto graph = BuildInnermostGraph(depth);

        for (int level = depth - 1; level >= 0; level--)
        {
            OnnxAttributeProto attribute = new OnnxAttributeProto
            {
                Name = repeated ? "bodies" : "then_branch",
            };

            if (repeated)
            {
                attribute.AttributeType = (int)OnnxAttributeType.Graphs;
                attribute.Graphs.Add(graph);
            }
            else
            {
                attribute.AttributeType = (int)OnnxAttributeType.Graph;
                attribute.Graph = graph;
            }

            OnnxNodeProto node = new OnnxNodeProto { OpType = "If", Name = "if" + level };
            node.Attributes.Add(attribute);
            graph = new OnnxGraphProto { Name = "level" + level };
            graph.Nodes.Add(node);
        }

        OnnxModelProto proto = new OnnxModelProto { IrVersion = 9, Graph = graph };
        proto.OpsetImports.Add(new OnnxOperatorSetId { Domain = string.Empty, Version = 17 });
        return proto;
    }

    //The encoded form of what BuildNestedModel builds, assembled one level at a time rather than serialized,
    //because the codec refuses to write a graph nested past the cap just as it refuses to parse one. A level
    //is its own frame around a length-delimited copy of the level below it, so this wraps iteratively and
    //recurses nowhere. The field numbers are ONNX's own: GraphProto node = 1 and name = 2, NodeProto
    //name = 3, op_type = 4 and attribute = 5, AttributeProto name = 1, g = 6, graphs = 11 and type = 20,
    //ModelProto ir_version = 1, graph = 7 and opset_import = 8.
    private static byte[] BuildNestedBytes(int depth, bool repeated)
    {
        OnnxGraphProto innermost = BuildInnermostGraph(depth);
        ProtobufWriter innermostWriter = new ProtobufWriter(innermost.CalculateSize());
        innermost.WriteTo(innermostWriter);
        byte[] graph = innermostWriter.ToArray();

        for (int level = depth - 1; level >= 0; level--)
        {
            ProtobufWriter attribute = new ProtobufWriter(graph.Length + 64);
            attribute.WriteStringField(1, repeated ? "bodies" : "then_branch");
            attribute.WriteBytesField(repeated ? 11 : 6, graph);
            attribute.WriteVarintField(
                20,
                (long)(repeated ? OnnxAttributeType.Graphs : OnnxAttributeType.Graph));

            ProtobufWriter node = new ProtobufWriter(attribute.Length + 64);
            node.WriteStringField(3, "if" + level);
            node.WriteStringField(4, "If");
            node.WriteBytesField(5, attribute.WrittenSpan);

            ProtobufWriter wrapper = new ProtobufWriter(node.Length + 64);
            wrapper.WriteBytesField(1, node.WrittenSpan);
            wrapper.WriteStringField(2, "level" + level);
            graph = wrapper.ToArray();
        }

        OnnxOperatorSetId opset = new OnnxOperatorSetId { Domain = string.Empty, Version = 17 };
        opset.CalculateSize();
        ProtobufWriter model = new ProtobufWriter(graph.Length + 64);
        model.WriteVarintField(1, 9);
        model.WriteBytesField(7, graph);
        model.WriteMessageField(8, opset);
        return model.ToArray();
    }

    //The graph at the bottom of the nest, named for the level it sits at.
    private static OnnxGraphProto BuildInnermostGraph(int depth)
    {
        OnnxGraphProto graph = new OnnxGraphProto { Name = "level" + depth };
        graph.Initializers.Add(new OnnxTensorProto
        {
            Name = "innermost",
            DataType = (int)OnnxTensorDataType.Float,
            RawData = new byte[] { 0, 0, 128, 63 },
        });

        return graph;
    }
}

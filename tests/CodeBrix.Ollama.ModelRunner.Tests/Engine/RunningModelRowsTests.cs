using System;
using System.Threading;
using System.Threading.Tasks;
using SilverAssertions;
using Xunit;

namespace CodeBrix.Ollama.ModelRunner.Tests;

/// <summary>
/// The embedding-row half of the engine (<c>RunningModel.Rows.cs</c>), on the tiny conformance model: a row of
/// the token-embedding table decoded through the extended batch gives the logits that token gives through the
/// token path, a busy model refuses a second request, and what a driver attaches is released with the model.
/// </summary>
public sealed class RunningModelRowsTests
{
    /// <summary>
    /// Decoding a token's own embedding row as an input row is decoding the token: the logits agree with the
    /// token path's. This is the whole Qwen3-TTS road - rows read with the patched getter, an extended batch
    /// with positions and an output flag, <c>llama_process</c> - checked against the road the conformance
    /// gate already holds to the reference.
    /// </summary>
    [Fact]
    public async Task An_embedding_row_decodes_like_its_token()
    {
        //Arrange
        RunningModel model = await LoadAsync();

        try
        {
            float[][] expected = await model.DecodeForLogitsAsync(new[] { 17 }, TestContext.Current.CancellationToken);

            //Act
            float[] actual = await model.RunExclusiveAsync(
                () => model.RunRowsAsync(handles => DecodeRowOnWorker(model, handles, 17), CancellationToken.None),
                CancellationToken.None);

            //Assert
            actual.Length.Should().Be(expected[0].Length);
            for (int i = 0; i < actual.Length; i++) Math.Abs(actual[i] - expected[0][i]).Should().BeLessThan(1e-4f);
        }
        finally
        {
            await model.DisposeAsync();
        }
    }

    /// <summary>A second request while one holds the model is refused, not queued.</summary>
    [Fact]
    public async Task A_busy_model_refuses_a_second_request()
    {
        //Arrange
        RunningModel model = await LoadAsync();
        TaskCompletionSource<bool> release = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        TaskCompletionSource<bool> entered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

        try
        {
            Task<bool> first = model.RunExclusiveAsync(async () =>
            {
                entered.SetResult(true);
                return await release.Task;
            }, CancellationToken.None);
            await entered.Task;

            //Act
            Func<Task> second = () => model.RunExclusiveAsync(() => Task.FromResult(true), CancellationToken.None);

            //Assert
            (await second.Should().ThrowAsync<InferenceException>()).Which.Message.Should().Contain("already in use");
            release.SetResult(true);
            (await first).Should().BeTrue();
            (await model.RunExclusiveAsync(() => Task.FromResult(true), CancellationToken.None)).Should().BeTrue();
        }
        finally
        {
            release.TrySetResult(true);
            await model.DisposeAsync();
        }
    }

    /// <summary>An attached resource is disposed once, when the model is, and the model's own work still runs after attaching.</summary>
    [Fact]
    public async Task An_attachment_is_released_with_the_model()
    {
        //Arrange
        RunningModel model = await LoadAsync();
        Attachment attachment = new Attachment();

        //Act
        await model.SetUpOnWorkerAsync(handles =>
        {
            model.AttachOnWorker(attachment);
            return true;
        });
        int beforeDispose = attachment.Disposals;
        await model.DisposeAsync();
        model.Dispose();

        //Assert
        beforeDispose.Should().Be(0);
        attachment.Disposals.Should().Be(1);
    }

    private static unsafe float[] DecodeRowOnWorker(RunningModel model, EngineHandles handles, int token)
    {
        model.ClearRowsMemoryOnWorker();
        int width = NativeMethods.llama_model_n_embd_inp(handles.Model);
        float[] row = new float[width];
        int[] tokens = { token };

        IntPtr batch = NativeMethods.llama_batch_ext_init(handles.Context);
        try
        {
            fixed (int* ids = tokens)
            fixed (float* data = row)
            {
                NativeMethods.llama_model_get_tok_embd_rows(handles.Model, ids, 1, data).Should().Be((uint)width);

                int index = NativeMethods.llama_batch_ext_add_embd(batch, 0, new LlamaEmbd { Data = data, NRows = 1, NEmbd = (nuint)width });
                index.Should().Be(0);
                int* positions = stackalloc int[4] { 0, 0, 0, 0 };
                NativeMethods.llama_batch_ext_set_pos(batch, index, positions).Should().BeTrue();
                NativeMethods.llama_batch_ext_set_output_logits(batch, index, true).Should().BeTrue();
                model.ProcessRowsOnWorker(batch, CancellationToken.None);
            }

            int size = NativeMethods.llama_vocab_n_tokens(handles.Vocab);
            float* logits = NativeMethods.llama_get_logits_ith(handles.Context, -1);
            float[] copy = new float[size];
            for (int i = 0; i < size; i++) copy[i] = logits[i];
            return copy;
        }
        finally
        {
            NativeMethods.llama_batch_ext_free(batch);
        }
    }

    private static async Task<RunningModel> LoadAsync()
    {
        IRunningModel loaded = await ModelRunner.LoadAsync(new ModelRunnerOptions
        {
            ModelPath = TestVectors.ConformanceModelPath,
            ContextSize = 64,
            GpuLayers = 0,
        }, TestContext.Current.CancellationToken);

        return (RunningModel)loaded;
    }

    private sealed class Attachment : IDisposable
    {
        public int Disposals { get; private set; }

        public void Dispose() => Disposals++;
    }
}

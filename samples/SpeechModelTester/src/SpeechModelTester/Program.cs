using System;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester;

/// <summary>
/// The entry point: wires Ctrl+C to a cancellation token and hands the command line to
/// <see cref="SpeechTestRun"/> with the real services.
/// </summary>
internal static class Program
{
    /// <summary>
    /// Runs the application.
    /// </summary>
    /// <param name="args">The command line: a settings file, or --help.</param>
    /// <returns>The exit code; see <see cref="ExitCodes"/>.</returns>
    private static async Task<int> Main(string[] args)
    {
        using var cancellation = new CancellationTokenSource();

        // The first Ctrl+C cancels cleanly - what has been downloaded stays, and the run ends with 130. A
        // second one is let through, so a run that does not stop can still be stopped at once.
        ConsoleCancelEventHandler onCancel = (sender, eventArgs) =>
        {
            if (cancellation.IsCancellationRequested)
            {
                return;
            }

            eventArgs.Cancel = true;
            Console.Error.WriteLine("cancelling... (press Ctrl+C again to stop at once)");
            cancellation.Cancel();
        };

        Console.CancelKeyPress += onCancel;
        try
        {
            var run = new SpeechTestRun(SpeechTesterServices.CreateDefault());
            return await run.RunAsync(args, cancellation.Token).ConfigureAwait(false);
        }
        finally
        {
            Console.CancelKeyPress -= onCancel;
        }
    }
}

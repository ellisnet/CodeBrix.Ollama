using System;
using System.Collections.Generic;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// Records every report, on the thread that makes it, in the order it was made. (The framework's own
/// <see cref="Progress{T}"/> posts reports elsewhere and would let a test look before they arrive.)
/// </summary>
/// <typeparam name="T">The report type.</typeparam>
internal sealed class RecordingProgress<T> : IProgress<T>
{
    private readonly List<T> _reports = new List<T>();
    private readonly object _sync = new object();

    /// <summary>Gets a copy of every report so far.</summary>
    public IReadOnlyList<T> Reports
    {
        get
        {
            lock (_sync)
            {
                return _reports.ToArray();
            }
        }
    }

    /// <inheritdoc />
    public void Report(T value)
    {
        lock (_sync)
        {
            _reports.Add(value);
        }
    }
}

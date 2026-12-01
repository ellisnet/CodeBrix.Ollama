using Xunit.Sdk;
using Xunit.v3;

// The one-time setup points the PROCESS's temporary directory (TMPDIR, or TMP and TEMP on Windows) at a
// scratch folder while it runs, and several tests here run a setup. Every other test makes its folders
// under the temporary directory, so running the two kinds side by side would let one test's folder land in
// another's scratch folder and be deleted with it. The tests are fast; they run one at a time.
[assembly: Parallelization(Mode = ParallelMode.None)]

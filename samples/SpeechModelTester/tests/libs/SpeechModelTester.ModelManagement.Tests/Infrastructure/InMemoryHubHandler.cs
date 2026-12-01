using System;
using System.Collections.Generic;
using System.Globalization;
using System.Net;
using System.Net.Http;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace SpeechModelTester.ModelManagement.Tests;

/// <summary>
/// A Hugging Face Hub that exists only in memory, behind an <see cref="HttpMessageHandler"/>: the
/// repository document of a commit with its licence, the recursive tree of that commit, and the
/// <c>resolve</c> addresses that serve the bytes. It is just enough Hub for the store's own bundle pull to
/// run end to end with nothing reaching the network.
/// </summary>
/// <remarks>
/// Each repository holds exactly one commit, and a request for any other revision but "main" is answered
/// 404 - which is what lets a test show that a pin is asked for by its commit. Files outside large-file
/// storage state only their git blob id, as on the real Hub, and the store holds a download to it.
/// </remarks>
internal sealed class InMemoryHubHandler : HttpMessageHandler
{
    private const string HubHost = "huggingface.co";

    private readonly Dictionary<string, HubRepository> _repositories =
        new Dictionary<string, HubRepository>(StringComparer.Ordinal);
    private readonly List<string> _requests = new List<string>();
    private readonly object _sync = new object();

    /// <summary>Gets every request so far, as "METHOD address", in order.</summary>
    public IReadOnlyList<string> Requests
    {
        get
        {
            lock (_sync)
            {
                return _requests.ToArray();
            }
        }
    }

    /// <summary>
    /// Adds a repository at one commit.
    /// </summary>
    /// <param name="repository">The repository, as &lt;namespace&gt;/&lt;repository&gt;.</param>
    /// <param name="commit">The commit it is at.</param>
    /// <param name="licenseId">The licence its card states, or <see langword="null"/>.</param>
    public void AddRepository(string repository, string commit, string licenseId)
    {
        lock (_sync)
        {
            _repositories[repository] = new HubRepository(commit, licenseId);
        }
    }

    /// <summary>
    /// Adds a file to a repository.
    /// </summary>
    /// <param name="repository">The repository.</param>
    /// <param name="path">The publisher's relative path.</param>
    /// <param name="content">The bytes.</param>
    /// <param name="largeFileStorage">Whether the tree states the SHA-256 of the content, as it does for weights.</param>
    public void AddFile(string repository, string path, byte[] content, bool largeFileStorage)
    {
        lock (_sync)
        {
            _repositories[repository].Files.Add(new HubFile(path, content, largeFileStorage));
        }
    }

    /// <summary>
    /// Adds a small text file to a repository, outside large-file storage.
    /// </summary>
    /// <param name="repository">The repository.</param>
    /// <param name="path">The publisher's relative path.</param>
    /// <param name="text">The text.</param>
    public void AddTextFile(string repository, string path, string text)
    {
        AddFile(repository, path, Encoding.UTF8.GetBytes(text), false);
    }

    /// <summary>Forgets the requests so far.</summary>
    public void ClearRequests()
    {
        lock (_sync)
        {
            _requests.Clear();
        }
    }

    /// <summary>
    /// Answers one request.
    /// </summary>
    /// <param name="request">The request.</param>
    /// <param name="cancellationToken">A token that cancels the request.</param>
    /// <returns>The response.</returns>
    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        Uri uri = request.RequestUri;
        lock (_sync)
        {
            _requests.Add(request.Method + " " + uri);
        }

        if (!string.Equals(uri.Host, HubHost, StringComparison.OrdinalIgnoreCase))
        {
            return Task.FromResult(Text(HttpStatusCode.NotFound, "no route for " + uri));
        }

        string[] segments = uri.AbsolutePath.Trim('/').Split('/');
        for (int index = 0; index < segments.Length; index++)
        {
            segments[index] = Uri.UnescapeDataString(segments[index]);
        }

        lock (_sync)
        {
            if (segments.Length >= 4 && segments[0] == "api" && segments[1] == "models")
            {
                string name = segments[2] + "/" + segments[3];
                if (!_repositories.TryGetValue(name, out HubRepository repository))
                {
                    return Task.FromResult(Text(HttpStatusCode.NotFound, "{\"error\":\"Repository not found\"}"));
                }

                if (segments.Length == 4)
                {
                    return Task.FromResult(ServeDocument(name, repository));
                }
                if (segments.Length == 6 && segments[4] == "revision")
                {
                    return Task.FromResult(segments[5] == repository.Commit
                        ? ServeDocument(name, repository)
                        : Text(HttpStatusCode.NotFound, "{\"error\":\"Revision not found\"}"));
                }
                if (segments.Length == 6 && segments[4] == "tree")
                {
                    return Task.FromResult(segments[5] == repository.Commit
                        ? ServeTree(repository)
                        : Text(HttpStatusCode.NotFound, "{\"error\":\"Revision not found\"}"));
                }
            }

            if (segments.Length >= 5 && segments[2] == "resolve")
            {
                string name = segments[0] + "/" + segments[1];
                string path = string.Join("/", segments, 4, segments.Length - 4);
                if (_repositories.TryGetValue(name, out HubRepository repository) && segments[3] == repository.Commit)
                {
                    foreach (HubFile file in repository.Files)
                    {
                        if (file.Path == path)
                        {
                            return Task.FromResult(ServeFile(request, file));
                        }
                    }
                }
                return Task.FromResult(Text(HttpStatusCode.NotFound, "Entry not found"));
            }
        }

        return Task.FromResult(Text(HttpStatusCode.NotFound, "no route for " + uri));
    }

    /// <summary>
    /// The git blob id of some bytes: SHA-1 of "blob &lt;length&gt;\0" followed by the bytes.
    /// </summary>
    /// <param name="content">The bytes.</param>
    /// <returns>The id in lower-case hexadecimal.</returns>
    private static string GitBlobSha1(byte[] content)
    {
        byte[] header = Encoding.ASCII.GetBytes("blob " + content.Length.ToString(CultureInfo.InvariantCulture) + "\0");
        byte[] whole = new byte[header.Length + content.Length];
        Buffer.BlockCopy(header, 0, whole, 0, header.Length);
        Buffer.BlockCopy(content, 0, whole, header.Length, content.Length);
        return Convert.ToHexStringLower(SHA1.HashData(whole));
    }

    /// <summary>
    /// The repository document: the commit, the licence and that it is neither gated nor private.
    /// </summary>
    /// <param name="name">The repository.</param>
    /// <param name="repository">What it holds.</param>
    /// <returns>The response.</returns>
    private static HttpResponseMessage ServeDocument(string name, HubRepository repository)
    {
        var tags = new List<string> { "safetensors" };
        var document = new Dictionary<string, object>
        {
            ["id"] = name,
            ["sha"] = repository.Commit,
            ["private"] = false,
            ["gated"] = false,
            ["tags"] = tags
        };
        if (repository.LicenseId != null)
        {
            tags.Add("license:" + repository.LicenseId);
            document["cardData"] = new Dictionary<string, object> { ["license"] = repository.LicenseId };
        }

        return Json(JsonSerializer.Serialize(document));
    }

    /// <summary>
    /// The recursive tree of the repository's commit.
    /// </summary>
    /// <param name="repository">What it holds.</param>
    /// <returns>The response.</returns>
    private static HttpResponseMessage ServeTree(HubRepository repository)
    {
        var entries = new List<Dictionary<string, object>>();
        foreach (HubFile file in repository.Files)
        {
            var entry = new Dictionary<string, object>
            {
                ["type"] = "file",
                ["oid"] = GitBlobSha1(file.Content),
                ["size"] = file.Content.Length,
                ["path"] = file.Path
            };
            if (file.LargeFileStorage)
            {
                entry["lfs"] = new Dictionary<string, object>
                {
                    ["oid"] = Convert.ToHexStringLower(SHA256.HashData(file.Content)),
                    ["size"] = file.Content.Length,
                    ["pointerSize"] = 134
                };
            }
            entries.Add(entry);
        }

        return Json(JsonSerializer.Serialize(entries));
    }

    /// <summary>
    /// The bytes of one file; only the headers for a HEAD request.
    /// </summary>
    /// <param name="request">The request.</param>
    /// <param name="file">The file.</param>
    /// <returns>The response.</returns>
    private static HttpResponseMessage ServeFile(HttpRequestMessage request, HubFile file)
    {
        var response = new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = request.Method == HttpMethod.Head
                ? new ByteArrayContent(Array.Empty<byte>())
                : new ByteArrayContent(file.Content)
        };
        response.Content.Headers.ContentLength = file.Content.Length;
        return response;
    }

    /// <summary>A JSON response.</summary>
    /// <param name="json">The body.</param>
    /// <returns>The response.</returns>
    private static HttpResponseMessage Json(string json)
    {
        return new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json")
        };
    }

    /// <summary>A plain-text response.</summary>
    /// <param name="status">The status.</param>
    /// <param name="text">The body.</param>
    /// <returns>The response.</returns>
    private static HttpResponseMessage Text(HttpStatusCode status, string text)
    {
        return new HttpResponseMessage(status) { Content = new StringContent(text, Encoding.UTF8, "text/plain") };
    }

    /// <summary>One repository: its commit, its licence and its files.</summary>
    private sealed class HubRepository
    {
        public HubRepository(string commit, string licenseId)
        {
            Commit = commit;
            LicenseId = licenseId;
        }

        public string Commit { get; }

        public string LicenseId { get; }

        public List<HubFile> Files { get; } = new List<HubFile>();
    }

    /// <summary>One file of a repository.</summary>
    private sealed class HubFile
    {
        public HubFile(string path, byte[] content, bool largeFileStorage)
        {
            Path = path;
            Content = content;
            LargeFileStorage = largeFileStorage;
        }

        public string Path { get; }

        public byte[] Content { get; }

        public bool LargeFileStorage { get; }
    }
}

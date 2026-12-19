using System.Diagnostics;
using System.Text;

namespace NpuChat;

internal static class SharedTerminalRouter
{
    private static string Python(string project) => Path.Combine(project, "runtime", "python", "python.exe");
    private static string Proxy(string project) => Path.Combine(project, "apps", "phoenix_terminal", "desktop_d1.py");
    internal static bool Installed(string project) => File.Exists(Python(project)) && File.Exists(Proxy(project));

    internal static async Task<string> RunAsync(string project, string? query, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        var start = new ProcessStartInfo(Python(project))
        {
            WorkingDirectory = project, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            StandardInputEncoding = new UTF8Encoding(false), StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        foreach (string arg in new[] { "-E", "-s", "-B", "-X", "utf8", Proxy(project) })
            start.ArgumentList.Add(arg);
        if (query is null) start.ArgumentList.Add("--release");
        using var process = Process.Start(start) ?? throw new InvalidOperationException("Could not start the D1 proxy.");
        // The proxy owns a connection to the shared host. Its exit cancels this request only.
        using var registration = token.Register(() =>
        {
            try { if (!process.HasExited) process.Kill(); }
            catch (Exception error) when (error is InvalidOperationException or System.ComponentModel.Win32Exception) { }
        });
        var output = process.StandardOutput.ReadToEndAsync();
        var errors = process.StandardError.ReadToEndAsync();
        try
        {
            if (query is not null) await process.StandardInput.WriteLineAsync(query.AsMemory(), token);
            process.StandardInput.Close();
            await process.WaitForExitAsync(token);
            string result = await output;
            string diagnostic = (await errors).Trim();
            if (process.ExitCode != 0)
                throw new InvalidOperationException($"Shared D1 failed (exit {process.ExitCode}). {diagnostic}");
            return result;
        }
        finally
        {
            if (!process.HasExited)
            {
                try { process.Kill(); }
                catch (InvalidOperationException) { }
            }
        }
    }
}

using System.Reflection;
using System.Text.Json;
using System.Threading.Channels;

// Drive the deployed engine without opening windows or touching chat history.
var app = Path.GetFullPath(args[0]);
AppContext.SetData("APP_CONTEXT_BASE_DIRECTORY", app + Path.DirectorySeparatorChar);
var dll = Assembly.LoadFrom(Path.Combine(app, "PhoenixAI.dll"));
const BindingFlags instance = BindingFlags.NonPublic | BindingFlags.Instance;
const BindingFlags stat = BindingFlags.NonPublic | BindingFlags.Static;
Type T(string name) => dll.GetType("NpuChat." + name, true);
T("PortableRuntime").GetMethod("Configure", stat).Invoke(null, [app]);
var type = T("LocalEngine");
if (!(bool)type.GetProperty("CoreEnabled", stat).GetValue(null) ||
    (bool)type.GetProperty("CorePreview", stat).GetValue(null))
    throw new Exception("Expected normal portable Core binding.");
var queue = Channel.CreateUnbounded<JsonElement>();
Action<JsonElement> receive = item => queue.Writer.TryWrite(item.Clone());
Action<string> exit = err => queue.Writer.TryComplete(new Exception(err));
var model = Enum.Parse(T("LocalModel"), args[1]);
var job = JsonSerializer.Deserialize<JsonElement>(Console.ReadLine());
var worker = Activator.CreateInstance(type, instance, null, [app,receive,exit,model,null,false,false,false,false,0],null);
try
{
    if (!(bool)type.GetProperty("UsesCore", instance).GetValue(worker)) throw new Exception("Wrong provider");
    using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(args[1].StartsWith("Bonsai") ? 360 : 115));
    while (true)
    {
        var evt = await queue.Reader.ReadAsync(deadline.Token);
        Console.WriteLine(evt.GetRawText());
        var kind = evt.GetProperty("kind").GetString();
        if (kind == "ready")
            type.GetMethod("Send", instance).MakeGenericMethod(typeof(JsonElement)).Invoke(worker,[job]);
        if (kind is "fatal" or "error" or "reply") break;
    }
}
finally
{
    await (Task)type.GetMethod("StopAsync", instance).Invoke(worker,null);
}

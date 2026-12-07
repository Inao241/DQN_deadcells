// Dump every public type and member signature of the DCCM game proxy (GameProxy.dll) to a text
// file, one line per member: "Namespace.Type :: kind signature". Reads metadata only (no
// decompiling), so it is fast and light; grep the output to find game functions and fields.
//
//   dotnet run -- <GameProxy.dll> <out.txt>
using System.Reflection;
using System.Runtime.InteropServices;

var dll = args[0];
var outPath = args[1];
var dir = Path.GetDirectoryName(Path.GetFullPath(dll));
var host = Path.Combine(dir, "..", "core", "host");  // DCCM runtime, next to coremod/cache
var paths = Directory.GetFiles(RuntimeEnvironment.GetRuntimeDirectory(), "*.dll")
    .Concat(Directory.GetFiles(dir, "*.dll"))
    .Concat(Directory.Exists(host) ? Directory.GetFiles(host, "*.dll") : [])
    .GroupBy(Path.GetFileName).Select(g => g.First());
using var mlc = new MetadataLoadContext(new PathAssemblyResolver(paths));
var asm = mlc.LoadFromAssemblyPath(dll);

static string T(Type t)
{
    try
    {
        if (t.IsGenericType)
            return t.Name.Split('`')[0] + "<" + string.Join(",", t.GetGenericArguments().Select(T)) + ">";
        return t.Name;
    }
    catch { return "?"; }
}

const BindingFlags F = BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
using var w = new StreamWriter(outPath);
int n = 0;
Type[] types;
try { types = asm.GetTypes(); } catch (ReflectionTypeLoadException e) { types = e.Types.Where(t => t != null).ToArray(); }
foreach (var t in types.Where(t => t.IsPublic || t.IsNestedPublic).OrderBy(t => t.FullName))
{
    string tn = t.FullName;
    string bt = "";
    try { bt = t.BaseType != null ? " : " + T(t.BaseType) : ""; } catch { }
    w.WriteLine($"{tn} :: type{bt}");
    try
    {
        foreach (var f in t.GetFields(F)) w.WriteLine($"{tn} :: field {(f.IsStatic ? "static " : "")}{T(f.FieldType)} {f.Name}");
        foreach (var p in t.GetProperties(F)) w.WriteLine($"{tn} :: prop {T(p.PropertyType)} {p.Name}");
        foreach (var m in t.GetMethods(F).Where(m => !m.IsSpecialName))
            w.WriteLine($"{tn} :: method {(m.IsStatic ? "static " : "")}{T(m.ReturnType)} {m.Name}({string.Join(", ", m.GetParameters().Select(p => T(p.ParameterType) + " " + p.Name))})");
        foreach (var c in t.GetConstructors(BindingFlags.Public | BindingFlags.Instance))
            w.WriteLine($"{tn} :: ctor ({string.Join(", ", c.GetParameters().Select(p => T(p.ParameterType) + " " + p.Name))})");
        foreach (var e in t.GetEvents(F)) w.WriteLine($"{tn} :: event {T(e.EventHandlerType)} {e.Name}");
    }
    catch (Exception e) { w.WriteLine($"{tn} :: error {e.GetType().Name}"); }
    n++;
}
Console.WriteLine($"{n} types -> {outPath}");

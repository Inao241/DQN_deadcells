// RLBridge: turns Dead Cells into a lockstep RL environment.
//
// A Python client connects over TCP (127.0.0.1, port DC_RL_PORT, default 5555) and sends one JSON
// object per line; the mod answers each with one JSON line. While a client is connected the game
// only advances when told to: every "step" sets the virtual key state, then runs N game frames with
// a fixed dt (1 / wantedFPS), independent of wall-clock time. No client = the game runs normally.
//
// Commands:
//   {"cmd":"state"}                          -> state only, no frames run
//   {"cmd":"step","down":[37,32],"frames":8} -> keys in "down" held, every other key we pressed
//                                               released, then 8 frames; returns the state after them
//   {"cmd":"release"}                        -> release all virtual keys
//   {"cmd":"act","segments":[{"down":[39],"frames":1},{"down":[49],"frames":6},...],"capture":4}
//        -> one agent step: the key segments run back to back (keys change only between
//           segments), the last "capture" frames are rendered and each one is read back from the
//           GPU and turned into an observation frame (see "obs"). Returns the state after the last
//           frame plus "obs": base64 of capture*size*size gray bytes, oldest frame first.
//   {"cmd":"obs","x0":..,"y0":..,"x1":..,"y1":..,"size":128}
//        -> observation crop in back-buffer pixels (top-left origin; may reach outside the buffer,
//           that part is black). Each captured frame: crop, gray, bilinear resize to size x size.
//   {"cmd":"rawshot","path":"C:/x.rgba"}     -> 1 rendered frame, its full back buffer saved as raw
//           RGBA rows (top row first); returns w, h. For calibrating the crop.
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using dc;
using dc.en;
using dc.en.mob.boss;
using dc.pr;
using ModCore.Mods;
using ModCore.Utilities;
using Math = System.Math;

namespace RLBridge
{
    public class RLBridgeMod(ModInfo info) : ModBase(info)
    {
        sealed class Request
        {
            public JsonElement Body;
            public readonly ManualResetEventSlim Done = new(false);
            public string Reply;
        }

        readonly BlockingCollection<Request> requests = new();
        volatile bool clientConnected;
        bool fixedTimer;                         // while a step runs frames: Timer.update uses a fixed dt
        readonly HashSet<int> pressed = new();   // virtual keys currently held
        Behemoth boss;                           // last Concierge spawned
        int deaths;                              // training-mode deaths (Hero.deathRespawn calls)

        // An "act" whose rendered frames are still running: Boot.mainLoop (the only path that
        // renders) may run once per OS loop iteration, so each captured frame takes one call.
        sealed class ActJob
        {
            public Request Req;
            public List<HashSet<int>> Keys;      // key set for each frame
            public int Next;                     // next frame to run
            public int Capture;                  // the last Capture frames are rendered + captured
            public System.Diagnostics.Stopwatch Sw;
        }
        ActJob job;
        volatile bool backToFreeRun;             // set when a client disconnects
        bool vsyncOff;                           // a client turned vsync off

        // Capture: right after Boot.mainLoop has drawn a frame. hxd.System swaps the buffers only
        // after mainLoop returns, so the back buffer still holds that frame.
        string rawPath;                          // rawshot: save the next frame here
        int rawW, rawH;
        readonly List<byte[]> captured = new();
        double cx0 = 0, cy0 = 0, cx1 = 960, cy1 = 250;  // crop, back-buffer pixels (set by "obs")
        int obsSize = 128;
        IntPtr capBuf = IntPtr.Zero;
        int capBufLen;

        public override void Initialize()
        {
            Hook_Boot.mainLoop += OnMainLoop;
            dc.hxd.Hook__Timer.update += OnTimerUpdate;
            Hook_Behemoth.init += (orig, self) => { orig(self); boss = self; };
            // In training mode a lethal hit does not kill the hero: deathRespawn plays a cinematic,
            // heals him fully (the loadout is kept) and sends him back to the dojo.
            // While a client is connected the client owns the level flow:
            //  - a lethal hit only counts a death and leaves the hero at 1 HP (no death cinematic,
            //    no trip back to the dojo); the client then resets with "goto".
            //  - Boss.dispose in training schedules tpHeroBackToTraining 1 s later (also when the
            //    boss room is simply reloaded, the old boss being disposed): skipped.
            Hook_Hero.deathRespawn += (orig, self) =>
            {
                deaths++;
                if (clientConnected) { self.life = 1; return; }
                orig(self);
            };
            Hook_Mob.tpHeroBackToTraining += (orig, self) =>
            {
                if (clientConnected) { Trace("tpHeroBackToTraining skipped"); return; }
                orig(self);
            };
            // Level-change log (DC_RL_TRACE=1): which transitions the game runs, in which frame.
            if (Environment.GetEnvironmentVariable("DC_RL_TRACE") == "1")
            {
                dc.cine.Hook__LevelTransition.@goto += (orig, id) => { Trace("LevelTransition.goto " + id + "\n" + HaxeStack()); return orig(id); };
                dc.cine.Hook__LevelTransition.gotoNoLoading += (orig, id) => { Trace("LevelTransition.gotoNoLoading " + id); return orig(id); };
                dc.cine.Hook__LevelTransition.gotoSub += (orig, map, link) => { Trace("LevelTransition.gotoSub " + map?.id + " link " + link); return orig(map, link); };
                Hook_Game.loadMainLevel += (orig, self, cine, id, activate, seed) => { Trace("Game.loadMainLevel " + id); orig(self, cine, id, activate, seed); };
                Hook_Game.activateSubLevel += (orig, self, map, link, save, anim) => { Trace("Game.activateSubLevel " + map?.id + " link " + link); orig(self, map, link, save, anim); };
                Hook_Game.transitionToLevel += (orig, self) => { Trace("Game.transitionToLevel"); orig(self); };
                // who schedules delayed callbacks in the frames after a "goto" command
                dc.libs.Hook_Delayer.addS += (orig, self, id, cb, sec) => { TraceDelay("addS " + sec + "s id " + id); orig(self, id, cb, sec); };
                dc.libs.Hook_Delayer.addF += (orig, self, id, cb, fr) => { TraceDelay("addF " + fr + "f id " + id); orig(self, id, cb, fr); };
                dc.libs.Hook_Delayer.addMs += (orig, self, id, cb, ms) => { TraceDelay("addMs " + ms + "ms id " + id); orig(self, id, cb, ms); };
            }
            int port = int.TryParse(Environment.GetEnvironmentVariable("DC_RL_PORT"), out var p) ? p : 5555;
            new Thread(() => Serve(port)) { IsBackground = true, Name = "RLBridge" }.Start();
            Logger.Information("RLBridge listening on 127.0.0.1:{port}", port);
        }

        static string HaxeStack()
        {
            try { return dc.haxe._CallStack.s_toString(dc.haxe._CallStack.s_callStack())?.ToString(); }
            catch (Exception e) { return "(no stack: " + e.Message + ")"; }
        }

        int delayTraceUntil = -1;
        void TraceDelay(string what)
        {
            if (dc.hxd.Timer.Class.frameCount <= delayTraceUntil)
                Trace("Delayer." + what + "\n" + HaxeStack());
        }

        void Trace(string what)
        {
            if (Environment.GetEnvironmentVariable("DC_RL_TRACE") != "1") return;
            Logger.Information("TRACE f{frame} {what} (level {lvl})", dc.hxd.Timer.Class.frameCount, what, LevelId());
        }

        // ------------------------------------------------------------ game thread
        void OnTimerUpdate(dc.hxd.Hook__Timer.orig_update orig)
        {
            if (!fixedTimer) { orig(); return; }
            AdvanceTimer();
        }

        static void AdvanceTimer()
        {
            var t = dc.hxd.Timer.Class;
            t.frameCount = t.frameCount + 1;
            double dt = 1.0 / t.wantedFPS;
            t.elapsedTime = dt;
            t.currentDT = dt;
            t.dt = dt;
            // lastTimeStamp is left alone: lockstep runs far ahead of the wall clock, and a stamp
            // in the future gives the first free-running Timer.update after a disconnect a
            // negative dt (the game then crashed ~10 s later allocating a texture). A stale stamp
            // gives a large elapsed time instead, which Timer.update clamps to one frame.
        }

        void OnMainLoop(Hook_Boot.orig_mainLoop orig, Boot self)
        {
            if (!clientConnected)
            {
                job = null;
                if (backToFreeRun)
                {
                    // the client is gone: no keys stuck down, vsync back on if it was turned off
                    backToFreeRun = false;
                    SetKeys(new HashSet<int>());
                    if (vsyncOff) { dc.hxd._Window.s_getInstance().set_vsync(true); vsyncOff = false; }
                }
                orig(self);
                return;
            }
            // A minimized window has a 0x0 drawable: rendering then fails to allocate textures and
            // the game crashes. Restore it (without taking focus) and run nothing until the engine
            // has its size back; a pending request / act just waits.
            if (WindowUnusable()) return;
            if (job != null)
            {
                // one rendered + captured frame of a running "act"
                var j = job;
                try
                {
                    RunRenderedFrame(j, orig, self);
                    if (j.Next < j.Keys.Count) return;
                    j.Req.Reply = ActReply(j);
                }
                catch (Exception e) { j.Req.Reply = JsonSerializer.Serialize(new { error = e.ToString() }); }
                job = null;
                j.Req.Done.Set();
                return;
            }
            // Lockstep: no frame without a command. Returning lets the system loop pump OS events.
            if (!requests.TryTake(out var req, 2)) return;
            try
            {
                if (req.Body.GetProperty("cmd").GetString() == "act")
                {
                    if (StartAct(req, orig, self)) return;   // more rendered frames to come
                }
                else req.Reply = Handle(req.Body, orig, self);
            }
            catch (Exception e) { job = null; req.Reply = JsonSerializer.Serialize(new { error = e.ToString() }); }
            req.Done.Set();
        }

        // Runs the logic-only frames of an act and its first rendered frame. Returns true if
        // rendered frames remain (the reply is then sent by a later mainLoop call).
        bool StartAct(Request req, Hook_Boot.orig_mainLoop orig, Boot self)
        {
            var body = req.Body;
            var keys = new List<HashSet<int>>();
            foreach (var seg in body.GetProperty("segments").EnumerateArray())
            {
                var down = new HashSet<int>();
                if (seg.TryGetProperty("down", out var d))
                    foreach (var k in d.EnumerateArray()) down.Add(k.GetInt32());
                int n = seg.GetProperty("frames").GetInt32();
                for (int i = 0; i < n; i++) keys.Add(down);
            }
            if (keys.Count == 0) throw new ArgumentException("act: no frames");
            int capture = body.TryGetProperty("capture", out var c) ? c.GetInt32() : 0;
            capture = Math.Clamp(capture, 0, keys.Count);
            var j = new ActJob { Req = req, Keys = keys, Capture = capture, Sw = System.Diagnostics.Stopwatch.StartNew() };
            captured.Clear();
            // logic-only frames up to the first rendered one (with no capture the last frame
            // still goes through mainLoop, so the window shows the game)
            int firstRendered = keys.Count - Math.Max(capture, 1);
            for (; j.Next < firstRendered; j.Next++)
            {
                SetKeys(keys[j.Next]);
                LogicFrame(self);
            }
            RunRenderedFrame(j, orig, self);
            if (j.Next < keys.Count) { job = j; return true; }
            req.Reply = ActReply(j);
            return false;
        }

        [System.Runtime.InteropServices.DllImport("user32.dll")] static extern bool IsIconic(IntPtr hWnd);
        [System.Runtime.InteropServices.DllImport("user32.dll")] static extern bool ShowWindow(IntPtr hWnd, int cmd);
        IntPtr hwnd;
        long lastRestore;

        bool WindowUnusable()
        {
            if (hwnd == IntPtr.Zero) hwnd = System.Diagnostics.Process.GetCurrentProcess().MainWindowHandle;
            var eng = dc.h3d.Engine.Class.CURRENT;
            bool iconic = hwnd != IntPtr.Zero && IsIconic(hwnd);
            if (!iconic && (eng == null || (eng.width > 0 && eng.height > 0))) return false;
            long now = Environment.TickCount64;
            if (iconic && now - lastRestore > 1000)
            {
                lastRestore = now;
                Logger.Warning("RLBridge: game window minimized - restoring it (training needs it rendered)");
                ShowWindow(hwnd, 4 /* SW_SHOWNOACTIVATE */);
            }
            Thread.Sleep(5);
            return true;
        }

        // A frame without drawing: what hxd.App.mainLoop does minus events and the GPU work.
        // Boot.update runs the game; then the 2D scene is synced as h2d.Scene.render would
        // (ctx.frame/time advance, sync(ctx)) but not drawn. Without the sync, everything that
        // advances in Object.sync (fades, the level-entry cinematic, sprite effects) only moves on
        // rendered frames: after a level load the hero stayed locked for ~10x longer.
        bool syncScene = true;
        void LogicFrame(Boot self)
        {
            AdvanceTimer();
            double dt = dc.hxd.Timer.Class.dt;
            self.update(dt);
            if (!syncScene) return;
            var s2d = self.s2d;
            s2d.setElapsedTime(dt);
            var ctx = s2d.ctx;
            ctx.engine = self.engine;
            ctx.frame = ctx.frame + 1;
            ctx.time = ctx.time + ctx.elapsedTime;
            ctx.globalAlpha = s2d.alpha;
            s2d.sync(ctx);
        }

        void RunRenderedFrame(ActJob j, Hook_Boot.orig_mainLoop orig, Boot self)
        {
            SetKeys(j.Keys[j.Next]);
            fixedTimer = true;
            try { orig(self); }
            finally { fixedTimer = false; }
            if (j.Capture > 0) Capture();   // throws -> the act replies with the error
            j.Next++;
        }

        string ActReply(ActJob j)
        {
            var all = new byte[captured.Sum(b => b.Length)];
            int o = 0;
            foreach (var b in captured) { Buffer.BlockCopy(b, 0, all, o, b.Length); o += b.Length; }
            string st = State(j.Sw.Elapsed.TotalMilliseconds);
            // splice the frames into the state object
            return st.Substring(0, st.Length - 1) + ",\"nobs\":" + captured.Count + ",\"obs\":\"" + Convert.ToBase64String(all) + "\"}";
        }

        // Reads the back buffer (only the rows the crop needs) and appends one size x size gray
        // frame to "captured", made the way the old pipeline made it from a screen grab:
        // cv2.cvtColor(img, COLOR_BGR2GRAY) on RGB data (so gray = .114 R + .587 G + .299 B),
        // then cv2.resize(crop, (size, size)) with INTER_LINEAR.
        unsafe void Capture()
        {
            var eng = dc.h3d.Engine.Class.CURRENT;
            int w = eng.width, h = eng.height;
            bool raw = rawPath != null;
            int ry0 = raw ? 0 : Math.Clamp((int)Math.Floor(cy0) - 1, 0, h);
            int ry1 = raw ? h : Math.Clamp((int)Math.Ceiling(cy1) + 1, 0, h);
            int rows = ry1 - ry0;
            if (rows <= 0 || w <= 0) { if (!raw) captured.Add(new byte[obsSize * obsSize]); return; }
            int need = w * rows * 4;
            if (capBufLen < need)
            {
                if (capBuf != IntPtr.Zero) System.Runtime.InteropServices.Marshal.FreeHGlobal(capBuf);
                capBuf = System.Runtime.InteropServices.Marshal.AllocHGlobal(need);
                capBufLen = need;
            }
            HashlinkNET.Native.Impl.Lib_sdl.gl_read_pixels(0, h - ry1, w, rows, 0x1908 /* GL_RGBA */, 0x1401 /* GL_UNSIGNED_BYTE */, capBuf);
            byte* px = (byte*)capBuf;
            // GL rows are bottom-up: image row iy (top origin) is buffer row (ry1 - 1 - iy)
            if (raw)
            {
                var bytes = new byte[w * h * 4];
                for (int y = 0; y < h; y++)
                    System.Runtime.InteropServices.Marshal.Copy((IntPtr)(px + (long)(h - 1 - y) * w * 4), bytes, y * w * 4, w * 4);
                File.WriteAllBytes(rawPath, bytes);
                rawW = w; rawH = h; rawPath = null;
                return;
            }
            int ox0 = (int)Math.Round(cx0), oy0 = (int)Math.Round(cy0);
            int cw = (int)Math.Round(cx1 - cx0), ch = (int)Math.Round(cy1 - cy0);
            int Gray(int x, int y)   // crop coords
            {
                int ix = ox0 + x, iy = oy0 + y;
                if (ix < 0 || ix >= w || iy < ry0 || iy >= ry1) return 0;
                byte* p = px + ((long)(ry1 - 1 - iy) * w + ix) * 4;
                return (p[0] * 1868 + p[1] * 9617 + p[2] * 4899 + (1 << 13)) >> 14;  // cv2's fixed point
            }
            int n = obsSize;
            var outp = new byte[n * n];
            double sx = (double)cw / n, sy = (double)ch / n;
            for (int oy = 0; oy < n; oy++)
            {
                double fy = (oy + 0.5) * sy - 0.5;
                int y0 = (int)Math.Floor(fy); double ay = fy - y0;
                if (y0 < 0) { y0 = 0; ay = 0; }
                if (y0 >= ch - 1) { y0 = ch - 1; ay = 0; }
                int y1 = Math.Min(y0 + 1, ch - 1);
                for (int ox = 0; ox < n; ox++)
                {
                    double fx = (ox + 0.5) * sx - 0.5;
                    int x0 = (int)Math.Floor(fx); double ax = fx - x0;
                    if (x0 < 0) { x0 = 0; ax = 0; }
                    if (x0 >= cw - 1) { x0 = cw - 1; ax = 0; }
                    int x1 = Math.Min(x0 + 1, cw - 1);
                    double v = (1 - ay) * ((1 - ax) * Gray(x0, y0) + ax * Gray(x1, y0))
                             + ay * ((1 - ax) * Gray(x0, y1) + ax * Gray(x1, y1));
                    outp[oy * n + ox] = (byte)Math.Clamp((int)Math.Round(v), 0, 255);
                }
            }
            captured.Add(outp);
        }

        string Handle(JsonElement body, Hook_Boot.orig_mainLoop orig, Boot self)
        {
            string cmd = body.GetProperty("cmd").GetString();
            switch (cmd)
            {
                case "step":
                {
                    var down = new HashSet<int>();
                    if (body.TryGetProperty("down", out var d))
                        foreach (var k in d.EnumerateArray()) down.Add(k.GetInt32());
                    SetKeys(down);
                    int frames = body.TryGetProperty("frames", out var f) ? f.GetInt32() : 1;
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    // Boot.mainLoop may run only once per OS loop iteration (it throws "Oups" when
                    // called again before the frame is presented). So the first frames-1 frames run
                    // the game logic only (Boot.update, no render), the last one the full mainLoop
                    // (timer + events + update + render).
                    for (int i = 0; i < frames - 1; i++)
                        LogicFrame(self);
                    fixedTimer = true;
                    try { orig(self); }
                    finally { fixedTimer = false; }
                    return State(sw.Elapsed.TotalMilliseconds);
                }
                case "obs":
                    cx0 = body.GetProperty("x0").GetDouble(); cy0 = body.GetProperty("y0").GetDouble();
                    cx1 = body.GetProperty("x1").GetDouble(); cy1 = body.GetProperty("y1").GetDouble();
                    if (body.TryGetProperty("size", out var sz)) obsSize = sz.GetInt32();
                    return JsonSerializer.Serialize(new { x0 = cx0, y0 = cy0, x1 = cx1, y1 = cy1, size = obsSize });
                case "rawshot":
                {
                    string path = body.GetProperty("path").GetString();
                    fixedTimer = true;
                    try { orig(self); }
                    finally { fixedTimer = false; }
                    rawPath = path;
                    try { Capture(); }
                    finally { rawPath = null; }
                    return JsonSerializer.Serialize(new { w = rawW, h = rawH, path });
                }
                case "release":
                    SetKeys(new HashSet<int>());
                    return State(0);
                case "doors":
                    return Doors();
                case "entities":
                {
                    // Every entity of the current level: proxy class name and cell position.
                    var lvl = Game.Class.ME?.hero?._level;
                    var list = new List<object>();
                    if (lvl != null)
                        for (int i = 0; i < lvl.entities.length; i++)
                            if (As<Entity>(lvl.entities.array[i]) is { } e)
                                list.Add(new { cls = e.GetType().Name, cx = e.cx, cy = e.cy });
                    return JsonSerializer.Serialize(new { level = LevelId(), entities = list });
                }
                case "goto":
                {
                    // Load a level by its map id (what a door does), hero fully healed first.
                    // The caller then steps frames until "level" and "boss" in the state show it.
                    // only from inside a game: at the main menu LevelTransition crashes the game
                    var hero = Game.Class.ME?.hero ?? throw new InvalidOperationException("goto: no game running (send \"train\" first)");
                    hero.fullHeal();
                    boss = null;
                    delayTraceUntil = dc.hxd.Timer.Class.frameCount + 150;
                    dc.cine._LevelTransition.s_goto(body.GetProperty("level").GetString().AsHaxeString());
                    return State(0);
                }
                case "train":
                    // Start a new training-mode game (what the training door in the prison does).
                    // Works from the main menu; the caller steps frames until a hero is there.
                    boss = null;
                    Main.Class.ME.launchGame(new LaunchMode.NewTrainingGame(false), null, null);
                    return State(0);
                case "loadout":
                    return Loadout(body);
                case "sync":
                    // {"cmd":"sync","on":false}: logic-only frames skip the scene sync (old behaviour)
                    syncScene = body.GetProperty("on").GetBoolean();
                    return JsonSerializer.Serialize(new { sync = syncScene });
                case "vsync":
                {
                    // {"cmd":"vsync","on":false}: with vsync each rendered frame waits for the
                    // monitor refresh, which caps lockstep throughput.
                    bool on = body.GetProperty("on").GetBoolean();
                    dc.hxd._Window.s_getInstance().set_vsync(on);
                    vsyncOff = !on;
                    return JsonSerializer.Serialize(new { vsync = on });
                }
                case "inventory":
                    return Inventory();
                case "controller":
                {
                    // Why the hero ignores input: his ControllerAccess and its Controller. Input is
                    // dropped while the controller is locked or suspended, or another access holds it
                    // exclusively.
                    var ca = Game.Class.ME?.hero?.controller;
                    var c = ca?.parent;
                    return JsonSerializer.Serialize(new
                    {
                        access = ca == null ? null : new { id = ca.id?.ToString(), manualLock = ca.manualLock },
                        parent = c == null ? null : new
                        {
                            isLocked = c.isLocked, exclusiveId = c.exclusiveId?.ToString(), suspendTimer = c.suspendTimer,
                            mode = c.mode, mainMode = c.mainMode?.ToString(), hasAnyPress = c.hasAnyPress,
                        },
                        keys = new { right = KeyStamp(39), frame = dc.hxd.Timer.Class.frameCount },
                    });
                }
                case "bindings":
                {
                    // keyboard bindings of every controller: per action id, primary/secondary/third key
                    var all = dc.tool.Controller.Class.ALL;
                    var list = new List<object>();
                    for (int i = 0; all != null && i < all.length; i++)
                        if (As<dc.tool.Controller>(all.array[i]) is { } c)
                        {
                            var bp = c.get_bindings();
                            list.Add(new { custom = c.useCustomBindings, primary = Ints(bp?.primary), secondary = Ints(bp?.secondary), third = Ints(bp?.third) });
                        }
                    return JsonSerializer.Serialize(new { controllers = list });
                }
                case "state":
                    return State(0);
                default:
                    return JsonSerializer.Serialize(new { error = "unknown cmd " + cmd });
            }
        }

        // Same encoding as hxd.Key.onEvent: +(frame+1) = went down, -(frame+1) = went up. Written
        // before the frame's Timer.update, so isPressed() is true in exactly the next frame.
        void SetKeys(HashSet<int> down)
        {
            var arr = dc.hxd.Key.Class.keyPressed;
            int stamp = dc.hxd.Timer.Class.frameCount + 1;
            foreach (int k in down)
                if (!pressed.Contains(k)) Write(arr, k, stamp);
            foreach (int k in pressed)
                if (!down.Contains(k)) Write(arr, k, -stamp);
            pressed.Clear();
            pressed.UnionWith(down);
        }

        static unsafe int[] Ints(dc.hl.types.ArrayBytes_Int arr)
        {
            if (arr == null) return null;
            var r = new int[arr.length];
            for (int i = 0; i < r.Length; i++) r[i] = *(int*)(arr.bytes + i * 4);
            return r;
        }

        static unsafe void Write(dc.hl.types.ArrayBytes_Int arr, int code, int value)
        {
            if (code >= arr.length) arr.__expand(code);
            *(int*)(arr.bytes + code * 4) = value;
        }

        static unsafe int KeyStamp(int code)
        {
            var arr = dc.hxd.Key.Class.keyPressed;
            return arr == null || code >= arr.length ? 0 : *(int*)(arr.bytes + code * 4);
        }

        // Replace the hero's gear and scrolls:
        //   {"cmd":"loadout","items":["NunchuckPan","WarriorShield","P_DmgKill"],
        //    "brutality":15,"tactics":7,"survival":7,"level":null}
        // Items are created plain (no random affixes, unlike the training armory, whose
        // lootGen.finalizeItem rolls them), at item level "level" (null = the game default).
        // Scroll level N = N-1 "...Up" items in the inventory, as in the training scroll panel
        // (TierSelectFree.equipTier). The hero ends fully healed.
        string Loadout(JsonElement body)
        {
            var hero = Game.Class.ME?.hero ?? throw new InvalidOperationException("no hero");
            var inv = hero.inventory;
            inv.removeAllEquipments();
            inv.removeAllPerks();
            int? level = body.TryGetProperty("level", out var lv) && lv.ValueKind == JsonValueKind.Number ? lv.GetInt32() : null;
            var failed = new List<string>();
            if (body.TryGetProperty("items", out var items))
                foreach (var it in items.EnumerateArray())
                {
                    string id = it.GetString();
                    var ii = dc.tool._InventItem.s_fromItem(id.AsHaxeString(), level);
                    if (ii == null) { failed.Add(id + ": unknown item"); continue; }
                    inv.add(ii);
                    if (!inv.isEquiped(ii) && !inv.equip(ii)) failed.Add(id + ": could not equip");
                }
            void Scrolls(string kind, string key)
            {
                if (!body.TryGetProperty(key, out var v)) return;
                int want = v.GetInt32() - 1;
                var k = kind.AsHaxeString();
                while (inv.countItemKind(k) > want && inv.removeOne(k)) { }
                while (inv.countItemKind(k) < want) inv.add(dc.tool._InventItem.s_fromItem(k, null));
            }
            Scrolls("BrutalityUp", "brutality");
            Scrolls("TacticUp", "tactics");
            Scrolls("SurvivalUp", "survival");
            bool t = true, f = false;
            hero.onEquipedItemsChange(ref t, ref f, ref f);
            hero.computeTiers();
            hero.fullHeal();
            if (failed.Count > 0) Logger.Warning("RLBridge loadout: {f}", string.Join("; ", failed));
            return JsonSerializer.Serialize(new { failed, inventory = InventoryObj() });
        }

        object InventoryObj()
        {
            var hero = Game.Class.ME?.hero;
            if (hero == null) return null;
            var inv = hero.inventory;
            var all = new List<object>();
            var arr = inv.items;
            for (int i = 0; i < arr.length; i++)
                if (As<dc.tool.InventItem>(arr.array[i]) is { } ii)
                    all.Add(new { kind = ii.getItemKind()?.ToString(), equipped = inv.isEquiped(ii) });
            bool w = false;
            return new
            {
                brutality = inv.countBrutalityUp(ref w) + 1,
                tactics = inv.countTacticUp(ref w) + 1,
                survival = inv.countSurvivalUp(ref w) + 1,
                life = hero.life,
                maxLife = hero.maxLife,
                training = Game.Class.ME.isTraining(),
                perks = Kinds(inv.getAllPerks()),
                items = all,
            };
        }

        string Inventory() => JsonSerializer.Serialize(InventoryObj());

        static List<string> Kinds(dc.hl.types.ArrayObj arr)
        {
            var l = new List<string>();
            if (arr != null)
                for (int i = 0; i < arr.length; i++)
                    if (As<dc.tool.InventItem>(arr.array[i]) is { } ii) l.Add(ii.getItemKind()?.ToString());
            return l;
        }

        // Array elements come back as raw Hashlink objects; wrap them in their typed proxy.
        static T As<T>(object o) where T : class
        {
            if (o is T t) return t;
            if (o is Hashlink.Proxy.HashlinkObj h) return HaxeProxy.Runtime.HaxeProxyUtils.AsObject(h) as T;
            return null;
        }

        // Training boss doors in the current level: where they lead and which boss.
        string Doors()
        {
            var lvl = Game.Class.ME?.hero?._level;
            var list = new List<object>();
            if (lvl != null)
            {
                var ents = lvl.entities;
                for (int i = 0; i < ents.length; i++)
                {
                    if (As<dc.en.inter.exit.TrainingBossDoor>(ents.array[i]) is { } d)
                        list.Add(new { dest = d.destLevel?.ToString(), bossKind = d.bossKind?.ToString(), bossName = d.bossName?.ToString(), cx = d.cx, cy = d.cy });
                }
            }
            return JsonSerializer.Serialize(new { level = LevelId(), doors = list });
        }

        static string LevelId()
        {
            var lvl = Game.Class.ME?.hero?._level;
            return lvl?.map?.id?.ToString();
        }

        string State(double ms)
        {
            var game = Game.Class.ME;
            Hero hero = game?.hero;
            var b = boss;
            bool bossOk = b != null && !b.destroyed;
            return JsonSerializer.Serialize(new
            {
                frame = dc.hxd.Timer.Class.frameCount,
                ms,
                level = LevelId(),
                deaths,
                hero = hero == null ? null : new { life = hero.life, maxLife = hero.maxLife, cx = hero.cx, cy = hero.cy, xr = hero.xr, yr = hero.yr, dir = hero.dir, locked = HeroLocked(hero) },
                cine = game?.curCine?.GetType().Name,
                boss = !bossOk ? null : new { life = b.life, maxLife = b.maxLife, cx = b.cx, cy = b.cy, xr = b.xr, yr = b.yr, dir = b.dir },
            });
        }

        static bool HeroLocked(Hero h)
        {
            bool menu = false;
            try { return h.controlsLocked(ref menu); } catch { return false; }
        }

        // ------------------------------------------------------------ network thread
        void Serve(int port)
        {
            var listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start();
            while (true)
            {
                using var client = listener.AcceptTcpClient();
                client.NoDelay = true;
                Logger.Information("RLBridge: client connected");
                try
                {
                    using var stream = client.GetStream();
                    using var reader = new StreamReader(stream, Encoding.UTF8);
                    using var writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" };
                    clientConnected = true;
                    string line;
                    while ((line = reader.ReadLine()) != null)
                    {
                        var req = new Request { Body = JsonDocument.Parse(line).RootElement.Clone() };
                        requests.Add(req);
                        req.Done.Wait();
                        writer.WriteLine(req.Reply);
                    }
                }
                catch (Exception e) { Logger.Warning("RLBridge: client error {e}", e.Message); }
                finally
                {
                    clientConnected = false;
                    backToFreeRun = true;
                    Logger.Information("RLBridge: client disconnected");
                }
            }
        }
    }
}

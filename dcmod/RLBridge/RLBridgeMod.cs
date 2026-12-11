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
//
// For the full-run agent (fullrun/), no frames run:
//   {"cmd":"map"}          -> current level: wid, hei, seeds, "coll" / "room" = base64 of wid*hei
//                             little-endian int32 (collision bits / room index per cell, row-major),
//                             rooms, platforms, next levels (with their rune gates), "colTypes"
//                             (the collision value of each cell type: what the bits mean)
//   {"cmd":"levels"}       -> every level of the game data: id, name, depth, next levels
//   {"cmd":"hash"}         -> FNV-1a hash of hero + entity positions, speeds and HP (determinism tests)
//   {"cmd":"seed","seed":123|null,"level":456} -> run seed (GameData.gameSeed) and, if "level" is
//                             given, the level seed (loadMainLevel's forcedSeed) forced on every
//                             main-level load; null = the game's own. Cleared when the client disconnects.
//   {"cmd":"reseed","seed":N}      -> reseed the game's global random generator, restart the
//                             frame counter / Game.ftime from fixed values, hero facing right at
//                             rest: the anchor of a replay
//   "seed" with "clock": true also runs game frames (and commands) on a lockstep wall clock
//   (hl_sys_time patched) while the level seed is set: needed for identical replays. Off by
//   default: the real clock, as before (the boss-fight env never turns it on).
//   {"cmd":"place","cx":10,"cy":20} -> hero put on that cell, speed zero; returns the state
//   {"cmd":"difficulty","bc":1}    -> active boss cells for the levels loaded from now on; the
//                             profile's own value comes back when the client disconnects
//   {"cmd":"clearmobs","keep":[uid]} -> every mob of the level removed but those (navigation tests,
//                             measuring one mob alone)
//   {"cmd":"interact","i":idx}     -> the interact key aimed at entity idx (or "uid": stable) (doors, items, exits):
//                             only within 3 cells and if the game allows it ("force": true:
//                             even if not, e.g. exits in training mode); returns done
//   {"cmd":"items"}                -> item drops / altars of the level: kind, category, name, level,
//                             dps / shield, price, scaling stats, description ("inventory" gives
//                             the equipped ones the same way in "gear")
//   {"cmd":"heal","v":30}          -> hero healed by v (training mode has no flask: the planner models it)
//   {"cmd":"takescroll","uid":u,"stat":"tactics"} -> the scroll on that pedestal, stat chosen directly
//   {"cmd":"takeitem","uid":u,"slot":0} -> that weapon / skill / amulet into slot 0 or 1 (no prompt)
//   {"cmd":"perks"} / {"cmd":"takeperk","id":"P_xxx"} -> the mutation shop's offer; take one
//   {"cmd":"perkdoor"}             -> opens the mutation room doors (PerkMaster.setDoor; a run opens
//                             them once a mutation is picked)
//   {"cmd":"mobs","r":20}          -> live mobs within r cells of the hero: uid (stable; "i" is not),
//                             x, y, dir, dx, dy, life,
//                             and "atk" = the attack being charged {id, f, max} or null ("f"
//                             counts down to the release); "shots" = grenades and bullets near him
//   {"cmd":"fullstate","on":true}  -> hero in every state reply gets dx, dy, ground, climb, cells,
//                             radius / hei (pixels) and grid (pixels per cell).
//                             Off again when the client disconnects.
//   "entities" also gives index, HP, alive, mob / elite, an exit's destination and lock, and an
//   elevator's shaft ("elev": xLeft, xRight, yTop, yBottom in cells, moving, ready, dir).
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
// a row of the "level" sheet of the game data (also LevelMap.infos)
using LevelInfo = Hashlink.Virtuals.virtual_baseLootLevel_biome_bonusTripleScrollAfterBC_cellBonus_dlc_doubleUps_eliteRoomChance_eliteWanderChance_flagsProps_group_icon_id_index_loreDescriptions_mapDepth_minGold_mobDensity_mobs_name_nextLevels_parallax_props_quarterUpsBC3_quarterUpsBC4_specificLoots_specificSubBiome_transitionTo_tripleUps_worldDepth_;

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
        volatile bool resetSession;              // client gone: clear the per-client settings below
        int? wantSeed;                           // "seed": run seed forced on main-level loads
        int? wantLevelSeed;                      // "seed" "level": forcedSeed of main-level loads
        bool wantClock;                          // "seed" "clock": lockstep wall clock (opt-in)
        int? origBossRune;                       // "difficulty": the profile's value, put back on disconnect
        bool fullState;                          // "fullstate": extra hero fields in State()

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
            // "seed": every level of a run is generated from GameData.gameSeed; set it before the
            // level is built so the same seed gives the same level.
            Hook_Game.loadMainLevel += (orig, self, cine, id, activate, forcedSeed) =>
            {
                if (wantSeed is int s && self.data != null)
                {
                    self.data.gameSeed = s;
                    Trace("loadMainLevel " + id + ": gameSeed forced to " + s);
                }
                // gameSeed alone is not enough: the map seed was gameSeed + 1, then + 2 on the next
                // load of the same level. A level seed is passed as the game's own forcedSeed.
                if (wantLevelSeed is int ls)
                {
                    forcedSeed = ls;
                    // the global generator too (sub-cell spawn offsets, mob HP, mob AI), see SeedHaxeRandom
                    try { SeedHaxeRandom(ls); }
                    catch (Exception e) { Logger.Warning("RLBridge: could not seed the Haxe random generator: {e}", e.Message); }
                    ResetClock(self);
                }
                orig(self, cine, id, activate, forcedSeed);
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
            virtFrame = t.frameCount;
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
            // before any request of a client that connected since is handled
            if (resetSession)
            {
                resetSession = false; wantSeed = null; wantLevelSeed = null; wantClock = false; fullState = false;
                SetLockstepClock(false);
                if (origBossRune is int br && Game.Class.ME?.user is { } u) u.bossRuneActivated = br;
                origBossRune = null;
            }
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
            inCommand = true;   // what a command reads from the game, it reads at game time
            try
            {
                if (req.Body.GetProperty("cmd").GetString() == "act")
                {
                    if (StartAct(req, orig, self)) return;   // more rendered frames to come
                }
                else req.Reply = Handle(req.Body, orig, self);
            }
            catch (Exception e) { job = null; req.Reply = JsonSerializer.Serialize(new { error = e.ToString() }); }
            finally { inCommand = false; }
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
            inFrame = true;
            try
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
            finally { inFrame = false; }
        }

        void RunRenderedFrame(ActJob j, Hook_Boot.orig_mainLoop orig, Boot self)
        {
            SetKeys(j.Keys[j.Next]);
            fixedTimer = true; inFrame = true;
            try { orig(self); }
            finally { fixedTimer = false; inFrame = false; }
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
                    fixedTimer = true; inFrame = true;
                    try { orig(self); }
                    finally { fixedTimer = false; inFrame = false; }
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
                    fixedTimer = true; inFrame = true;
                    try { orig(self); }
                    finally { fixedTimer = false; inFrame = false; }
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
                    return Entities();
                case "map":
                    return MapDump();
                case "levels":
                    return Levels();
                case "hash":
                    return HashState();
                case "seed":
                {
                    var v = body.GetProperty("seed");
                    wantSeed = v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;
                    wantLevelSeed = body.TryGetProperty("level", out var lv) && lv.ValueKind == JsonValueKind.Number ? lv.GetInt32() : null;
                    // "clock": true = lockstep wall clock (needed for identical replays; see
                    // SysTimeHook). Default: the real clock.
                    wantClock = body.TryGetProperty("clock", out var ck) && ck.ValueKind == JsonValueKind.True;
                    SetLockstepClock(wantLevelSeed != null && wantClock);
                    return JsonSerializer.Serialize(new { seed = wantSeed, level = wantLevelSeed, clock = virtualTime, gameSeed = Game.Class.ME?.data?.gameSeed });
                }
                case "reseed":
                    // {"cmd":"reseed","seed":N}: reseed the Haxe generator and restart the frame
                    // counter / Game.ftime now. A level load takes a varying number of frames, so
                    // a replay anchors here, after the load.
                    SeedHaxeRandom(body.GetProperty("seed").GetInt32());
                    ResetClock(Game.Class.ME ?? throw new InvalidOperationException("reseed: no game"));
                    // The hero object outlives a level load: the facing of the last replay's end
                    // came along (2026-12-08: dir 1 / -1 at the anchor, a Rat then moved a frame
                    // apart). Facing right, at rest.
                    if (Game.Class.ME.hero is { } rh) { rh.dir = 1; rh.dx = 0; rh.dy = 0; }
                    return State(0);
                case "place":
                {
                    // {"cmd":"place","cx":..,"cy":..}: put the hero on a cell (feet at the bottom of
                    // it), speed zero. "goto" from training mode leaves him at (0, 0) in most levels.
                    var hero = Game.Class.ME?.hero ?? throw new InvalidOperationException("place: no hero");
                    hero.setPosCase(body.GetProperty("cx").GetInt32(), body.GetProperty("cy").GetInt32(), 0.5, 1.0);
                    hero.dx = 0; hero.dy = 0;
                    return State(0);
                }
                case "difficulty":
                {
                    // {"cmd":"difficulty","bc":1}: active boss cells (User.bossRuneActivated) for the
                    // levels loaded from now on. The user profile is saved by the game, so the
                    // value it had is put back when the client disconnects. No "bc" = just read.
                    var user = Game.Class.ME?.user ?? throw new InvalidOperationException("difficulty: no game");
                    if (body.TryGetProperty("bc", out var bc))
                    {
                        origBossRune ??= user.bossRuneActivated;
                        user.bossRuneActivated = bc.GetInt32();
                    }
                    return JsonSerializer.Serialize(new { bc = user.bossRuneActivated, difficulty = user.br_getDifficulty(), saved = origBossRune });
                }
                case "interact":
                {
                    // {"cmd":"interact","i":idx}: what the interact key does, aimed at one entity
                    // (the key picks the nearest interactive: next to a door it took an item off an
                    // altar instead). Only within 3 cells of the hero, and only if the game allows it.
                    var hero = Game.Class.ME?.hero ?? throw new InvalidOperationException("interact: no hero");
                    var lvl = hero._level;
                    // "uid" (stable) or "i" (the entity's index now: indices shift when one is removed)
                    int idx = -1;
                    if (body.TryGetProperty("uid", out var uv))
                    {
                        int uid = uv.GetInt32();
                        for (int k = 0; k < lvl.entities.length && idx < 0; k++)
                            if (As<Entity>(lvl.entities.array[k]) is { } ek && ek.__uid == uid) idx = k;
                    }
                    else idx = body.GetProperty("i").GetInt32();
                    if (idx < 0 || idx >= lvl.entities.length || As<Entity>(lvl.entities.array[idx]) is not { } e)
                        throw new InvalidOperationException("interact: no entity " + idx);
                    double dist = Math.Abs(e.cx + e.xr - hero.cx - hero.xr) + Math.Abs(e.cy + e.yr - hero.cy - hero.yr);
                    bool can = false, done = false;
                    // "force": true activates even if canBeActivated says no (exits in training
                    // mode refuse; their onActivate still starts the level transition)
                    bool force = body.TryGetProperty("force", out var fv) && fv.GetBoolean();
                    if (dist <= 3)
                    {
                        try { can = e.canBeActivated(hero); } catch { can = false; }
                        if (can || force) { e.onActivate(hero, false); done = true; }
                    }
                    return JsonSerializer.Serialize(new { i = idx, cls = e.GetType().Name, dist, can, done });
                }
                case "heal":
                {
                    // {"cmd":"heal","v":30}: hero.heal(v). Training mode has no health flask: the
                    // full-run planner models one (charges, heal per charge) and drinks through this.
                    var hero = Game.Class.ME?.hero ?? throw new InvalidOperationException("heal: no hero");
                    hero.heal(body.GetProperty("v").GetInt32());
                    return State(0);
                }
                case "perks":
                {
                    // {"cmd":"perks"}: the mutations the level's mutation shop offers (PerkMaster.isVisible
                    // over every P_ item of the game data), and the hero's current ones.
                    var lvl = Game.Class.ME?.hero?._level ?? throw new InvalidOperationException("perks: no level");
                    dc.en.inter.npc.PerkMaster pm = null;
                    for (int i = 0; i < lvl.entities.length && pm == null; i++)
                        pm = As<dc.en.inter.npc.PerkMaster>(lvl.entities.array[i]);
                    var offer = new List<object>();
                    if (pm != null)
                    {
                        var all = dc.Data.Class.item.all;
                        int n = all.get_length();
                        for (int i = 0; i < n; i++)
                        {
                            var row = AsVirtual<Hashlink.Virtuals.virtual_ambiantDesc_castCD_cellCost_commonProps_dlc_droppable_gameplayDesc_group_icon_id_legendAffixes_moneyCost_name_props_synergy_tags_tier1_tier2_>(all.getDyn(i));
                            string id = row?.id?.ToString();
                            if (id == null || !id.StartsWith("P_")) continue;
                            bool vis;
                            try { vis = pm.isVisible(id.AsHaxeString()); } catch { vis = false; }
                            if (!vis) continue;
                            var it = dc.tool._InventItem.s_fromItem(id.AsHaxeString(), null);
                            if (it != null) offer.Add(ItemInfo(it));
                        }
                    }
                    var inv = Game.Class.ME.hero.inventory;
                    return JsonSerializer.Serialize(new { shop = pm != null, max = pm?.maxPerkHere, offer, have = Kinds(inv.getAllPerks()) });
                }
                case "takeperk":
                {
                    // {"cmd":"takeperk","id":"P_xxx"}: the hero takes that mutation (what the shop's menu
                    // does), then the mutation room's door opens ("perkdoor").
                    var hero = Game.Class.ME?.hero ?? throw new InvalidOperationException("takeperk: no hero");
                    var it = dc.tool._InventItem.s_fromItem(body.GetProperty("id").GetString().AsHaxeString(), null)
                             ?? throw new InvalidOperationException("takeperk: unknown item");
                    hero.inventory.add(it);
                    bool eq = hero.inventory.isEquiped(it) || hero.inventory.equip(it);
                    bool hud = true, init = false, transform = false;
                    hero.onEquipedItemsChange(ref hud, ref init, ref transform);
                    return JsonSerializer.Serialize(new { equipped = eq, have = Kinds(hero.inventory.getAllPerks()) });
                }
                case "takescroll":
                {
                    // {"cmd":"takescroll","uid":u,"stat":"brutality|tactics|survival"}: the scroll on that
                    // pedestal, the stat chosen without the choice screen (cinematic TierItemFound, no API
                    // to pick): the stat's "...Up" item added (as the training scroll panel does), the
                    // pedestal removed. Only a stat the scroll offers: AnyUp all three, else the letters
                    // of its kind (B, T, S: e.g. TSUp = tactics or survival).
                    var hero = Game.Class.ME?.hero ?? throw new InvalidOperationException("takescroll: no hero");
                    var lvl = hero._level;
                    int uid = body.GetProperty("uid").GetInt32();
                    string stat = body.GetProperty("stat").GetString();
                    dc.en.inter.UpgradeShrine sh = null;
                    for (int k = 0; k < lvl.entities.length && sh == null; k++)
                        if (As<dc.en.inter.UpgradeShrine>(lvl.entities.array[k]) is { } u && u.__uid == uid && !u.destroyed) sh = u;
                    if (sh == null) throw new InvalidOperationException("takescroll: no scroll pedestal " + uid);
                    double dist = Math.Abs(sh.cx + sh.xr - hero.cx - hero.xr) + Math.Abs(sh.cy + sh.yr - hero.cy - hero.yr);
                    if (dist > 3) return JsonSerializer.Serialize(new { done = false, dist, reason = "too far" });
                    string kind = sh.item?.getItemKind()?.ToString() ?? "";
                    string letter = stat == "brutality" ? "B" : stat == "tactics" ? "T" : stat == "survival" ? "S" : null;
                    if (letter == null) throw new InvalidOperationException("takescroll: stat " + stat);
                    string offers = kind == "AnyUp" ? "BTS" : kind.EndsWith("Up") ? kind[..^2] : "";
                    if (!offers.Contains(letter)) return JsonSerializer.Serialize(new { done = false, kind, reason = "not offered" });
                    string up = letter == "B" ? "BrutalityUp" : letter == "T" ? "TacticUp" : "SurvivalUp";
                    double life0 = hero.life, max0 = hero.maxLife;
                    var upItem = dc.tool._InventItem.s_fromItem(up.AsHaxeString(), null);
                    hero.inventory.add(upItem);
                    // what picking an item does afterwards (stats, max life), then tiers recomputed
                    try { hero.onAfterPickItem(upItem); } catch { }
                    hero.computeTiers();
                    hero.updateMaxLife();
                    sh.destroy();
                    return JsonSerializer.Serialize(new { done = true, kind, took = up, life0, max0, life = hero.life, maxLife = hero.maxLife });
                }
                case "takeitem":
                {
                    // {"cmd":"takeitem","uid":u,"slot":0|1}: the weapon / skill / amulet of that drop or
                    // altar into the hero's slot (weapons: 0 = key 1, 1 = key 2; skills: 0 = key 3,
                    // 1 = key 4), replacing what is there. With both slots full the game asks which
                    // one through a prompt (the hero stays locked until answered): this skips it.
                    var hero = Game.Class.ME?.hero ?? throw new InvalidOperationException("takeitem: no hero");
                    var lvl = hero._level;
                    int uid = body.GetProperty("uid").GetInt32();
                    int slot = body.TryGetProperty("slot", out var sv) ? sv.GetInt32() : 0;
                    Entity src = null; dc.tool.InventItem it = null;
                    for (int k = 0; k < lvl.entities.length && src == null; k++)
                        if (As<Entity>(lvl.entities.array[k]) is { } ek && ek.__uid == uid && !ek.destroyed)
                        {
                            it = (ek as dc.en.inter.ItemDrop)?.item ?? (ek as dc.en.inter.ItemAltar)?.item;
                            if (it != null) src = ek;
                        }
                    if (src == null) throw new InvalidOperationException("takeitem: no item drop / altar " + uid);
                    double dist = Math.Abs(src.cx + src.xr - hero.cx - hero.xr) + Math.Abs(src.cy + src.yr - hero.cy - hero.yr);
                    if (dist > 3) return JsonSerializer.Serialize(new { done = false, dist, reason = "too far" });
                    var inv = hero.inventory;
                    string cat = it.kind?.GetType().Name;
                    dc.tool.InventItem old = cat == "Weapon" ? inv.getEquippedWeaponOn(slot)
                                           : cat == "Active" ? inv.getActiveOn(slot)
                                           : cat == "Talisman" ? inv.getTalisman() : null;
                    if (old != null) inv.replace(old, it);
                    else { inv.add(it); if (!inv.isEquiped(it)) inv.equip(it); }
                    src.destroy();
                    // rebuild the weapon / skill objects from the slots: without this the hero kept
                    // swinging the old weapon (same damage per hit) while the slot held the new one
                    bool hud = true, init = false, transform = false;
                    hero.onEquipedItemsChange(ref hud, ref init, ref transform);
                    try { hero.onAfterPickItem(it); } catch { }
                    hero.computeTiers();
                    hero.updateMaxLife();
                    return JsonSerializer.Serialize(new { done = true, cat, took = it.getItemKind()?.ToString(),
                        replaced = old?.getItemKind()?.ToString(), equipped = inv.isEquiped(it) });
                }
                case "perkdoor":
                {
                    // {"cmd":"perkdoor"}: open the door of every mutation room (PerkMaster.setDoor):
                    // in a run it opens once a mutation is picked. Stand-in until the agent picks one.
                    var lvl = Game.Class.ME?.hero?._level ?? throw new InvalidOperationException("perkdoor: no level");
                    // setDoor alone does not stick (the PerkMaster closes it again while a mutation
                    // can still be picked): no mutation left to pick here, and its door forced open.
                    int n = 0, doors = 0;
                    var pms = new List<dc.en.inter.npc.PerkMaster>();
                    for (int i = 0; i < lvl.entities.length; i++)
                        if (As<dc.en.inter.npc.PerkMaster>(lvl.entities.array[i]) is { } pm && !pm.destroyed)
                        {
                            pm.maxPerkHere = 0;
                            pm.setDoor(true);
                            pms.Add(pm); n++;
                        }
                    for (int i = 0; i < lvl.entities.length; i++)
                        if (As<dc.en.inter.door.TriggeredDoor>(lvl.entities.array[i]) is { } d && !d.destroyed)
                            foreach (var pm in pms)
                                if (Math.Abs(d.cx - pm.cx) <= 15 && Math.Abs(d.cy - pm.cy) <= 4)
                                {
                                    d.openFast(d.cx >= pm.cx ? 1 : -1, null);
                                    doors++;
                                    break;
                                }
                    return JsonSerializer.Serialize(new { perkMasters = n, doors });
                }
                case "clearmobs":
                {
                    // {"cmd":"clearmobs"}: remove every mob of the current level (destroy: no death,
                    // no drops). For navigation tests only.
                    // "keep": uids (see "mobs") to leave alive, e.g. one mob for a measurement.
                    var lvl = Game.Class.ME?.hero?._level ?? throw new InvalidOperationException("clearmobs: no level");
                    var keep = new HashSet<int>();
                    if (body.TryGetProperty("keep", out var kv))
                        foreach (var k in kv.EnumerateArray()) keep.Add(k.GetInt32());
                    int n = 0;
                    for (int i = 0; i < lvl.entities.length; i++)
                        if (As<dc.en.Mob>(lvl.entities.array[i]) is { } mob && !mob.destroyed && !keep.Contains(mob.__uid)) { mob.destroy(); n++; }
                    return JsonSerializer.Serialize(new { removed = n });
                }
                case "mobs":
                {
                    // {"cmd":"mobs","r":20}: the live mobs within r cells (each axis) of the hero:
                    // position, facing, speed, life, and the attack being charged ("atk": skill id,
                    // chargeF / chargeMaxF of the game's skill timer), for FightMobs. No frames run.
                    var hero = Game.Class.ME?.hero ?? throw new InvalidOperationException("mobs: no hero");
                    var lvl = hero._level;
                    double r = body.TryGetProperty("r", out var rv) ? rv.GetDouble() : 20;
                    double hx = hero.cx + hero.xr, hy = hero.cy + hero.yr;
                    var list = new List<object>();
                    var shots = new List<object>();
                    for (int i = 0; i < lvl.entities.length; i++)
                    {
                        if (As<Entity>(lvl.entities.array[i]) is { } pe && !pe.destroyed
                            && (pe is dc.en.Grenade || pe is dc.en.Bullet))
                        {
                            double px = pe.cx + pe.xr, py = pe.cy + pe.yr;
                            if (Math.Abs(px - hx) <= r && Math.Abs(py - hy) <= r)
                                shots.Add(new { i, cls = pe.GetType().Name, x = px, y = py, dx = pe.dx, dy = pe.dy });
                            continue;
                        }
                        if (As<dc.en.Mob>(lvl.entities.array[i]) is not { } mob || mob.destroyed) continue;
                        bool alive;
                        try { alive = mob.isAlive(); } catch { alive = true; }
                        if (!alive) continue;
                        double x = mob.cx + mob.xr, y = mob.cy + mob.yr;
                        if (Math.Abs(x - hx) > r || Math.Abs(y - hy) > r) continue;
                        object atk = null;
                        try
                        {
                            if (mob.getChargingOldSkill() is { } os)
                                atk = new { id = os.id?.ToString(), f = os.chargeF, max = os.chargeMaxF };
                            else if (mob.getChargingNewSkill() is { } ns)
                                atk = new { id = ns.id?.ToString(), f = ns.chargeF, max = ns.chargeMaxF };
                        }
                        catch { }
                        list.Add(new
                        {
                            i, uid = mob.__uid, cls = mob.GetType().Name, x, y, dir = mob.dir, dx = mob.dx, dy = mob.dy,
                            life = mob.life, maxLife = mob.maxLife, elite = mob.elite, atk,
                        });
                    }
                    return JsonSerializer.Serialize(new { hx, hy, mobs = list, shots });
                }
                case "fullstate":
                    fullState = body.GetProperty("on").GetBoolean();
                    return JsonSerializer.Serialize(new { fullstate = fullState });
                case "goto":
                {
                    // Load a level by its map id (what a door does), hero fully healed first.
                    // The caller then steps frames until "level" and "boss" in the state show it.
                    // only from inside a game: at the main menu LevelTransition crashes the game
                    // "heal": false keeps his life (chaining levels like a run does)
                    var hero = Game.Class.ME?.hero ?? throw new InvalidOperationException("goto: no game running (send \"train\" first)");
                    if (!body.TryGetProperty("heal", out var hv) || hv.GetBoolean()) hero.fullHeal();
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
                case "items":
                    return JsonSerializer.Serialize(new { items = Items() });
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
        // "maxlife": true also recomputes max life for the new gear and scrolls (updateMaxLife); off by
        // default: the boss DQN was trained without it. Max life comes from the survival scrolls and
        // the amulet: survival 1 / 2 / 3 = 100 / 170 / 239 with the start gear, in any level (2026-12-10).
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
            if (body.TryGetProperty("maxlife", out var ml) && ml.ValueKind == JsonValueKind.True) hero.updateMaxLife();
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
            var gear = new List<object>();
            var arr = inv.items;
            for (int i = 0; i < arr.length; i++)
                if (As<dc.tool.InventItem>(arr.array[i]) is { } ii)
                {
                    bool eq = inv.isEquiped(ii);
                    all.Add(new { kind = ii.getItemKind()?.ToString(), equipped = eq });
                    if (eq) gear.Add(ItemInfo(ii));
                }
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
                gear,
                // what each key uses: weapons on 1 / 2, skills on 3 / 4
                weapons = new[] { inv.getEquippedWeaponOn(0)?.getItemKind()?.ToString(), inv.getEquippedWeaponOn(1)?.getItemKind()?.ToString() },
                skills = new[] { inv.getActiveOn(0)?.getItemKind()?.ToString(), inv.getActiveOn(1)?.getItemKind()?.ToString() },
            };
        }

        string Inventory() => JsonSerializer.Serialize(InventoryObj());

        // What the full-run agent's item choice (an LLM) is told about an item. Every getter can
        // throw on some item kinds: each is tried on its own.
        static Dictionary<string, object> ItemInfo(dc.tool.InventItem it)
        {
            var d = new Dictionary<string, object>();
            void Try(string k, Func<object> f) { try { d[k] = f(); } catch { } }
            Try("kind", () => it.getItemKind()?.ToString());
            Try("cat", () => it.kind?.GetType().Name);
            Try("name", () => { bool n = false; return it.getOnlyName(ref n)?.ToString(); });
            Try("level", () => it.getAdjustedItemLevel());
            Try("dps", () => it.getBaseWeaponDPS(false));
            Try("shield", () => it.getShieldAbsorb());
            Try("price", () => it.getDefaultPriceWithAffixes());
            Try("tiers", () => new[] { "Brutality", "Tactic", "Survival" }.Where(t => it.isTierCategory(t.AsHaxeString())).ToArray());
            Try("desc", () => it.getGameplayDesc(null)?.ToString());
            // a skill's cooldown in seconds at the hero's current scroll levels (the fight policies
            // track when it is ready: the game keeps cooldowns in an int-keyed table)
            if (it.kind?.GetType().Name == "Active")
                Try("cooldown", () =>
                {
                    var inv = Game.Class.ME.hero.inventory;
                    bool w = false;
                    return it.getActiveCooldown(inv.countBrutalityUp(ref w) + 1, inv.countTacticUp(ref w) + 1, inv.countSurvivalUp(ref w) + 1);
                });
            // the game data's item group and tags (tell a melee weapon from a bow / thrown one)
            Try("group", () => it._itemData?.group);
            Try("tags", () =>
            {
                var a = it._itemData?.tags;
                var l = new List<string>();
                for (int i = 0; a != null && i < a.length; i++) l.Add(DataStr(a.array[i]));
                return l;
            });
            return d;
        }

        // A game-data row as text: its properties (name=value), or ToString.
        static string DataStr(object o)
        {
            if (o == null) return null;
            var ps = o.GetType().GetProperties(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.DeclaredOnly);
            if (ps.Length == 0) return o.ToString();
            return string.Join(",", ps.Select(p => { try { return p.Name + "=" + p.GetValue(o); } catch { return p.Name + "=?"; } }));
        }

        static List<object> Items()
        {
            var lvl = Game.Class.ME?.hero?._level ?? throw new InvalidOperationException("items: no level");
            var list = new List<object>();
            for (int i = 0; i < lvl.entities.length; i++)
            {
                if (As<Entity>(lvl.entities.array[i]) is not { } e || e.destroyed) continue;
                // drops and altars (weapons, skills, amulets), scroll pedestals (UpgradeShrine),
                // rune-sealed scroll pedestals (RunicShrine)
                dc.tool.InventItem it = (e as dc.en.inter.ItemDrop)?.item ?? (e as dc.en.inter.ItemAltar)?.item
                                        ?? (e as dc.en.inter.UpgradeShrine)?.item ?? (e as dc.en.inter.RunicShrine)?.item;
                if (it == null) continue;
                var d = ItemInfo(it);
                d["i"] = i; d["uid"] = e.__uid; d["cls"] = e.GetType().Name; d["cx"] = e.cx; d["cy"] = e.cy;
                if (e is dc.en.inter.ItemDrop dr) { d["locked"] = dr.pickLocked; d["armory"] = dr.inArmory; }
                if (e is dc.en.inter.RunicShrine rs) { d["sealed"] = rs.isSealed; d["runes"] = rs.neededRunes; }
                list.Add(d);
            }
            return list;
        }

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

        // Std.random and Math.random draw from one global generator of the Hashlink runtime
        // (Std.rnd, seeded from the clock at startup). With only the level seed fixed, two loads of
        // the same level differed in every entity's sub-cell offset and in mob HP, and mob AI
        // (a Rat's wandering) diverged a few steps into a replay. Hooking Math.random / Std.random
        // fixed the spawn offsets but not the AI: callers that reach the native directly bypass
        // the hooks. So the generator itself is reseeded (libhl's hl_rnd_set_seed) at each
        // main-level load while a level seed is set.
        [System.Runtime.InteropServices.DllImport("kernel32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
        static extern IntPtr GetModuleHandleW(string name);
        static IntPtr rndSetSeed;

        static unsafe void SeedHaxeRandom(int seed)
        {
            if (rndSetSeed == IntPtr.Zero)
            {
                var lib = GetModuleHandleW("libhl.dll");
                if (lib == IntPtr.Zero) throw new InvalidOperationException("libhl.dll not loaded");
                rndSetSeed = System.Runtime.InteropServices.NativeLibrary.GetExport(lib, "hl_rnd_set_seed");
            }
            var rnd = dc.Std.Class.rnd;
            if (rnd == IntPtr.Zero) throw new InvalidOperationException("Std.rnd not initialised");
            ((delegate* unmanaged[Cdecl]<IntPtr, int, void>)rndSetSeed)(rnd, seed);
        }

        // With the generator reseeded, a replay in a fight still diverged (a Rat's wandering, a few
        // steps in): the frame counter and Game.ftime keep counting across loads, and timed
        // decisions depend on them. A seeded load starts them from fixed values. Key stamps are
        // frame numbers, so every key is released and its stamp cleared first (a stale stamp
        // could otherwise read as "pressed" once the counter goes back).
        const int SeededFrameBase = 1000;
        const int SeededProcessIdBase = 1 << 30;

        // Wall-clock time (Sys.time / haxe.Timer.stamp, the native hl_sys_time) still differed
        // between replays: same inputs gave a different jump height and mobs offset by 0.1 cell.
        // The game runs in the Hashlink JIT, which calls libhl's hl_sys_time directly, so the
        // function itself is patched (a 12-byte absolute jump to SysTimeHook). While a level seed
        // is set it returns lockstep time (start + frame / 60) inside lockstep frames, else real
        // time from a Stopwatch, continuing the clock the game had. The patch is in only while a
        // level seed is set (SetLockstepClock), level loads included: with real time during the
        // load and lockstep time only from "reseed" on, replays diverged again (state the game
        // derives from measured frame times outlives the load). Without it a replay with a fight
        // diverged after 4 steps (hero included); with it, 3 replays of 300 steps were identical.
        static double sysTimeBase;
        static System.Diagnostics.Stopwatch sysClock;
        static volatile bool virtualTime;
        static volatile int virtFrame;
        static bool sysTimePatched;
        // Lockstep time = clockBase + (virtFrame - frameBase) / 60. It never goes back: the game
        // keeps absolute wall-clock deadlines across a load (the hero's controller is suspended
        // until one), and moving the clock back (2026-12-08: to start + 1000 / 60 at every seeded
        // load) held the hero locked for that much longer, and after the client left the game hung
        // in a JIT loop. A reset moves it on to the next whole second instead: the real clock
        // (~1.8e9 s) is in [2^30, 2^31), where a double has 2^-22 s steps, so for any whole-second
        // base clockBase + k / 60 rounds the same way and replays see bit-identical frame times.
        static double clockBase;
        static int frameBase;
        static double lockstepEnd;   // lockstep time when it was last turned off
        static double RealTime() => sysTimeBase + sysClock.Elapsed.TotalSeconds;
        static double LockstepTime() => clockBase + (virtFrame - frameBase) / 60.0;
        // Only the game frames that lockstep runs see lockstep time. Outside them (the engine's
        // own loop and frame pacing, other threads) the clock must keep moving: with lockstep
        // time everywhere the second level load hung and frames got ~3x slower.
        [ThreadStatic] static bool inFrame;
        // Command handling (on the game thread, between frames) reads game time too. Found
        // 2026-12-08: a level load pumps ~2500 lockstep frames (~40 s of game time in ~2 s), the
        // hero's controller is suspended until an absolute game time, and "state" checked
        // controlsLocked against real time: the hero read as locked for another ~80 s of real
        // time, which looked like a hung load ("goto" gave up after 6000 frames).
        [ThreadStatic] static bool inCommand;

        [System.Runtime.InteropServices.UnmanagedCallersOnly(CallConvs = new[] { typeof(System.Runtime.CompilerServices.CallConvCdecl) })]
        static double SysTimeHook() => virtualTime && (inFrame || inCommand) ? LockstepTime() : RealTime();

        // Lockstep time restarts at the next whole second after both clocks, at frame newFrame.
        static void AdvanceClockBase(int newFrame)
        {
            if (sysClock == null) return;   // never patched
            double now = Math.Max(RealTime(), lockstepEnd);
            if (virtualTime) now = Math.Max(now, LockstepTime());
            clockBase = Math.Floor(now) + 1;
            frameBase = newFrame;
        }

        [System.Runtime.InteropServices.DllImport("kernel32.dll")]
        static extern bool VirtualProtect(IntPtr addr, UIntPtr size, uint prot, out uint old);
        [System.Runtime.InteropServices.DllImport("kernel32.dll")]
        static extern bool FlushInstructionCache(IntPtr process, IntPtr addr, UIntPtr size);
        [System.Runtime.InteropServices.DllImport("kernel32.dll")]
        static extern IntPtr GetCurrentProcess();

        // The patch stays in only while lockstep time is on: with it in and real time served by
        // SysTimeHook, frames ran ~6x slower (34 s instead of 6 s for 3600 frames), which a later
        // boss-fight client in the same game process must not get. Off = original bytes back.
        static IntPtr sysTimeFn;
        static byte[] sysTimeOrig, sysTimePatch;

        static void WriteCode(IntPtr target, byte[] code)
        {
            if (!VirtualProtect(target, (UIntPtr)code.Length, 0x40 /* PAGE_EXECUTE_READWRITE */, out uint old))
                throw new InvalidOperationException("VirtualProtect failed");
            System.Runtime.InteropServices.Marshal.Copy(code, 0, target, code.Length);
            VirtualProtect(target, (UIntPtr)code.Length, old, out _);
            FlushInstructionCache(GetCurrentProcess(), target, (UIntPtr)code.Length);
        }

        unsafe void SetLockstepClock(bool on)
        {
            if (virtualTime) lockstepEnd = LockstepTime();
            virtualTime = false;
            if (!sysTimePatched)
            {
                if (!on) return;
                sysTimePatched = true;   // tried once; on failure the clock just stays real
                var lib = GetModuleHandleW("libhl.dll");
                if (lib == IntPtr.Zero) { Logger.Warning("RLBridge: libhl.dll not loaded, wall clock not virtualised"); return; }
                var target = System.Runtime.InteropServices.NativeLibrary.GetExport(lib, "hl_sys_time");
                byte* p = (byte*)target;
                // a jump thunk would be shorter than the patch: leave it alone
                if (p[0] == 0xE9 || p[0] == 0xEB || (p[0] == 0xFF && p[1] == 0x25))
                {
                    Logger.Warning("RLBridge: hl_sys_time starts with a jump ({b:x2}), wall clock not virtualised", p[0]);
                    return;
                }
                sysTimeBase = ((delegate* unmanaged[Cdecl]<double>)target)();
                sysClock = System.Diagnostics.Stopwatch.StartNew();
                delegate* unmanaged[Cdecl]<double> hook = &SysTimeHook;
                var code = new byte[12];
                code[0] = 0x48; code[1] = 0xB8;                       // mov rax, imm64
                BitConverter.GetBytes((long)(IntPtr)hook).CopyTo(code, 2);
                code[10] = 0xFF; code[11] = 0xE0;                     // jmp rax
                sysTimeOrig = new byte[12];
                System.Runtime.InteropServices.Marshal.Copy(target, sysTimeOrig, 0, 12);
                sysTimePatch = code;
                sysTimeFn = target;
            }
            if (sysTimeFn == IntPtr.Zero) return;
            if (on) AdvanceClockBase(virtFrame);
            try { WriteCode(sysTimeFn, on ? sysTimePatch : sysTimeOrig); }
            catch (Exception e) { Logger.Warning("RLBridge: hl_sys_time {what} failed: {e}", on ? "patch" : "restore", e.Message); return; }
            virtualTime = on;
            if (!on)
            {
                // The game stamps hxd.Timer.lastTimeStamp itself (Timer.skip after a level load), in
                // lockstep time, which runs ahead of the real clock. The first free-running
                // Timer.update then got a negative dt, and an angle went to -infinity: the game hung
                // in its angle-wrapping loop (2026-12-08, every time after a clock session). Restart
                // the timer from the real clock.
                var t = dc.hxd.Timer.Class;
                t.lastTimeStamp = ((delegate* unmanaged[Cdecl]<double>)sysTimeFn)();
                double dt = 1.0 / t.wantedFPS;
                t.elapsedTime = dt; t.currentDT = dt; t.dt = dt;
            }
            Trace("hl_sys_time " + (on ? "patched (lockstep clock)" : "restored"));
        }

        void ResetClock(Game g)
        {
            var arr = dc.hxd.Key.Class.keyPressed;
            for (int k = 0; arr != null && k < arr.length; k++) Write(arr, k, 0);
            pressed.Clear();
            AdvanceClockBase(SeededFrameBase);   // before virtFrame changes: "now" is read from it
            dc.hxd.Timer.Class.frameCount = SeededFrameBase;
            virtFrame = SeededFrameBase;
            g.ftime = 0;
            dc.libs.Process.Class.UNIQ_ID = SeededProcessIdBase;
            Trace("clock reset for a seeded load");
        }

        // Game-data rows (CastleDB) come back as dynamic objects (HaxeDynObj), which do not cast to
        // the virtual proxy type: view them through it instead.
        static T AsVirtual<T>(object o) where T : HaxeProxy.Runtime.HaxeVirtual
        {
            if (As<T>(o) is { } t) return t;
            if (o is HaxeProxy.Runtime.HaxeProxyBase pb)
                try { return pb.ToVirtual<T>(); } catch { }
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

        // ------------------------------------------------------------ full-run agent queries

        // Every entity of the current level. "i" is the index in Level.entities (stable only while
        // no entity is added or removed). cls / cx / cy as before; the rest added for fullrun/.
        static string Entities()
        {
            var lvl = Game.Class.ME?.hero?._level;
            var list = new List<object>();
            if (lvl != null)
                for (int i = 0; i < lvl.entities.length; i++)
                {
                    if (As<Entity>(lvl.entities.array[i]) is not { } e) continue;
                    var m = e as dc.en.Mob;
                    var x = e as dc.en.inter.Exit;
                    var el = e as dc.en.inter.Elevator;
                    bool alive;
                    try { alive = !e.destroyed && e.isAlive(); } catch { alive = !e.destroyed; }
                    list.Add(new
                    {
                        i, uid = e.__uid, cls = e.GetType().Name, cx = e.cx, cy = e.cy, xr = e.xr, yr = e.yr,
                        life = e.life, maxLife = e.maxLife, alive,
                        mob = m != null, elite = m?.elite,
                        dest = x?.destLevel?.ToString(), locked = x?.locked,
                        elev = el == null ? null : new
                        {
                            xLeft = el.xLeft, xRight = el.xRight, yTop = el.yTop, yBottom = el.yBottom,
                            moving = el.isMoving(), ready = el.isReady(), dir = el.moveDir,
                        },
                    });
                }
            return JsonSerializer.Serialize(new { level = LevelId(), entities = list });
        }

        static unsafe string B64Ints(dc.hl.types.ArrayBytes_Int arr, int n)
        {
            if (arr == null) return null;
            n = Math.Min(n, arr.length);
            var bytes = new byte[n * 4];
            System.Runtime.InteropServices.Marshal.Copy(arr.bytes, bytes, 0, bytes.Length);
            return Convert.ToBase64String(bytes);
        }

        static List<object> NextLevels(dc.hl.types.ArrayObj next)
        {
            var l = new List<object>();
            for (int i = 0; next != null && i < next.length; i++)
                if (AsVirtual<Hashlink.Virtuals.virtual_gates_level_>(next.array[i]) is { } g)
                    l.Add(new { level = g.level?.ToString(), gates = g.gates });
            return l;
        }

        // The current level's map. Cells are row-major: index = cx + cy * wid.
        string MapDump()
        {
            var game = Game.Class.ME;
            var m = game?.hero?._level?.map ?? throw new InvalidOperationException("map: no level");
            int w = m.wid, h = m.hei;
            var rooms = new List<object>();
            for (int i = 0; m.rooms != null && i < m.rooms.length; i++)
                if (As<dc.level.Room>(m.rooms.array[i]) is { } r)
                {
                    var marks = new List<object>();
                    for (int k = 0; r.markers != null && k < r.markers.length; k++)
                        if (As<dc.level.Marker>(r.markers.array[k]) is { } mk)
                            marks.Add(new { kind = mk.kind?.ToString(), cx = mk.cx, cy = mk.cy, w = mk.width, h = mk.height, id = mk.customId?.ToString() });
                    rooms.Add(new
                    {
                        id = r.id, x = r.x, y = r.y, wid = r.wid, hei = r.hei, type = r.rType?.ToString(),
                        tpl = r.rTemplate?.ToString(), exit = r.exitLevel?.ToString(), parent = r.parent?.id,
                        markers = marks,
                    });
                }
            var plats = new List<object>();
            for (int i = 0; m.platforms != null && i < m.platforms.length; i++)
                if (As<dc.level.Platform>(m.platforms.array[i]) is { } p)
                    plats.Add(new { left = p.left, wid = p.wid, walkY = p.walkY, collY = p.collY });
            List<object> next = null;
            try { next = NextLevels(m.infos?.nextLevels); } catch (Exception e) { Logger.Warning("RLBridge map: nextLevels {e}", e.Message); }
            return JsonSerializer.Serialize(new
            {
                level = m.id?.ToString(), wid = w, hei = h, seed = m.seed, gameSeed = game.data?.gameSeed,
                ncoll = m.collisions?.length, coll = B64Ints(m.collisions, w * h),
                room = B64Ints(m.cellToRoom, w * h), rooms, platforms = plats, next, colTypes = ColTypeBits(),
            });
        }

        // The collision value the game writes for each cell type (LevelMap.setCell): the meaning of
        // the bits in "coll".
        static Dictionary<string, int> ColTypeBits()
        {
            var r = new Dictionary<string, int>();
            void Add(string n, dc.level.ColType t)
            {
                try { r[n] = dc.level._LevelMap._CollisionData_Impl_.s_fromColType(t); }
                catch (Exception) { r[n] = -1; }
            }
            Add("Empty", new dc.level.ColType.Empty());
            Add("Plain", new dc.level.ColType.Plain());
            Add("OneWay", new dc.level.ColType.OneWay());
            Add("Ladder", new dc.level.ColType.Ladder());
            Add("RollZone", new dc.level.ColType.RollZone());
            Add("Invisible", new dc.level.ColType.Invisible());
            Add("SlopeRight", new dc.level.ColType.SlopeRight());
            Add("SlopeLeft", new dc.level.ColType.SlopeLeft());
            return r;
        }

        // Every level of the game data ("level" sheet).
        static string Levels()
        {
            var all = dc.Data.Class.level.all;
            var list = new List<object>();
            var bad = new HashSet<string>();
            int n = all.get_length();
            for (int i = 0; i < n; i++)
            {
                var o = all.getDyn(i);
                if (AsVirtual<LevelInfo>(o) is { } r)
                    list.Add(new { id = r.id?.ToString(), name = r.name?.ToString(), mapDepth = r.mapDepth, worldDepth = r.worldDepth, next = NextLevels(r.nextLevels) });
                else bad.Add(o?.GetType().FullName ?? "null");
            }
            return JsonSerializer.Serialize(new { n, levels = list, uncast = bad });
        }

        // FNV-1a over what should be identical between two runs with the same seed and inputs:
        // hero and every entity (array order): cell, sub-cell position, speed, HP. Not the frame
        // counter, which keeps counting across resets.
        static string HashState()
        {
            ulong hsh = 14695981039346656037UL;
            void Mix(long v)
            {
                for (int k = 0; k < 8; k++) { hsh ^= (byte)(v >> (8 * k)); hsh *= 1099511628211UL; }
            }
            void MixE(Entity e)
            {
                Mix(e.cx); Mix(e.cy); Mix(BitConverter.DoubleToInt64Bits(e.xr)); Mix(BitConverter.DoubleToInt64Bits(e.yr));
                Mix(BitConverter.DoubleToInt64Bits(e.dx)); Mix(BitConverter.DoubleToInt64Bits(e.dy)); Mix(e.life);
            }
            var hero = Game.Class.ME?.hero;
            var lvl = hero?._level;
            int n = 0;
            string heroHash = null;
            if (hero != null) { MixE(hero); heroHash = hsh.ToString("x16"); }
            if (lvl != null)
                for (int i = 0; i < lvl.entities.length; i++)
                    if (As<Entity>(lvl.entities.array[i]) is { } e) { MixE(e); n++; }
            return JsonSerializer.Serialize(new { frame = dc.hxd.Timer.Class.frameCount, level = LevelId(), hash = hsh.ToString("x16"), hero = heroHash, n });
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
                hero = hero == null ? null : fullState ? FullHero(hero) : new { life = hero.life, maxLife = hero.maxLife, cx = hero.cx, cy = hero.cy, xr = hero.xr, yr = hero.yr, dir = hero.dir, locked = HeroLocked(hero) },
                cine = game?.curCine?.GetType().Name,
                boss = !bossOk ? null : new { life = b.life, maxLife = b.maxLife, cx = b.cx, cy = b.cy, xr = b.xr, yr = b.yr, dir = b.dir },
            });
        }

        // State's hero with "fullstate" on: the short fields plus speed (cells per frame at 60 fps),
        // distance to the ground in cells (0 = standing), climbing (ledge / ladder) and cells.
        static object FullHero(Hero h)
        {
            double ground;
            try { ground = h.distToGroundCase(); } catch { ground = -1; }
            return new
            {
                life = h.life, maxLife = h.maxLife, cx = h.cx, cy = h.cy, xr = h.xr, yr = h.yr, dir = h.dir,
                locked = HeroLocked(h), dx = h.dx, dy = h.dy, ground, climb = h.climbPhase, cells = h.cells,
                radius = h.radius, hei = h.hei, grid = dc.Const.Class.GRID,   // size in pixels, pixels per cell
            };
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
                    resetSession = true;
                    Logger.Information("RLBridge: client disconnected");
                }
            }
        }
    }
}

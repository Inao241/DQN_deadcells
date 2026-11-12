"""Check screen capture (DXGI Desktop Duplication, what dxcam uses) on this machine, without
importing dxcam: `import dxcam` crashes with "NULL COM pointer access" when any graphics
adapter cannot create a D3D11 device (common on cloud PCs with a virtual display adapter).

    python probe_dxgi.py

For every adapter: its name, whether a D3D11 device can be made on it, its outputs (screens)
and whether Desktop Duplication works on each. Paste the whole output back.
"""
import ctypes
import importlib.util
import os
import sys
import types

import comtypes


def load_dxcam_libs():
    """dxcam/_libs (pure ctypes/comtypes definitions) as a package of its own, so dxcam's
    __init__ (which creates devices on import) never runs."""
    spec = importlib.util.find_spec("dxcam")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("dxcam is not installed in this Python (%s)" % sys.executable)
    libs_dir = os.path.join(list(spec.submodule_search_locations)[0], "_libs")
    pkg = types.ModuleType("dxlibs")
    pkg.__path__ = [libs_dir]
    sys.modules["dxlibs"] = pkg
    import dxlibs.d3d11 as d3d11  # noqa: E402
    import dxlibs.dxgi as dxgi  # noqa: E402
    return d3d11, dxgi


def hr(code):
    return "0x%08X" % (code & 0xFFFFFFFF)


def main():
    d3d11, dxgi = load_dxcam_libs()
    print("python:", sys.executable)

    create_factory = ctypes.windll.dxgi.CreateDXGIFactory1
    create_factory.argtypes = (comtypes.GUID, ctypes.POINTER(ctypes.c_void_p))
    create_factory.restype = ctypes.c_int32
    pf = ctypes.c_void_p(0)
    r = create_factory(dxgi.IDXGIFactory1._iid_, ctypes.byref(pf))
    if r != 0 or not pf.value:
        raise SystemExit("CreateDXGIFactory1 failed: %s" % hr(r))
    factory = ctypes.POINTER(dxgi.IDXGIFactory1)(pf.value)

    create_device = ctypes.windll.d3d11.D3D11CreateDevice
    create_device.restype = ctypes.c_int32
    levels = (ctypes.c_uint * 3)(d3d11.D3D_FEATURE_LEVEL_11_0, d3d11.D3D_FEATURE_LEVEL_10_1,
                                 d3d11.D3D_FEATURE_LEVEL_10_0)
    usable = 0
    i = 0
    while True:
        adapter = ctypes.POINTER(dxgi.IDXGIAdapter1)()
        try:
            factory.EnumAdapters1(i, ctypes.byref(adapter))
        except comtypes.COMError:
            break
        desc = dxgi.DXGI_ADAPTER_DESC1()
        adapter.GetDesc1(ctypes.byref(desc))
        print("\nadapter %d: %s (vendor 0x%04X, %d MB dedicated, flags %d)"
              % (i, desc.Description, desc.VendorId, desc.DedicatedVideoMemory // 2 ** 20, desc.Flags))
        device = ctypes.POINTER(d3d11.ID3D11Device)()
        context = ctypes.POINTER(d3d11.ID3D11DeviceContext)()
        r = create_device(adapter, 0, None, 0, ctypes.byref(levels), 3, 7, ctypes.byref(device), None,
                          ctypes.byref(context))
        ok_device = r == 0 and bool(device)
        print("  D3D11 device: %s" % ("ok" if ok_device else "FAILED %s  <- this is what crashes `import dxcam`" % hr(r)))
        j = 0
        while True:
            output = ctypes.POINTER(dxgi.IDXGIOutput1)()
            try:
                adapter.EnumOutputs(j, ctypes.byref(output))
            except comtypes.COMError:
                break
            od = dxgi.DXGI_OUTPUT_DESC()
            output.GetDesc(ctypes.byref(od))
            rc = od.DesktopCoordinates
            line = "  output %d: %s %dx%d attached=%s" % (j, od.DeviceName, rc.right - rc.left, rc.bottom - rc.top,
                                                          bool(od.AttachedToDesktop))
            if ok_device:
                dup = ctypes.POINTER(dxgi.IDXGIOutputDuplication)()
                try:
                    output.DuplicateOutput(device, ctypes.byref(dup))
                    line += "  Desktop Duplication: ok"
                    usable += 1
                except comtypes.COMError as e:
                    line += "  Desktop Duplication: FAILED %s" % hr(e.args[0])
            print(line)
            j += 1
        if j == 0:
            print("  (no outputs)")
        i += 1

    print("\n%d adapter(s); %d screen(s) where capture works" % (i, usable))
    if usable == 0:
        print("=> Desktop Duplication does not work on any screen here: dxcam cannot capture on this machine.")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # skip comtypes' __del__ on the empty end-of-list pointers (harmless "COM method call without VTable")

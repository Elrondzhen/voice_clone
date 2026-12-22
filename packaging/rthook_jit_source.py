# PyInstaller runtime hook: TorchScript 源码检索兜底。
# 冻结模块的 .pyc 虚拟路径在 linecache 里读不到时，翻译为 _MEIPASS 下收集好的 .py。
import os
import sys

if getattr(sys, "frozen", False):
    import linecache

    _meipass = os.path.normpath(sys._MEIPASS)

    def _translate(filename):
        if filename and filename.startswith(_meipass) and filename.endswith((".pyc", ".pyo")):
            py = filename[:-1]
            if os.path.exists(py):
                return py
        return filename

    _orig_update = linecache.updatecache

    def _update(filename, module_globals=None):
        return _orig_update(_translate(filename), module_globals)

    linecache.updatecache = _update

    import inspect

    _orig_gsf = inspect.getsourcefile

    def _gsf(obj):
        f = _orig_gsf(obj)
        if f is None or not os.path.exists(f):
            code = getattr(obj, "__code__", None)
            if code is not None:
                rel = code.co_filename
                if rel.endswith((".pyc", ".pyo")):
                    rel = rel[:-1]
                cand = os.path.join(sys._MEIPASS, rel)
                if os.path.exists(cand):
                    return cand
        return f

    inspect.getsourcefile = _gsf
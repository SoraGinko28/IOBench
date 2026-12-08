from importlib import import_module

REGISTRY = {"dcp": ("native_dcp", "NativeDCP"), "gdcp": ("gdcp_engine", "GDCP")}


def engine(name):
    module, cls = REGISTRY[name]
    return getattr(import_module("." + module, __name__), cls)()

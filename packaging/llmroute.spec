# PyInstaller spec. Build with:  pyinstaller packaging/llmroute.spec
# Run from the repository root.
import os

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))  # paths below are from the repo root

hidden = (
    collect_submodules("uvicorn")
    + collect_submodules("webview")
    + collect_submodules("llmroute")
    + ["anyio._backends._asyncio", "h11", "yaml"]
)

a = Analysis(
    [os.path.join(ROOT, "packaging", "launch.py")],
    pathex=[os.path.join(ROOT, "src")],
    datas=[
        (os.path.join(ROOT, "src", "llmroute", "ui"), "llmroute/ui"),
        (os.path.join(ROOT, "src", "llmroute", "support", "shop"), "llmroute/support/shop"),
    ],
    hiddenimports=hidden,
    excludes=["pytest", "ruff"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="LLMRoute",
    icon=os.path.join(ROOT, "packaging", "icon.ico"),
    console=False,  # no black terminal window
    upx=False,
)

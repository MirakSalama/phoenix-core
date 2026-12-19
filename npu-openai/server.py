"""Compatibility entry point. The Core gateway owns the model and all HTTP routes."""
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
python=root/'Phoenix AI/dist/Phoenix-AI-Portable-win-x64/App/runtime/python/python.exe'
if Path(sys.executable).resolve()!=python.resolve():
    raise SystemExit(subprocess.call([python,'-B','-X','utf8',__file__,*sys.argv[1:]]))
sys.path.insert(0,str(root/'Phoenix Core'))
from gateway import main
main()

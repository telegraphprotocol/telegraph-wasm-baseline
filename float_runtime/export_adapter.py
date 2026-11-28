"""Export a MiniCheck lora-v2 package. See tools/minicheck/export_adapter.py --help."""
from pathlib import Path
import runpy
if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/minicheck/export_adapter.py"), run_name="__main__")

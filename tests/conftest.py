"""pytest configuration — put src/ on the import path so `import ppd` works."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import sys
import os
from pathlib import Path

print(f"Current Working Directory: {os.getcwd()}")
print(f"File Path: {__file__}")
print("\nSystem Path (sys.path):")
for p in sys.path:
    print(f"  {p}")

try:
    import core.config
    print(f"\nImported core.config from: {core.config.__file__}")
    print(f"XGB_LOW exists: {hasattr(core.config, 'XGB_LOW')}")
except Exception as e:
    print(f"\nError importing core.config: {e}")

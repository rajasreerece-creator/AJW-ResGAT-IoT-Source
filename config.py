"""All settings come from config.json."""
import json
from pathlib import Path

C = json.loads((Path(__file__).parent / "config.json").read_text())

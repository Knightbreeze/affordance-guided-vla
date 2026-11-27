import json
from pathlib import Path


def test_five_pairs_differ_only_by_alignment_and_output_identity():
    root = Path(__file__).resolve().parents[1] / "configs"
    files = sorted((root / "smolvla").glob("*.json"))
    assert len(files) == 5
    for path in files:
        baseline = json.loads(path.read_text())
        afford = json.loads((root / "smolvla_afford" / path.name).read_text())
        assert baseline["alignment"]["coefficient"] == 0
        assert afford["alignment"]["coefficient"] == 0.5
        for c in (baseline, afford):
            c.pop("variant")
            c.pop("output_root")
            c.pop("run_identity")
            c["alignment"].pop("coefficient")
        assert baseline == afford

"""The device brief travels with the package: a wheel ships docs/device.md inside op_bridge and that copy is read first,
a checkout reads its own docs/device.md. No device, no network."""
import tomllib
from pathlib import Path

from op_bridge import knowledge

REPO = Path(__file__).resolve().parent.parent


def test_the_checkout_serves_its_own_device_brief():
    text = knowledge.guide("device")
    assert text == (REPO / "docs" / "device.md").read_text(encoding="utf-8")
    assert text.startswith("# OP-1 field") and "verified" in text


def test_the_wheel_carries_the_brief_and_the_packaged_copy_is_read_first(tmp_path, monkeypatch):
    cfg = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    include = cfg["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert include["docs/device.md"] == "op_bridge/docs/device.md" and (REPO / "docs" / "device.md").is_file()
    assert "docs/reference" not in str(include), "TE's documents stay user-supplied and out of the wheel"
    docs = tmp_path / "op_bridge" / "docs"
    docs.mkdir(parents=True)
    (docs / "device.md").write_text("# the installed copy\n", encoding="utf-8")
    monkeypatch.setattr(knowledge, "PACKAGE_DOCS", docs)
    assert knowledge.guide("device") == "# the installed copy\n", "an installed wheel reads the copy inside the package"
    (docs / "device.md").unlink()
    assert knowledge.guide("device").startswith("# OP-1 field"), "without a packaged copy, the checkout's file"
    monkeypatch.setattr(knowledge, "repo_dir", lambda: str(tmp_path / "nowhere"))
    assert knowledge.guide("device") == knowledge.DEVICE_BRIEF_MISSING

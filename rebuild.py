"""Rebuild mnist362.jelly from its stored signs using just the standard library."""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGE = (ROOT / "reproduction/codepage.txt").read_text(encoding="utf-8")
HEAD = "÷SḋJ_J÷²ḋ½ɗ¥\nḊI+Ɲ€¹Zƭ);ṖŒċP€\nx9µ§Ñ×ḋ¥Ä§$~ṙ\"@s€9§ZƬµS÷S$Ñ_3H×þ4ÆS)ḋþƒÇFæ.“"
TAIL = "’BḤ’s95¤²s⁵SṚM’"

signs = "".join((ROOT / "reproduction/filters362.txt").read_text().split())
value = int(signs.replace("+", "1").replace("-", "0"), 2)
digits = []
while value:
    value, digit = divmod(value - 1, 250)
    digits.append(digit)
encode = lambda text: bytes(PAGE.index(c) for c in text.replace("\n", "¶"))
blob = encode(HEAD) + bytes(reversed(digits)) + encode(TAIL)
record = json.loads((ROOT / "results.json").read_text())["362"]
if len(blob) != 362 or hashlib.sha256(blob).hexdigest() != record["sha256"]:
    raise SystemExit("Mismatch")
target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "mnist362.jelly"
target.write_bytes(blob)
print(target, len(blob), record["sha256"])

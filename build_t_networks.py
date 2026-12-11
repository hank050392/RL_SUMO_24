"""Generate the four T junction variants of the C04 SUMO template."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from build_network import ARMS, ROOT


def main():
    network = ROOT / "network"
    for missing in ARMS:
        with TemporaryDirectory() as directory:
            inputs = []
            for suffix in ("nod", "edg", "con"):
                path = Path(directory) / f"c04.{suffix}.xml"
                tree = ET.parse(network / path.name)
                root = tree.getroot()
                for child in list(root):
                    if (child.get("id") == missing
                            or child.get("from") == missing or child.get("to") == missing
                            or f"{missing}_in" in child.get("edges", "").split()):
                        root.remove(child)
                tree.write(path, encoding="utf-8")
                inputs.append(str(path))
            output = network / f"c04-t-{missing.lower()}.net.xml"
            subprocess.run(["netconvert", "--node-files", inputs[0], "--edge-files", inputs[1],
                            "--connection-files", inputs[2], "--offset.disable-normalization", "true",
                            "--walkingareas", "true", "--no-turnarounds", "true", "--output-file",
                            str(output)], check=True)
            # Drop netconvert's generated comment with temporary input paths.
            content = output.read_text()
            start = content.index("<net ")
            output.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + content[start:])


if __name__ == "__main__":
    main()

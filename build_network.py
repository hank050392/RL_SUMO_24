"""Build a schematic four-arm C04 junction in SUMO."""
from pathlib import Path
import shutil
import subprocess
import sysconfig
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
ARMS = "NESW"
POINTS = {"N": (0, 260), "E": (260, 0), "S": (0, -260), "W": (-260, 0)}


def write(root, filename):
    ET.indent(root)
    ET.ElementTree(root).write(ROOT / "network" / filename, encoding="utf-8")


def main():
    nodes = ET.Element("nodes")
    ET.SubElement(nodes, "node", id="C04", x="0", y="0", type="traffic_light")
    edges = ET.Element("edges")
    connections = ET.Element("connections")
    for arm, (x, y) in POINTS.items():
        ET.SubElement(nodes, "node", id=arm, x=str(x), y=str(y), type="priority")
        main_road = arm in "NS"
        for source, target, direction in ((arm, "C04", "in"), ("C04", arm, "out")):
            ET.SubElement(edges, "edge", {
                "id": f"{arm}_{direction}", "from": source, "to": target,
                "numLanes": "3" if main_road else "2", "speed": "11.11",
                "priority": "3" if main_road else "2", "sidewalkWidth": "2.4",
            })
        ET.SubElement(connections, "crossing", node="C04",
                      edges=f"{arm}_in {arm}_out", priority="true", width="4.0")
    write(nodes, "c04.nod.xml")
    write(edges, "c04.edg.xml")
    write(connections, "c04.con.xml")
    local_bin = Path(sysconfig.get_path("scripts", scheme="posix_user")) / "netconvert"
    binary = shutil.which("netconvert") or (str(local_bin) if local_bin.exists() else None)
    if binary is None:
        raise SystemExit("Install eclipse-sumo, then rerun build_network.py.")
    subprocess.run([binary, "--node-files", "c04.nod.xml", "--edge-files", "c04.edg.xml",
                    "--connection-files", "c04.con.xml", "--offset.disable-normalization", "true",
                    "--walkingareas", "true", "--no-turnarounds", "true",
                    "--output-file", "c04.net.xml"], cwd=ROOT / "network", check=True)


if __name__ == "__main__":
    main()

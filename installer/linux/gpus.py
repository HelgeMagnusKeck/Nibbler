"""gpus.py - the installer's part about graphics cards: which this computer has, and how one is called. A model.json names the
cards a model runs on as <maker>:<architecture>, "nvidia:12.1" (the compute capability) or "amd:gfx1151".

A GPU here is a dictionary: id (such a text; nothing behind the colon: the architecture is not known), name, gib (its
memory; 0: not told), driver (the version of NVIDIA's; empty: not told).
"""
import os, pathlib, re, shutil, subprocess

KFD = "/sys/class/kfd/kfd/topology"   # where Linux' own driver for AMD's cards says what they are; no tool of AMD's is needed
PCI = "/sys/bus/pci/devices"   # every card in the computer, with a driver or without
NVIDIA_DRIVER = "580"   # the oldest that runs what is built with CUDA 13.0


def from_text(lines):
    """GPUs written as "nvidia:12.1,65536,580.95", with the memory in MiB; the driver can be missing. A line of another form is none."""
    found = []
    for line in lines:
        if m := re.match(r"\s*([a-z]+:[a-z0-9.]*)\s*,\s*([^\s,]+)(?:\s*,\s*([0-9.]+))?", line):
            found.append({"id": m[1], "name": "", "gib": float(m[2]) / 1024 if m[2].replace(".", "", 1).isdigit() else 0, "driver": m[3] or ""})
    return found


def old_driver(gpu):
    """Whether an NVIDIA card's driver is too old for the kernels. Not when its version is not known"""
    numbers = lambda version: [int(n) for n in version.split(".") if n]
    return gpu["id"].startswith("nvidia:") and bool(gpu.get("driver")) and numbers(gpu["driver"]) < numbers(NVIDIA_DRIVER)


def nvidia():
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    try:
        out = subprocess.run([smi, "--query-gpu=compute_cap,memory.total,driver_version", "--format=csv,noheader,nounits"], capture_output=True, text=True, errors="replace").stdout
    except OSError:
        return []
    return from_text("nvidia:" + line.strip() for line in out.splitlines())


def silent_nvidia(devices):
    """NVIDIA's cards when their driver does not answer. What they are is not known then; several of one kind count once."""
    def word(card, name):
        try:
            return (card / name).read_text().strip()
        except (OSError, ValueError):
            return ""
    kinds = {word(card, "device") for card in pathlib.Path(devices).glob("*") if word(card, "vendor") == "0x10de" and word(card, "class").startswith("0x03")}
    return [{"id": "nvidia:", "name": "", "gib": 0} for _ in kinds]


def properties(file):
    """The numbers in a file of lines "name value"; empty when it cannot be read"""
    try:
        return {name: int(value) for name, value in re.findall(r"^(\w+)\s+(\d+)\s*$", file.read_text(), re.M)}
    except (OSError, ValueError):
        return {}


def amd(topology):
    found = []
    for node in sorted(pathlib.Path(topology).glob("nodes/*"), key=lambda n: (len(n.name), n.name)):
        p = properties(node / "properties")
        version = p.get("gfx_target_version", 0)   # 110501: 11, 5 and 1; 0: a processor
        if not version or p.get("vendor_id") != 0x1002:
            continue
        name = f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}"
        banks = [properties(bank) for bank in node.glob("mem_banks/*/properties")]
        size = sum(b.get("size_in_bytes", 0) for b in banks if b.get("heap_type") in (1, 2))   # the card's own memory
        found.append({"id": f"amd:{name}", "name": f"AMD Radeon {name}", "gib": size / (1 << 30)})
    return found


def find(devices=PCI, topology=KFD):
    """This computer's graphics cards, NVIDIA's first. NIBBLER_GPU stands in for them in tests: "nvidia:12.1,65536", several with
    ; between them, or none."""
    if stand_ins := os.environ.get("NIBBLER_GPU"):
        return from_text(stand_ins.split(";"))
    return (nvidia() or silent_nvidia(devices)) + amd(topology)


def words(gpu_id, name=""):
    """A graphics card for people. name: what it is called when its architecture is not known"""
    maker, _, architecture = gpu_id.partition(":")
    if not architecture:
        return name or maker.upper()
    return {"nvidia": "NVIDIA, compute capability "}.get(maker, maker.upper() + ", ") + architecture

#!/usr/bin/python3 -I
"""models.py - the part of install.sh that decides: which kernels and models the server gets, where their files are, and what
stands in the settings; it also downloads the files. Only Python's standard library, which every supported system has; the
server itself needs no Python. The Windows installer (install.ps1) does the same in PowerShell; both read
earlier-settings.json.

    models.py request <folder>       install.sh's options (its variables) as request.json
    models.py plan <request.json>    decides, asks, prints what will be done, writes plan.json beside the request
    models.py kernels <plan.json>    copies the kernels of the plan into the installation
    models.py fetch <plan.json> new|all|used    downloads and checks model files; used: checks those in other folders
    models.py settings <plan.json>   writes settings.json
    models.py remove <request.json>  the plan for --remove-kernel: decides, asks, prints, writes plan.json
    models.py removed <plan.json>    carries it out
    models.py uninstall <root>       lists the model files that came from the installer
    models.py value <file> <key>...  prints a value of a JSON file, empty when it is not there
    models.py lines <file> <key>...  prints a list of a JSON file, a line for each member
    models.py slots                  counts the requests at work in an earlier server's answer to /slots
"""
import contextlib, json, os, pathlib, re, shutil, subprocess, sys

sys.dont_write_bytecode = True   # the folder of the package stays as it was unpacked
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import (Problem, answer, folders_in, inside, model_files, nice, own_file, read_json, say, sha256, size_text, warn,
                    write_json, yes)
from gpus import find, words
from kernels import Kernels, install, numbers

ON = ("true", "on")


def part_size(part):
    return sum(f["size"] for f in part["files"])


# ---- The model files ----------------------------------------------------------------------------------------------

class Store:
    """The models folder of the installation, and .verified.json in it: files whose checksum was right, with the size and
    time they had then."""

    def __init__(self, root, verify=False):
        self.folder, self.verify, self.fresh = pathlib.Path(root) / "models", verify, set()
        self.cache = self.folder / ".verified.json"
        try:
            self.checked = read_json(self.cache)
        except Problem:
            self.checked = {}

    @staticmethod
    def stamp(path):
        s = path.stat()
        return {"size": str(s.st_size), "mtime": f"{s.st_mtime_ns // 10**9}.{s.st_mtime_ns % 10**9:09d}"}

    def state(self, part, file):
        """missing, wrong, unknown (to be checked) or right"""
        name = f"{part['folder']}/{file['name']}"
        path = self.folder / name
        if not path.is_file():
            return "missing"
        now, was = self.stamp(path), self.checked.get(name)
        if now["size"] != str(file["size"]):
            return "wrong"
        if not was or str(was["size"]) != now["size"] or str(was["mtime"]) != now["mtime"] or (self.verify and name not in self.fresh):
            return "unknown"
        return "right" if was["sha256"] in accepted(file) else "wrong"

    def mark(self, name, sha):
        self.checked[name] = {**self.stamp(self.folder / name), "sha256": sha}
        self.fresh.add(name)
        write_json(self.cache, self.checked)

    def fetch(self, part, file):
        """One file: goes on where an earlier try stopped, and stands under its own name only when its checksum is right."""
        name = f"{part['folder']}/{file['name']}"
        path = self.folder / name
        state = self.state(part, file)
        if state == "right":
            return
        if state == "unknown":
            say(f"  checking {name}")
            sha = sha256(path)
            if sha in accepted(file):
                return self.mark(name, sha)
            warn(f"{name} is damaged or another version, and is downloaded again.")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = pathlib.Path(f"{path}.part")
        base = os.environ.get("NIBBLER_HF_BASE", "https://huggingface.co").rstrip("/")   # another one: tests
        url = f"{base}/{file['repo']}/resolve/{file['commit']}/{file['path']}"
        tries = 0
        while True:
            tries += 1
            have = partial.stat().st_size if partial.exists() else 0
            if have > file["size"]:
                partial.unlink()
                have = 0
            if have < file["size"]:
                say(f"  downloading {name} ({size_text(file['size'])}{', going on at ' + size_text(have) if have else ''})")
                code = subprocess.run(["curl", "--progress-bar" if sys.stderr.isatty() else "-sS", "-fL", "--retry", "5", "--retry-delay", "5",
                                       "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "120", "-C", "-",
                                       "-o", str(partial), url]).returncode
                if code in (22, 33) and have:   # the server cannot go on in the middle
                    partial.unlink()
                    if tries < 3:
                        continue
                if code:
                    raise Problem(f"{url} could not be downloaded (curl's exit code {code}). Run the installer again: it goes on where it stopped.")
            sha = sha256(partial)
            if sha in accepted(file):
                break
            partial.unlink()
            if tries >= 2:
                raise Problem(f"{name} arrived damaged twice: its checksum is not the one in model.json. Nothing was installed under its name.")
            warn(f"{name} arrived damaged, and is downloaded again from the start.")
        partial.replace(path)
        self.mark(name, sha)


def accepted(file):
    return [file["sha256"], *file.get("sha256_also", [])]


def complete(folder, part):
    """Whether a folder has all files of a part, by name and size"""
    files = [(pathlib.Path(folder) / f["name"], f["size"]) for f in part["files"]]
    return bool(files) and all(p.is_file() and p.stat().st_size == size for p, size in files)


# ---- The plan -----------------------------------------------------------------------------------------------------

class Plan:
    def __init__(self, request):
        self.r = r = request
        self.root = pathlib.Path(r["root"])
        self.store = Store(self.root, r["verify"])
        self.gpus, self.ask = r["gpus"], r["ask"]
        self.kernels = Kernels(r)
        self.rules = read_json(r["rules"])
        self.lines, self.new, self.own, self.used, self.names = [], [], [], [], {}
        self.install = {}   # the kernels that will be copied into the installation

    def notes(self, m):
        """What to know about a model before it is installed, in sentences: whether it runs is not known, or memory looks too small"""
        if m.get("gpus") and not self.gpus:
            yield f"No NVIDIA or AMD graphics card was found (it needs its driver to be seen), so it is not known whether {m['title']} runs on this computer."
        if unsure := self.kernels.unsure_of(m):
            yield (f"The NVIDIA driver does not answer, so it is not known whether {m['title']} runs on this computer: install the driver, or update it."
                   if unsure["id"] == "nvidia:" else f"It is not known whether {m['title']} runs on {words(unsure['id'], unsure['name'])}.")
        gpu = self.kernels.gpu_of(m)
        need = m.get("memory_on", {}).get(gpu["id"] if gpu else "", m.get("memory"))
        if not need:
            return
        gib, ram = gpu["gib"] if gpu else 0, self.r["ram_gib"]
        # A card that names no memory of its own shares the computer's
        total = need["ram_gib"] + (need["gpu_gib"] if gpu and not gib else 0)
        if gib and need["gpu_gib"] > gib:
            yield f"{m['title']} needs about {need['gpu_gib']} GiB of GPU memory with its usual options, and there are {gib:.0f}."
        elif total > ram:
            yield f"{m['title']} needs about {total} GiB of memory{' beside the GPU' + chr(39) + 's' if gib else ''}, and this computer has {ram:.0f}."

    # ---- Settings of the earlier installations

    def find_earlier(self):
        """The earlier installations: each had one server for one model, a folder of its own and a settings.json in another
        form. earlier-settings.json says which there were and how their settings are called here. The one this server takes the
        place of is in its own folder, and later on only its settings are, under another name."""
        found, in_place, mine = [], self.r["in_place"], self.rules["inPlace"]
        kept = self.root / mine["settings"]
        for rule in self.rules["installations"]:
            at = pathlib.Path(self.r["earlier_in"]) / rule["linux"]
            here = (in_place or self.r["old_form"] or kept.is_file()) and rule["kernel"] == mine["kernel"]
            if here:
                at = self.root
            elif at == self.root:
                continue
            file = at / "settings.json"
            if here and not ((in_place or self.r["old_form"]) and file.is_file()):
                file = kept
            if not (file.is_file() or (at / "bin" / "nibbler").is_file()):
                continue
            s = {k: v for k, v in (read_json(file) if file.is_file() else {}).items() if v is not None and v != ""}
            times = [f.stat().st_mtime for f in [*at.glob("logs/*.log"), file] if f.is_file()]
            found.append({"rule": rule, "at": at, "settings": s, "last": max(times, default=0), "taken": False, "here": here})
        return found

    @staticmethod
    def to_option(value, option):
        """A value as an option of this kind has it; None: it does not fit"""
        if isinstance(value, (list, dict)):
            return None
        text = value.strip() if isinstance(value, str) else json.dumps(value)
        kind = option["kind"]
        if kind == "flag":
            return True if text in ON else False if text in ("false", "off") else None
        if kind in ("integer", "real"):
            try:
                n = float(text)
            except ValueError:
                return None
            return int(n) if n == int(n) else n if kind == "real" else None
        if kind == "choice":
            return text if text in option["choices"] else None
        if kind == "path":
            return text if text.startswith("/") else None
        return text if isinstance(value, str) else None

    def convert(self, earlier):
        """The options of an earlier installation under the names of the model's kernel, and a line for all that is not taken over"""
        rule, s = earlier["rule"], earlier["settings"]
        known = {o["key"]: o for o in self.kernels.all[rule["kernel"]]["described"]["options"]}
        options, lost = {}, []

        def is_on(key):
            v = s.get(key)
            return (json.dumps(v) if isinstance(v, bool) else v) in ON
        for key, brings in rule["with"].items():
            if is_on(key):
                options.update({k: v for k, v in brings.items() if k in known})
        taken = {*self.rules["host"], self.rules["name"], rule["modelDir"]}
        for w in rule["switched"]:
            taken |= {w["switch"], w["value"]}
            value = s.get(w["value"], w["otherwise"])
            if is_on(w["switch"]) and value and w["option"] in known:
                options[w["option"]] = self.to_option(value, known[w["option"]])
        if disk := rule["disk"]:
            taken |= {disk["folder"], disk["option"]}
            if s.get(disk["folder"]) and disk["option"] in known:
                options[disk["option"]] = self.to_option(s.get(disk["option"]) or disk["gib"], known[disk["option"]])
                lost.append(f"{disk['folder']}: conversations are saved in this installation's store folder now, and those saved earlier stay behind")
        for key, value in s.items():
            if key in taken:
                continue
            try:
                number = float(value) if not isinstance(value, (bool, list, dict)) else None
            except ValueError:
                number = None
            if number is not None and ((number == 0 and key in rule["zeroIsUnset"]) or (number < 0 and key in rule["negativeIsUnset"])):
                continue
            # Without a word about its partner a switch that is on had its effect
            partner = rule["onlyWith"].get(key)
            if partner and not is_on(partner) and (partner in s or not is_on(key)):
                lost.append(f"{key}, which had no effect without {partner}")
                continue
            values = rule["values"].get(key, {})
            text = json.dumps(value) if isinstance(value, bool) else str(value).lower()
            if text in values:
                value = values[text]
                if value is None:
                    continue
            name = rule["options"].get(key, key)
            if name not in known:
                if key not in rule["with"]:
                    lost.append(f"{key}, for which there is no option")
                continue
            converted = self.to_option(value, known[name])
            if converted is None:
                lost.append(f"{key}, whose value does not fit the option")
            else:
                options[name] = converted
        return {"options": options, "lost": lost, "name": s.get(self.rules["name"]), "dir": s.get(rule["modelDir"])}

    # ---- Where a model's parts are

    def wanted_part(self, m, p, converted, ask):
        name = f"{m['kernel']}/{p['name']}"
        if p["required"] or name in self.r["model_dir"] or name in self.r["with"]:
            return True
        if name in self.r["without"]:
            return False
        if converted:
            return p["option"] in converted["options"] or bool(p.get("recommended"))
        if not ask:
            return bool(p.get("recommended"))
        return yes(f"  {p['title']} ({size_text(part_size(p))}) - {p['about']} Install it?", bool(p.get("recommended")))

    @staticmethod
    def set_part(options, part, path, converted=None):
        """Puts a part into a model's options, or takes it out. The options that go with it (model.json's "with" and
        "without") do not replace what an earlier installation had set."""
        if path:
            options[part["option"]] = str(path)
        else:
            options.pop(part["option"], None)
        sets, drops = part.get("with", {}), part.get("without", {})
        if not path:
            sets, drops = drops, sets
        kept = converted["options"] if converted else {}
        for k in drops:
            if k not in kept:
                options.pop(k, None)
        options.update({k: v for k, v in sets.items() if k not in kept})

    def named(self, path, part):
        path = pathlib.Path(path)
        if part and part.get("file") and path.is_dir():
            path /= part["file"]
        if not path.exists():
            raise Problem(f"--model-dir: there is no {path}")
        return path

    def resolve(self, m, earlier, converted, ask):
        """Finds every part of a model: named with --model-dir, here from an earlier run, in the earlier installation, beside
        the model's folder, else to be downloaded."""
        given, kernel = self.r["model_dir"], m["kernel"]
        options = {**m["options"], **(converted["options"] if converted else {})}
        folder = pathlib.Path(given[kernel]) if kernel in given else None
        fetch, used = [], []
        if not m["parts"]:
            self.named(folder, None)
        for p in m["parts"]:
            is_model, name = not p["option"], f"{kernel}/{p['name']}"
            if not self.wanted_part(m, p, converted, ask):
                self.set_part(options, p, None, converted)
                continue
            here = self.store.folder / p["folder"]
            named = given.get(kernel) if is_model and kernel in given else given.get(name)
            if named:
                path = self.named(named, p)
            else:
                before = converted and (converted["dir"] if is_model else converted["options"].get(p["option"]))
                if before and not pathlib.Path(before).exists():
                    warn(f"{before} is not there, though the earlier settings name it.")
                    before = None
                places = [here, *([earlier["at"] / "models" / p["folder"]] if earlier else []),
                          *([folder.parent / p["folder"]] if folder and not is_model else [])]
                place = next((f for f in places if complete(f, p)), None)
                if not before and not place and converted and not p["required"] and name not in self.r["with"]:
                    self.set_part(options, p, None, converted)
                    continue
                path = pathlib.Path(before) if before else (place or here) / p.get("file", "")
            path = pathlib.Path(os.path.normpath(path))
            if path == here or inside(path, here):
                fetch.append({"kernel": kernel, "part": p})
            else:
                used.append({"part": p, "at": str(path.parent if p.get("file") else path)})
            if is_model:
                folder = path
            else:
                self.set_part(options, p, path, converted)
        return folder, options, fetch, used

    def own_parts(self, m, entry):
        """The parts of a model in the settings whose files are this installation's own: an update completes and corrects them"""
        for p in m["parts"]:
            here = self.store.folder / p["folder"]
            path = entry.get("dir") if not p["option"] else (entry.get("options") or {}).get(p["option"])
            if not path and p["required"] and inside(entry.get("dir", "/"), self.store.folder):
                path = here
            if path and (pathlib.Path(path) == here or inside(path, here)):
                yield {"kernel": m["kernel"], "part": p}

    # ---- Questions

    def choose(self, entry_of):
        """Shows the models this computer can run and returns the chosen kernels' names"""
        say("\nThe models this server can run here:")
        choice, others = [], []
        for k in self.kernels.all.values():
            m = k["model"]
            if why := self.kernels.obstacle(m) if m else k["why"]:
                others.append(f"  Not for this computer: {m['title'] if m else k['offer']['title'] if 'offer' in k else k['name']} ({why})")
                continue
            if not m["parts"]:
                continue
            choice.append(k["name"])
            size = sum(part_size(p) for p in m["parts"] if p["required"])
            say(f"\n  {len(choice)}  {m['title']}, {size_text(size)}{'  (installed)' if entry_of(k['name']) else ''}")
            say(f"     {m['about']}")
            say(f"     License: {m['license']['name']}, {m['license']['url']}")
            for note in self.notes(m):
                say(f"     {note}")
        say()
        if others:
            say("\n".join(others) + "\n")
        if not choice:
            say("There is none.")
            return []
        while True:
            numbers = re.split(r"[,\s]+", answer("Which ones? Numbers with commas between them, or 0 for none now:"))
            if all(n.isdigit() and int(n) <= len(choice) for n in numbers):
                return [choice[int(n) - 1] for n in numbers if int(n)]

    # ---- The kernels

    def use(self, kernel, line):
        self.kernels.all[kernel["name"]] = self.install[kernel["name"]] = kernel
        self.lines.append(line)

    def use_listed(self, kernel):
        self.use(kernel, f"Install the kernel {kernel['name']} {kernel['version']} ({size_text(kernel['size'])})")

    def find_kernels(self, menu):
        """The package's own kernels and those of the installation, each in its newer version; returns the names of those that
        are newer in the installation"""
        r, k = self.r, self.kernels
        kept, update, theirs = [], r["update_kernels"] or menu, self.root / "bin" / "kernels"
        if not r["same"] and theirs.is_dir():
            update = True
            for name, there in k.installed(theirs).items():
                if name in k.all:
                    if "described" not in there or numbers(there["version"]) <= numbers(k.all[name]["version"]):
                        continue
                    kept.append(name)
                k.all[name] = there
        if update:
            missed = k.update(lambda new, old: self.use(new, f"Update the kernel {old['name']} {old['version']} to {new['version']} ({size_text(new['size'])})"))
            if r["update_kernels"] and not self.install and not missed:
                say("The kernels are up to date.")
        return kept

    def add_kernel(self, where):
        """The kernel of --add-kernel. The same file as on the list is one of the list, wherever it was downloaded. For any other
        the question comes before the server loads it, which runs its code."""
        where, entries = pathlib.Path(where), self.kernels.listed()
        if not where.exists():
            raise Problem(f"--add-kernel: there is no {where}")
        listed = where.is_file() and sha256(where) in [s for e in entries.values() for s in e["sums"]]
        if not listed:
            warn(f"The kernel in {where} is not on the list of kernels: nobody of this project has looked at it. It is a program that can do whatever you can.")
            if self.ask and not yes("Add it?", False):
                raise Problem("Nothing was changed.")
        added = self.kernels.look_at(where)
        name = added["name"]
        owner = "" if listed else "one on the list of kernels" if name in entries else "the server's own" if name in self.r["own_kernels"] else ""
        if owner:
            raise Problem(f"The kernel in {where} calls itself {name}, and so does {owner}, but it is another file. A kernel from elsewhere needs a name of its own.")
        self.use(added, f"Add the kernel {name} {added['version']} from {where}{', which is on the list of kernels' if listed else ''}")
        return added

    def take_over(self, earlier, chosen, always):
        """Which earlier installations are taken over: by a new installation all, else those whose model is asked for. Their
        kernels are downloaded when they are not here."""
        taken = []
        for e in earlier:
            name, title = e["rule"]["kernel"], e["rule"]["title"]
            if name not in chosen and not always and not ((self.r["in_place"] or self.r["old_form"]) and e["here"]):
                continue
            if not self.kernels.usable(name):
                self.kernels.add_offers()
                k = self.kernels.all.get(name)
                if why := "there is no kernel for its model" if not k else self.kernels.obstacle(k["model"]) if k["model"] else k["why"]:
                    warn(f"The settings of {title} are not taken over: {why}.")
                    continue
                try:
                    self.kernels.all[name] = self.kernels.fetch(k["offer"])
                except Problem as problem:
                    warn(f"{problem} The settings of {title} are not taken over now. Later this does it: ./install.sh --models {name}")
                    continue
            taken.append(e)
        return taken

    def warn_of_unfit(self):
        listed = self.kernels.list
        for name, k in self.kernels.all.items():
            if "unfit" in k:
                how = ("you add a version that does (--add-kernel)" if listed is not None and name not in listed else
                       'the kernel is updated: "./install.sh --update-kernels" does that when there is a version for this server')
                warn(f"The kernel {name} {k['version']} does not fit this server ({k['unfit']}). Its model cannot be used until {how}.")

    # ---- All of it

    def make(self):
        r = self.r
        wanted, with_, given = r["models"], r["with"], r["model_dir"]

        # The settings as they are, or those of the earlier installations
        file = self.root / "settings.json"
        settings = read_json(file) if file.is_file() and not r["in_place"] and not r["old_form"] else None
        old, is_new = nice(settings), settings is None
        if is_new:
            settings = {"port": 8085, "store": str(self.root / "store"), "defaultModel": "", "models": []}
        entries = settings.setdefault("models", [])
        had_models = bool(entries)

        def entry_of(kernel):
            return next((e for e in entries if e.get("kernel") == kernel or (not e.get("kernel") and e.get("name") == kernel)), None)
        earlier = [] if r["no_convert"] or "none" in wanted else [e for e in self.find_earlier() if not entry_of(e["rule"]["kernel"])]
        # The question about models is for a run that asks for nothing else. An update leaves the models alone, and so do
        # earlier installations whose settings are taken over
        menu = (self.ask and not wanted and not given and not r["add_kernel"] and not r["update_kernels"]
                and (not entries or (r["same"] and not r["asks_more"])) and not (is_new and earlier))
        kept = self.find_kernels(menu)
        kernels = self.kernels
        added = self.add_kernel(r["add_kernel"]) if r["add_kernel"] else None

        # What the list has beside them, when it matters
        chosen = [m for m in wanted if m not in ("all", "none")]
        words = chosen + list(given) + with_ + r["without"]
        chosen = chosen + [g.partition("/")[0] for g in given]
        if menu or "all" in wanted or not all(kernels.usable(w.partition("/")[0]) for w in words):
            kernels.add_offers()
        for word in words:
            kernel, _, part = word.partition("/")
            k = kernels.all.get(kernel)
            if not k:
                raise Problem(f"There is no kernel {kernel}. There are: {', '.join(kernels.all)}.")
            if not k["model"]:
                raise Problem(f"The model of {kernel} cannot be used on this computer: {k['why']}.")
            parts = [p["name"] for p in k["model"]["parts"]]
            if part and part not in parts:
                raise Problem(f"The model of {kernel} has no part {part} here. It has: {', '.join(parts)}.")

        # Which models
        if "all" in wanted:
            chosen += [name for name, k in kernels.all.items() if k["model"] and k["model"]["parts"] and not kernels.obstacle(k["model"])]
        if added and self.ask and added["model"]["parts"]:
            chosen.append(added["name"])
        if menu:
            chosen = self.choose(entry_of)
        for name in dict.fromkeys(chosen):
            if not kernels.usable(name):
                m = kernels.all[name]["model"]
                if why := kernels.obstacle(m):
                    raise Problem(f"{m['title']} does not run on this computer: {why}. (--force installs it all the same.)")
                self.use_listed(kernels.fetch(kernels.all[name]["offer"]))
        left, earlier = earlier, self.take_over(earlier, chosen, is_new and not wanted)
        self.warn_of_unfit()

        for kernel, k in [(name, k) for name, k in kernels.all.items() if "described" in k]:
            m, entry = k["model"], entry_of(kernel)
            if entry:
                self.names[kernel] = entry.get("name", kernel)
                for g, path in given.items():
                    if g.partition("/")[0] != kernel:
                        continue
                    part = next((p for p in m["parts"] if p["name"] == g.partition("/")[2]), None)
                    path = self.named(path, part)
                    if part and part["option"]:
                        self.set_part(entry.setdefault("options", {}), part, path)
                    else:
                        entry["dir"] = str(path)
                    self.lines.append(f"Use {path} for {m['title']}")
                for p in m["parts"]:
                    options = entry.get("options") or {}
                    if f"{kernel}/{p['name']}" in with_ and p["option"] and not options.get(p["option"]):
                        self.set_part(entry.setdefault("options", {}), p, self.store.folder / p["folder"] / p.get("file", ""))
                self.own += self.own_parts(m, entry)
                continue
            e = next((e for e in earlier if e["rule"]["kernel"] == kernel), None)
            if kernel not in chosen and not e:
                continue
            if why := kernels.obstacle(m):
                if kernel not in chosen:
                    warn(f"The settings of {e['rule']['title']} are not taken over: {why}.")
                    continue
                if not r["force"]:
                    raise Problem(f"{m['title']} does not run on this computer: {why}. (--force installs it all the same.)")
            for note in self.notes(m):
                warn(note)
            converted = self.convert(e) if e else None
            if not m["parts"] and kernel not in given:
                raise Problem(f"The kernel {kernel} says nothing about where its model can be had: name its folder with --model-dir {kernel}=<folder>.")
            if self.ask and not e and m["parts"] and kernel not in given:
                say()
                if a := answer(f"{m['title']}: the folder of its files if you have them already (Enter: download them):"):
                    given[kernel] = os.path.abspath(os.path.expanduser(a))
            folder, options, fetch, used = self.resolve(m, e, converted, self.ask and not e)
            if e and kernel not in chosen and any(not f["part"]["option"] and not complete(folder, f["part"]) for f in fetch):
                # Tens of gigabytes are not downloaded because of an old settings file
                warn(f"{e['rule']['title']}: its settings do not say where the model's files are. To take it over, run the installer "
                     f"with --model-dir {kernel}=<folder>, or with --models {kernel} to download them.")
                continue
            name, n = (converted and converted["name"]) or kernel, 2
            while any(x.get("name") == name for x in entries):
                name, n = f"{kernel}-{n}", n + 1
            self.names[kernel] = name
            entries.append({"name": name, "dir": str(folder), "kernel": kernel, **({"options": options} if options else {})})
            self.new += fetch
            self.used += used
            if "offer" in k and kernel not in self.install:
                self.use_listed(k)
            if e:
                self.lines.append(f"Take over the settings of {e['rule']['title']} in {e['at']}")
                self.lines += [f"  not taken over: {l}" for l in converted["lost"]]
                e["taken"] = True
            self.lines.append(f"Add the model {name} ({m['title']}), its files in {folder}")
            self.lines += [f"  {u['part']['title']}: {u['at']}, used where it is" for u in used if u["part"]["option"]]

        # A server that works is not replaced by one without its model
        if (r["in_place"] or r["old_form"]) and any(e["here"] and not e["taken"] for e in left):
            raise Problem(f"The installation in {self.root} is left as it is, because its settings cannot be taken over: the note above says why. "
                          "--no-convert installs this server without them.")

        # The server's own settings: of the earlier installation that ran last
        taken = sorted((e for e in earlier if e["taken"]), key=lambda e: -e["last"])
        if is_new and taken:
            for key, name in self.rules["host"].items():
                if key in taken[0]["settings"]:
                    v = taken[0]["settings"][key]
                    settings[name] = int(v) if key == "port" else v
                for t in taken[1:]:
                    if key in t["settings"] and t["settings"][key] != settings.get(name):
                        value = "" if key == "apiKey" else " " + json.dumps(t["settings"][key])
                        self.lines.append(f"  not taken over from {t['rule']['title']}: {key}{value} (one server has one)")
            if not r["default_model"]:
                settings["defaultModel"] = self.names[taken[0]["rule"]["kernel"]]
        if r["port"]:
            settings["port"] = r["port"]
        if r["default_model"]:
            name = self.names.get(r["default_model"], r["default_model"])
            if not any(e.get("name") == name for e in entries):
                raise Problem(f"--default-model: no model of the settings is called {r['default_model']}.")
            settings["defaultModel"] = name
        elif not had_models and not settings.get("defaultModel") and entries:
            settings["defaultModel"] = entries[0]["name"]
        changed = bool(entries or r["port"]) and nice(settings) != old

        # What is to be downloaded, and whether there is room for it
        total = 0
        for f in self.new + self.own:
            need, p = 0, f["part"]
            for x in p["files"]:
                if self.store.state(p, x) in ("missing", "wrong"):
                    partial = self.store.folder / p["folder"] / (x["name"] + ".part")
                    need += x["size"] - min(partial.stat().st_size if partial.exists() else 0, x["size"])
            if need:
                m = kernels.all[f["kernel"]]["model"]
                license = p.get("license") or m["license"]
                self.lines.append(f"Download {m['title']}, {p['title'].lower()}: {size_text(need)} from {p['files'][0]['repo']} "
                                  f"(license: {license['name']}, {license['url']})")
            total += need
        if total:
            place = next(p for p in (self.root, *self.root.parents) if p.exists())
            free = shutil.disk_usage(place).free
            if total + 1e9 > free:
                raise Problem(f"The download takes {size_text(total)}, and {place} has {size_text(free)} free. Choose another place with --root, "
                              "or name files you have with --model-dir.")

        say()
        kept_lines = [f"The kernel {name} stays at version {kernels.all[name]['version']}, which is newer than the package's" for name in kept]
        for line in r["head"] + kept_lines + self.lines:
            say(line)
        if changed:
            first = settings.get("defaultModel")
            say(f"Settings: {file}, port {settings.get('port', 8080)}" + (f", the model at the start is {first}" if first else ""))
        if settings.get("host", "127.0.0.1") not in ("127.0.0.1", "localhost", "::1") and not settings.get("apiKey"):
            warn(f"The server listens on {settings['host']} without a key: everybody in your network can use it (apiKey in settings.json).")
        go = True
        if self.ask and not r["dry_run"] and (self.lines or not r["before"]) and not yes("Go on?", True):
            say("Nothing was changed.")
            go = False
        return {"go": go, "root": str(self.root), "kept": kept, "kernels": [{x: k[x] for x in ("name", "folder")} for k in self.install.values()],
                "verify": r["verify"], "new": self.new, "own": self.own, "used": self.used,
                "changed": changed, "settings": settings, "models": len(entries), "converted": any(not e["here"] for e in taken)}


def plan_removal(r):
    """--remove-kernel: takes kernels out of the installation and their models out of the settings, with --remove-models also the
    model files in the installation's own folder that no other model uses."""
    root, names = pathlib.Path(r["root"]), r["remove_kernel"]
    there = folders_in(root / "bin" / "kernels")
    for name in names:
        if name not in there:
            raise Problem(f"There is no kernel {name} in {root}. There are: {', '.join(there)}.")
        if name in r["own_kernels"]:
            raise Problem(f"The kernel {name} is the server's default kernel: it belongs to the server and cannot be removed.")
    file = root / "settings.json"
    settings = read_json(file) if file.is_file() else {}
    entries = settings.get("models", [])
    gone = [e for e in entries if (e.get("kernel") or e.get("name")) in names]
    stay = [e for e in entries if e not in gone]

    def paths(some):
        return [os.path.realpath(v) for e in some for v in (e.get("dir"), *(e.get("options") or {}).values()) if isinstance(v, str) and v.startswith("/")]

    def name_of(e):
        return e.get("name") or e.get("kernel")
    used = {*paths(stay), *map(str, model_files(root, [k for k in there if k not in names]))}
    files = [f for f in dict.fromkeys(model_files(root, names)) if str(f) not in used and not any(inside(f, u) for u in used)]
    size = size_text(sum(f.stat().st_size for f in files))
    places = [p for p in dict.fromkeys(paths(gone)) if os.path.exists(p) and not any(str(f) == p or inside(f, p) for f in files)]

    remove = r["remove_models"]
    if files and not remove and r["ask"]:
        remove = yes(f"Remove the downloaded model files of {', '.join(names)} too ({size})?", False)
    say()
    for name in names:
        say(f"Remove the kernel {name}")
    for e in gone:
        say(f"Take the model {name_of(e)} out of the settings")
    if files:
        folders = ", ".join(dict.fromkeys(str(f.parent) for f in files))
        say(f"Delete the downloaded model files in {folders}: {size}" if remove else
            f"The downloaded model files stay in {folders}: {size}. (--remove-models deletes them too.)")
    if places:
        say(f"These stay, because they are your own or another kernel uses them: {', '.join(places)}")
    if settings.get("defaultModel") in [name_of(e) for e in gone]:
        settings["defaultModel"] = name_of(stay[0]) if stay else ""
        if stay:
            say(f"The model at the start is {settings['defaultModel']}")
    settings["models"] = stay
    go = True
    if r["ask"] and not yes("Go on?", True):
        say("Nothing was changed.")
        go = False
    return {"go": go, "root": str(root), "remove": names, "files": [str(f) for f in files] if remove else [], "changed": bool(gone), "settings": settings,
            "models": len(stay)}


def carry_out_removal(plan):
    root = pathlib.Path(plan["root"])
    write_settings(plan)
    for name in plan["remove"]:
        shutil.rmtree(root / "bin" / "kernels" / name)
    for f in plan["files"]:
        pathlib.Path(f).unlink(missing_ok=True)
    if plan["files"]:
        for folder, _, _ in os.walk(root / "models", topdown=False):
            if folder != str(root / "models") and not os.listdir(folder):
                os.rmdir(folder)


def write_settings(plan):
    if plan["changed"]:
        write_json(pathlib.Path(plan["root"]) / "settings.json", plan["settings"], 0o600)   # it may hold a key


def in_old_form(file, rules):
    """Whether settings.json is still the earlier installation's. It can be so beside this server's program too: when the
    package was unpacked over the earlier one, or when that one was not recognised."""
    if not pathlib.Path(file).is_file():
        return False
    s = read_json(file)
    return isinstance(s, dict) and not s.get("models") and any(k in s for k in read_json(rules)["inPlace"]["signs"])


def request(folder):
    """What the plan needs to know: the options and this computer."""
    folder, env = pathlib.Path(folder), os.environ
    source, root = pathlib.Path(env["SOURCE"]), pathlib.Path(env["ROOT"])

    def listed(name):
        return [w.strip() for w in env[name].split(",") if w.strip()]
    same, remove = env["SAME"] == "1", list(dict.fromkeys(listed("REMOVE")))
    package = read_json((root if remove else source) / "package.json")
    ram = next(int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemTotal:")) / (1 << 20)
    head = [] if same or remove else [f"Program: {len((source / 'SHA256SUMS').read_text().splitlines())} files"
                                      + "".join(f", with the kernel {k['name']} {k['version']}" for k in package["kernels"])]
    write_json(folder / "request.json", {
        "root": str(root), "source": str(source), "temp": str(folder), "rules": str(source / "installer" / "earlier-settings.json"),
        "in_place": env["IN_PLACE"] == "1", "old_form": env["OLD_FORM"] == "1",
        "platform": env["PLATFORM"], "gpus": [] if remove else find(), "ram_gib": ram, "own_kernels": [k["name"] for k in package["kernels"]], "same": same,
        "before": env["BEFORE"], "head": head, "ask": env["ASK"] == "1", "dry_run": env["DRY"] == "1", "verify": env["VERIFY"] == "1",
        "force": env["FORCE"] == "1", "no_convert": env["CONVERT"] == "0", "earlier_in": env["EARLIER"], "models": listed("MODELS"),
        "with": listed("WITH"), "without": listed("WITHOUT"), "model_dir": dict(d.split("=", 1) for d in env["DIRS"].splitlines() if d),
        "default_model": env["DEFAULT"], "port": int(env["PORT"]), "add_kernel": env["ADD"], "update_kernels": env["UPDATE"] == "1",
        "remove_kernel": remove, "remove_models": env["REMOVE_MODELS"] == "1", "asks_more": env["ASKS_MORE"] == "1"})


def main():
    command, args = sys.argv[1], sys.argv[2:]
    if command == "request":
        request(args[0])
    elif command in ("plan", "remove"):
        path = pathlib.Path(args[0])
        r = read_json(path)
        write_json(path.with_name("plan.json"), Plan(r).make() if command == "plan" else plan_removal(r), 0o600)   # it may hold a key
    elif command == "kernels":
        plan = read_json(args[0])
        for k in plan["kernels"]:
            install(k, plan["root"])
    elif command == "removed":
        carry_out_removal(read_json(args[0]))
    elif command == "fetch":
        plan = read_json(args[0])
        if args[1] == "used":
            for u in plan["used"]:
                for x in u["part"]["files"]:
                    path = pathlib.Path(u["at"]) / x["name"]
                    if not path.is_file():
                        warn(f"{path} is missing.")
                    elif sha256(path) not in accepted(x):
                        warn(f"{path} is not the file model.json names: another version, or damaged.")
            return
        store = Store(plan["root"], plan["verify"])
        for f in plan["new"] + (plan["own"] if args[1] == "all" else []):
            for x in f["part"]["files"]:
                store.fetch(f["part"], x)
    elif command == "old-form":
        print(int(in_old_form(*args)))
    elif command == "settings":
        write_settings(read_json(args[0]))
    elif command == "uninstall":
        # Those the kernels' model.json name, and those downloaded for kernels that are gone
        root = pathlib.Path(args[0])
        with contextlib.redirect_stdout(sys.stderr):
            files = [*model_files(root, folders_in(root / "bin" / "kernels")), *(f for name in Store(root).checked for f in own_file(root, name))]
        print("\n".join(map(str, dict.fromkeys(files))), end="\n" if files else "")
    elif command == "slots":
        slots = json.load(sys.stdin)
        print(sum(bool(isinstance(s, dict) and s.get("is_processing")) for s in slots) if isinstance(slots, list) else "")
    elif command in ("value", "lines"):
        value = read_json(args[0])
        for key in args[1:]:
            value = value.get(key) if isinstance(value, dict) else None
        if command == "lines":
            return print("\n".join(map(str, value or [])))
        print("" if value is None else value if isinstance(value, (str, int)) and not isinstance(value, bool) else json.dumps(value))


if __name__ == "__main__":
    try:
        main()
    except Problem as e:
        print(f"\n{e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)

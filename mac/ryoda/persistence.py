"""Conversation persistence on a macOS RAM disk (fallback: temp dir); atomic JSON."""
import json
import os
import subprocess
import tempfile

from . import settings

ROLES = ("user", "ai")


def ensure_ramdisk():
    # macOS: create a small RAM disk, no sudo; leave it mounted so next run can load convo. Fallback: temp dir.
    mount = settings.RAMDISK_MOUNT
    if os.path.ismount(mount):
        return mount

    volname = os.path.basename(mount) or "RYODA_RAM"
    sectors = settings.RAMDISK_SECTORS

    try:
        attach = subprocess.run(
            ["hdiutil", "attach", "-nomount", "ram://%d" % sectors],
            capture_output=True, text=True, check=True,
        )
        dev = None
        for line in attach.stdout.strip().splitlines():
            parts = line.split()
            if parts and parts[0].startswith("/dev/"):
                dev = parts[0]
        if dev is None:
            raise RuntimeError("could not find /dev/diskN in hdiutil output")

        subprocess.run(
            ["diskutil", "eraseVolume", "HFS+", volname, dev],
            capture_output=True, text=True, check=True,
        )
        if os.path.ismount(mount):
            print("[RAMDISK] Created %s" % mount)
            return mount
        raise RuntimeError("ramdisk did not mount at " + mount)
    except Exception as e:
        fallback = tempfile.gettempdir()
        print("[RAMDISK] Could not use ramdisk (%s); using %s instead" % (e, fallback))
        return fallback


def convo_file_path():
    if settings.CONVO_FILE:
        return settings.CONVO_FILE
    directory = ensure_ramdisk()
    return os.path.join(directory, settings.CONVO_NAME)


def is_valid_convo(data):
    return isinstance(data, list) and all(
        isinstance(turn, dict)
        and turn.get("role") in ROLES
        and isinstance(turn.get("text"), str)
        for turn in data
    )


def load_convo(path):
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if is_valid_convo(data):
            return data
    except (OSError, ValueError):
        pass
    return []


def save_convo(path, conv):
    """Atomic write: serialize to sibling temp, then os.replace (atomic rename same fs).
    A crash mid-write cannot corrupt an existing good convo.json. Creates parent dirs."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(conv, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise

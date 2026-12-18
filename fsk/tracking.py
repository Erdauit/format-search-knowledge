"""Optional experiment tracking with Weights & Biases.

Only numbers and run settings are sent, never complaint text: real complaints must not leave this
machine. log() and summary() drop every value that is not a number, and console capture is off,
so nothing printed is uploaded either. The run records in runs/ stay the source of truth;
the dashboard is for watching runs and comparing them.

Modes: online (needs `wandb login` once), offline (written to ./wandb, git-ignored; upload later
with `wandb sync wandb/offline-run-*`), off, and auto: online if this machine is logged in,
otherwise offline.
"""
import netrc
import numbers
import os
from pathlib import Path
from urllib.parse import urlparse

PROJECT = "format-search-knowledge"
MODES = ("auto", "online", "offline", "off")


def wandb_hosts():
    """The API hosts a stored login may be under: wandb's configured server (newer versions use
    api.forge.coreweave.com), WANDB_BASE_URL if set, and the classic api.wandb.ai."""
    hosts = {"api.wandb.ai"}
    urls = [os.environ.get("WANDB_BASE_URL", "")]
    try:
        import wandb
        urls.append(wandb.Settings().base_url)
    except Exception:  # wandb missing or its settings unreadable: check the classic host only
        pass
    hosts.update(urlparse(u).hostname for u in urls if u and urlparse(u).hostname)
    return hosts


def logged_in():
    """Whether wandb has an API key here (environment or netrc), without reading it out."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    hosts = wandb_hosts()
    for name in ("_netrc", ".netrc"):
        path = Path.home() / name
        if path.exists():
            try:
                stored = netrc.netrc(str(path))
            except (netrc.NetrcParseError, OSError):
                continue
            if any(stored.authenticators(h) for h in hosts):
                return True
    return False


def numbers_only(metrics, prefix=""):
    """Flatten nested dicts to 'a/b' keys and keep numeric values only."""
    out = {}
    for key, value in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(numbers_only(value, name + "/"))
        elif isinstance(value, numbers.Number) and not isinstance(value, bool):
            out[name] = value
    return out


class Tracker:
    def __init__(self, mode, name, group, job_type, config, directory):
        self.run, self.mode = None, mode
        if mode == "auto":
            self.mode = "online" if logged_in() else "offline"
        if self.mode == "off":
            return
        import wandb
        safe_config = {k: v for k, v in config.items() if isinstance(v, (numbers.Number, str, list, dict, type(None)))}
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.run = wandb.init(project=PROJECT, name=name, group=group, job_type=job_type, config=safe_config,
                              mode=self.mode, dir=str(directory), settings=wandb.Settings(console="off"))
        where = self.run.url if self.mode == "online" else f"{directory}/wandb (offline; `wandb sync` uploads it)"
        print(f"wandb {self.mode}: {where}", flush=True)

    def log(self, metrics, step=None):
        if self.run:
            self.run.log(numbers_only(metrics), step=step)

    def summary(self, metrics):
        if self.run:
            self.run.summary.update(numbers_only(metrics))

    def finish(self):
        if self.run:
            self.run.finish()

"""Load the original, content-verified fine-tuning code alongside the graph ranker's model classes."""
import fcntl
import hashlib
import importlib
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from ..fetch_reference import REPO, REVISION


CACHE = Path("/tmp/avito-retrieved-history-ranker/grouped-upstream")
ROOT = CACHE / REVISION
ARCHIVE = Path(f"/tmp/avito-grouped-adaptation-{REVISION[:5]}-src.tar.gz")
URL = f"https://codeload.github.com/{REPO}/tar.gz/{REVISION}"
PREFIX = f"{REPO.rsplit('/', 1)[1]}-{REVISION}"
RECIPE = "configs/recipes/finetune.toml"
# SHA-256 of sorted lines "relative path<TAB>file SHA-256<LF>" in this commit.
MANIFEST_SHA = "8a0c1386dfc405acd2b22da97b03229f5a07c49d67d953ddb1c100c50dc1289b"


def _check(root):
    files = [root / "LICENSE", root / RECIPE, *sorted((root / "avito_ranker").rglob("*.py"))]
    manifest = "".join(f"{p.relative_to(root)}\t{hashlib.sha256(p.read_bytes()).hexdigest()}\n" for p in sorted(files))
    if hashlib.sha256(manifest.encode()).hexdigest() != MANIFEST_SHA:
        raise ValueError(f"Source files differ from pinned commit {REVISION} in {root}")


def prepare():
    """Materialize only regular package .py files, the recipe, and the license."""
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if ROOT.exists():
            _check(ROOT)
            return ROOT
        with TemporaryDirectory(dir=CACHE) as work:
            stage = Path(work) / "source"
            archive = ARCHIVE
            if not archive.is_file():
                archive = Path(work) / "source.tar.gz"
                with urlopen(URL, timeout=90) as response, archive.open("xb") as out:
                    shutil.copyfileobj(response, out)
            with tarfile.open(archive, "r:gz") as tar:
                for member in tar:
                    name = PurePosixPath(member.name)
                    if name.parts[:1] != (PREFIX,) or ".." in name.parts:
                        raise ValueError(f"Unexpected archive path {name}")
                    rel = PurePosixPath(*name.parts[1:])
                    if str(rel) not in ("LICENSE", RECIPE) and not (rel.parts[:1] == ("avito_ranker",) and rel.suffix == ".py"):
                        continue
                    if not member.isfile():
                        raise ValueError(f"Expected regular file {name}")
                    dest = stage / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as src, dest.open("xb") as out:
                        shutil.copyfileobj(src, out)
            _check(stage)
            stage.rename(ROOT)
    return ROOT


def load():
    """Return the fine-tuning module, its production TOML recipe, and the unbound batch planner."""
    root = prepare()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    # fetch_reference supplies an identical, partial namespace. Preserve model class
    # identity if it was imported before this loader; make missing submodules visible.
    for name, module in list(sys.modules.items()):
        if name != "avito_ranker" and not name.startswith("avito_ranker."):
            continue
        path = root.joinpath(*name.split("."))
        package = hasattr(module, "__path__")
        origin = getattr(module, "__file__", None)
        expected = path / "__init__.py" if package else path.with_suffix(".py")
        if origin and Path(origin).read_bytes() != expected.read_bytes():
            raise ValueError(f"Already imported {name} differs from {REVISION}")
        if package and str(path) not in module.__path__:
            module.__path__ = [str(path), *module.__path__]
    ft = importlib.import_module("avito_ranker.training.finetune")
    loader = importlib.import_module("avito_ranker.data.loader")
    return ft, ft.load_finetune_recipe(root / RECIPE), loader.SplitTensors.plan_batches

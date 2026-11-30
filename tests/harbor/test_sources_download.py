"""Task downloads (sources.download_tasks): a Hub dataset's tasks from a huggingface_hub
snapshot of the pinned revision, so Git LFS files arrive as files (#174); other repositories
through Harbor's TaskClient. The Hub is faked: a snapshot_download over in-memory revisions
that lays out the Hub cache as huggingface_hub 2.2 does (snapshots/<commit>/ links into the
repo's blobs/, and for large files into the cache-wide blobs/),
filtered with huggingface_hub's own allow_patterns matching."""

import asyncio
import hashlib
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
from harbor.models.task.id import GitTaskId
from huggingface_hub.utils import filter_repo_objects

from legion import secrets_file
from legion.harbor import sources

REPO = "HuggingFaceSwarms/collaborative-intelligence-benchmark"
URL = f"https://huggingface.co/datasets/{REPO}"
FIRST, SECOND = "1" * 40, "2" * 40
ARCHIVE = bytes(range(256)) * 20  # what an LFS file holds, not its pointer
TEAM = bytes(reversed(range(256))) * 30
POINTER = (f"version https://git-lfs.github.com/spec/v1\noid sha256:{'a' * 64}\n"
           f"size {len(ARCHIVE)}\n").encode()
SHARING = {"tests/runtime.tar.gz": ARCHIVE, "environment/team/runtime.tar.gz": TEAM,
           "task.toml": b"[agent]\n"}


def files(task: str, contents: dict[str, bytes]) -> dict[str, bytes]:
    return {f"{task}/{name}": data for name, data in contents.items()}


class Hub:
    """snapshot_download over {(repo_id, revision): {path: bytes, or a Path to link to}} into
    a Hub cache, recording its calls; `gate`, when set, holds each call until it opens."""

    def __init__(self, cache: Path, revisions):
        self.cache, self.revisions = cache, revisions
        self.calls, self.returned = [], []
        self.gate: threading.Event | None = None

    def __call__(self, repo_id, *, repo_type, revision, allow_patterns, token):
        self.calls.append({"repo_id": repo_id, "repo_type": repo_type, "revision": revision,
                           "allow_patterns": allow_patterns, "token": token})
        if self.gate is not None:
            self.gate.wait()
        repo = self.revisions[(repo_id, revision)]
        storage = self.cache / f"datasets--{repo_id.replace('/', '--')}"
        snapshot = storage / "snapshots" / (revision or "0" * 40)
        self.modes(0o755)
        links = [name for name, data in repo.items() if isinstance(data, Path)]
        for name in {*filter_repo_objects(repo, allow_patterns=allow_patterns), *links}:
            link = snapshot / name
            link.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(repo[name], Path):  # what a corrupt or hostile cache might hold
                link.symlink_to(repo[name])
                continue
            sha = hashlib.sha256(repo[name]).hexdigest()  # large (Xet) files: the shared store
            blob = (self.cache / "blobs" / sha[:2] / sha if len(repo[name]) > 1024
                    else storage / "blobs" / sha)
            blob.parent.mkdir(parents=True, exist_ok=True)
            blob.unlink(missing_ok=True)
            blob.write_bytes(repo[name])
            blob.chmod(0o444)
            link.unlink(missing_ok=True)
            link.symlink_to(os.path.relpath(blob, link.parent))
        self.modes(0o555)  # as huggingface_hub 2.2 leaves a shared cache: read-only
        self.returned.append(revision)
        return str(snapshot)

    def modes(self, mode: int):
        for directory, _, _ in self.cache.walk() if self.cache.exists() else []:
            directory.chmod(mode)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(secrets_file, "_secrets", {})  # no secrets file's values
    hub = Hub(tmp_path / "hub-cache",
              {(REPO, FIRST): {**files("tasks/sharing", SHARING),
                               **files("tasks/other", {"task.toml": b"[agent]\n"}),
                               "README.md": b"# CIB\n"},
               (REPO, SECOND): files("tasks/sharing", {**SHARING, "task.toml": b"[v2]\n"})})
    monkeypatch.setattr(sources, "snapshot_download", hub)
    return hub


def task(path="tasks/sharing", commit=FIRST, url=URL) -> sources.ResolvedTask:
    return sources.ResolvedTask(GitTaskId(git_url=url, git_commit_id=commit, path=Path(path)),
                                commit or "d" * 40, "cib@1")


def place(task: sources.ResolvedTask, directory: Path) -> Path:
    """Where the task goes: Harbor's TaskClient layout, <directory>/<hash>/<name>."""
    return directory / task.task_id.get_local_path().relative_to(sources.TASK_CACHE_DIR)


def tree(path: Path) -> dict[str, bytes]:
    assert not any(p.is_symlink() for p in path.rglob("*"))
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*"))
            if p.is_file()}


@pytest.mark.parametrize(("url", "repo_id"), [
    (URL, REPO),
    (f"{URL}.git", REPO),
    (f"{URL}/", REPO),
    (f"{URL}.git/", REPO),
    ("https://hf.co/datasets/org/name", "org/name"),
    ("https://HuggingFace.co:443/datasets/org/name", "org/name"),
    (f"http://huggingface.co/datasets/{REPO}", None),
    ("https://huggingface.co:8443/datasets/org/name", None),
    ("https://user:pass@huggingface.co/datasets/org/name", None),
    ("https://huggingface.co:x/datasets/org/name", None),
    ("https://huggingface.co:0/datasets/org/name", None),
    (f"https://github.com/{REPO}.git", None),
    (f"https://huggingface.co/{REPO}", None),  # a model
    (f"https://huggingface.co/spaces/{REPO}", None),
    (f"{URL}/tree/main", None),
    (f"{URL}?x=1", None),
    ("https://huggingface.co/datasets/org/.git", None),
    ("https://huggingface.co/datasets/org/..", None),
    ("https://huggingface.co/datasets/../name", None),
    ("https://huggingface.co/datasets/org/name%2Fsub", None),
    ("https://huggingface.co.evil.com/datasets/org/name", None),
    ("https:///datasets/org/name", None),
    ("file:///tmp/dataset", None),
])
def test_hub_dataset_urls(url, repo_id):
    assert sources.hub_dataset(url) == repo_id


@pytest.mark.parametrize(("endpoint", "url", "repo_id"), [
    ("http://127.0.0.1:8080", "http://127.0.0.1:8080/datasets/org/name", "org/name"),
    ("http://127.0.0.1:8080", "https://127.0.0.1:8080/datasets/org/name", None),
    ("http://127.0.0.1:8080", "https://huggingface.co/datasets/org/name", "org/name"),
    ("", "https:///datasets/org/name", None),
    ("http://127.0.0.1:bad", "file:///datasets/org/name", None),
    ("http://127.0.0.1:bad", "https:///datasets/org/name", None),
    ("http://127.0.0.1:0", "http://127.0.0.1/datasets/org/name", None),
    ("http://127.0.0.1:0", "http://127.0.0.1:0/datasets/org/name", "org/name"),
])
def test_hub_dataset_urls_with_an_endpoint(monkeypatch, endpoint, url, repo_id):
    monkeypatch.setattr(sources.constants, "ENDPOINT", endpoint)
    assert sources.hub_dataset(url) == repo_id


async def test_a_hub_task_is_its_snapshot_at_the_pinned_revision(hub, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    path = await sources.download_task(task(), tmp_path / "sources")
    assert path == place(task(), tmp_path / "sources")
    assert tree(path) == SHARING  # the LFS archives' contents as files, nothing else
    assert hub.calls == [{"repo_id": REPO, "repo_type": "dataset", "revision": FIRST,
                          "allow_patterns": ["tasks/sharing/*"], "token": "hf_x"}]


@pytest.mark.parametrize(("env", "token"), [({}, "hf_file"), ({"HF_TOKEN": ""}, None)])
async def test_the_token_from_the_secrets_file(hub, tmp_path, monkeypatch, env, token):
    """A worker given a secrets file (Slurm) has HF_TOKEN there, not in its environment."""
    if env:
        monkeypatch.setenv("HF_TOKEN", env["HF_TOKEN"])
    else:
        secrets = tmp_path / "secrets.env"
        secrets.write_text("HF_TOKEN=hf_file\n")
        secrets.chmod(0o600)
        secrets_file.load({secrets_file.SECRETS_FILE_ENV: str(secrets)})
    await sources.download_task(task(), tmp_path / "sources")
    assert hub.calls[0]["token"] == token


async def test_one_snapshot_per_revision_for_a_batch(hub, tmp_path):
    tasks = [task(), task("tasks/other"), task(commit=SECOND), task()]
    paths = await sources.download_tasks(tasks, tmp_path / "sources")
    assert [c["revision"] for c in hub.calls] == [FIRST, SECOND]
    assert hub.calls[0]["allow_patterns"] == ["tasks/sharing/*", "tasks/other/*"]
    assert hub.calls[1]["allow_patterns"] == ["tasks/sharing/*"]
    assert tree(paths[0]) == SHARING
    assert tree(paths[1]) == {"task.toml": b"[agent]\n"}
    assert tree(paths[2]) == {**SHARING, "task.toml": b"[v2]\n"}
    assert paths[3] == paths[0]
    assert [t.local_path for t in tasks] == paths


@pytest.mark.parametrize("commit", [None, ""])
async def test_a_pinned_download_is_reused_and_an_unpinned_one_is_not(hub, tmp_path, commit):
    hub.revisions[(REPO, None)] = hub.revisions[(REPO, FIRST)]
    for _ in range(2):
        await sources.download_tasks([task(), task(commit=commit)], tmp_path / "sources")
    assert [c["revision"] for c in hub.calls] == [FIRST, None, None]


async def test_a_download_from_before_the_snapshots_is_replaced(hub, tmp_path):
    """Harbor's Git download of a task, with an LFS pointer for an archive (#174), has no
    marker: it is downloaded again, and a marked sibling at the same revision is left alone."""
    directory = tmp_path / "sources"
    kept = await sources.download_task(task("tasks/other"), directory)
    inode = (kept / "task.toml").stat().st_ino
    stale = place(task(), directory)
    (stale / "tests").mkdir(parents=True)
    (stale / "tests" / "runtime.tar.gz").write_bytes(POINTER)
    (stale / "leftover").write_text("x")
    assert await sources.download_tasks([task("tasks/other"), task()], directory) == [kept, stale]
    assert tree(stale) == SHARING
    assert hub.calls[-1]["allow_patterns"] == ["tasks/sharing/*"]
    assert (kept / "task.toml").stat().st_ino == inode


async def test_a_marker_without_its_task_is_not_taken_for_done(hub, tmp_path):
    """`rm -rf <hash>/*` leaves the dotfile marker behind: the task is downloaded again."""
    path = await sources.download_task(task(), tmp_path / "sources")
    shutil.rmtree(path)
    assert tree(await sources.download_task(task(), tmp_path / "sources")) == SHARING
    path.rename(path.with_name("moved"))
    path.write_text("not a task")
    assert tree(await sources.download_task(task(), tmp_path / "sources")) == SHARING
    assert len(hub.calls) == 3


async def test_a_task_named_like_the_marker_is_not_taken_for_done(hub, tmp_path):
    hub.revisions[(REPO, FIRST)] = files("tasks/.legion-hub", {"task.toml": b"odd\n"})
    stale = place(task("tasks/.legion-hub"), tmp_path / "sources")
    stale.mkdir(parents=True)  # Harbor's download, unmarked
    assert tree(await sources.download_task(task("tasks/.legion-hub"),
                                            tmp_path / "sources")) == {"task.toml": b"odd\n"}


async def test_glob_characters_in_a_task_path_match_only_themselves(hub, tmp_path):
    hub.revisions[(REPO, FIRST)] = {**files("tasks/[a]*", {"task.toml": b"odd\n"}),
                                    **files("tasks/a", {"task.toml": b"plain\n"})}
    path = await sources.download_task(task("tasks/[a]*"), tmp_path / "sources")
    assert hub.calls[0]["allow_patterns"] == ["tasks/[[]a][*]/*"]
    assert tree(path) == {"task.toml": b"odd\n"}


async def test_a_missing_task_path_fails(hub, tmp_path):
    missing = task("tasks/nope")
    with pytest.raises(FileNotFoundError, match=f"No task at tasks/nope in dataset {REPO}"):
        await sources.download_task(missing, tmp_path / "sources")
    assert missing.local_path is None


@pytest.mark.parametrize("path", [".", "a/.."])
async def test_a_task_path_must_be_in_the_repository(hub, tmp_path, path):
    bad = task(path)
    with pytest.raises(ValueError, match="must be a relative path"):
        await sources.download_task(bad, tmp_path / "sources")
    assert bad.local_path is None and hub.calls == []


@pytest.mark.parametrize(("link", "to", "error"), [
    ("tasks/sharing/escape", "secret", "outside the Hub cache's blobs"),  # out of the cache
    ("tasks/sharing/dir", "outside", "outside the Hub cache's blobs"),  # a folder
    ("tasks/sharing/blobs", "blobs", "outside the Hub cache's blobs"),  # the blobs folder
    ("tasks/sharing/broken", "missing", "Broken link"),
    ("tasks/sharing/loop", "loop", "Broken link"),  # a link to itself
    ("tasks/sharing", "outside", "goes through a link"),  # the task folder itself
    ("tasks", "outside", "goes through a link"),  # a folder on the way to it
])
async def test_links_in_a_snapshot_are_rejected(hub, tmp_path, link, to, error):
    outside = tmp_path / "outside"
    (outside / "sharing").mkdir(parents=True)
    (outside / "secret").write_text("x")
    snapshot = hub.cache / f"datasets--{REPO.replace('/', '--')}" / "snapshots" / FIRST
    target = {"secret": outside / "secret", "outside": outside, "missing": tmp_path / "nope",
              "blobs": hub.cache / "blobs", "loop": snapshot / link}[to]
    revisions = hub.revisions[(REPO, FIRST)]
    if link in ("tasks/sharing", "tasks"):
        hub.revisions[(REPO, FIRST)] = {link: target}
    else:
        revisions[link] = target
    with pytest.raises(ValueError, match=error):
        await sources.download_task(task(), tmp_path / "sources")


async def test_concurrent_downloads_into_one_directory_take_turns(hub, tmp_path):
    """Local workers share one sources directory: the first downloads, the rest reuse it."""
    paths = await asyncio.gather(*[sources.download_task(task(), tmp_path / "sources")
                                   for _ in range(4)])
    assert len(set(paths)) == 1 and len(hub.calls) == 1
    assert tree(paths[0]) == SHARING


async def test_a_cancelled_download_places_nothing_after_it_lets_go(hub, tmp_path,
                                                                    monkeypatch):
    """Cancelling leaves the snapshot's thread running: it must not write the task once the
    lock is released, where another worker may be placing it."""
    hub.gate, exited = threading.Event(), threading.Event()
    run = sources._download_snapshot

    def download_snapshot(*args):
        try:
            run(*args)
        finally:
            exited.set()

    monkeypatch.setattr(sources, "_download_snapshot", download_snapshot)
    download = asyncio.create_task(sources.download_task(task(), tmp_path / "sources"))
    while not hub.calls and not download.done():
        await asyncio.sleep(0.01)
    assert not download.done()
    download.cancel()
    with pytest.raises(asyncio.CancelledError):
        await download
    hub.gate.set()
    assert await asyncio.to_thread(exited.wait, 10)
    assert not place(task(), tmp_path / "sources").exists()
    assert tree(await sources.download_task(task(), tmp_path / "sources")) == SHARING


def git_repo(root: Path) -> str:
    """A local Git repository with tasks/local: its commit."""
    (root / "tasks" / "local").mkdir(parents=True)
    (root / "tasks" / "local" / "task.toml").write_text("[local]\n")
    commit = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
              "commit", "-qm", "t"]
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], commit):
        subprocess.run(["git", *args], cwd=root, check=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.mark.skipif(not shutil.which("git"), reason="needs git")
async def test_other_repositories_go_through_harbor(hub, tmp_path, monkeypatch):
    """A non-Hub repository (here a local Git one) downloads with Harbor's TaskClient, in a
    batch with a Hub task, each result in its task's place."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)
    monkeypatch.delenv("GIT_CONFIG_PARAMETERS", raising=False)
    local = task("tasks/local", git_repo(tmp_path / "repo"), (tmp_path / "repo").as_uri())
    paths = await sources.download_tasks([local, task()], tmp_path / "sources")
    assert tree(paths[0]) == {"task.toml": b"[local]\n"}
    assert tree(paths[1]) == SHARING
    assert [c["revision"] for c in hub.calls] == [FIRST]

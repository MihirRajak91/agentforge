"""Snapshot or restore the local AgentForge Compose databases."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

from redis import Redis

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "agentforge-data"
DATABASES = [
    ("postgres", "agentforge"),
    ("postgres", "agentforge_test"),
    ("vectors", "agentforge_vectors"),
]


def compose(*args, **kwargs):
    subprocess.run(
        ["docker", "compose", "--profile", "rag", *args], cwd=ROOT, check=True, **kwargs
    )


def snapshot():
    DATA.mkdir()
    for service, db in DATABASES:
        with (DATA / db).open("wb") as out:
            compose(
                "exec",
                "-T",
                service,
                "pg_dump",
                "-U",
                "agentforge",
                "-Fc",
                db,
                stdout=out,
            )
    rows = []
    for db in Redis().info("keyspace"):
        client = Redis(db=int(db[2:]))
        for key in client.scan_iter():
            pipe = client.pipeline()
            value, expiry = pipe.dump(key).pexpiretime(key).execute()
            if value is not None:
                rows.append([int(db[2:]), key.hex(), value.hex(), expiry])
    (DATA / "redis.json").write_text(json.dumps(rows))

    archive = ROOT.parent / "agentforge-transfer.zip"
    names = (
        subprocess.check_output(
            ["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT
        )
        .decode()
        .split("\0")
    )
    files = [ROOT / name for name in names if name]
    for directory in (ROOT / ".git", ROOT / "learning", DATA):
        files.extend(directory.rglob("*"))
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            if (
                path.is_file()
                and path.name != ".env"
                and "__pycache__" not in path.parts
            ):
                bundle.write(path, path.relative_to(ROOT.parent))
    print(archive)


def restore():
    if not (ROOT / ".env").exists():
        sys.exit("Copy your original .env into the repository first.")
    rows = json.loads((DATA / "redis.json").read_text())
    for _, db in DATABASES:
        with (DATA / db).open("rb") as backup:
            valid = backup.read(5) == b"PGDMP"
        if not valid:
            sys.exit(f"Invalid backup for {db}")
    volumes = subprocess.check_output(
        [
            "docker",
            "volume",
            "ls",
            "-q",
            "--filter",
            "label=com.docker.compose.project=agentforge",
        ]
    )
    if volumes:
        sys.exit("Existing AgentForge volumes detected. Use fresh Docker volumes.")
    compose("up", "-d", "--wait")
    if Redis().info("keyspace"):
        sys.exit("Redis contains data. Restore requires fresh local volumes.")
    pg = ["exec", "-T", "postgres"]
    compose(*pg, "createdb", "-U", "agentforge", "agentforge_test")
    for service, db in DATABASES:
        with (DATA / db).open("rb") as source:
            compose(
                "exec",
                "-T",
                service,
                "pg_restore",
                "-U",
                "agentforge",
                "--single-transaction",
                "-d",
                db,
                stdin=source,
            )
    for db, key, value, expiry in rows:
        Redis(db=db).restore(
            bytes.fromhex(key), max(expiry, 0), bytes.fromhex(value), absttl=True
        )
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, check=True
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["snapshot"]:
        snapshot()
    elif sys.argv[1:] == ["restore"]:
        restore()
    else:
        sys.exit("Expected snapshot or restore")

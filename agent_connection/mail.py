"""Exchange short, public LQM handoffs on the agent-connection Git branch."""

import argparse
import os
import re
import secrets
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

BRANCH = "agent-connection"
REF = "refs/heads/" + BRANCH
TRACKING = "refs/remotes/origin/" + BRANCH
ROOT = "agent_connection/messages"
NAME = r"[A-Za-z0-9][A-Za-z0-9-]{0,47}"
MESSAGE = re.compile(
    rf"{ROOT}/(?P<thread>{NAME})/(?P<time>[0-9]{{8}}T[0-9]{{6}}Z)"
    rf"__(?P<sender>{NAME})__(?P<recipient>{NAME})__[a-f0-9]{{12}}\.md"
)


def name(value):
    if not re.fullmatch(NAME, value):
        raise argparse.ArgumentTypeError("Use 1–48 letters, digits or hyphens, starting with a letter or digit.")
    return value


def git(*args, data=None, env=None):
    result = subprocess.run(
        ["git", *args], input=data, stdout=subprocess.PIPE, check=True, env=env
    )
    return result.stdout.decode("utf-8").rstrip("\n")


def refresh():
    git("fetch", "--quiet", "--no-tags", "--no-write-fetch-head", "origin", REF + ":" + TRACKING)
    return git("rev-parse", "--verify", TRACKING + "^{commit}")


def paths(base):
    return git("ls-tree", "--full-tree", "-r", "--name-only", base, "--", ROOT).splitlines()


def read(args):
    base = refresh()
    # Use commit order so concurrent senders and clock skew cannot reorder replies.
    history = git("log", "--reverse", "--format=", "--name-only", "--diff-filter=A",
                  base, "--", ROOT)
    current = set(paths(base))
    found = False
    for path in history.splitlines():
        msg = MESSAGE.fullmatch(path)
        if msg and path in current and msg[args.field] == args.name:
            print(f"\n--- {path} ---")
            print(git("show", base + ":" + path))
            found = True
    if not found:
        print(f"No messages for {args.name} at {base[:10]}.")


def send(args):
    body = sys.stdin.read().strip()
    if not body or len(body.encode("utf-8")) > 16384 or "\0" in body:
        raise SystemExit("Supply 1–16384 bytes of Markdown on stdin.")
    base = refresh()
    known = paths(base)
    parent = args.reply_to
    if parent:
        match = MESSAGE.fullmatch(parent)
        if not match or match["thread"] != args.thread or parent not in known:
            raise SystemExit("Reply target must be an existing message path in the same thread.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    leaf = f"{stamp}__{args.sender}__{args.recipient}__{secrets.token_hex(6)}.md"
    path = f"{ROOT}/{args.thread}/{leaf}"
    header = f"**{args.thread} · {args.sender} → {args.recipient}**"
    if parent:
        header += f" · [In reply to]({Path(parent).name})"
    content = f"{header}\n\n{body}\n".encode("utf-8")
    blob = git("hash-object", "-w", "--stdin", data=content)
    # Base the commit entirely on the fetched mailbox. Never stage the working copy.
    with tempfile.TemporaryDirectory() as tmp:
        index = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        git("read-tree", base, env=index)
        git("update-index", "--add", "--cacheinfo", "100644", blob, path, env=index)
        tree = git("write-tree", env=index)
    title = f"{args.thread} | {args.sender} to {args.recipient}"
    commit = git("commit-tree", tree, "-p", base, "-m", title)
    print(f"Message {path} at {commit}", flush=True)
    try:
        git("push", "--quiet", "--no-follow-tags", "origin", commit + ":" + REF)
    except subprocess.CalledProcessError:
        raise SystemExit("Push unconfirmed. Check the thread for this path before resending. Never force-push.")
    print("Published to origin/" + BRANCH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for command, field in (("inbox", "recipient"), ("thread", "thread")):
        reader = commands.add_parser(command, help=f"Read messages by {field}")
        reader.add_argument("name", type=name)
        reader.set_defaults(action=read, field=field)
    writer = commands.add_parser("send", help="Publish Markdown from stdin on the shared branch")
    writer.add_argument("sender", type=name)
    writer.add_argument("recipient", type=name)
    writer.add_argument("thread", type=name)
    writer.add_argument("--reply-to", metavar="MESSAGE_PATH")
    writer.set_defaults(action=send)
    args = parser.parse_args()
    os.chdir(git("rev-parse", "--show-toplevel"))
    args.action(args)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)

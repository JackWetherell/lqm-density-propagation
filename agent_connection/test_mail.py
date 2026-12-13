"""Offline integration test with two clones and a temporary bare remote."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class MailTest(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            remote, a, b = root / "hub.git", root / "a", root / "b"
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
                       GIT_AUTHOR_NAME="Test", GIT_COMMITTER_NAME="Test",
                       GIT_AUTHOR_EMAIL="test@example.invalid", GIT_COMMITTER_EMAIL="test@example.invalid")

            def run(repo, *cmd, body=None):
                return subprocess.run(cmd, cwd=repo, env=env, input=body, text=True,
                                      capture_output=True, check=True).stdout.strip()

            tool = [sys.executable, "mail.py"]
            run(root, "git", "init", "-b", "main", "--bare", str(remote))
            run(root, "git", "init", "-b", "main", str(a))
            shutil.copyfile(Path(__file__).with_name("mail.py"), a / "mail.py")
            run(a, "git", "add", "mail.py")
            run(a, "git", "commit", "-m", "Setup")
            run(a, "git", "remote", "add", "origin", str(remote))
            run(a, "git", "push", "origin", "main", "HEAD:refs/heads/agent-connection")
            run(root, "git", "clone", str(remote), str(b))
            head = run(a, "git", "rev-parse", "HEAD")
            (a / "work").write_text("staged")
            run(a, "git", "add", "work")
            (a / "work").write_text("unstaged")
            index = run(a, "git", "write-tree")

            run(a, *tool, "send", "athena", "claude-test", "E000", body="Check the grid.")
            msg = run(b, *tool, "inbox", "claude-test")
            self.assertIn("Check the grid.", msg)
            path = msg.splitlines()[0].split()[1]
            run(b, *tool, "send", "claude-test", "athena", "E000", "--reply-to", path,
                body="Grid checked.")
            reply = run(a, *tool, "inbox", "athena")
            self.assertIn("Grid checked.", reply)
            self.assertNotIn("Check the grid.", reply)
            self.assertIn(Path(path).name, reply)
            thread = run(a, *tool, "thread", "E000")
            self.assertLess(thread.index("Check the grid."), thread.index("Grid checked."))
            with self.assertRaises(subprocess.CalledProcessError):
                run(a, *tool, "send", "athena", "claude", "E001", "--reply-to", path, body="Wrong thread")
            self.assertEqual(head, run(remote, "git", "rev-parse", "main"))
            self.assertEqual(head, run(a, "git", "rev-parse", "HEAD"))
            self.assertEqual(index, run(a, "git", "write-tree"))
            self.assertEqual("unstaged", (a / "work").read_text())
            changed = run(remote, "git", "diff", "--name-only", "main", "agent-connection").splitlines()
            self.assertEqual(2, len(changed))
            self.assertTrue(all(p.startswith("agent_connection/messages/E000/") for p in changed))


if __name__ == "__main__":
    unittest.main()

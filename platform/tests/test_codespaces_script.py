"""Failure-path checks using isolated command stubs, without starting Docker."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy/codespaces.sh"


class CodespacesDiagnostics(unittest.TestCase):
    def run_script(self, action, docker=None):
        with tempfile.TemporaryDirectory() as folder:
            bin_dir = Path(folder)
            # Restrict PATH to prove the missing-Docker path independently of
            # the runner's installed tools and Docker socket.
            for name in ("dirname", "timeout", "tail", "sleep"):
                (bin_dir / name).symlink_to(shutil.which(name))
            if docker is not None:
                stub = bin_dir / "docker"
                stub.write_text("#!/bin/sh\n" + docker)
                stub.chmod(0o755)
            env = dict(os.environ, PATH=str(bin_dir))
            return subprocess.run(
                [shutil.which("bash"), str(SCRIPT), action], env=env,
                capture_output=True, text=True, timeout=15,
            )

    def test_missing_docker_has_rebuild_instruction(self):
        result = self.run_script("start")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Codespaces: Rebuild Container", result.stdout)

    def test_doctor_survives_connection_error(self):
        result = self.run_script("doctor", 'echo "Cannot connect to Docker" >&2\nexit 1\n')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Cannot connect to Docker", result.stdout)
        self.assertIn("DOCKER_HOST=", result.stdout)

    def test_unknown_action_fails_without_starting_docker(self):
        result = self.run_script("invalid", 'echo "MUST NOT RUN DOCKER"\nexit 0\n')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("MUST NOT RUN DOCKER", result.stdout)
        self.assertIn("doctor", result.stderr)


if __name__ == "__main__":
    unittest.main()

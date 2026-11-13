"""Path migration must not rewrite sibling worktrees or create asset cycles."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'rebind_environment.py'


class RebindEnvironmentTests(unittest.TestCase):
    def test_preview_apply_backup_and_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, workspace, env = root / 'projects', root / 'UVIP', root / 'env'
            dependency = old / 'UniVTAC/assets'
            dependency.mkdir(parents=True)
            alias = workspace / 'benchmarks/UniVTAC/repo/assets'
            alias.parent.mkdir(parents=True)
            alias.symlink_to(dependency)
            site = env / 'lib/python3.10/site-packages'
            site.mkdir(parents=True)
            metadata = site / 'source.pth'
            original = '\n'.join(str(old / name / 'third_party') for name in
                                 ('AdaViP', 'AdaViP-main', 'AdaViP-c-teacher-residual')) + '\n'
            metadata.write_text(original)
            command = [sys.executable, str(SCRIPT), '--old-project-root', str(old),
                       '--workspace', str(workspace), '--environment', str(env)]
            preview = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertIn('1 path updates; no files changed', preview.stdout)
            self.assertEqual(metadata.read_text(), original)
            self.assertFalse((workspace / '.local').exists())
            subprocess.run(command + ['--apply'], capture_output=True, text=True, check=True)
            updated = metadata.read_text().splitlines()
            self.assertEqual(updated[0], str(workspace / 'code/AdaViP/third_party'))
            self.assertEqual(updated[1:], original.splitlines()[1:])
            self.assertEqual(alias.readlink(), dependency)
            self.assertTrue(alias.is_dir())
            backups = list((workspace / '.local/path-repair').glob('*/0'))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(), original)
            repeat = subprocess.run(command + ['--apply'], capture_output=True, text=True, check=True)
            self.assertIn('0 path updates; no files changed', repeat.stdout)


if __name__ == '__main__':
    unittest.main()

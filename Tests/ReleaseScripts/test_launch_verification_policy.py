"""Exercise launch verification policy before packaging or publication."""
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]

class LaunchVerificationPolicyTests(unittest.TestCase):
    def invoke(self, script, args=(), **environment):
        shell = shutil.which("zsh")
        if shell is None:
            self.skipTest("zsh is required for macOS packaging")
        env = {"PATH": "/usr/bin:/bin", **environment}
        return subprocess.run(
            [shell, str(ROOT / "Scripts" / script), *args],
            env=env, capture_output=True, text=True, timeout=10,
        )

    def test_release_rejects_skip_before_stable_or_dev_build(self):
        for channel in ("stable", "dev"):
            with self.subTest(channel=channel):
                result = self.invoke("release.sh", VERSION="1.2.3", CHANNEL=channel,
                                     SKIP_APP_LAUNCH_CHECKS="1")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Release builds require App launch checks", result.stderr)

    def test_distribution_package_and_notarized_local_reject_skip(self):
        for env in ({"WHALLM_BUILD_FLAVOR": "distribution"},
                    {"WHALLM_BUILD_FLAVOR": "local", "NOTARY_PROFILE": "profile"}):
            with self.subTest(env=env):
                result = self.invoke("package-app.sh", SKIP_APP_LAUNCH_CHECKS="1", **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("only allowed for non-notarized local builds", result.stderr)

    def test_verifier_rejects_skip_except_explicit_non_notarized_local(self):
        for expected, notarization in (("", "0"), ("0", "0"), ("0", "1"), ("1", "1")):
            with self.subTest(expected=expected, notarization=notarization):
                result = self.invoke("verify-packaged-app.sh", ("missing.app", "missing.zip"),
                                     EXPECTED_LOCAL_BUILD=expected,
                                     REQUIRE_NOTARIZATION=notarization,
                                     SKIP_APP_LAUNCH_CHECKS="1")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("only allowed for non-notarized local builds", result.stderr)

    def test_local_static_verification_can_proceed(self):
        result = self.invoke("verify-packaged-app.sh", ("missing.app", "missing.zip"),
                             EXPECTED_LOCAL_BUILD="1", SKIP_APP_LAUNCH_CHECKS="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Packaged App or ZIP is missing", result.stderr)
        self.assertNotIn("only allowed", result.stderr)

    def test_invalid_skip_values_rejected(self):
        for script, args in (("package-app.sh", ()),
                             ("verify-packaged-app.sh", ("missing.app", "missing.zip"))):
            with self.subTest(script=script):
                result = self.invoke(script, args, SKIP_APP_LAUNCH_CHECKS="yes")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("SKIP_APP_LAUNCH_CHECKS must be 0 or 1", result.stderr)

if __name__ == "__main__":
    unittest.main()

"""v4 リプレイ網羅性静的監査のユニットテスト."""

import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import audit_replay_coverage as audit


class TestAuditReplayCoverage(unittest.TestCase):
    def test_repo_passes_audit(self):
        """リポジトリ全体が v4 リプレイ網羅性監査をパスすること."""
        result = audit.audit_replay_coverage(repo_root=_REPO_ROOT)
        self.assertEqual(
            result["status"],
            "PASS",
            msg=f"違反が検出されました: {result['violations']}",
        )
        self.assertEqual(result["violations"], [])

    def test_detects_unclassified_mut_method_and_direct_field_assign(self):
        """未分類の &mut self メソッドおよび直接フィールド代入を検知すること."""
        dummy_lib = """
        impl ClothSimulator {
            fn unrecorded_new_mutator(&mut self, x: f32) {
                self.simulator.foo = x;
            }
            fn set_gravity(&mut self, gx: f32, gy: f32, gz: f32) {
                self.simulator.gravity = [gx, gy, gz];
            }
        }
        """
        violations, _ = audit.check_pymethods_src(dummy_lib)
        joined = "\n".join(violations)
        self.assertIn("unrecorded_new_mutator", joined)
        self.assertIn("self.simulator.gravity = ...", joined)

    def test_detects_unguarded_dispatch_step(self):
        """録画ガードのない step* メソッドを dispatch.rs から検知すること."""
        dummy_dispatch = """
        impl GpuClothSimulator {
            pub fn step_experimental(&mut self, dt: f32) {
                self.step_raw(dt, 1, None);
            }
        }
        """
        violations, _ = audit.check_dispatch_src(dummy_dispatch)
        joined = "\n".join(violations)
        self.assertIn("step_experimental", joined)

    def test_detects_core_mutator_missing_recording_path(self):
        """RECORDED_MUTATORS の Rust コア委譲先に記録経路がない場合に検知すること."""
        dummy_lib = """
        impl ClothSimulator {
            fn set_gravity(&mut self, gx: f32, gy: f32, gz: f32) {
                self.simulator.set_gravity(gx, gy, gz);
            }
        }
        """
        dummy_sim = """
        impl GpuClothSimulator {
            pub fn set_gravity(&mut self, gx: f32, gy: f32, gz: f32) {
                self.gravity = [gx, gy, gz];
            }
        }
        """
        violations = audit.check_core_mutator_recording(dummy_lib, [dummy_sim])
        joined = "\n".join(violations)
        self.assertIn("set_gravity", joined)


if __name__ == "__main__":
    unittest.main()

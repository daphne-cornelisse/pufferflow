"""Checks for the synthetic ring-road PufferDrive adapter."""

from dataclasses import replace
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from eval.macro_metrics.runtime import DriveRuntime
from eval.ringroad.pufferdrive import (
    build_pufferdrive_scenario,
    cartesian_rollout_result,
    cartesian_to_ring,
    pufferdrive_teacher_result,
    ring_to_cartesian,
    score_cartesian_rollout,
    write_pufferdrive_dataset,
)
from eval.ringroad.simulation import (
    RingRoadConfig,
    RingRoadVariant,
    reverse_wave_direction,
    simulate_ring_road,
)
from utils.common import DRIVE_LOG_MAX


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_LIBRARY = ROOT / "build" / "libdrive_offline.so"


class RingRoadPufferDriveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = RingRoadConfig(
            circumference_m=400.0,
            vehicle_count=20,
            integration_step_s=0.05,
            burn_in_s=5.0,
            duration_s=64.0,
            trajectory_sample_interval_s=0.1,
            sample_interval_s=1.0,
            spatial_bins=24,
        )
        cls.variant = RingRoadVariant(
            "reference", "Reference", "test reference", cls.config
        )
        cls.result = simulate_ring_road(cls.config)

    def test_canonical_default_covers_full_150_seconds(self):
        result = simulate_ring_road(RingRoadConfig())
        self.assertEqual(result.trajectory_position_m.shape, (1501, 60))
        self.assertEqual(len(result.time_s), 150)
        self.assertEqual(float(result.trajectory_time_s[-1]), 150.0)
        self.assertEqual(DRIVE_LOG_MAX, 1501)

    def test_ring_cartesian_round_trip(self):
        positions = np.array([0.0, 10.0, 199.0, 399.999])
        x, y = ring_to_cartesian(positions, self.config.circumference_m)
        restored = cartesian_to_ring(x, y, self.config.circumference_m)
        np.testing.assert_allclose(restored, positions, atol=1.0e-10)

    def test_scenario_has_tangent_10_hz_trajectories(self):
        scenario = build_pufferdrive_scenario(self.variant, self.result)
        self.assertEqual(scenario["metadata"]["frame_count"], 641)
        self.assertEqual(scenario["metadata"]["duration_seconds"], 64.0)
        self.assertEqual(len(scenario["objects"]), 20)
        obj = scenario["objects"][0]
        velocity = np.array([[value["x"], value["y"]] for value in obj["velocity"]])
        teacher = pufferdrive_teacher_result(self.variant, self.result)
        np.testing.assert_allclose(
            np.linalg.norm(velocity, axis=1),
            teacher.trajectory_speed_mps[:, 0],
            atol=1.0e-12,
        )
        self.assertTrue(all(obj["valid"]))
        self.assertTrue(scenario["metadata"]["continuous_route_required"])
        first = scenario["roads"][0]["geometry"][0]
        last = scenario["roads"][0]["geometry"][-1]
        np.testing.assert_allclose(
            [first["x"], first["y"]], [last["x"], last["y"]], atol=1.0e-12
        )

    def test_counter_wave_preserves_clockwise_vehicle_motion(self):
        variant = replace(
            self.variant,
            key="counter_wave",
            generation="reverse_reference",
        )
        reflected = reverse_wave_direction(self.result)
        scenario = build_pufferdrive_scenario(variant, reflected)
        self.assertEqual(
            scenario["metadata"]["coordinate_system"]["vehicle_direction_sign"],
            -1,
        )
        self.assertIsNotNone(scenario["metadata"]["counter_wave_limitation"])
        obj = scenario["objects"][0]
        position = np.array([[p["x"], p["y"]] for p in obj["position"]])
        velocity = np.array([[v["x"], v["y"]] for v in obj["velocity"]])
        ccw_tangent = np.column_stack((-position[:, 1], position[:, 0]))
        self.assertTrue(np.all(np.sum(velocity * ccw_tangent, axis=1) < 0.0))

    def test_cartesian_identity_scores_zero(self):
        scenario = build_pufferdrive_scenario(self.variant, self.result)
        teacher = pufferdrive_teacher_result(self.variant, self.result)
        x = np.array([[p["x"] for p in obj["position"]]
                      for obj in scenario["objects"]]).T
        y = np.array([[p["y"] for p in obj["position"]]
                      for obj in scenario["objects"]]).T
        speed = teacher.trajectory_speed_mps
        candidate = cartesian_rollout_result(teacher, x, y, speed)
        np.testing.assert_allclose(candidate.speed_mps, teacher.speed_mps)
        row, _ = score_cartesian_rollout(teacher, x, y, speed)
        self.assertLess(abs(float(row["velocity_mae_mps"])), 1.0e-10)
        self.assertLess(abs(float(row["alignment_symmetric_deficit_error_percent"])),
                        1.0e-10)

    def test_dataset_writes_json_binary_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            paths = write_pufferdrive_dataset(
                output, (self.variant,), {self.variant.key: self.result}
            )
            self.assertEqual(len(paths), 1)
            payload = json.loads(paths[0].read_text())
            self.assertEqual(payload["metadata"]["frame_count"], 641)
            with (output / "binaries" / "map_000.bin").open("rb") as stream:
                object_count, road_count, object_type, state_count = struct.unpack(
                    "iiii", stream.read(16)
                )
            self.assertEqual((object_count, road_count), (20, 3))
            self.assertEqual(object_type, 1)
            self.assertEqual(state_count, 641)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["sample_hz"], 10)
            self.assertEqual(manifest["variants"][0]["variant_key"], "reference")

    @unittest.skipUnless(
        RUNTIME_LIBRARY.exists(),
        "build the native runtime with eval/macro_metrics/build_runtime.sh",
    )
    def test_native_teacher_replay_matches_every_logged_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            paths = write_pufferdrive_dataset(
                output, (self.variant,), {self.variant.key: self.result}
            )
            scenario = json.loads(paths[0].read_text())
            expected_x = np.array(
                [[p["x"] for p in obj["position"]] for obj in scenario["objects"]]
            ).T
            expected_y = np.array(
                [[p["y"] for p in obj["position"]] for obj in scenario["objects"]]
            ).T
            expected_vx = np.array(
                [[v["x"] for v in obj["velocity"]] for obj in scenario["objects"]]
            ).T
            expected_vy = np.array(
                [[v["y"] for v in obj["velocity"]] for obj in scenario["objects"]]
            ).T
            expected_heading = np.array(
                [[h for h in obj["heading"]] for obj in scenario["objects"]]
            ).T

            runtime = DriveRuntime(RUNTIME_LIBRARY)
            handle = runtime.create_teacher_replay(
                output,
                map_id=0,
                agents=len(scenario["objects"]),
                episode_length=scenario["metadata"]["frame_count"],
            )
            try:
                # Deliberately extreme bins demonstrate that actions are ignored.
                runtime.set_actions(
                    handle, np.full((len(scenario["objects"]), 2), 256.0)
                )
                mean_x, mean_y = runtime.mean_xy(handle)
                max_position_error = 0.0
                max_velocity_error = 0.0
                max_heading_error = 0.0
                for frame in range(scenario["metadata"]["frame_count"]):
                    if frame:
                        runtime.lib.pf_drive_step(handle)
                    state = runtime.states(handle)
                    position_error = np.hypot(
                        state[:, 0] + mean_x - expected_x[frame],
                        state[:, 1] + mean_y - expected_y[frame],
                    )
                    velocity_error = np.hypot(
                        state[:, 3] - expected_vx[frame],
                        state[:, 4] - expected_vy[frame],
                    )
                    heading_error = np.abs(
                        np.angle(
                            np.exp(1j * (state[:, 2] - expected_heading[frame]))
                        )
                    )
                    max_position_error = max(
                        max_position_error, float(position_error.max())
                    )
                    max_velocity_error = max(
                        max_velocity_error, float(velocity_error.max())
                    )
                    max_heading_error = max(
                        max_heading_error, float(heading_error.max())
                    )

                self.assertLess(max_position_error, 1.0e-4)
                self.assertLess(max_velocity_error, 1.0e-4)
                self.assertLess(max_heading_error, 1.0e-5)

                # The frame after the final endpoint starts the same log again.
                runtime.lib.pf_drive_step(handle)
                reset = runtime.states(handle)
                np.testing.assert_allclose(
                    reset[:, 0] + mean_x, expected_x[0], atol=1.0e-4
                )
                np.testing.assert_allclose(
                    reset[:, 1] + mean_y, expected_y[0], atol=1.0e-4
                )
            finally:
                runtime.lib.pf_close(handle)


if __name__ == "__main__":
    unittest.main()

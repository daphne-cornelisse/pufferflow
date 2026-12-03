"""Focused checks for reusable synthetic ring-road experiments."""

from dataclasses import replace
import unittest

import numpy as np

from eval.macro_metrics.speed_field import SpeedField, velocity_error
from eval.macro_metrics.temporal_psd import compare_position_temporal_psd
from eval.macro_metrics.time_alignment import align_speed_fields
from eval.macro_metrics.welch_coherence import compare_localized_welch_coherence
from eval.ringroad.legacy_metrics import (
    legacy_2d_coherence_distance,
    legacy_2d_log_psd_distance,
)
from eval.ringroad.simulation import (
    RingRoadConfig,
    default_variants,
    reverse_wave_direction,
    simulate_ring_road,
)


class RingRoadSimulationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = RingRoadConfig(
            circumference_m=400.0,
            vehicle_count=20,
            integration_step_s=0.05,
            burn_in_s=5.0,
            duration_s=64.0,
            sample_interval_s=1.0,
            spatial_bins=8,
        )
        cls.result = simulate_ring_road(cls.config)

    def test_output_shape_and_units(self):
        self.assertEqual(self.result.speed_mps.shape, (8, 64))
        self.assertEqual(self.result.trajectory_position_m.shape, (641, 20))
        self.assertEqual(self.result.trajectory_speed_mps.shape, (641, 20))
        np.testing.assert_allclose(self.result.time_s, np.arange(64.0))
        np.testing.assert_allclose(
            self.result.trajectory_time_s, np.arange(641, dtype=float) * 0.1
        )
        np.testing.assert_allclose(
            self.result.position_m, np.arange(8, dtype=float) * 50.0
        )
        self.assertGreaterEqual(float(self.result.speed_mps.min()), 0.0)
        self.assertLessEqual(
            float(self.result.speed_mps.max()), self.config.maximum_speed_mps
        )
        self.assertGreaterEqual(float(self.result.trajectory_position_m.min()), 0.0)
        self.assertLess(
            float(self.result.trajectory_position_m.max()),
            self.config.circumference_m,
        )
        np.testing.assert_allclose(self.result.speed_kmh, self.result.speed_mps * 3.6)

    def test_simulation_is_deterministic(self):
        repeated = simulate_ring_road(self.config)
        np.testing.assert_array_equal(repeated.speed_mps, self.result.speed_mps)
        np.testing.assert_array_equal(
            repeated.trajectory_position_m, self.result.trajectory_position_m
        )
        np.testing.assert_array_equal(
            repeated.trajectory_speed_mps, self.result.trajectory_speed_mps
        )

    def test_zero_perturbation_produces_no_spatial_wave(self):
        no_wave_config = next(
            variant.config
            for variant in default_variants()
            if variant.key == "no_wave"
        )
        no_wave = simulate_ring_road(
            replace(
                no_wave_config,
                circumference_m=self.config.circumference_m,
                vehicle_count=self.config.vehicle_count,
                integration_step_s=self.config.integration_step_s,
                burn_in_s=self.config.burn_in_s,
                duration_s=self.config.duration_s,
                spatial_bins=self.config.spatial_bins,
            )
        )
        np.testing.assert_allclose(
            no_wave.speed_mps,
            np.broadcast_to(no_wave.speed_mps[:1], no_wave.speed_mps.shape),
            rtol=0.0,
            atol=1.0e-10,
        )

    def test_counter_wave_is_an_exact_periodic_reflection(self):
        reflected = reverse_wave_direction(self.result)
        expected = np.roll(np.flip(self.result.speed_mps, axis=0), 1, axis=0)
        np.testing.assert_array_equal(reflected.speed_mps, expected)
        restored = reverse_wave_direction(reflected)
        np.testing.assert_array_equal(restored.speed_mps, self.result.speed_mps)
        np.testing.assert_allclose(
            reflected.trajectory_position_m,
            (-self.result.trajectory_position_m) % self.config.circumference_m,
        )

    def test_all_identity_scores(self):
        counts = np.ones(self.result.speed_mps.shape)
        field = SpeedField(self.result.speed_mps, counts)
        velocity = velocity_error(field, field)
        self.assertAlmostEqual(velocity["mape_percent"], 0.0)
        self.assertAlmostEqual(velocity["stabilized_mape_percent"], 0.0)
        self.assertAlmostEqual(velocity["mae_mps"], 0.0)
        self.assertAlmostEqual(velocity["rmse_mps"], 0.0)
        self.assertAlmostEqual(velocity["bias_mps"], 0.0)
        self.assertEqual(velocity["support_recall"], 1.0)
        self.assertEqual(velocity["support_precision"], 1.0)

        alignment = align_speed_fields(self.result.speed_mps, self.result.speed_mps)
        self.assertEqual(alignment.best_lag_bins, 0)
        self.assertAlmostEqual(alignment.symmetric_deficit_error_percent, 0.0)

        temporal_psd = compare_position_temporal_psd(
            self.result.speed_mps, self.result.speed_mps
        )
        self.assertAlmostEqual(temporal_psd.log_psd_mae_db, 0.0)
        self.assertAlmostEqual(temporal_psd.log_psd_rmse_db, 0.0)
        self.assertAlmostEqual(temporal_psd.spectral_cosine_similarity, 1.0)
        self.assertAlmostEqual(temporal_psd.wave_band_power_ratio, 1.0)

        coherence = compare_localized_welch_coherence(
            self.result.speed_mps,
            self.result.speed_mps,
            spatial_window_bins=6,
            spatial_step_bins=2,
        )
        self.assertAlmostEqual(coherence.coherence_distance, 0.0)
        self.assertAlmostEqual(coherence.weighted_coherence, 1.0)
        self.assertAlmostEqual(coherence.gt_wave_power_coverage, 1.0)

        self.assertAlmostEqual(
            legacy_2d_log_psd_distance(
                self.result.speed_kmh, self.result.speed_kmh
            ),
            0.0,
        )
        self.assertAlmostEqual(
            legacy_2d_coherence_distance(
                self.result.speed_kmh, self.result.speed_kmh
            ),
            0.0,
        )

    def test_known_integer_time_lag_is_recovered(self):
        positions = np.arange(8, dtype=np.float64)[:, None]
        times = np.arange(64, dtype=np.float64)[None, :]
        free_flow = 25.0
        deficit = 10.0 * np.exp(
            -0.5 * np.square((positions - (1.5 + times / 16.0)) / 0.7)
        )
        reference = free_flow - deficit
        delayed = np.full_like(reference, free_flow)
        delayed[:, 3:] = reference[:, :-3]
        alignment = align_speed_fields(
            reference, delayed, max_lag_seconds=8.0
        )
        self.assertEqual(alignment.best_lag_bins, 3)
        self.assertGreater(alignment.deficit_cosine_similarity, 0.999999)
        self.assertLess(alignment.symmetric_deficit_error_percent, 1.0e-10)


if __name__ == "__main__":
    unittest.main()

import unittest

from gear_sonic.tactile_3d.heat_style import HeatStyle


class HeatStyleTests(unittest.TestCase):
    def test_noise_floor_and_saturation(self) -> None:
        style = HeatStyle()
        self.assertFalse(style.active(0))
        self.assertEqual(style.level(0), 0.0)
        self.assertTrue(style.active(1))
        self.assertLess(style.level(1), style.level(16))
        self.assertLess(style.level(16), style.level(64))
        self.assertEqual(style.level(64), 1.0)
        self.assertEqual(style.level(255), 1.0)

    def test_low_contact_is_visible_and_distinct(self) -> None:
        style = HeatStyle()
        low = style.color(1)
        self.assertGreater(max(low), 0.2)
        self.assertNotEqual(low, style.color(64))

    def test_calibrated_noise_floor_is_optional(self) -> None:
        style = HeatStyle(noise_floor=2)
        self.assertFalse(style.active(2))
        self.assertTrue(style.active(3))

    def test_invalid_style_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            HeatStyle(noise_floor=float("nan"))
        with self.assertRaises(ValueError):
            HeatStyle(noise_floor=64, saturation=64)

    def test_debug_vmax_remains_monotonic(self) -> None:
        style = HeatStyle()
        self.assertLess(style.level(3, vmax=32), style.level(12, vmax=32))
        self.assertLess(style.level(12, vmax=32), style.level(32, vmax=32))


if __name__ == "__main__":
    unittest.main()

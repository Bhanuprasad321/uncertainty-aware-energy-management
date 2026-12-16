import math
import unittest
from dataclasses import replace

from src.battery import Battery, BatteryConfig


class TestBattery(unittest.TestCase):
    def setUp(self):
        self.config = BatteryConfig()
        self.battery = Battery(self.config)

    def test_initial_state(self):
        self.assertAlmostEqual(self.battery.energy_kwh, 10)
        self.assertAlmostEqual(self.battery.soc, 0.5)

    def test_charging_efficiency(self):
        r = self.battery.step(5)
        self.assertAlmostEqual(r.energy_after_kwh, 14.75)
        self.assertAlmostEqual(r.loss_kwh, 0.25)

    def test_discharging_efficiency(self):
        r = self.battery.step(-5)
        self.assertAlmostEqual(r.energy_after_kwh, 10 - 5 / 0.95)
        self.assertAlmostEqual(r.discharge_kw, 5)
        self.assertAlmostEqual(r.loss_kwh, 5 / 0.95 - 5)

    def test_power_limits(self):
        self.assertAlmostEqual(self.battery.step(100).charge_kw, 5)
        self.battery.reset()
        self.assertAlmostEqual(self.battery.step(-100).discharge_kw, 5)

    def test_maximum_soc(self):
        self.battery.step(5)
        r = self.battery.step(5)
        self.assertAlmostEqual(r.charge_kw, 3.25 / 0.95)
        self.assertAlmostEqual(r.soc, 0.9)
        self.assertAlmostEqual(self.battery.step(5).charge_kw, 0)

    def test_minimum_soc(self):
        self.battery.step(-5)
        r = self.battery.step(-5)
        self.assertAlmostEqual(r.discharge_kw, 0.7)
        self.assertAlmostEqual(r.soc, 0.2)
        self.assertAlmostEqual(self.battery.step(-5).discharge_kw, 0)

    def test_idle_and_reset(self):
        r = self.battery.step(0)
        self.assertEqual(r.energy_before_kwh, r.energy_after_kwh)
        self.assertEqual(r.loss_kwh, 0)
        self.battery.step(5)
        self.battery.reset()
        self.assertAlmostEqual(self.battery.soc, 0.5)

    def test_half_hour(self):
        r = self.battery.step(5, dt_hours=0.5)
        self.assertAlmostEqual(r.energy_after_kwh, 12.375)

    def test_configurable_capacity(self):
        battery = Battery(replace(self.config, capacity_kwh=30))
        self.assertAlmostEqual(battery.energy_kwh, 15)
        self.assertAlmostEqual(battery.max_energy_kwh, 27)

    def test_invalid_inputs(self):
        for updates in [{"capacity_kwh": 0}, {"initial_soc": 0.99},
                        {"min_soc": 0.95}, {"charge_efficiency": 0},
                        {"max_charge_kw": -1}, {"capacity_kwh": math.nan}]:
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                replace(self.config, **updates)
        for command, dt in [(math.nan, 1), (1, 0), (1, -1), (1, math.inf)]:
            with self.subTest(command=command, dt=dt), self.assertRaises(ValueError):
                self.battery.step(command, dt)

    def test_energy_conservation(self):
        for command, dt in [(5, 1), (100, 2), (0, 1), (-3, 0.5), (-100, 4)]:
            r = self.battery.step(command, dt)
            self.assertAlmostEqual(r.energy_before_kwh + r.charge_kw * dt,
                                   r.energy_after_kwh + r.discharge_kw * dt + r.loss_kwh)
            self.assertFalse(r.charge_kw > 0 and r.discharge_kw > 0)
            self.assertGreaterEqual(r.soc, self.config.min_soc - 1e-12)
            self.assertLessEqual(r.soc, self.config.max_soc + 1e-12)


if __name__ == "__main__":
    unittest.main()

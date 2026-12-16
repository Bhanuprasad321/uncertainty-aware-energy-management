import math
import random
import unittest
from dataclasses import replace

from src.battery import Battery, BatteryConfig
from src.energy_system import EnergySystem


class TestEnergySystem(unittest.TestCase):
    def setUp(self):
        self.config = BatteryConfig()
        self.system = EnergySystem(Battery(self.config))

    def assert_balanced(self, r):
        self.assertAlmostEqual(r.power_balance_error_kw, 0)
        self.assertAlmostEqual(r.energy_balance_error_kwh, 0)
        self.assertAlmostEqual(r.solar_kw, r.solar_to_load_kw +
                               r.solar_to_battery_kw + r.curtailed_solar_kw)
        self.assertAlmostEqual(r.load_kw, r.solar_to_load_kw +
                               r.grid_to_load_kw + r.discharge_kw)
        self.assertAlmostEqual(r.charge_kw, r.solar_to_battery_kw + r.grid_to_battery_kw)
        self.assertAlmostEqual(r.grid_import_kw, r.grid_to_load_kw + r.grid_to_battery_kw)
        for v in (r.grid_import_kw, r.curtailed_solar_kw, r.grid_to_load_kw,
                  r.grid_to_battery_kw, r.charge_kw, r.discharge_kw):
            self.assertGreaterEqual(v, -1e-12)
        self.assertFalse(r.charge_kw > 0 and r.discharge_kw > 0)

    def test_solar_meets_load(self):
        r = self.system.step(3, 3, 7)
        self.assertAlmostEqual(r.solar_to_load_kw, 3)
        self.assertAlmostEqual(r.grid_import_kw, 0)
        self.assertAlmostEqual(r.curtailed_solar_kw, 0)
        self.assert_balanced(r)

    def test_grid_supplies_deficit(self):
        r = self.system.step(2, 5, 7)
        self.assertAlmostEqual(r.grid_import_kw, 3)
        self.assertAlmostEqual(r.cost_inr, 21)
        self.assert_balanced(r)

    def test_surplus_charges_battery(self):
        r = self.system.step(6, 2, 7, 4)
        self.assertAlmostEqual(r.solar_to_battery_kw, 4)
        self.assertAlmostEqual(r.grid_import_kw, 0)
        self.assertAlmostEqual(r.battery_energy_after_kwh, 13.8)
        self.assert_balanced(r)

    def test_grid_charging(self):
        r = self.system.step(0, 2, 4.5, 5)
        self.assertAlmostEqual(r.grid_to_load_kw, 2)
        self.assertAlmostEqual(r.grid_to_battery_kw, 5)
        self.assertAlmostEqual(r.grid_import_kw, 7)
        self.assertAlmostEqual(r.cost_inr, 31.5)
        self.assert_balanced(r)

    def test_mixed_solar_and_grid_charging(self):
        r = self.system.step(5, 3, 7, 5)
        self.assertAlmostEqual(r.solar_to_battery_kw, 2)
        self.assertAlmostEqual(r.grid_to_battery_kw, 3)
        self.assertAlmostEqual(r.grid_import_kw, 3)
        self.assert_balanced(r)

    def test_full_battery_curtailment(self):
        system = EnergySystem(Battery(replace(self.config, initial_soc=0.9)))
        r = system.step(6, 2, 7, 5)
        self.assertAlmostEqual(r.charge_kw, 0)
        self.assertAlmostEqual(r.curtailed_solar_kw, 4)
        self.assertAlmostEqual(r.grid_import_kw, 0)
        self.assert_balanced(r)

    def test_discharge_reduces_import(self):
        r = self.system.step(0, 7, 10.5, -5)
        self.assertAlmostEqual(r.discharge_kw, 5)
        self.assertAlmostEqual(r.grid_import_kw, 2)
        self.assertAlmostEqual(r.cost_inr, 21)
        self.assert_balanced(r)

    def test_discharge_limited_by_net_load(self):
        r = self.system.step(1, 3, 7, -5)
        self.assertAlmostEqual(r.requested_battery_kw, -5)
        self.assertAlmostEqual(r.discharge_kw, 2)
        self.assertAlmostEqual(r.grid_import_kw, 0)
        self.assertAlmostEqual(r.battery_energy_after_kwh, 10 - 2 / 0.95)
        self.assert_balanced(r)

    def test_no_discharge_with_solar_surplus(self):
        r = self.system.step(5, 2, 7, -5)
        self.assertAlmostEqual(r.discharge_kw, 0)
        self.assertAlmostEqual(r.battery_energy_after_kwh, 10)
        self.assertAlmostEqual(r.curtailed_solar_kw, 3)
        self.assert_balanced(r)

    def test_empty_battery_grid_fallback(self):
        system = EnergySystem(Battery(replace(self.config, initial_soc=0.2)))
        r = system.step(0, 6, 10.5, -5)
        self.assertAlmostEqual(r.discharge_kw, 0)
        self.assertAlmostEqual(r.grid_import_kw, 6)
        self.assert_balanced(r)

    def test_no_battery(self):
        system = EnergySystem()
        for solar, load in [(2, 5), (5, 2)]:
            r = system.step(solar, load, 7)
            self.assertIsNone(r.soc)
            self.assertAlmostEqual(r.grid_import_kw, max(0, load - solar))
            self.assertAlmostEqual(r.curtailed_solar_kw, max(0, solar - load))
            self.assert_balanced(r)
        with self.assertRaises(ValueError):
            system.step(0, 1, 7, 1)

    def test_half_hour_cost(self):
        r = self.system.step(0, 2, 7, 0, dt_hours=0.5)
        self.assertAlmostEqual(r.grid_import_kwh, 1)
        self.assertAlmostEqual(r.cost_inr, 7)
        self.assert_balanced(r)

    def test_invalid_inputs_leave_battery_unchanged(self):
        for args in [(-1, 2, 7), (1, -2, 7), (1, 2, -7),
                     (math.nan, 2, 7), (1, 2, math.inf),
                     (1, 2, 7, math.nan), (1, 2, 7, 0, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.system.step(*args)
            self.assertAlmostEqual(self.system.battery.energy_kwh, 10)

    def test_random_sequence_and_reset(self):
        rng = random.Random(42)
        for _ in range(500):
            r = self.system.step(rng.uniform(0, 7), rng.uniform(0, 17),
                                 rng.choice([4.5, 7, 10.5]),
                                 rng.uniform(-10, 10), rng.choice([0.5, 1]))
            self.assert_balanced(r)
            self.assertGreaterEqual(r.soc, 0.2 - 1e-12)
            self.assertLessEqual(r.soc, 0.9 + 1e-12)
        self.system.reset()
        self.assertAlmostEqual(self.system.battery.energy_kwh, 10)


if __name__ == "__main__":
    unittest.main()

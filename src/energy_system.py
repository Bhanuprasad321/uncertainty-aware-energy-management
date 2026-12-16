"""Single-bus, grid-connected energy system with no grid export."""
from dataclasses import dataclass
import math
from pathlib import Path

from src.battery import Battery, BatteryConfig


@dataclass(frozen=True)
class EnergyStep:
    solar_kw: float
    load_kw: float
    tariff_inr_kwh: float
    dt_hours: float
    requested_battery_kw: float
    solar_to_load_kw: float
    solar_to_battery_kw: float
    grid_to_load_kw: float
    grid_to_battery_kw: float
    charge_kw: float
    discharge_kw: float
    grid_import_kw: float
    curtailed_solar_kw: float
    battery_energy_before_kwh: float
    battery_energy_after_kwh: float
    soc: float | None
    battery_loss_kwh: float
    grid_import_kwh: float
    curtailed_solar_kwh: float
    cost_inr: float

    @property
    def power_balance_error_kw(self):
        supplied = self.solar_kw + self.grid_import_kw + self.discharge_kw
        consumed = self.load_kw + self.charge_kw + self.curtailed_solar_kw
        return supplied - consumed

    @property
    def energy_balance_error_kwh(self):
        incoming = ((self.solar_kw + self.grid_import_kw) * self.dt_hours
                    + self.battery_energy_before_kwh)
        outgoing = ((self.load_kw + self.curtailed_solar_kw) * self.dt_hours
                    + self.battery_energy_after_kwh + self.battery_loss_kwh)
        return incoming - outgoing


class EnergySystem:
    def __init__(self, battery: Battery | None = None):
        self.battery = battery

    def reset(self):
        if self.battery is not None:
            self.battery.reset()

    def step(self, solar_kw: float, load_kw: float, tariff_inr_kwh: float,
             requested_battery_kw: float = 0.0,
             dt_hours: float = 1.0) -> EnergyStep:
        """Advance one interval. Positive battery request charges, negative discharges.

        Solar serves load first. Grid charging is allowed; battery discharge
        is limited to net load. No export; surplus PV may be curtailed.
        Powers are external energy-bus powers, not internal battery powers.
        """
        for name, value in (
            ("Solar power", solar_kw),
            ("Building load", load_kw),
            ("Tariff", tariff_inr_kwh),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not math.isfinite(requested_battery_kw):
            raise ValueError("Requested battery power must be finite")
        if not math.isfinite(dt_hours) or dt_hours <= 0:
            raise ValueError("Time interval must be finite and positive")

        solar_to_load = min(solar_kw, load_kw)
        surplus = solar_kw - solar_to_load
        deficit = load_kw - solar_to_load

        if self.battery is None:
            if requested_battery_kw != 0:
                raise ValueError("Cannot request battery power without a battery")
            charge = discharge = before = after = loss = 0.0
            soc = None
        else:
            # A no-export system must not discharge more than net demand.
            # Apply this restriction BEFORE updating the battery state.
            allowed_request = max(requested_battery_kw, -deficit)
            result = self.battery.step(allowed_request, dt_hours)
            charge = result.charge_kw
            discharge = result.discharge_kw
            before = result.energy_before_kwh
            after = result.energy_after_kwh
            soc = result.soc
            loss = result.loss_kwh

        # Attribute battery charging to available solar first.
        solar_to_battery = min(surplus, charge)
        grid_to_battery = charge - solar_to_battery
        grid_to_load = deficit - discharge
        grid_import = grid_to_load + grid_to_battery
        curtailed = surplus - solar_to_battery
        grid_energy = grid_import * dt_hours
        cost = grid_energy * tariff_inr_kwh

        return EnergyStep(
            solar_kw=solar_kw,
            load_kw=load_kw,
            tariff_inr_kwh=tariff_inr_kwh,
            dt_hours=dt_hours,
            requested_battery_kw=requested_battery_kw,
            solar_to_load_kw=solar_to_load,
            solar_to_battery_kw=solar_to_battery,
            grid_to_load_kw=grid_to_load,
            grid_to_battery_kw=grid_to_battery,
            charge_kw=charge,
            discharge_kw=discharge,
            grid_import_kw=grid_import,
            curtailed_solar_kw=curtailed,
            battery_energy_before_kwh=before,
            battery_energy_after_kwh=after,
            soc=soc,
            battery_loss_kwh=loss,
            grid_import_kwh=grid_energy,
            curtailed_solar_kwh=curtailed * dt_hours,
            cost_inr=cost,
        )


def main():
    config_path = Path(__file__).resolve().parents[1] / "config" / "battery.json"
    system = EnergySystem(Battery(BatteryConfig.from_json(config_path)))

    # Manually supplied commands; no automatic control policy yet.
    cases = [
        ("Night: grid charging", 0, 2, 4.5, 5),
        ("Day: solar charging", 6, 2, 7, 4),
        ("Day: full battery", 5, 1, 7, 4),
        ("Evening: discharge", 0, 7, 10.5, -5),
        ("Evening: small load", 0, 2, 10.5, -5),
        ("Night: idle", 0, 3, 7, 0),
    ]

    print("ENERGY SYSTEM DEMONSTRATION")
    print("All intervals are one hour. Commands are manual.")
    print(f"{'Scenario':<25} {'PV':>5} {'Load':>5} {'Charge':>7} "
          f"{'Disch.':>7} {'Grid':>6} {'Curtail':>8} {'SOC':>7} {'Cost':>8}")
    total_cost = 0.0
    total_grid = 0.0
    for name, solar, load, tariff, command in cases:
        r = system.step(solar, load, tariff, command)
        print(f"{name:<25} {solar:5.1f} {load:5.1f} {r.charge_kw:7.3f} "
              f"{r.discharge_kw:7.3f} {r.grid_import_kw:6.3f} "
              f"{r.curtailed_solar_kw:8.3f} {r.soc:7.1%} {r.cost_inr:8.2f}")
        if abs(r.power_balance_error_kw) > 1e-9:
            raise RuntimeError("Power balance violated")
        if abs(r.energy_balance_error_kwh) > 1e-9:
            raise RuntimeError("Energy balance violated")
        total_cost += r.cost_inr
        total_grid += r.grid_import_kwh

    print(f"Total grid energy: {total_grid:.3f} kWh")
    print(f"Total electricity cost: INR {total_cost:.2f}")
    print("All power and energy balance checks passed.")


if __name__ == "__main__":
    main()

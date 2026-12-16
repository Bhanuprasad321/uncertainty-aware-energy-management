import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BatteryConfig:
    capacity_kwh: float = 20.0
    max_charge_kw: float = 5.0
    max_discharge_kw: float = 5.0
    min_soc: float = 0.20
    max_soc: float = 0.90
    initial_soc: float = 0.50
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95

    def __post_init__(self):
        for name, value in vars(self).items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.capacity_kwh <= 0:
            raise ValueError("Capacity must be positive")
        if min(self.max_charge_kw, self.max_discharge_kw) < 0:
            raise ValueError("Power limits must be non-negative")
        if not 0 <= self.min_soc < self.max_soc <= 1:
            raise ValueError("Invalid SOC limits")
        if not self.min_soc <= self.initial_soc <= self.max_soc:
            raise ValueError("Initial SOC is outside limits")
        if not (0 < self.charge_efficiency <= 1 and 0 < self.discharge_efficiency <= 1):
            raise ValueError("Efficiencies must be in (0, 1]")

    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf-8") as file:
            return cls(**json.load(file))


@dataclass(frozen=True)
class BatteryStep:
    requested_kw: float
    charge_kw: float
    discharge_kw: float
    energy_before_kwh: float
    energy_after_kwh: float
    soc: float
    loss_kwh: float


class Battery:
    def __init__(self, config: BatteryConfig):
        self.config = config
        self.reset()

    @property
    def min_energy_kwh(self):
        return self.config.capacity_kwh * self.config.min_soc

    @property
    def max_energy_kwh(self):
        return self.config.capacity_kwh * self.config.max_soc

    @property
    def energy_kwh(self):
        return self._energy_kwh

    @property
    def soc(self):
        return self.energy_kwh / self.config.capacity_kwh

    def reset(self):
        self._energy_kwh = self.config.capacity_kwh * self.config.initial_soc

    def step(self, requested_kw: float, dt_hours: float = 1.0) -> BatteryStep:
        """Positive power charges; negative power discharges; zero idles.

        Power is measured on the external energy-bus side of the battery.
        """
        if not math.isfinite(requested_kw):
            raise ValueError("Requested power must be finite")
        if not math.isfinite(dt_hours) or dt_hours <= 0:
            raise ValueError("Time interval must be finite and positive")

        c = self.config
        before = self.energy_kwh
        charge_kw = 0.0
        discharge_kw = 0.0

        if requested_kw > 0:
            headroom = max(0.0, self.max_energy_kwh - before)
            soc_limit = headroom / (c.charge_efficiency * dt_hours)
            charge_kw = min(requested_kw, c.max_charge_kw, soc_limit)
        elif requested_kw < 0:
            available = max(0.0, before - self.min_energy_kwh)
            soc_limit = available * c.discharge_efficiency / dt_hours
            discharge_kw = min(-requested_kw, c.max_discharge_kw, soc_limit)

        energy_in = charge_kw * dt_hours
        energy_out = discharge_kw * dt_hours
        stored = energy_in * c.charge_efficiency
        removed = energy_out / c.discharge_efficiency
        after = before + stored - removed

        # Guard against tiny floating-point boundary errors.
        self._energy_kwh = min(self.max_energy_kwh, max(self.min_energy_kwh, after))
        loss = (energy_in - stored) + (removed - energy_out)

        return BatteryStep(requested_kw, charge_kw, discharge_kw,
                           before, self.energy_kwh, self.soc, loss)


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "config" / "battery.json"
    battery = Battery(BatteryConfig.from_json(path))
    print(f"Initial energy: {battery.energy_kwh:.4f} kWh; SOC: {battery.soc:.2%}")
    for command in [5, 5, 0, -5, -5, -5]:
        result = battery.step(command)
        print(f"Request: {command:+.1f} kW | Charge: {result.charge_kw:.4f} | "
              f"Discharge: {result.discharge_kw:.4f} | Energy: {result.energy_after_kwh:.4f} kWh | "
              f"SOC: {result.soc:.2%} | Loss: {result.loss_kwh:.4f} kWh")

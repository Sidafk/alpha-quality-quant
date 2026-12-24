"""Cost of trading Indian equities for delivery, as a fraction of traded value."""
from dataclasses import dataclass

GST = 0.18


@dataclass(frozen=True)
class Costs:
    stt: float = 0.001               # securities transaction tax, both sides
    stamp: float = 0.00015           # buyer only
    exchange: float = 0.0000297      # NSE transaction charge
    sebi: float = 0.000001
    brokerage: float = 0.0           # zero at the large discount brokers
    dp_charge: float = 15.34         # rupees per stock sold, including GST
    half_spread: float = 0.0005
    impact: float = 1.0              # daily volatilities paid at 100% participation

    @property
    def buy(self):
        return self.stt + self.stamp + self._taxed() + self.half_spread

    @property
    def sell(self):
        return self.stt + self._taxed() + self.half_spread

    def _taxed(self):
        return (self.exchange + self.sebi + self.brokerage) * (1 + GST)


FREE = Costs(0, 0, 0, 0, 0, 0, 0, 0)

"""How much does keeping more cash affect the frozen rule? No selection or training."""

import numpy as np
from arena import BASE, DEV, HOLD, LAST, OUT, Tape, dates, index, returns, savecsv
from candidate import selected
from judge import run, months, sliding


def main():
    tape = Tape()
    weights = selected(tape)
    equal = np.full_like(weights, 0.5)
    rows = []
    for label, start, stop in [
        ("extended", index("2019-01-01"), LAST),
        ("earlier", index("2019-01-01"), DEV),
        ("early", DEV, HOLD),
        ("full", DEV, LAST),
        ("late", HOLD, LAST),
    ]:
        starts = months(tape, start, stop)
        _, years, _, _, days = dates(start, stop)
        for stress in (False, True):
            period_hold = sliding(tape, equal, starts, stress)
            account_hold = run(tape, equal, start, stop, stress)[1]
            for name, exposure in [
                ("50/50 hold", equal),
                ("BTC hold", np.tile([1.0, 0.0], (LAST, 1))),
                ("ETH hold", np.tile([0.0, 1.0], (LAST, 1))),
                *(
                    (f"target x {cap:.0%}", weights * cap)
                    for cap in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
                ),
            ]:
                loss, account, state = run(tape, exposure, start, stop, stress)
                periods = sliding(tape, exposure, starts, stress)
                rows.append(
                    dict(
                        period=label,
                        costs="stress" if stress else "base",
                        rule=name,
                        ending_usdt=account[-1],
                        annualised=(account[-1] / BASE) ** (365.25 / len(days)) - 1,
                        max_drawdown=loss,
                        fills=int(state[6]),
                        fees_usdt=state[4],
                        years_ahead=int(
                            (
                                returns(account, years) > returns(account_hold, years)
                            ).sum()
                        ),
                        total_years=len(years),
                        windows_ahead=int((periods > period_hold).sum()),
                        total_windows=len(starts),
                        worst_window=periods.min(),
                    )
                )
    assert len(rows) == 90
    savecsv(OUT / "exposure.csv", rows)


if __name__ == "__main__":
    main()

# Portfolio

::: quant_core.portfolio
    options:
      show_root_heading: false
      show_source: false
      members_order: source

## Scenario loss and optimization

Use equal-probability, single-period asset returns in decimal units. A
four-scenario sample at 62.5% confidence has 1.5 observations in the
tail. For losses of 10%, 4%, 4% and −50%, the fractional-tail mean is
8%. Including every observation tied at the threshold instead yields
6%. Use the former for comparing a solver objective to realized weights.

```python
import numpy as np
from quant_core.portfolio import minimum_cvar_weights
from quant_core.risk import scenario_expected_shortfall

scenarios = np.array([[-0.10, 0.0], [0.0, -0.20], [0.10, 0.20]])
solution = minimum_cvar_weights(scenarios, level=0.9)
risk = scenario_expected_shortfall(scenarios @ solution.weights, level=0.9)
np.testing.assert_allclose(solution.weights, [2/3, 1/3], atol=1e-6)
np.testing.assert_allclose(solution.objective_value, risk, atol=1e-8)
```

Only optimization requires the solver extra. For holding comparisons, include
cash explicitly, align both portfolios to the same observation instant and
aggregate duplicate labels first. A shared cash position contributes to
overlap. Take care when comparing partial sleeves.

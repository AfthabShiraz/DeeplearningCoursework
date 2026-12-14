# Document engineering assumptions before running. Power is in watts.
ENERGY = dict(
    watts=None,
    pue=1.0,
    intensity=None,
    source=None,
    ram_gb=None,
    method="engineering estimate",
    assumptions=None,
)
# Supply lower and upper multipliers on effective power, plus intensity bounds.
ENERGY.update(power_low=None, power_high=None, intensity_low=None, intensity_high=None)

# Fill these if automatic device detection reports only the architecture.
ENERGY.update(cpu_model=None, mps_model=None)

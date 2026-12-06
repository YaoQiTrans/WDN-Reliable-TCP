"""Parameter values for the KY 2 all-site sensitivity curves."""
FAILURE_PROBABILITIES = (.02, .05, .08, .10, .11, .15)
RELIABILITY_TARGETS = (.85, .89, .90, .91, .95, .97, .985, .99)
RELIABILITY_SETTINGS = ([(p, .90) for p in FAILURE_PROBABILITIES]
                        + [(.10, rho) for rho in RELIABILITY_TARGETS if rho != .90])

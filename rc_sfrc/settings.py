"""Public target selection and figure style; locked RC source selection is separate."""
TARGET_FAMILIES = ("XGB", "RF", "GBT")
DEFAULT_TARGET_FAMILY = TARGET_FAMILIES[0]
# Consistent learner colors for publication figures.
TARGET_COLORS = {"XGB": "#008F7A", "RF": "#77869B", "GBT": "#A39785"}
TARGET_MARKERS = {"XGB": "D", "RF": "s", "GBT": "^"}

from numbers import Real

from sklearn.feature_selection import SelectFwe as _SelectFwe
from sklearn.utils._param_validation import Interval

class SelectFwe(_SelectFwe):
    """Wrapper around sklearn.feature_selection.SelectFwe that allows alpha > 1 (e.g. magic_sauce's alpha=60).

    SelectFwe keeps features with p < alpha / n_features (Bonferroni). That threshold bounds the expected number of
    false positives by alpha, so alpha > 1 is meaningful: alpha=60 lets through about 60 chance features at most,
    a loose prefilter before PCA. scikit-learn >= 1.2 limits alpha to [0, 1], reading it only as a family-wise
    error probability. All methods are inherited; only the parameter constraint on alpha is changed.
    """
    _parameter_constraints = {**_SelectFwe._parameter_constraints,
                              "alpha": [Interval(Real, 0, None, closed="left")]}

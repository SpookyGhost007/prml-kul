"""Pattern recognition system for the recognition of hand-drawn digits {0, 1, ..., 9}.

Authors
-------
Ondřej Beneš <Ondrej.Benes@student.lut.fi>
Vladislav Frolov <Vladislav.Frolov@student.lut.fi>
Matěj Neděla <Matej.Nedela@student.lut.fi>
"""

from pathlib import Path

import numpy as np

from src.classifier import Classifier
from src.preprocessing import preprocess_stroke

CLASSIFIER = Classifier.load(
    Path(__file__).resolve().parent / "src" / "classifier_parameters.npz"
)


def digit_classify(
    testdata: np.ndarray,
) -> int:
    """Classify a single hand-drawn digit.

    Parameters
    ----------
    testdata : np.ndarray of shape (N, 3)
        Single hand-drawn digit

    Returns
    -------
    int
        Recognized digit in {0, 1, ..., 9}

    Examples
    --------
    >>> import numpy as np
    >>> from digit_classify import digit_classify
    >>> digit_classify(np.loadtxt("stroke_3_0001.csv", delimiter=","))
    3
    """

    stroke = preprocess_stroke(testdata).reshape(1, -1)

    return int(CLASSIFIER.predict(stroke)[0])

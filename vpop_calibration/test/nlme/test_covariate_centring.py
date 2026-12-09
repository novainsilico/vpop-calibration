import warnings

import pandas as pd
import torch
from pandera.typing import DataFrame

from vpop_calibration.pynlme.data import ObsData
from vpop_calibration.pynlme.model import StatisticalModel
from vpop_calibration.pynlme.params import MixedEffectParameters
from vpop_calibration.structural_model.analytical import StructuralAnalytical


def uncentred_covariate_warnings(covariate_values: list[float]) -> list[str]:
    input_params = MixedEffectParameters.model_validate(
        {
            "random_effect_parameters": {
                "pdu_1": {
                    "initial_value": 3.0,
                    "initial_omega": 0.2,
                    "covariate_effects": {
                        "c": {"coef_name": "beta_c", "initial_value": 0.3}
                    },
                },
            },
            "error_model": {
                "out_1": {"error_type": "additive", "initial_variance": 0.5}
            },
        }
    )
    df = pd.DataFrame(
        [
            {
                "id": str(patient),
                "c": c,
                "output_name": "out_1",
                "time": time,
                "value": 1.0,
            }
            for patient, c in enumerate(covariate_values)
            for time in [0.0, 1.0]
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        StatisticalModel(
            structural_model=StructuralAnalytical(
                equations=lambda pdu_1, t: torch.ones_like(t),
                variable_names=["out_1"],
            ),
            dataset=ObsData(DataFrame(df)),
            input_params=input_params,
        )
    return [
        str(warning.message)
        for warning in caught
        if "is not centred" in str(warning.message)
    ]


def test_uncentred_covariate_raises_a_warning():
    messages = uncentred_covariate_warnings([0.8, 0.9, 1.0, 1.1, 1.2])
    assert len(messages) == 1
    assert "covariate c" in messages[0]
    assert "pdu_1" in messages[0]
    assert "beta_c" in messages[0]


def test_centred_covariate_raises_no_warning():
    assert uncentred_covariate_warnings([-0.2, -0.1, 0.0, 0.1, 0.2]) == []


def test_two_valued_covariate_raises_no_warning():
    assert uncentred_covariate_warnings([1.0, 1.0, 1.0, 0.0, 1.0]) == []

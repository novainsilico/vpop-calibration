from typing import NamedTuple
import torch
from pydantic import BaseModel, ConfigDict
import pandas as pd
from pandera.typing import DataFrame

from vpop_calibration.pynlme.schemas import ObsDataSchema
from vpop_calibration.config import device


class TensorIndexing(NamedTuple):
    index_values: torch.Tensor
    ref_values: list
    raw_values: pd.Series


def remap_single_index(
    input_index: torch.Tensor, mapping: dict[int, int]
) -> torch.Tensor:
    assert (
        input_index.dim() == 1
    ), f"Unexpected indexing tensor dimension {input_index.dim()}"
    new_index = torch.as_tensor(
        [mapping[int(i.item())] for i in input_index],
        device=input_index.device,
        dtype=input_index.dtype,
    )
    return new_index


def remap_indexed_values(
    source_index: TensorIndexing,
    dest_ref_values: list | None,
) -> TensorIndexing:
    if dest_ref_values is None:
        return source_index

    assert set(source_index.ref_values) <= set(
        dest_ref_values
    ), f"Incompatible indexing lists provided:\nSource: {source_index.ref_values}\nDestination: {dest_ref_values}"
    mapping = {
        i: dest_ref_values.index(val) for i, val in enumerate(source_index.ref_values)
    }
    new_index_values = remap_single_index(source_index.index_values, mapping)
    new_index = TensorIndexing(
        index_values=new_index_values,
        ref_values=dest_ref_values,
        raw_values=source_index.raw_values,
    )
    return new_index


class DataIndex(NamedTuple):
    """Utility class to store and manipulate tensor indexings"""

    # The field names correspond to actual column names in ObsData
    id: TensorIndexing
    output_name: TensorIndexing
    protocol_arm: TensorIndexing
    task: TensorIndexing
    time: TensorIndexing

    @classmethod
    def from_dataframe(cls, df: DataFrame[ObsDataSchema]) -> "DataIndex":
        """Instantiate an DataIndex from an observed dataframe."""
        indexes = []
        for field in cls._fields:
            raw_values = df[field]
            ref_values = raw_values.drop_duplicates().sort_values().tolist()
            indexed_values = torch.tensor(
                raw_values.apply(lambda x: ref_values.index(x)).values, device=device
            )
            indexes.append(
                TensorIndexing(
                    index_values=indexed_values,
                    ref_values=ref_values,
                    raw_values=raw_values,
                )
            )

        prediction_index = cls(*indexes)
        return prediction_index

    def remap_observation_index(
        self,
        new_patient_ids: list | None = None,
        new_output_names: list | None = None,
        new_protocol_arms: list | None = None,
        new_tasks: list | None = None,
        new_times: list | None = None,
    ) -> "DataIndex":
        """Given an existing indexing, remap to new (compatible) reference values."""
        replacement_map = [
            (self.id, new_patient_ids),
            (self.output_name, new_output_names),
            (self.protocol_arm, new_protocol_arms),
            (self.task, new_tasks),
            (self.time, new_times),
        ]
        new_obs_index = DataIndex(
            *tuple(map(lambda args: remap_indexed_values(*args), replacement_map))
        )
        return new_obs_index


class SurvivalOutputs(NamedTuple):
    log_hazard: str
    cumulative_hazard: str


class ObservationsDataSet(BaseModel):
    obs_index: DataIndex
    obs_values: torch.Tensor
    survival_outputs: SurvivalOutputs | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def to_pandas(
        self,
        prediction: torch.Tensor | None = None,
    ) -> pd.DataFrame:
        """Convert the observations to a long dataframe, one row per observation.
        Also adds the predictions to the dataframe, if any

        Args:
            prediction (torch.Tensor | None): Predictions @ (1, Y)
        """
        if prediction is not None:
            assert (
                prediction.dim() == 2
            ), f"prediction should have shape (1, Y) but got {prediction.dim()} dimensions instead"
            expected_shape = torch.Size([1, self.obs_values.shape[0]])
            assert (
                prediction.shape == expected_shape
            ), f"prediction should have shape (1, {expected_shape}) but got {prediction.shape} instead"

        id_col = self.obs_index.id.raw_values
        output_name_col = self.obs_index.output_name.raw_values
        protocol_arm_col = self.obs_index.protocol_arm.raw_values
        time_col = self.obs_index.time.raw_values
        value_col = self.obs_values.detach().cpu().numpy()
        df_long = pd.DataFrame(
            {
                "id": id_col,
                "output_name": output_name_col,
                "protocol_arm": protocol_arm_col,
                "time": time_col,
                "value": value_col,
            }
        )
        if prediction is not None:
            df_long["predicted_value"] = prediction.reshape(-1).detach().cpu().numpy()

        return df_long


def generate_survival_time_grid(dataset: ObservationsDataSet) -> DataIndex:
    if dataset.survival_outputs is None:
        raise ValueError(
            "Cannot generate a survival time grid: the dataset has no survival outputs."
        )
    patient_arms = dataset.to_pandas()[["id", "protocol_arm"]].drop_duplicates("id")
    grid_df = patient_arms.merge(
        pd.DataFrame({"time": dataset.obs_index.time.ref_values}), how="cross"
    )
    grid_df["output_name"] = dataset.survival_outputs.cumulative_hazard
    grid_df["value"] = 0.0
    grid_df = ObsDataSchema.validate(grid_df.sort_values(["id", "time"]))
    return DataIndex.from_dataframe(grid_df).remap_observation_index(
        new_patient_ids=dataset.obs_index.id.ref_values,
        new_output_names=dataset.obs_index.output_name.ref_values,
        new_protocol_arms=dataset.obs_index.protocol_arm.ref_values,
        new_tasks=dataset.obs_index.task.ref_values,
        new_times=dataset.obs_index.time.ref_values,
    )

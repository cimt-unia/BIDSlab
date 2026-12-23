"""
Perf extension models for BIDS perfusion MRI datasets.

This module implements Perf-specific classes.
"""

#  Copyright (c) 2026 by Tobias Noak
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import os
import pathlib
from collections.abc import MutableSequence, Sequence
from dataclasses import asdict
from typing import (
    TYPE_CHECKING,
    Any,
)
from warnings import warn

import pandas as pd

from bidslab.common.specs_misc import (
    Entity,
    Institution,
    Run,
)
from bidslab.extensions.mri.mri_common import (
    MRICommonMetadata,
    MRIHardware,
)
from bidslab.settings import get_settings_value
from bidslab.utils.dict_manipulation import clean_dict
from bidslab.utils.exceptions import (
    FieldEntryNotValidError,
)
from bidslab.utils.helpers import (
    append_path,
    get_files,
    get_higher_directories,
    get_json_files,
    get_next_entity_ids,
    load_nii_data,
    load_tsv_data,
    parse_json_sidecar,
    set_attr_from_dict,
    write_entities,
    write_json,
    write_nii,
)
from bidslab.utils.string_manipulation import to_snakecase

if TYPE_CHECKING:
    from bidslab.common import Datatype

PERF_SCHEMAS = {
    "hardware": {
        "manufacturer",
        "manufacturers_model_name",
        "device_serial_number",
        "station_name",
        "software_versions",
        "hardcopy_device_software_version",
        "magnetic_field_strength",
        "recieve_coil_name",
        "recieve_coil_active_elements",
        "number_recieve_coil_active_elements",
        "gradient_set_type",
        "mr_transmit_coil_sequence",
        "matrix_coil_mode",
        "coil_combination_method",
        "number_transmit_coil_active_elements",
        "table_position",
    },
    "institution": {
        "institution_name",
        "institution_address",
        "institutional_department_name",
    },
}

# TODO how to handle asllabeling?


class PerfData(MRICommonMetadata):
    """
    Represent an ASL perfusion data object to handle the (meta)data.

    Parameters
    ----------
    part : PerfPart
        Top level part entity.
    file_ending : str
        Ending/Type of the data files (eg. `T1w`).
    **kwargs : Any
        Optional inherited description metadata.

    See Also
    --------
    :py:class:`PerfPart`
        Parent part object.
    """

    def __init__(self, part: "PerfPart", file_ending: str, **kwargs: Any):
        super().__init__()
        self._part: PerfPart | None = part
        self._file_ending: str = file_ending
        self._datafile_extension: str = "nii.gz"
        self._description: dict | None = None

        # common fields applicable to both (P)CASL and PASL
        self.arterial_spin_labeling_type: str | None = None
        self.post_labeling_delay: float | int | Sequence[float | int] | None = None
        self.background_suppression: bool | None = None
        self.m0_type: str | None = None
        self.total_acquired_pairs: int | None = None
        self.vascular_crushing: bool | None = None
        self.acquisition_voxel_size: Sequence[float | int] | None = None
        self.labeling_orientation: Sequence[float | int] | None = None
        self.labeling_distance: int | float | None = None
        self.labeling_location_description: str | None = None
        self.look_locker: bool | None = None
        self.labeling_efficiency: int | float | None = None
        self.m0_estimate: int | float | None = None
        self.background_suppression_number_pulses: int | None = None
        self.background_suppression_pulse_time: Sequence[float | int] | None = None
        self.vascular_crushing_venc: float | int | Sequence[float | int] | None = None

        # (P)CASL-specific metadata fields
        self.pcasl_type: str | None = None
        self.casl_type: str | None = None
        self.labeling_duration: float | int | Sequence[float | int] | None = None
        self.labeling_pulse_average_gradient: int | float | None = None
        self.labeling_pulse_maximum_gradient: int | float | None = None
        self.labeling_pulse_average_b1: int | float | None = None
        self.labeling_pulse_duration: int | float | None = None
        self.labeling_pulse_flip_angle: int | float | None = None
        self.labeling_pulse_interval: int | float | None = None

        # PASL-specific metadata fields
        self.bolus_cut_off_flag: bool | None = None
        self.pasl_type: str | None = None
        self.labeling_slab_thickness: int | float | None = None
        self.bolus_cut_off_delay_time: float | int | Sequence[float | int] | None = None
        self.bolus_cut_off_technique: str | None = None

        # m0scan metadata fields
        self.intended_for: str | Sequence[str] | None = None
        # acquisition_voxel_size already previously included

        self._data: pd.DataFrame | None = None

        set_attr_from_dict(self, kwargs)

    @property
    def data(self) -> pd.DataFrame | None:
        # numpydoc ignore=RT01
        """Return the ASL perfusion data."""
        if self._data is None:
            if self._part is None:
                return None
            data_file = get_files(
                self._part.root,
                "nii",
                self._file_ending,
                self._part.get_top_level_entities(),
                allow_compression=True,
            )
            if data_file is not None:
                self._datafile_extension = data_file.name.split(".", 1)[1]
                self._data = load_nii_data(path=data_file)
                return self._data
            data_file = get_files(
                self._part.root,
                "ome.zarr",
                self._file_ending,
                self._part.get_top_level_entities(),
            )
            if data_file is not None:
                self._datafile_extension = "ome.zarr"
                if not get_settings_value("IGNORE_NOT_IMPLEMENTED"):
                    raise NotImplementedError
                return self._data
        return self._data

    @data.setter
    def data(self, value: pd.DataFrame) -> None:
        # numpydoc ignore=GL08
        self._data = value

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write MRI json sidecar and data files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        path_json = append_path(output_path, f"_{self._file_ending}.json")
        path_data = append_path(
            output_path, f"_{self._file_ending}.{self._datafile_extension}"
        )

        json_data = asdict(self).copy()

        hardware_data = json_data.pop("_hardware", None)
        if hardware_data:
            json_data.update(**hardware_data)
        institution_data = json_data.pop("_institution", None)
        if institution_data:
            json_data.update(**institution_data)

        json_data = clean_dict(json_data)
        write_json(json_data, path_json)

        if self.data is not None:
            match self._datafile_extension:
                case "nii" | "nii.gz":
                    write_nii(self.data, path_data)

                case "ome.zarr":
                    if not get_settings_value("IGNORE_NOT_IMPLEMENTED"):
                        raise NotImplementedError

                case _:
                    if not get_settings_value("IGNORE_NOT_IMPLEMENTED"):
                        raise NotImplementedError
        else:
            warn("No data for this object available.")


class PerfPart(Entity):
    """
    Represent an ASL perfusion part.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing part-level ASL perfusion files.
    part_id : str
        Part identifier used to resolve ``part-<label>`` entities.
    echo : PerfEcho
        Top level echo object.
    perf_type : str
        The perf_type of data that is being handled (noRF or other).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`PerfEcho`
        Parent echo object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        part_id: str,
        echo: "PerfEcho",
        perf_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        if part_id not in {"mag", "phase", "real", "imag"} and not virtual_entity:
            raise FieldEntryNotValidError(
                "Field `part_id` must be one of `mag`, `phase`, `real`, `imag`"
            )

        self.part_id = f"part-{part_id}"

        super().__init__(
            _entity_name="part",
            _entity_id=part_id,
            _virtual_entity=virtual_entity,
        )

        self.perf_type: str = perf_type

        self._data_classes: dict[str, PerfData] | None = None

        self.root = pathlib.Path(base_path)

        self.echo: PerfEcho | None = echo

        set_attr_from_dict(self, kwargs)

    @property
    def data_classes(self) -> dict[str, PerfData] | None:
        # numpydoc ignore=RT01
        """Return data classes for the ASL perfusion part."""
        if not self._data_classes:
            self._data_classes = {}

            entities = self.get_top_level_entities()
            directories = get_higher_directories(self.root)

            if self.perf_type not in {"noRF", "other"}:
                warn(f"Unknown Perf_type given: {self.perf_type}.", UserWarning)
                return None

            file_endings_dict = {"noRF": "noRF", "other": {"asl", "m0scan"}}
            for ending in file_endings_dict[self.perf_type]:
                json_path = get_json_files(directories, ending, entities)
                json_content = {}
                if json_path is not None:
                    json_content = parse_json_sidecar(
                        json_path, PERF_SCHEMAS, string_manipulation=to_snakecase
                    )
                    self._data_classes[ending] = PerfData(
                        chunk=self,
                        file_ending=ending,
                        hardware=MRIHardware(**json_content["hardware"]),
                        institution=Institution(**json_content["institution"]),
                        **json_content["rest"],
                    )
        return self._data_classes

    def get_top_level_entities(self) -> list[str | Any]:
        """
        Method to get all top level entities.

        Returns
        -------
        list
            A list containing the entity_ids of all top level entities.
        """
        assert self.echo is not None
        entities = self.echo.get_top_level_entities()
        entities.append(self.part_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Part-level ASL perfusion files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.data_classes:
            for dc in self.data_classes.values():
                dc.write(output_path)


class PerfEcho(Entity):
    """
    Represent an ASL perfusion echo.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing echo-level ASL perfusion files.
    echo_id : str
        Numeric echo identifier used to resolve ``echo-<index>`` entities.
    top_level_entity : PerfRun | PerfCorrespondingModality
        Top level entity object.
    perf_type : str
        The perf_type of data that is being handled (noRF or other).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`PerfRun`
        Parent run object.
    :py:class:`PerfCorrespondingModality`
        Parent modality object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        echo_id: int,
        top_level_entity: "PerfRun | PerfCorrespondingModality",
        perf_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="echo",
            _entity_id=str(echo_id),
            _virtual_entity=virtual_entity,
        )

        self.perf_type: str = perf_type

        self.echo_id = f"echo-{echo_id}"

        self._parts: dict[str, PerfPart] | None = None

        self.root = pathlib.Path(base_path)

        self.top_level_entity: PerfRun | PerfCorrespondingModality | None = (
            top_level_entity
        )

        set_attr_from_dict(self, kwargs)

    @property
    def parts(self) -> dict[str, PerfPart] | None:
        # numpydoc ignore=RT01
        """Return parts discovered for the ASL perfusion echo."""
        if not self._parts:
            self._parts = {}
            file_endings = {"asl", "m0scan"}
            if self.perf_type == "noRF":
                file_endings = {"noRF"}

            part_entities = get_next_entity_ids(
                self.root,
                "part",
                self.get_top_level_entities(),
                file_ending=file_endings,
            )
            for key, value in part_entities.items():
                self._parts[key] = PerfPart(
                    base_path=self.root,
                    part_id=key.removeprefix("part-"),
                    echo=self,
                    perf_type=self.perf_type,
                    virtual_entity=value,
                )

        return self._parts

    @parts.setter
    def parts(
        self,
        value: MutableSequence[PerfPart] | dict[str, PerfPart],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, PerfPart) for entry in value):
                self._parts = {}
                for entry in value:
                    assert isinstance(entry, PerfPart)
                    assert isinstance(entry.part_id, str)
                    self._parts.update({f"part-{entry.part_id}": entry})
            else:
                raise TypeError("Field `Part` must be a list of PerfPart objects")
        elif isinstance(value, dict):
            self._parts = value
        else:
            raise TypeError("Field `Part` must be a list of PerfPart objects")

    def get_top_level_entities(self) -> list[str | Any]:
        """
        Method to get all top level entities.

        Returns
        -------
        list
            A list containing the entity_ids of all top level entities.
        """
        assert self.top_level_entity is not None
        entities = self.top_level_entity.get_top_level_entities()
        entities.append(self.echo_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Echo-level ASL perfusion files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.parts is not None:
            write_entities(output_path, self.parts.values())


class PerfCorrespondingModality(Entity):
    """
    Represent an ASL perfusion corresponding modality.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing modality-level ASL perfusion files.
    modality_id : str
        Modality identifier used to resolve ``mod-<label>`` entities.
    run : PerfRun
        Top level run object.
    perf_type : str
        The perf_type of data that is being handled (noRF).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`PerfRun`
        Parent run object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        modality_id: str,
        run: "PerfRun",
        perf_type: str = "noRF",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="mod",
            _entity_id=modality_id,
            _virtual_entity=virtual_entity,
        )

        self.perf_type: str = perf_type

        self.modality_id = modality_id
        if not modality_id.startswith("mod-"):
            self.modality_id = f"mod-{modality_id}"

        self._echos: dict[str, PerfEcho] | None = None

        self.root = pathlib.Path(base_path)

        self.run: PerfRun | None = run

        set_attr_from_dict(self, kwargs)

    @property
    def echos(self) -> dict[str, PerfEcho] | None:
        # numpydoc ignore=RT01
        """Return echos discovered for the ASL perfusion modality."""
        if not self._echos:
            self._echos = {}

            echo_entities = get_next_entity_ids(
                self.root, "echo", self.get_top_level_entities()
            )
            for key, value in echo_entities.items():
                self._echos[key] = PerfEcho(
                    base_path=self.root,
                    echo_id=int(key.removeprefix("echo-")),
                    top_level_entity=self,
                    perf_type=self.perf_type,
                    virtual_entity=value,
                )

        return self._echos

    @echos.setter
    def echos(
        self,
        value: MutableSequence[PerfEcho] | dict[str, PerfEcho],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, PerfEcho) for entry in value):
                self._echos = {}
                for entry in value:
                    assert isinstance(entry, PerfEcho)
                    assert isinstance(entry.echo_id, str)
                    self._echos.update({entry.echo_id: entry})
            else:
                raise TypeError("Field `Echo` must be a list of PerfEcho objects")
        elif isinstance(value, dict):
            self._echos = value
        else:
            raise TypeError("Field `Echo` must be a list of PerfEcho objects")

    def get_top_level_entities(self) -> list[str | Any]:
        """
        Method to get all top level entities.

        Returns
        -------
        list
            A list containing the entity_ids of all top level entities.
        """
        assert self.run is not None
        entities = self.run.get_top_level_entities()
        entities.append(self.modality_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write modality-level ASL perfusion files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.echos is not None:
            write_entities(output_path, self.echos.values())


class PerfRun(Run):
    """
    Represent an ASL perfusion run.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing run-level ASL perfusion files.
    run_id : int
        Numeric run identifier used to resolve ``run-<index>`` entities.
    direction : PerfPhaseEncodingDirection
        Top level direction object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`PerfPhaseEncodingDirection`
        Parent direction object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        run_id: int,
        direction: "PerfPhaseEncodingDirection",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            base_path=base_path, run_id=run_id, virtual_entity=virtual_entity
        )

        self.root = pathlib.Path(base_path)

        self.direction: PerfPhaseEncodingDirection | None = direction

        self._norf_modalities: dict[str, PerfCorrespondingModality] | None = None
        self._other_echos: dict[str, PerfEcho] | None = None

        self._aslcontext: pd.DataFrame | None = None

        set_attr_from_dict(self, kwargs)

    @property
    def norf_modalities(self) -> dict[str, PerfCorrespondingModality] | None:
        # numpydoc ignore=RT01
        """Return noRF modalities discovered for the ASL perfusion run."""
        if not self._norf_modalities:
            self._norf_modalities = {}

            part_entities = get_next_entity_ids(
                self.root, "mod", self.get_top_level_entities(), file_ending="noRF"
            )
            for key, value in part_entities.items():
                self._norf_modalities[key] = PerfCorrespondingModality(
                    base_path=self.root,
                    modality_id=key,
                    run=self,
                    perf_type="noRF",
                    virtual_entity=value,
                )

        return self._norf_modalities

    @norf_modalities.setter
    def norf_modalities(
        self,
        value: (
            MutableSequence[PerfCorrespondingModality]
            | dict[str, PerfCorrespondingModality]
        ),
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, PerfCorrespondingModality) for entry in value):
                self._norf_modalities = {}
                for entry in value:
                    assert isinstance(entry, PerfCorrespondingModality)
                    assert isinstance(entry.modality_id, str)
                    self._norf_modalities.update({entry.modality_id: entry})
            else:
                raise TypeError(
                    "Field `Modalities` must be a list "
                    "of PerfCorrespondingModality objects"
                )
        elif isinstance(value, dict):
            self._norf_modalities = value
        else:
            raise TypeError(
                "Field `Modalities` must be a list of PerfCorrespondingModality objects"
            )

    @property
    def other_echos(self) -> dict[str, PerfEcho] | None:
        # numpydoc ignore=RT01
        """Return echos discovered for the ASL perfusion run."""
        if not self._other_echos:
            self._other_echos = {}

            part_entities = get_next_entity_ids(
                self.root,
                "mod",
                self.get_top_level_entities(),
                file_ending={"asl", "m0scan"},
            )
            for key, value in part_entities.items():
                self._other_echos[key] = PerfEcho(
                    base_path=self.root,
                    echo_id=int(key.removeprefix("echo-")),
                    top_level_entity=self,
                    perf_type="other",
                    virtual_entity=value,
                )

        return self._other_echos

    @other_echos.setter
    def other_echos(
        self,
        value: MutableSequence[PerfEcho] | dict[str, PerfEcho],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, PerfEcho) for entry in value):
                self._other_echos = {}
                for entry in value:
                    assert isinstance(entry, PerfEcho)
                    assert isinstance(entry.echo_id, str)
                    self._other_echos.update({entry.echo_id: entry})
            else:
                raise TypeError("Field `Echos` must be a list of PerfEcho objects")
        elif isinstance(value, dict):
            self._other_echos = value
        else:
            raise TypeError("Field `Echos` must be a list of PerfEcho objects")

    @property
    def aslcontext(self) -> pd.DataFrame | None:
        # numpydoc ignore=RT01
        """Return the ASLContext data."""
        if not self._aslcontext:
            tsv_path = get_files(
                self.root,
                "tsv",
                "aslcontext",
                self.get_top_level_entities(),
            )
            if tsv_path is not None:
                self._aslcontext = load_tsv_data(tsv_path)
        return self._aslcontext

    @aslcontext.setter
    def aslcontext(self, value: pd.DataFrame) -> None:
        # numpydoc ignore=GL08
        self._aslcontext = value

    def get_top_level_entities(self) -> list[str | Any]:
        """
        Method to get all top level entities.

        Returns
        -------
        list
            A list containing the entity_ids of all top level entities.
        """
        assert self.direction is not None
        entities = self.direction.get_top_level_entities()
        entities.append(self.run_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write run-level ASL perfusion files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        super().write(output_path)
        if self.norf_modalities:
            write_entities(output_path, self.norf_modalities.values())
        if self.other_echos:
            write_entities(output_path, self.other_echos.values())

        context_path = append_path(output_path, "_aslcontext.tsv")
        if self.aslcontext is not None:
            self.aslcontext.to_csv(context_path, sep="\t", index=False)


class PerfPhaseEncodingDirection(Entity):
    """
    Represent an ASL perfusion phase encoding direction.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing direction-level ASL perfusion files.
    direction_id : str
        Direction identifier used to resolve ``dir-<label>`` entities.
    reconstruction : PerfReconstruction
        Top level direction object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`PerfReconstruction`
        Parent reconstruction object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        direction_id: str,
        reconstruction: "PerfReconstruction",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="dir",
            _entity_id=direction_id,
            _virtual_entity=virtual_entity,
        )

        self.direction_id = direction_id
        if not direction_id.startswith("dir-"):
            self.direction_id = f"dir-{direction_id}"

        self._runs: dict[str, PerfRun] | None = None

        self.root = pathlib.Path(base_path)

        self.reconstruction: PerfReconstruction | None = reconstruction

        set_attr_from_dict(self, kwargs)

    @property
    def runs(self) -> dict[str, PerfRun]:
        # numpydoc ignore=RT01
        """Return runs discovered for the ASL perfusion direction."""
        if not self._runs:
            self._runs = {}

            run_entities = get_next_entity_ids(
                self.root, "run", self.get_top_level_entities()
            )
            for key, value in run_entities.items():
                self._runs[key] = PerfRun(
                    base_path=self.root,
                    run_id=int(key.removeprefix("run-")),
                    direction=self,
                    virtual_entity=value,
                )

        return self._runs

    @runs.setter
    def runs(
        self,
        value: MutableSequence[PerfRun] | dict[str, PerfRun],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, PerfRun) for entry in value):
                self._runs = {}
                for entry in value:
                    assert isinstance(entry, PerfRun)
                    assert isinstance(entry.run_id, str)
                    self._runs.update({entry.run_id: entry})
            else:
                raise TypeError("Field `Run` must be a list of PerfRun objects")
        elif isinstance(value, dict):
            self._runs = value
        else:
            raise TypeError("Field `Run` must be a list of PerfRun objects")

    def get_top_level_entities(self) -> list[str | Any]:
        """
        Method to get all top level entities.

        Returns
        -------
        list
            A list containing the entity_ids of all top level entities.
        """
        assert self.reconstruction is not None
        entities = self.reconstruction.get_top_level_entities()
        entities.append(self.direction_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Direction-level ASL perfusion files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.runs.values())


class PerfReconstruction(Entity):
    """
    Represent an ASL perfusion reconstruction.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing reconstruction-level ASL perfusion files.
    reconstruction_id : str
        Reconstruction identifier used to resolve ``rec-<label>`` entities.
    acquisition : PerfAcquisition
        Top level acquisition object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`PerfAcquisition`
        Parent contrast_enhancing_agent object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        reconstruction_id: str,
        acquisition: "PerfAcquisition",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="rec",
            _entity_id=reconstruction_id,
            _virtual_entity=virtual_entity,
        )

        self.reconstruction_id = reconstruction_id
        if not reconstruction_id.startswith("rec-"):
            self.reconstruction_id = f"rec-{reconstruction_id}"

        self._directions: dict[str, PerfPhaseEncodingDirection] | None = None

        self.root = pathlib.Path(base_path)

        self.acquisition: PerfAcquisition | None = acquisition

        set_attr_from_dict(self, kwargs)

    @property
    def directions(self) -> dict[str, PerfPhaseEncodingDirection]:
        # numpydoc ignore=RT01
        """Return directions discovered for the ASL perfusion reconstruction."""
        if not self._directions:
            self._directions = {}

            dir_entities = get_next_entity_ids(
                self.root, "dir", self.get_top_level_entities()
            )
            for key, value in dir_entities.items():
                self._directions[key] = PerfPhaseEncodingDirection(
                    base_path=self.root,
                    direction_id=key,
                    reconstruction=self,
                    virtual_entity=value,
                )

        return self._directions

    @directions.setter
    def directions(
        self,
        value: (
            MutableSequence[PerfPhaseEncodingDirection]
            | dict[str, PerfPhaseEncodingDirection]
        ),
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, PerfPhaseEncodingDirection) for entry in value):
                self._directions = {}
                for entry in value:
                    assert isinstance(entry, PerfPhaseEncodingDirection)
                    assert isinstance(entry.direction_id, str)
                    self._directions.update({entry.direction_id: entry})
            else:
                raise TypeError(
                    "Field `Direction` must be a "
                    "list of PerfPhaseEncodingDirection objects"
                )
        elif isinstance(value, dict):
            self._directions = value
        else:
            raise TypeError(
                "Field `Direction` must be a list of PerfPhaseEncodingDirection objects"
            )

    def get_top_level_entities(self) -> list[str | Any]:
        """
        Method to get all top level entities.

        Returns
        -------
        list
            A list containing the entity_ids of all top level entities.
        """
        assert self.acquisition is not None
        entities = self.acquisition.get_top_level_entities()
        entities.append(self.reconstruction_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Reconstruction-level ASL perfusion files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.directions.values())


class PerfAcquisition(Entity):
    """
    Represent an ASL perfusion acquisition.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing acquisition-level ASL perfusion files.
    acquisition_id : str
        Acquisition identifier used to resolve ``acq-<label>`` entities.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        acquisition_id: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="acq",
            _entity_id=acquisition_id,
            _virtual_entity=virtual_entity,
        )

        self.acquisition_id = acquisition_id
        if not acquisition_id.startswith("acq-"):
            self.acquisition_id = f"acq-{acquisition_id}"

        self._reconstructions: dict[str, PerfReconstruction] | None = None

        self.root = pathlib.Path(base_path)

        self.datatype: Datatype | None = None

        set_attr_from_dict(self, kwargs)

    @property
    def reconstructions(self) -> dict[str, PerfReconstruction]:
        # numpydoc ignore=RT01
        """Return reconstrunćtions discovered for the ASL perfusion acquisition."""
        if not self._reconstructions:
            self._reconstructions = {}

            rec_entities = get_next_entity_ids(
                self.root, "rec", self.get_top_level_entities()
            )
            for key, value in rec_entities.items():
                self._reconstructions[key] = PerfReconstruction(
                    base_path=self.root,
                    reconstruction_id=key,
                    acquisition=self,
                    virtual_entity=value,
                )

        return self._reconstructions

    @reconstructions.setter
    def reconstructions(
        self,
        value: MutableSequence[PerfReconstruction] | dict[str, PerfReconstruction],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, PerfReconstruction) for entry in value):
                self._reconstructions = {}
                for entry in value:
                    assert isinstance(entry, PerfReconstruction)
                    assert isinstance(entry.reconstruction_id, str)
                    self._reconstructions.update({entry.reconstruction_id: entry})
            else:
                raise TypeError(
                    "Field `Reconstruction` must be a "
                    "list of PerfReconstruction objects"
                )
        elif isinstance(value, dict):
            self._reconstructions = value
        else:
            raise TypeError(
                "Field `Reconstruction` must be a list of PerfReconstruction objects"
            )

    def get_top_level_entities(self) -> list[str | Any]:
        """
        Method to get all top level entities.

        Returns
        -------
        list
            A list containing the entity_ids of all top level entities.
        """
        assert self.datatype is not None
        entities = self.datatype.get_top_level_entities()
        entities.append(self.acquisition_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Acquisition-level ASL perfusion files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.reconstructions is not None:
            write_entities(output_path, self.reconstructions.values())

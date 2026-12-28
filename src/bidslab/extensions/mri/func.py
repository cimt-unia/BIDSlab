"""
Func extension models for BIDS fMRI datasets.

This module implements Func-specific classes.
"""

#  Copyright (c) 2026 by Tobias Noak
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import os
import pathlib
from collections.abc import MutableMapping, MutableSequence, Sequence
from dataclasses import asdict
from typing import (
    TYPE_CHECKING,
    Any,
)
from warnings import warn

import pandas as pd

from bidslab.common.base import BaseTask
from bidslab.common.specs_misc import (
    Entity,
    Event,
    Institution,
    Run,
    get_events_from_files,
    write_events_to_files,
)
from bidslab.extensions.mri.mri_common import (
    MRICommonMetadata,
    MRIHardware,
)
from bidslab.settings import get_settings_value
from bidslab.utils.dict_manipulation import clean_dict
from bidslab.utils.exceptions import (
    FieldEntryNotValidError,
    FieldMissingWarning,
)
from bidslab.utils.helpers import (
    append_path,
    get_files,
    get_higher_directories,
    get_json_files,
    get_next_entity_ids,
    load_nii_data,
    parse_json_sidecar,
    set_attr_from_dict,
    write_entities,
    write_json,
    write_nii,
)
from bidslab.utils.string_manipulation import to_snakecase

if TYPE_CHECKING:
    from bidslab.common import Datatype

FUNC_SCHEMAS = {
    "task": {
        "task_name",
        "task_description",
        "instructions",
        "cog_atlas_id",
        "cog_po_id",
    },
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


class FuncData(MRICommonMetadata):
    """
    Represent a fMRI data object to handle the (meta)data.

    Parameters
    ----------
    chunk : FuncChunk
        Top level chunk entity.
    file_ending : str
        Ending/Type of the data files (eg. `bold`).
    **kwargs : Any
        Optional inherited description metadata.

    See Also
    --------
    :py:class:`FuncChunk`
        Parent chunk object.
    """

    def __init__(self, chunk: "FuncChunk", file_ending: str, **kwargs: Any):
        super().__init__()
        self._chunk: FuncChunk | None = chunk
        self._file_ending: str = file_ending
        self._datafile_extension: str = "nii.gz"
        self._description: dict | None = None

        self.repetition_time: int | float | None = None
        self.volume_timing: int | float | Sequence[int | float] | None = None

        self.number_of_volumes_discarded_by_scanner: int | None = None
        self.number_of_volumes_discarded_by_user: int | None = None
        self.delay_time: int | float | None = None
        self.frame_acquisition_duration: int | float | None = None
        self.delay_after_trigger: int | float | None = None

        self._data: pd.DataFrame | None = None

        set_attr_from_dict(self, kwargs)

        # make sure that the correct required fields are set
        if (
            self.repetition_time is not None  # type: ignore[redundant-expr]
            and self.volume_timing is not None  # type: ignore[unreachable]
        ) or (
            self.repetition_time is None  # type: ignore[redundant-expr]
            and self.volume_timing is None  # type: ignore[redundant-expr]
        ):
            # warning both fields are mutually exclusive but one must be set
            warn(
                "Field `repetition_time` and `volume_timing` are "
                "mutually exclusive. Exactly one of them must be set.",
                FieldMissingWarning,
            )

        if (
            self.volume_timing
            and self.slice_timing is None  # type: ignore[unreachable]
            and self.frame_acquisition_duration is None
        ):
            # warning when volume timing is used:
            # slice timing or frame acquisition duration must be set
            warn(  # type: ignore[unreachable]
                "Field `slice_timing` or `frame_acquisition_duration` "
                "or both must be set when using `volume_timing`.",
                FieldMissingWarning,
            )

    @property
    def data(self) -> pd.DataFrame | None:
        # numpydoc ignore=RT01
        """Return the fMRI data."""
        if self._data is None:
            if self._chunk is None:
                return None
            data_file = get_files(
                self._chunk.root,
                "nii",
                self._file_ending,
                self._chunk.get_top_level_entities(),
                allow_compression=True,
            )
            if data_file is not None:
                self._datafile_extension = data_file.name.split(".", 1)[1]
                self._data = load_nii_data(path=data_file)
                return self._data
            data_file = get_files(
                self._chunk.root,
                "ome.zarr",
                self._file_ending,
                self._chunk.get_top_level_entities(),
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
        Write fMRI json sidecar and data file.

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

        # Task information is currently fetched via _description
        # in this class, not from the actual top level entities
        task_info = self._description
        if task_info:
            json_data.update(task_info)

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


class FuncChunk(Entity):
    """
    Represent a fMRI chunk.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing chunk-level fMRI files.
    chunk_id : int
        Numeric chunk identifier used to resolve ``chunk-<index>`` entities.
    part : FuncPart
        Top level part object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FuncPart`
        Parent part object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        chunk_id: int,
        part: "FuncPart",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="chunk",
            _entity_id=str(chunk_id),
            _virtual_entity=virtual_entity,
        )

        self.chunk_id = f"chunk-{chunk_id}"

        self._data_classes: dict[str, FuncData] | None = None

        self.root = pathlib.Path(base_path)

        self.part: FuncPart | None = part

        set_attr_from_dict(self, kwargs)

    # TODO is it possible to have data files without any sidecars?
    @property
    def data_classes(self) -> dict[str, FuncData] | None:
        # numpydoc ignore=RT01
        """Return data classes for the fMRI chunks."""
        if not self._data_classes:
            self._data_classes = {}

            entities = self.get_top_level_entities()
            directories = get_higher_directories(self.root)

            file_endings = {"bold", "sbref", "cbv", "noRF"}
            for ending in file_endings:
                json_path = get_json_files(directories, ending, entities)
                json_content = {}
                if json_path is not None:
                    json_content = parse_json_sidecar(
                        json_path, FUNC_SCHEMAS, string_manipulation=to_snakecase
                    )
                    self._data_classes[ending] = FuncData(
                        chunk=self,
                        file_ending=ending,
                        hardware=MRIHardware(**json_content["hardware"]),
                        institution=Institution(**json_content["institution"]),
                        _description=json_content["task"],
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
        assert self.part is not None
        entities = self.part.get_top_level_entities()
        entities.append(self.chunk_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Chunk-level fMRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.data_classes:
            for dc in self.data_classes.values():
                dc.write(output_path)


class FuncPart(Entity):
    """
    Represent a fMRI part.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing part-level fMRI files.
    part_id : str
        Part identifier used to resolve ``part-<label>`` entities.
    echo : FuncEcho
        Top level echo object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FuncEcho`
        Parent echo object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        part_id: str,
        echo: "FuncEcho",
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

        self._chunks: dict[str, FuncChunk] | None = None

        self.root = pathlib.Path(base_path)

        self.echo: FuncEcho | None = echo

        set_attr_from_dict(self, kwargs)

    @property
    def chunks(self) -> dict[str, FuncChunk] | None:
        # numpydoc ignore=RT01
        """Return chunks discovered for the fMRI part."""
        if not self._chunks:
            self._chunks = {}

            chunk_entities = get_next_entity_ids(
                self.root, "chunk", self.get_top_level_entities()
            )
            for key, value in chunk_entities.items():
                self._chunks[key] = FuncChunk(
                    base_path=self.root,
                    chunk_id=int(key.removeprefix("chunk-")),
                    part=self,
                    virtual_entity=value,
                )

        return self._chunks

    @chunks.setter
    def chunks(
        self,
        value: MutableSequence[FuncChunk] | dict[str, FuncChunk],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FuncChunk) for entry in value):
                self._chunks = {}
                for entry in value:
                    assert isinstance(entry, FuncChunk)
                    assert isinstance(entry.chunk_id, str)
                    self._chunks.update({entry.chunk_id: entry})
            else:
                raise TypeError("Field `Chunk` must be a list of FuncChunk objects")
        elif isinstance(value, dict):
            self._chunks = value
        else:
            raise TypeError("Field `Chunk` must be a list of FuncChunk objects")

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
        Write Part-level fMRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.chunks is not None:
            write_entities(output_path, self.chunks.values())


class FuncEcho(Entity):
    """
    Represent a fMRI echo.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing echo-level fMRI files.
    echo_id : str
        Numeric echo identifier used to resolve ``echo-<index>`` entities.
    top_level_entity : FuncRun | FuncCorrespondingModality
        Top level entity object (either run or modality).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FuncRun`
        Parent run object.
    :py:class:`FuncCorrespondingModality`
        Parent modality object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        echo_id: int,
        top_level_entity: "FuncRun | FuncCorrespondingModality",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="echo",
            _entity_id=str(echo_id),
            _virtual_entity=virtual_entity,
        )

        self.echo_id = f"echo-{echo_id}"

        self._parts: dict[str, FuncPart] | None = None

        self.root = pathlib.Path(base_path)

        self.top_level_entity: FuncRun | FuncCorrespondingModality | None = (
            top_level_entity
        )

        set_attr_from_dict(self, kwargs)

    @property
    def parts(self) -> dict[str, FuncPart] | None:
        # numpydoc ignore=RT01
        """Return parts discovered for the fMRI echo."""
        if not self._parts:
            self._parts = {}

            part_entities = get_next_entity_ids(
                self.root, "part", self.get_top_level_entities()
            )
            for key, value in part_entities.items():
                self._parts[key] = FuncPart(
                    base_path=self.root,
                    part_id=key.removeprefix("part-"),
                    echo=self,
                    virtual_entity=value,
                )

        return self._parts

    @parts.setter
    def parts(
        self,
        value: MutableSequence[FuncPart] | dict[str, FuncPart],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FuncPart) for entry in value):
                self._parts = {}
                for entry in value:
                    assert isinstance(entry, FuncPart)
                    assert isinstance(entry.part_id, str)
                    self._parts.update({f"part-{entry.part_id}": entry})
            else:
                raise TypeError("Field `Part` must be a list of FuncPart objects")
        elif isinstance(value, dict):
            self._parts = value
        else:
            raise TypeError("Field `Part` must be a list of FuncPart objects")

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
        Write Echo-level fMRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.parts is not None:
            write_entities(output_path, self.parts.values())


class FuncCorrespondingModality(Entity):
    """
    Represent a fMRI corresponding modality.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing modality-level fMRI files.
    modality_id : str
        Modality identifier used to resolve ``mod-<label>`` entities.
    run : FuncRun
        Top level run object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FuncRun`
        Parent run object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        modality_id: str,
        run: "FuncRun",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="mod",
            _entity_id=modality_id,
            _virtual_entity=virtual_entity,
        )

        self.modality_id = modality_id
        if not modality_id.startswith("mod-"):
            self.modality_id = f"mod-{modality_id}"

        self._echos: dict[str, FuncEcho] | None = None

        self.root = pathlib.Path(base_path)

        self.run: FuncRun | None = run

        set_attr_from_dict(self, kwargs)

    @property
    def echos(self) -> dict[str, FuncEcho] | None:
        # numpydoc ignore=RT01
        """Return echos discovered for the fMRI modality."""
        if not self._echos:
            self._echos = {}

            echo_entities = get_next_entity_ids(
                self.root, "echo", self.get_top_level_entities()
            )
            for key, value in echo_entities.items():
                self._echos[key] = FuncEcho(
                    base_path=self.root,
                    echo_id=int(key.removeprefix("echo-")),
                    top_level_entity=self,
                    virtual_entity=value,
                )

        return self._echos

    @echos.setter
    def echos(
        self,
        value: MutableSequence[FuncEcho] | dict[str, FuncEcho],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FuncEcho) for entry in value):
                self._echos = {}
                for entry in value:
                    assert isinstance(entry, FuncEcho)
                    assert isinstance(entry.echo_id, str)
                    self._echos.update({entry.echo_id: entry})
            else:
                raise TypeError("Field `Echo` must be a list of FuncEcho objects")
        elif isinstance(value, dict):
            self._echos = value
        else:
            raise TypeError("Field `Echo` must be a list of FuncEcho objects")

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
        Write Modality-level fMRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.echos is not None:
            write_entities(output_path, self.echos.values())


class FuncRun(Run):
    """
    Represent a fMRI run.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing run-level fMRI files.
    run_id : int
        Numeric run identifier used to resolve ``run-<index>`` entities.
    direction : FuncPhaseEncodingDirection
        Top level direction object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FuncPhaseEncodingDirection`
        Parent direction object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        run_id: int,
        direction: "FuncPhaseEncodingDirection",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            base_path=base_path, run_id=run_id, virtual_entity=virtual_entity
        )

        self._echos: dict[str, FuncEcho] | None = None
        self._modalities: dict[str, FuncCorrespondingModality] | None = None

        self.root = pathlib.Path(base_path)

        self.direction: FuncPhaseEncodingDirection | None = direction

        self._events: Sequence[Event] | None = None

        set_attr_from_dict(self, kwargs)

    @property  # bold, sbref, cbv
    def echos(self) -> dict[str, FuncEcho] | None:
        # numpydoc ignore=RT01
        """Return echos discovered for the fMRI run (for bold, sbref, cbv files)."""
        if not self._echos:
            self._echos = {}

            echo_entities = get_next_entity_ids(
                self.root,
                "echo",
                self.get_top_level_entities(),
                {"bold", "cbv", "sbref"},
            )
            for key, value in echo_entities.items():
                self._echos[key] = FuncEcho(
                    base_path=self.root,
                    echo_id=int(key.removeprefix("echo-")),
                    top_level_entity=self,
                    virtual_entity=value,
                )

        return self._echos

    @echos.setter
    def echos(
        self,
        value: MutableSequence[FuncEcho] | dict[str, FuncEcho],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FuncEcho) for entry in value):
                self._echos = {}
                for entry in value:
                    assert isinstance(entry, FuncEcho)
                    assert isinstance(entry.echo_id, str)
                    self._echos.update({entry.echo_id: entry})
            else:
                raise TypeError("Field `Echo` must be a list of FuncEcho objects")
        elif isinstance(value, dict):
            self._echos = value
        else:
            raise TypeError("Field `Echo` must be a list of FuncEcho objects")

    @property  # noRF
    def modalities(self) -> dict[str, FuncCorrespondingModality] | None:
        # numpydoc ignore=RT01
        """Return modaltites discovered for the fMRI run (for noRF files)."""
        if not self._modalities:
            self._modalities = {}

            mod_entities = get_next_entity_ids(
                self.root, "mod", self.get_top_level_entities(), "noRF"
            )
            for key, value in mod_entities.items():
                self._modalities[key] = FuncCorrespondingModality(
                    base_path=self.root,
                    modality_id=key,
                    run=self,
                    virtual_entity=value,
                )

        return self._modalities

    @modalities.setter
    def modalities(
        self,
        value: (
            MutableSequence[FuncCorrespondingModality]
            | dict[str, FuncCorrespondingModality]
        ),
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FuncCorrespondingModality) for entry in value):
                self._modalities = {}
                for entry in value:
                    assert isinstance(entry, FuncCorrespondingModality)
                    assert isinstance(entry.modality_id, str)
                    self._modalities.update({entry.modality_id: entry})
            else:
                raise TypeError(
                    "Field `Modality` must be a "
                    "list of FuncCorrespondingModality objects"
                )
        elif isinstance(value, dict):
            self._modalities = value
        else:
            raise TypeError(
                "Field `Modality` must be a list of FuncCorrespondingModality objects"
            )

    @property
    def events(self) -> Sequence[Event] | None:
        # numpydoc ignore=RT01
        """Load or return cached events sequence."""
        if self._events is None:
            self._events = get_events_from_files(self, self.root)

        return self._events

    @events.setter
    def events(self, value: Sequence[Event]) -> None:
        # numpydoc ignore=GL08
        self._events = value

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
        Write run-level fMRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        super().write(output_path)

        if self.echos is not None:
            write_entities(output_path, self.echos.values())
        if self.modalities is not None:
            write_entities(output_path, self.modalities.values())
        if self.events:
            write_events_to_files(self, self.events, output_path)


class FuncPhaseEncodingDirection(Entity):
    """
    Represent a fMRI phase encoding direction.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing direction-level fMRI files.
    direction_id : str
        Direction identifier used to resolve ``dir-<label>`` entities.
    reconstruction : FuncReconstruction
        Top level direction object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FuncReconstruction`
        Parent reconstruction object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        direction_id: str,
        reconstruction: "FuncReconstruction",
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

        self._runs: dict[str, FuncRun] | None = None

        self.root = pathlib.Path(base_path)

        self.reconstruction: FuncReconstruction | None = reconstruction

        set_attr_from_dict(self, kwargs)

    @property
    def runs(self) -> dict[str, FuncRun]:
        # numpydoc ignore=RT01
        """Return runs discovered for the fMRI direction."""
        if not self._runs:
            self._runs = {}

            run_entities = get_next_entity_ids(
                self.root, "run", self.get_top_level_entities()
            )
            for key, value in run_entities.items():
                self._runs[key] = FuncRun(
                    base_path=self.root,
                    run_id=int(key.removeprefix("run-")),
                    direction=self,
                    virtual_entity=value,
                )

        return self._runs

    @runs.setter
    def runs(
        self,
        value: MutableSequence[FuncRun] | dict[str, FuncRun],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FuncRun) for entry in value):
                self._runs = {}
                for entry in value:
                    assert isinstance(entry, FuncRun)
                    assert isinstance(entry.run_id, str)
                    self._runs.update({entry.run_id: entry})
            else:
                raise TypeError("Field `Run` must be a list of FuncRun objects")
        elif isinstance(value, dict):
            self._runs = value
        else:
            raise TypeError("Field `Run` must be a list of FuncRun objects")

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
        Write Direction-level fMRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.runs.values())


class FuncReconstruction(Entity):
    """
    Represent a fMRI reconstruction.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing reconstruction-level fMRI files.
    reconstruction_id : str
        Reconstruction identifier used to resolve ``rec-<label>`` entities.
    contrast_enhancing_agent : FuncContrastEnhancingAgent
        Top level contrast_enhancing_agent object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FuncContrastEnhancingAgent`
        Parent contrast_enhancing_agent object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        reconstruction_id: str,
        contrast_enhancing_agent: "FuncContrastEnhancingAgent",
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

        self._directions: dict[str, FuncPhaseEncodingDirection] | None = None

        self.root = pathlib.Path(base_path)

        self.contrast_enhancing_agent: FuncContrastEnhancingAgent | None = (
            contrast_enhancing_agent
        )

        set_attr_from_dict(self, kwargs)

    @property
    def directions(self) -> dict[str, FuncPhaseEncodingDirection]:
        # numpydoc ignore=RT01
        """Return phase encoding directions discovered for the fMRI reconstruction."""
        if not self._directions:
            self._directions = {}

            dir_entities = get_next_entity_ids(
                self.root, "dir", self.get_top_level_entities()
            )
            for key, value in dir_entities.items():
                self._directions[key] = FuncPhaseEncodingDirection(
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
            MutableSequence[FuncPhaseEncodingDirection]
            | dict[str, FuncPhaseEncodingDirection]
        ),
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FuncPhaseEncodingDirection) for entry in value):
                self._directions = {}
                for entry in value:
                    assert isinstance(entry, FuncPhaseEncodingDirection)
                    assert isinstance(entry.direction_id, str)
                    self._directions.update({entry.direction_id: entry})
            else:
                raise TypeError(
                    "Field `Direction` must be a "
                    "list of FuncPhaseEncodingDirection objects"
                )
        elif isinstance(value, dict):
            self._directions = value
        else:
            raise TypeError(
                "Field `Direction` must be a list of FuncPhaseEncodingDirection objects"
            )

    def get_top_level_entities(self) -> list[str | Any]:
        """
        Method to get all top level entities.

        Returns
        -------
        list
            A list containing the entity_ids of all top level entities.
        """
        assert self.contrast_enhancing_agent is not None
        entities = self.contrast_enhancing_agent.get_top_level_entities()
        entities.append(self.reconstruction_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Reconstruction-level fMRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.directions.values())


class FuncContrastEnhancingAgent(Entity):
    """
    Represent a fMRI contrast enhancing agent.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing ce-level fMRI files.
    contrast_enhancing_agent_id : str
        CEA identifier used to resolve ``ce-<label>`` entities.
    acquisition : FuncAcquisition
        Top level acquisition object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FuncAcquisition`
        Parent acquisition object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        contrast_enhancing_agent_id: str,
        acquisition: "FuncAcquisition",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="ce",
            _entity_id=contrast_enhancing_agent_id,
            _virtual_entity=virtual_entity,
        )

        self.contrast_enhancing_agent_id = contrast_enhancing_agent_id
        if not contrast_enhancing_agent_id.startswith("ce-"):
            self.contrast_enhancing_agent_id = f"ce-{contrast_enhancing_agent_id}"

        self._reconstructions: dict[str, FuncReconstruction] | None = None

        self.root = pathlib.Path(base_path)

        self.acquisition: FuncAcquisition | None = acquisition

        set_attr_from_dict(self, kwargs)

    @property
    def reconstructions(self) -> dict[str, FuncReconstruction]:
        # numpydoc ignore=RT01
        """Return reconstrunćtions discovered for the fMRI ce."""
        if not self._reconstructions:
            self._reconstructions = {}

            rec_entities = get_next_entity_ids(
                self.root, "rec", self.get_top_level_entities()
            )
            for key, value in rec_entities.items():
                self._reconstructions[key] = FuncReconstruction(
                    base_path=self.root,
                    reconstruction_id=key,
                    contrast_enhancing_agent=self,
                    virtual_entity=value,
                )

        return self._reconstructions

    @reconstructions.setter
    def reconstructions(
        self,
        value: MutableSequence[FuncReconstruction] | dict[str, FuncReconstruction],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FuncReconstruction) for entry in value):
                self._reconstructions = {}
                for entry in value:
                    assert isinstance(entry, FuncReconstruction)
                    assert isinstance(entry.reconstruction_id, str)
                    self._reconstructions.update({entry.reconstruction_id: entry})
            else:
                raise TypeError(
                    "Field `Reconstruction` must be a "
                    "list of FuncReconstruction objects"
                )
        elif isinstance(value, dict):
            self._reconstructions = value
        else:
            raise TypeError(
                "Field `Reconstruction` must be a list of FuncReconstruction objects"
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
        entities.append(self.contrast_enhancing_agent_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write ContrastEnhancingAgent-level fMRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.reconstructions.values())


class FuncAcquisition(Entity):
    """
    Represent a fMRI acquisition.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing acquisition-level fMRI files.
    acquisition_id : str
        Acquisition identifier used to resolve ``acq-<label>`` entities.
    task : FuncTask
        Top level task object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FuncTask`
        Parent tsak object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        acquisition_id: str,
        task: "FuncTask",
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

        self._contrast_enhancing_agents: (
            dict[str, FuncContrastEnhancingAgent] | None
        ) = None

        self.root = pathlib.Path(base_path)

        self.task: FuncTask | None = task

        set_attr_from_dict(self, kwargs)

    @property
    def contrast_enhancing_agents(self) -> dict[str, FuncContrastEnhancingAgent]:
        # numpydoc ignore=RT01
        """Return contrast enhancing agents discovered for the fMRI acquisition."""
        if not self._contrast_enhancing_agents:
            self._contrast_enhancing_agents = {}

            ce_entities = get_next_entity_ids(
                self.root, "ce", self.get_top_level_entities()
            )
            for key, value in ce_entities.items():
                self._contrast_enhancing_agents[key] = FuncContrastEnhancingAgent(
                    base_path=self.root,
                    contrast_enhancing_agent_id=key,
                    acquisition=self,
                    virtual_entity=value,
                )

        return self._contrast_enhancing_agents

    @contrast_enhancing_agents.setter
    def contrast_enhancing_agents(
        self,
        value: (
            MutableSequence[FuncContrastEnhancingAgent]
            | dict[str, FuncContrastEnhancingAgent]
        ),
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FuncContrastEnhancingAgent) for entry in value):
                self._contrast_enhancing_agents = {}
                for entry in value:
                    assert isinstance(entry, FuncContrastEnhancingAgent)
                    assert isinstance(entry.contrast_enhancing_agent_id, str)
                    self._contrast_enhancing_agents.update(
                        {entry.contrast_enhancing_agent_id: entry}
                    )
            else:
                raise TypeError(
                    "Field `ContrastEnhancingAgent` must be a "
                    "list of FuncContrastEnhancingAgent objects"
                )
        elif isinstance(value, dict):
            self._contrast_enhancing_agents = value
        else:
            raise TypeError(
                "Field `ContrastEnhancingAgent` must be a "
                "list of FuncContrastEnhancingAgent objects"
            )

    def get_top_level_entities(self) -> list[str | Any]:
        """
        Method to get all top level entities.

        Returns
        -------
        list
            A list containing the entity_ids of all top level entities.
        """
        assert self.task is not None
        entities = self.task.get_top_level_entities()
        entities.append(self.acquisition_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Acquisition-level fMRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.contrast_enhancing_agents.values())


class FuncTask(BaseTask):
    """
    Represent a fMRI task.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing task-level fMRI files.
    task_name : str
        Task identifier used to resolve ``task-<label>`` entities.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        task_name: str,
        virtual_entity: bool = False,
        **kwargs: "str | Datatype | MutableSequence | MutableMapping",
    ) -> None:
        super().__init__(
            base_path=base_path,
            task_name=task_name,
            virtual_entity=virtual_entity,
            **kwargs,
        )

        self._acquisitions: dict[str, FuncAcquisition] | None = None

        self.cog_atlas_id: str | None = None
        self.cog_po_id: str | None = None

        set_attr_from_dict(self, kwargs)

    @property
    def acquisitions(self) -> dict[str, FuncAcquisition]:
        # numpydoc ignore=RT01
        """Return acquisitions discovered for the fMRI task."""
        if not self._acquisitions:
            self._acquisitions = {}

            acquisition_entities = get_next_entity_ids(
                self.root, "acq", self.get_top_level_entities()
            )
            for key, value in acquisition_entities.items():
                self._acquisitions[key] = FuncAcquisition(
                    base_path=self.root,
                    acquisition_id=key,
                    task=self,
                    virtual_entity=value,
                )

        return self._acquisitions

    @acquisitions.setter
    def acquisitions(
        self, value: MutableSequence[str] | MutableSequence[FuncAcquisition]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, str) for entry in value):
                self._acquisitions = {}
                for entry in value:
                    assert isinstance(entry, str)  # for mypy
                    self._acquisitions.update(
                        {
                            entry: FuncAcquisition(
                                acquisition_id=entry,
                                base_path=self.root,
                                task=self,
                            )
                        }
                    )
            elif all(isinstance(entry, FuncAcquisition) for entry in value):
                self._acquisitions = {}
                for entry in value:
                    assert isinstance(entry, FuncAcquisition)
                    assert isinstance(entry.acquisition_id, str)
                    self._acquisitions.update({entry.acquisition_id: entry})
        else:
            raise TypeError(
                "Field `Acquisitions` must be a list of FuncAcquisition objects"
            )

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write task-level fMRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.acquisitions.values())

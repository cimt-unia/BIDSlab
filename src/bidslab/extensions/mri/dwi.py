"""
Dwi extension models for BIDS diffusion MRI datasets.

This module implements Dwi-specific classes.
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
    parse_json_sidecar,
    set_attr_from_dict,
    write_entities,
    write_json,
    write_nii,
)
from bidslab.utils.string_manipulation import to_snakecase

if TYPE_CHECKING:
    from bidslab.common import Datatype


DWI_PATIENT_IMAGE_SUFFIX = {
    "dwi",
    "sbrev",
}

DWI_SCANNER_GENERATED_IMAGE_SUFFIX = {
    "ADC",
    "FA",
    "S0map",
    "colFA",
    "expADC",
    "trace",
}

DWI_SCHEMAS = {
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


class DWIData(MRICommonMetadata):
    """
    Represent a DWI data object to handle the (meta)data.

    Parameters
    ----------
    chunk : DWIChunk
        Top level chunk entity.
    file_ending : str
        Ending/Type of the data files (eg. `dwi`).
    **kwargs : Any
        Optional inherited description metadata.

    See Also
    --------
    :py:class:`DWIChunk`
        Parent chunk object.
    """

    def __init__(self, chunk: "DWIChunk", file_ending: str, **kwargs: Any):
        super().__init__()
        self._chunk: DWIChunk | None = chunk
        self._file_ending: str = file_ending
        self._datafile_extension: str = "nii.gz"

        self.multipart_id: str | None = None
        self.big_delta: int | float | Sequence[int | float] | None = None
        self.small_delta: int | float | Sequence[int | float] | None = None

        self._data: pd.DataFrame | None = None

        set_attr_from_dict(self, kwargs)

    # TODO check the allowed types of extensions (for dwi)
    @property
    def data(self) -> pd.DataFrame | None:
        # numpydoc ignore=RT01
        """Return the DWI data."""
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
        Write DWI json sidecar and data files.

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


class DWIChunk(Entity):
    """
    Represent a DWI chunk.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing chunk-level DWI files.
    chunk_id : int
        Numeric chunk identifier used to resolve ``chunk-<index>`` entities.
    top_level_entity : DWIRun | DWIPart
        Top level entity object.
    dwi_type : str
        The dwi_type of data that is being handled.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`DWIRun`
        Potential parent run object.
    :py:class:`DWIPart`
        Potential parent part object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        chunk_id: int,
        top_level_entity: "DWIRun | DWIPart",
        dwi_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="chunk",
            _entity_id=str(chunk_id),
            _virtual_entity=virtual_entity,
        )

        self.dwi_type: str = dwi_type

        self.chunk_id = f"chunk-{chunk_id}"

        self._data_classes: dict[str, DWIData] | None = None

        self.root = pathlib.Path(base_path)

        self.top_level_entity: DWIRun | DWIPart | None = top_level_entity

        set_attr_from_dict(self, kwargs)

    @property
    def data_classes(self) -> dict[str, DWIData] | None:
        # numpydoc ignore=RT01
        """Return data classes for the DWI chunks."""
        if not self._data_classes:
            self._data_classes = {}

            entities = self.get_top_level_entities()
            directories = get_higher_directories(self.root)

            if self.dwi_type not in {"participant", "scanner_generated"}:
                warn(f"Unknown dwi_type given: {self.dwi_type}.", UserWarning)
                return None

            file_endings_dict = {
                "participant": DWI_PATIENT_IMAGE_SUFFIX,
                "scanner_generated": DWI_SCANNER_GENERATED_IMAGE_SUFFIX,
            }
            for ending in file_endings_dict[self.dwi_type]:
                json_path = get_json_files(directories, ending, entities)
                json_content = {}
                if json_path is not None:
                    json_content = parse_json_sidecar(
                        json_path, DWI_SCHEMAS, string_manipulation=to_snakecase
                    )
                    self._data_classes[ending] = DWIData(
                        chunk=self,
                        file_ending=ending,
                        hardware=MRIHardware(**json_content["hardware"]),
                        institution=Institution(**json_content["institution"]),
                        **json_content["rest"],
                    )
                else:  # TODO check which extensions are possible
                    other_path = get_files(
                        self.root, "nii", ending, entities, allow_compression=True
                    )
                    if other_path is None:
                        other_path = get_files(self.root, "ome.zarr", ending, entities)
                    if other_path is not None:
                        self._data_classes[ending] = DWIData(
                            chunk=self,
                            file_ending=ending,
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
        assert self.top_level_entity is not None
        entities = self.top_level_entity.get_top_level_entities()
        entities.append(self.chunk_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Chunk-level DWI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.data_classes:
            for dc in self.data_classes.values():
                dc.write(output_path)


class DWIPart(Entity):
    """
    Represent a DWI part.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing part-level DWI files.
    part_id : str
        Part identifier used to resolve ``part-<label>`` entities.
    run : DWIRun
        Top level run object.
    dwi_type : str
        The type of data that is being handled (participant).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`DWIRun`
        Parent run object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        part_id: str,
        run: "DWIRun",
        dwi_type: str = "participant",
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

        self.dwi_type: str = dwi_type

        self._chunks: dict[str, DWIChunk] | None = None

        self.root = pathlib.Path(base_path)

        self.run: DWIRun | None = run

        set_attr_from_dict(self, kwargs)

    @property
    def chunks(self) -> dict[str, DWIChunk] | None:
        # numpydoc ignore=RT01
        """Return chunks discovered for the DWI part."""
        if not self._chunks:
            self._chunks = {}

            chunk_entities = get_next_entity_ids(
                self.root, "chunk", self.get_top_level_entities()
            )
            for key, value in chunk_entities.items():
                self._chunks[key] = DWIChunk(
                    base_path=self.root,
                    chunk_id=int(key.removeprefix("chunk-")),
                    top_level_entity=self,
                    dwi_type=self.dwi_type,
                    virtual_entity=value,
                )

        return self._chunks

    @chunks.setter
    def chunks(
        self,
        value: MutableSequence[DWIChunk] | dict[str, DWIChunk],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, DWIChunk) for entry in value):
                self._chunks = {}
                for entry in value:
                    assert isinstance(entry, DWIChunk)
                    assert isinstance(entry.chunk_id, str)
                    self._chunks.update({entry.chunk_id: entry})
            else:
                raise TypeError("Field `Chunk` must be a list of DWIChunk objects")
        elif isinstance(value, dict):
            self._chunks = value
        else:
            raise TypeError("Field `Chunk` must be a list of DWIChunk objects")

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
        entities.append(self.part_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Part-level DWI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.chunks is not None:
            write_entities(output_path, self.chunks.values())


class DWIRun(Run):
    """
    Represent a DWI run.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing run-level DWI files.
    run_id : int
        Numeric run identifier used to resolve ``run-<index>`` entities.
    direction : DWIPhaseEncodingDirection
        Top level direction object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`DWIPhaseEncodingDirection`
        Parent direction object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        run_id: int,
        direction: "DWIPhaseEncodingDirection",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            base_path=base_path, run_id=run_id, virtual_entity=virtual_entity
        )

        self.root = pathlib.Path(base_path)

        self.direction: DWIPhaseEncodingDirection | None = direction

        self._scanner_generated_chunks: dict[str, DWIChunk] | None = None
        self._participant_data_parts: dict[str, DWIPart] | None = None

        set_attr_from_dict(self, kwargs)

    @property
    def scanner_generated_chunks(self) -> dict[str, DWIChunk] | None:
        # numpydoc ignore=RT01
        """Return chunks discovered for the DWI run."""
        if not self._scanner_generated_chunks:
            self._scanner_generated_chunks = {}

            chunk_entities = get_next_entity_ids(
                self.root, "chunk", self.get_top_level_entities()
            )
            for key, value in chunk_entities.items():
                self._scanner_generated_chunks[key] = DWIChunk(
                    base_path=self.root,
                    chunk_id=int(key.removeprefix("chunk-")),
                    top_level_entity=self,
                    dwi_type="scanner_generated",
                    virtual_entity=value,
                )

        return self._scanner_generated_chunks

    @scanner_generated_chunks.setter
    def scanner_generated_chunks(
        self, value: MutableSequence[DWIChunk] | dict[str, DWIChunk]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, DWIChunk) for entry in value):
                self._scanner_generated_chunks = {}
                for entry in value:
                    assert isinstance(entry, DWIChunk)
                    assert isinstance(entry.chunk_id, str)
                    self._scanner_generated_chunks.update({entry.chunk_id: entry})
            else:
                raise TypeError("Field `Chunk` must be a list of DWIChunk objects")
        elif isinstance(value, dict):
            self._scanner_generated_chunks = value
        else:
            raise TypeError("Field `Chunk` must be a list of DWIChunk objects")

    @property
    def participant_data_parts(self) -> dict[str, DWIPart] | None:
        # numpydoc ignore=RT01
        """Return parts discovered for the DWI run."""
        if not self._participant_data_parts:
            self._participant_data_parts = {}

            part_entities = get_next_entity_ids(
                self.root, "part", self.get_top_level_entities()
            )
            for key, value in part_entities.items():
                self._participant_data_parts[key] = DWIPart(
                    base_path=self.root,
                    part_id=key.removeprefix("part-"),
                    run=self,
                    dwi_type="participant",
                    virtual_entity=value,
                )

        return self._participant_data_parts

    @participant_data_parts.setter
    def participant_data_parts(
        self, value: MutableSequence[DWIPart] | dict[str, DWIPart]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, DWIPart) for entry in value):
                self._participant_data_parts = {}
                for entry in value:
                    assert isinstance(entry, DWIPart)
                    assert isinstance(entry.part_id, str)
                    self._participant_data_parts.update({entry.part_id: entry})
            else:
                raise TypeError("Field `Part` must be a list of DWIPart objects")
        elif isinstance(value, dict):
            self._participant_data_parts = value
        else:
            raise TypeError("Field `Part` must be a list of DWIPart objects")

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
        Write run-level DWI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        super().write(output_path)
        if self.scanner_generated_chunks:
            write_entities(output_path, self.scanner_generated_chunks.values())
        if self.participant_data_parts:
            write_entities(output_path, self.participant_data_parts.values())


class DWIPhaseEncodingDirection(Entity):
    """
    Represent a DWI phase encoding direction.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing direction-level DWI files.
    direction_id : str
        Direction identifier used to resolve ``dir-<label>`` entities.
    reconstruction : DWIReconstruction
        Top level direction object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`DWIReconstruction`
        Parent reconstruction object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        direction_id: str,
        reconstruction: "DWIReconstruction",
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

        self._runs: dict[str, DWIRun] | None = None

        self.root = pathlib.Path(base_path)

        self.reconstruction: DWIReconstruction | None = reconstruction

        set_attr_from_dict(self, kwargs)

    @property
    def runs(self) -> dict[str, DWIRun]:
        # numpydoc ignore=RT01
        """Return runs discovered for the DWI direction."""
        if not self._runs:
            self._runs = {}

            run_entities = get_next_entity_ids(
                self.root, "run", self.get_top_level_entities()
            )
            for key, value in run_entities.items():
                self._runs[key] = DWIRun(
                    base_path=self.root,
                    run_id=int(key.removeprefix("run-")),
                    direction=self,
                    virtual_entity=value,
                )

        return self._runs

    @runs.setter
    def runs(
        self,
        value: MutableSequence[DWIRun] | dict[str, DWIRun],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, DWIRun) for entry in value):
                self._runs = {}
                for entry in value:
                    assert isinstance(entry, DWIRun)
                    assert isinstance(entry.run_id, str)
                    self._runs.update({entry.run_id: entry})
            else:
                raise TypeError("Field `Run` must be a list of DWIRun objects")
        elif isinstance(value, dict):
            self._runs = value
        else:
            raise TypeError("Field `Run` must be a list of DWIRun objects")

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
        Write Direction-level DWI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.runs.values())


class DWIReconstruction(Entity):
    """
    Represent a DWI reconstruction.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing reconstruction-level DWI files.
    reconstruction_id : str
        Reconstruction identifier used to resolve ``rec-<label>`` entities.
    acquisition : DWIAcquisition
        Top level acquisition object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`DWIAcquisition`
        Parent contrast_enhancing_agent object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        reconstruction_id: str,
        acquisition: "DWIAcquisition",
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

        self._directions: dict[str, DWIPhaseEncodingDirection] | None = None

        self.root = pathlib.Path(base_path)

        self.acquisition: DWIAcquisition | None = acquisition

        set_attr_from_dict(self, kwargs)

    @property
    def directions(self) -> dict[str, DWIPhaseEncodingDirection]:
        # numpydoc ignore=RT01
        """Return phase encoding directions discovered for the DWI reconstruction."""
        if not self._directions:
            self._directions = {}

            dir_entities = get_next_entity_ids(
                self.root, "dir", self.get_top_level_entities()
            )
            for key, value in dir_entities.items():
                self._directions[key] = DWIPhaseEncodingDirection(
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
            MutableSequence[DWIPhaseEncodingDirection]
            | dict[str, DWIPhaseEncodingDirection]
        ),
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, DWIPhaseEncodingDirection) for entry in value):
                self._directions = {}
                for entry in value:
                    assert isinstance(entry, DWIPhaseEncodingDirection)
                    assert isinstance(entry.direction_id, str)
                    self._directions.update({entry.direction_id: entry})
            else:
                raise TypeError(
                    "Field `Direction` must be a "
                    "list of DWIPhaseEncodingDirection objects"
                )
        elif isinstance(value, dict):
            self._directions = value
        else:
            raise TypeError(
                "Field `Direction` must be a list of DWIPhaseEncodingDirection objects"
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
        Write Reconstruction-level DWI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.directions.values())


class DWIAcquisition(Entity):
    """
    Represent a DWI acquisition.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing acquisition-level DWI files.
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

        self._reconstructions: dict[str, DWIReconstruction] | None = None

        self.root = pathlib.Path(base_path)

        self.datatype: Datatype | None = None

        set_attr_from_dict(self, kwargs)

    @property
    def reconstructions(self) -> dict[str, DWIReconstruction]:
        # numpydoc ignore=RT01
        """Return reconstrunćtions discovered for the DWI acquisition."""
        if not self._reconstructions:
            self._reconstructions = {}

            rec_entities = get_next_entity_ids(
                self.root, "rec", self.get_top_level_entities()
            )
            for key, value in rec_entities.items():
                self._reconstructions[key] = DWIReconstruction(
                    base_path=self.root,
                    reconstruction_id=key,
                    acquisition=self,
                    virtual_entity=value,
                )

        return self._reconstructions

    @reconstructions.setter
    def reconstructions(
        self,
        value: MutableSequence[DWIReconstruction] | dict[str, DWIReconstruction],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, DWIReconstruction) for entry in value):
                self._reconstructions = {}
                for entry in value:
                    assert isinstance(entry, DWIReconstruction)
                    assert isinstance(entry.reconstruction_id, str)
                    self._reconstructions.update({entry.reconstruction_id: entry})
            else:
                raise TypeError(
                    "Field `Reconstruction` must be a list of DWIReconstruction objects"
                )
        elif isinstance(value, dict):
            self._reconstructions = value
        else:
            raise TypeError(
                "Field `Reconstruction` must be a list of DWIReconstruction objects"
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
        Write Acquisition-level DWI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.reconstructions is not None:
            write_entities(output_path, self.reconstructions.values())

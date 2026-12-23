"""
Anat extension models for BIDS anatomical MRI datasets.

This module implements Anat-specific classes.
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


ANAT_NON_PARAMETRIC_SMRI_SUFFIX = {
    "FLAIR",
    "PDT2",
    "PDw",
    "T1w",
    "T2starw",
    "T2w",
    "angio",
    "implaneT1",
    "inplaneT2",
}

ANAT_PARAMETRIC_SMRI_SUFFIX = {
    "Chimap",
    "M0map",
    "MTRmap",
    "MTVmap",
    "MTsat",
    "MWFmap",
    "PDmap",
    "R1map",
    "R2map",
    "R2starmap",
    "RB1map",
    "S0map",
    "T1map",
    "T1rho",
    "T2map",
    "T2starmap",
    "TB1map",
}


ANAT_SCHEMAS = {
    "task": {
        "task_name",
        "task_description",
        "instructions",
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


class AnatData(MRICommonMetadata):
    """
    Represent a structural MRI data object to handle the (meta)data.

    Parameters
    ----------
    chunk : AnatChunk
        Top level chunk entity.
    file_ending : str
        Ending/Type of the data files (eg. `T1w`).
    **kwargs : Any
        Optional inherited description metadata.

    See Also
    --------
    :py:class:`AnatChunk`
        Parent chunk object.
    """

    def __init__(self, chunk: "AnatChunk", file_ending: str, **kwargs: Any):
        super().__init__()
        self._chunk: AnatChunk | None = chunk
        self._file_ending: str = file_ending
        self._datafile_extension: str = "nii.gz"
        self._description: dict | None = None

        self.contrast_bolus_ingredient: str | None = None
        self.repetition_time_excitation: float | int | None = None
        self.repetition_time_preparation: float | int | Sequence[float | int] | None = (
            None
        )

        self._data: pd.DataFrame | None = None

        set_attr_from_dict(self, kwargs)

    @property
    def data(self) -> pd.DataFrame | None:
        # numpydoc ignore=RT01
        """Return the MRI data."""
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


class AnatChunk(Entity):
    """
    Represent a structural MRI chunk.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing chunk-level structural MRI files.
    chunk_id : int
        Numeric chunk identifier used to resolve ``chunk-<index>`` entities.
    top_level_entity : AnatRun | AnatPart | AnatCorrespondingModality
        Top level entity object.
    anat_type : str
        The anat_type of data that is being handled.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`AnatRun`
        Potential parent run object.
    :py:class:`AnatPart`
        Potential parent part object.
    :py:class:`AnatCorrespondingModality`
        Potential parent modality object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        chunk_id: int,
        top_level_entity: "AnatRun | AnatPart | AnatCorrespondingModality",
        anat_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="chunk",
            _entity_id=str(chunk_id),
            _virtual_entity=virtual_entity,
        )

        self.anat_type: str = anat_type

        self.chunk_id = f"chunk-{chunk_id}"

        self._data_classes: dict[str, AnatData] | None = None

        self.root = pathlib.Path(base_path)

        self.top_level_entity: AnatRun | AnatPart | AnatCorrespondingModality | None = (
            top_level_entity
        )

        set_attr_from_dict(self, kwargs)

    @property
    def data_classes(self) -> dict[str, AnatData] | None:
        # numpydoc ignore=RT01
        """Return data classes for the structural MRI chunks."""
        if not self._data_classes:
            self._data_classes = {}

            entities = self.get_top_level_entities()
            directories = get_higher_directories(self.root)

            if self.anat_type not in {
                "non-parametric",
                "non-parametric-UNIT1",
                "parametric",
                "defacemask",
            }:
                warn(f"Unknown anat_type given: {self.anat_type}.", UserWarning)
                return None

            file_endings_dict = {
                "non-parametric": ANAT_NON_PARAMETRIC_SMRI_SUFFIX,
                "non-parametric-UNIT1": "UNIT1",
                "parametric": ANAT_PARAMETRIC_SMRI_SUFFIX,
                "defacemask": "defacemask",
            }
            for ending in file_endings_dict[self.anat_type]:
                json_path = get_json_files(directories, ending, entities)
                json_content = {}
                if json_path is not None:
                    json_content = parse_json_sidecar(
                        json_path, ANAT_SCHEMAS, string_manipulation=to_snakecase
                    )
                    self._data_classes[ending] = AnatData(
                        chunk=self,
                        file_ending=ending,
                        hardware=MRIHardware(**json_content["hardware"]),
                        institution=Institution(**json_content["institution"]),
                        _description=json_content["task"],
                        **json_content["rest"],
                    )
                else:  # allow files without a json sidecar
                    other_path = get_files(
                        self.root, "nii", ending, entities, allow_compression=True
                    )
                    if other_path is None:
                        other_path = get_files(self.root, "ome.zarr", ending, entities)
                    if other_path is not None:
                        self._data_classes[ending] = AnatData(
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
        Write Chunk-level structural MRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.data_classes:
            for dc in self.data_classes.values():
                dc.write(output_path)


class AnatPart(Entity):
    """
    Represent a structural MRI part.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing part-level structural MRI files.
    part_id : str
        Part identifier used to resolve ``part-<label>`` entities.
    echo : AnatEcho
        Top level echo object.
    anat_type : str
        The anat_type of data that is being handled (defacemask).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`AnatEcho`
        Parent echo object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        part_id: str,
        echo: "AnatEcho",
        anat_type: str = "non-parametric",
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

        self.anat_type: str = anat_type

        self._chunks: dict[str, AnatChunk] | None = None

        self.root = pathlib.Path(base_path)

        self.echo: AnatEcho | None = echo

        set_attr_from_dict(self, kwargs)

    @property
    def chunks(self) -> dict[str, AnatChunk] | None:
        # numpydoc ignore=RT01
        """Return chunks discovered for the structural MRI part."""
        if not self._chunks:
            self._chunks = {}

            chunk_entities = get_next_entity_ids(
                self.root, "chunk", self.get_top_level_entities()
            )
            for key, value in chunk_entities.items():
                self._chunks[key] = AnatChunk(
                    base_path=self.root,
                    chunk_id=int(key.removeprefix("chunk-")),
                    top_level_entity=self,
                    anat_type=self.anat_type,
                    virtual_entity=value,
                )

        return self._chunks

    @chunks.setter
    def chunks(
        self,
        value: MutableSequence[AnatChunk] | dict[str, AnatChunk],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, AnatChunk) for entry in value):
                self._chunks = {}
                for entry in value:
                    assert isinstance(entry, AnatChunk)
                    assert isinstance(entry.chunk_id, str)
                    self._chunks.update({entry.chunk_id: entry})
            else:
                raise TypeError("Field `Chunk` must be a list of AnatChunk objects")
        elif isinstance(value, dict):
            self._chunks = value
        else:
            raise TypeError("Field `Chunk` must be a list of AnatChunk objects")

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
        Write Part-level structural MRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.chunks is not None:
            write_entities(output_path, self.chunks.values())


class AnatEcho(Entity):
    """
    Represent a structural MRI echo.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing echo-level structural MRI files.
    echo_id : str
        Numeric echo identifier used to resolve ``echo-<index>`` entities.
    run : AnatRun
        Top level run object.
    anat_type : str
        The anat_type of data that is being handled (defacemask).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`AnatRun`
        Parent run object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        echo_id: int,
        run: "AnatRun",
        anat_type: str = "non-parametric",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="echo",
            _entity_id=str(echo_id),
            _virtual_entity=virtual_entity,
        )

        self.anat_type: str = anat_type

        self.echo_id = f"echo-{echo_id}"

        self._parts: dict[str, AnatPart] | None = None

        self.root = pathlib.Path(base_path)

        self.run: AnatRun | None = run

        set_attr_from_dict(self, kwargs)

    @property
    def parts(self) -> dict[str, AnatPart] | None:
        # numpydoc ignore=RT01
        """Return parts discovered for the structural MRI echo."""
        if not self._parts:
            self._parts = {}

            part_entities = get_next_entity_ids(
                self.root, "part", self.get_top_level_entities()
            )
            for key, value in part_entities.items():
                self._parts[key] = AnatPart(
                    base_path=self.root,
                    part_id=key.removeprefix("part-"),
                    echo=self,
                    anat_type=self.anat_type,
                    virtual_entity=value,
                )

        return self._parts

    @parts.setter
    def parts(
        self,
        value: MutableSequence[AnatPart] | dict[str, AnatPart],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, AnatPart) for entry in value):
                self._parts = {}
                for entry in value:
                    assert isinstance(entry, AnatPart)
                    assert isinstance(entry.part_id, str)
                    self._parts.update({f"part-{entry.part_id}": entry})
            else:
                raise TypeError("Field `Part` must be a list of AnatPart objects")
        elif isinstance(value, dict):
            self._parts = value
        else:
            raise TypeError("Field `Part` must be a list of AnatPart objects")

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
        entities.append(self.echo_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Echo-level structural MRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.parts is not None:
            write_entities(output_path, self.parts.values())


class AnatCorrespondingModality(Entity):
    """
    Represent a structural MRI corresponding modality.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing modality-level structural MRI files.
    modality_id : str
        Modality identifier used to resolve ``mod-<label>`` entities.
    run : AnatRun
        Top level run object.
    anat_type : str
        The anat_type of data that is being handled (defacemask).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`AnatRun`
        Parent run object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        modality_id: str,
        run: "AnatRun",
        anat_type: str = "defacemask",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="mod",
            _entity_id=modality_id,
            _virtual_entity=virtual_entity,
        )

        self.anat_type: str = anat_type

        self.modality_id = modality_id
        if not modality_id.startswith("mod-"):
            self.modality_id = f"mod-{modality_id}"

        self._chunks: dict[str, AnatChunk] | None = None

        self.root = pathlib.Path(base_path)

        self.run: AnatRun | None = run

        set_attr_from_dict(self, kwargs)

    @property
    def chunks(self) -> dict[str, AnatChunk] | None:
        # numpydoc ignore=RT01
        """Return chunks discovered for the structural MRI modality."""
        if not self._chunks:
            self._chunks = {}

            chunk_entities = get_next_entity_ids(
                self.root, "chunk", self.get_top_level_entities()
            )
            for key, value in chunk_entities.items():
                self._chunks[key] = AnatChunk(
                    base_path=self.root,
                    chunk_id=int(key.removeprefix("chunk-")),
                    top_level_entity=self,
                    anat_type=self.anat_type,
                    virtual_entity=value,
                )

        return self._chunks

    @chunks.setter
    def chunks(
        self,
        value: MutableSequence[AnatChunk] | dict[str, AnatChunk],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, AnatChunk) for entry in value):
                self._chunks = {}
                for entry in value:
                    assert isinstance(entry, AnatChunk)
                    assert isinstance(entry.chunk_id, str)
                    self._chunks.update({entry.chunk_id: entry})
            else:
                raise TypeError("Field `Chunk` must be a list of AnatChunk objects")
        elif isinstance(value, dict):
            self._chunks = value
        else:
            raise TypeError("Field `Chunk` must be a list of AnatChunk objects")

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
        Write modality-level structural MRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.chunks is not None:
            write_entities(output_path, self.chunks.values())


class AnatRun(Run):
    """
    Represent a structural MRI run.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing run-level structural MRI files.
    run_id : int
        Numeric run identifier used to resolve ``run-<index>`` entities.
    reconstruction : AnatReconstruction
        Top level reconstruction object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`AnatReconstruction`
        Parent reconstruction object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        run_id: int,
        reconstruction: "AnatReconstruction",
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            base_path=base_path, run_id=run_id, virtual_entity=virtual_entity
        )

        self._non_parametric_echos: dict[str, AnatEcho] | None = None
        self._non_parametric_unit1_chunks: dict[str, AnatChunk] | None = None
        self._parametric_chunks: dict[str, AnatChunk] | None = None
        self._defacemask_modalities: dict[str, AnatCorrespondingModality] | None = None

        self.root = pathlib.Path(base_path)

        self.reconstruction: AnatReconstruction | None = reconstruction

        self._events: Sequence[Event] | None = None

        set_attr_from_dict(self, kwargs)

    @property
    def non_parametric_echos(self) -> dict[str, AnatEcho]:
        # numpydoc ignore=RT01
        """Return echos discovered for the non-parametric structural MRI run."""
        if not self._non_parametric_echos:
            self._non_parametric_echos = {}

            echo_entities = get_next_entity_ids(
                self.root,
                "echo",
                self.get_top_level_entities(),
                file_ending=ANAT_NON_PARAMETRIC_SMRI_SUFFIX,
            )
            for key, value in echo_entities.items():
                self._non_parametric_echos[key] = AnatEcho(
                    base_path=self.root,
                    echo_id=int(key.removeprefix("echo-")),
                    run=self,
                    anat_type="non-parametric",
                    virtual_entity=value,
                )

        return self._non_parametric_echos

    @non_parametric_echos.setter
    def non_parametric_echos(
        self, value: MutableSequence[AnatEcho] | dict[str, AnatEcho]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, AnatEcho) for entry in value):
                self._non_parametric_echos = {}
                for entry in value:
                    assert isinstance(entry, AnatEcho)
                    assert isinstance(entry.echo_id, str)
                    self._non_parametric_echos.update({entry.echo_id: entry})
            else:
                raise TypeError("Field `Echo` must be a list of AnatEcho objects")
        elif isinstance(value, dict):
            self._non_parametric_echos = value
        else:
            raise TypeError("Field `Echo` must be a list of AnatEcho objects")

    @property
    def non_parametric_unit1_chunks(self) -> dict[str, AnatChunk]:
        # numpydoc ignore=RT01
        """Return UNIT1 chunks discovered for the non-parametric structural MRI run."""
        if not self._non_parametric_unit1_chunks:
            self._non_parametric_unit1_chunks = {}

            chunk_entities = get_next_entity_ids(
                self.root,
                "chunk",
                self.get_top_level_entities(),
                file_ending="UNIT1",
            )
            for key, value in chunk_entities.items():
                self._non_parametric_unit1_chunks[key] = AnatChunk(
                    base_path=self.root,
                    chunk_id=int(key.removeprefix("chunk-")),
                    top_level_entity=self,
                    anat_type="non-parametric-UNIT1",
                    virtual_entity=value,
                )

        return self._non_parametric_unit1_chunks

    @non_parametric_unit1_chunks.setter
    def non_parametric_unit1_chunks(
        self, value: MutableSequence[AnatChunk] | dict[str, AnatChunk]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, AnatChunk) for entry in value):
                self._non_parametric_unit1_chunks = {}
                for entry in value:
                    assert isinstance(entry, AnatChunk)
                    assert isinstance(entry.chunk_id, str)
                    self._non_parametric_unit1_chunks.update({entry.chunk_id: entry})
            else:
                raise TypeError("Field `Chunk` must be a list of AnatChunk objects")
        elif isinstance(value, dict):
            self._non_parametric_unit1_chunks = value
        else:
            raise TypeError("Field `Chunk` must be a list of AnatChunk objects")

    @property
    def parametric_chunks(self) -> dict[str, AnatChunk]:
        # numpydoc ignore=RT01
        """Return chunks discovered for the parametric structural MRI run."""
        if not self._parametric_chunks:
            self._parametric_chunks = {}

            chunk_entities = get_next_entity_ids(
                self.root,
                "chunk",
                self.get_top_level_entities(),
                file_ending=ANAT_PARAMETRIC_SMRI_SUFFIX,
            )
            for key, value in chunk_entities.items():
                self._parametric_chunks[key] = AnatChunk(
                    base_path=self.root,
                    chunk_id=int(key.removeprefix("chunk-")),
                    top_level_entity=self,
                    anat_type="parametric",
                    virtual_entity=value,
                )

        return self._parametric_chunks

    @parametric_chunks.setter
    def parametric_chunks(
        self, value: MutableSequence[AnatChunk] | dict[str, AnatChunk]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, AnatChunk) for entry in value):
                self._parametric_chunks = {}
                for entry in value:
                    assert isinstance(entry, AnatChunk)
                    assert isinstance(entry.chunk_id, str)
                    self._parametric_chunks.update({entry.chunk_id: entry})
            else:
                raise TypeError("Field `Chunk` must be a list of AnatChunk objects")
        elif isinstance(value, dict):
            self._parametric_chunks = value
        else:
            raise TypeError("Field `Chunk` must be a list of AnatChunk objects")

    @property
    def defacemask_modalities(self) -> dict[str, AnatCorrespondingModality]:
        # numpydoc ignore=RT01
        """Return modalities discovered for the defacemask structural MRI run."""
        if not self._defacemask_modalities:
            self._defacemask_modalities = {}

            chunk_entities = get_next_entity_ids(
                self.root,
                "chunk",
                self.get_top_level_entities(),
                file_ending="defacemask",
            )
            for key, value in chunk_entities.items():
                self._defacemask_modalities[key] = AnatCorrespondingModality(
                    base_path=self.root,
                    modality_id=key,
                    run=self,
                    anat_type="defacemask",
                    virtual_entity=value,
                )

        return self._defacemask_modalities

    @defacemask_modalities.setter
    def defacemask_modalities(
        self,
        value: (
            MutableSequence[AnatCorrespondingModality]
            | dict[str, AnatCorrespondingModality]
        ),
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, AnatCorrespondingModality) for entry in value):
                self._defacemask_modalities = {}
                for entry in value:
                    assert isinstance(entry, AnatCorrespondingModality)
                    assert isinstance(entry.modality_id, str)
                    self._defacemask_modalities.update({entry.modality_id: entry})
            else:
                raise TypeError(
                    "Field `Modality` must be a list of "
                    "AnatCorrespondingModality objects"
                )
        elif isinstance(value, dict):
            self._defacemask_modalities = value
        else:
            raise TypeError(
                "Field `Modality` must be a list of AnatCorrespondingModality objects"
            )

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
        entities.append(self.run_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write run-level structural MRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.non_parametric_echos is not None:
            write_entities(output_path, self.non_parametric_echos.values())
        if self.non_parametric_unit1_chunks is not None:
            write_entities(output_path, self.non_parametric_unit1_chunks.values())
        if self.parametric_chunks is not None:
            write_entities(output_path, self.parametric_chunks.values())
        if self.defacemask_modalities is not None:
            write_entities(output_path, self.defacemask_modalities.values())


class AnatReconstruction(Entity):
    """
    Represent a structural MRI reconstruction.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing reconstruction-level structural MRI files.
    reconstruction_id : str
        Reconstruction identifier used to resolve ``rec-<label>`` entities.
    contrast_enhancing_agent : AnatContrastEnhancingAgent
        Top level contrast_enhancing_agent object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`AnatContrastEnhancingAgent`
        Parent contrast_enhancing_agent object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        reconstruction_id: str,
        contrast_enhancing_agent: "AnatContrastEnhancingAgent",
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

        self._runs: dict[str, AnatRun] | None = None

        self.root = pathlib.Path(base_path)

        self.contrast_enhancing_agent: AnatContrastEnhancingAgent | None = (
            contrast_enhancing_agent
        )

        set_attr_from_dict(self, kwargs)

    @property
    def runs(self) -> dict[str, AnatRun]:
        # numpydoc ignore=RT01
        """Return runs discovered for the structural MRI reconstruction."""
        if not self._runs:
            self._runs = {}

            run_entities = get_next_entity_ids(
                self.root, "run", self.get_top_level_entities()
            )
            for key, value in run_entities.items():
                self._runs[key] = AnatRun(
                    base_path=self.root,
                    run_id=int(key.removeprefix("run-")),
                    reconstruction=self,
                    virtual_entity=value,
                )

        return self._runs

    @runs.setter
    def runs(
        self,
        value: MutableSequence[AnatRun] | dict[str, AnatRun],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, AnatRun) for entry in value):
                self._runs = {}
                for entry in value:
                    assert isinstance(entry, AnatRun)
                    assert isinstance(entry.run_id, str)
                    self._runs.update({entry.run_id: entry})
            else:
                raise TypeError("Field `Run` must be a list of AnatRun objects")
        elif isinstance(value, dict):
            self._runs = value
        else:
            raise TypeError("Field `Run` must be a list of AnatRun objects")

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
        Write Reconstruction-level structural MRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.runs.values())


class AnatContrastEnhancingAgent(Entity):
    """
    Represent a structural MRI contrast enhancing agent.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing ce-level structural MRI files.
    contrast_enhancing_agent_id : str
        CEA identifier used to resolve ``ce-<label>`` entities.
    acquisition : AnatAcquisition
        Top level acquisition object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`AnatAcquisition`
        Parent acquisition object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        contrast_enhancing_agent_id: str,
        acquisition: "AnatAcquisition",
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

        self._reconstructions: dict[str, AnatReconstruction] | None = None

        self.root = pathlib.Path(base_path)

        self.acquisition: AnatAcquisition | None = acquisition

        set_attr_from_dict(self, kwargs)

    @property
    def reconstructions(self) -> dict[str, AnatReconstruction]:
        # numpydoc ignore=RT01
        """Return reconstrunćtions discovered for the structural MRI ce."""
        if not self._reconstructions:
            self._reconstructions = {}

            rec_entities = get_next_entity_ids(
                self.root, "rec", self.get_top_level_entities()
            )
            for key, value in rec_entities.items():
                self._reconstructions[key] = AnatReconstruction(
                    base_path=self.root,
                    reconstruction_id=key,
                    contrast_enhancing_agent=self,
                    virtual_entity=value,
                )

        return self._reconstructions

    @reconstructions.setter
    def reconstructions(
        self,
        value: MutableSequence[AnatReconstruction] | dict[str, AnatReconstruction],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, AnatReconstruction) for entry in value):
                self._reconstructions = {}
                for entry in value:
                    assert isinstance(entry, AnatReconstruction)
                    assert isinstance(entry.reconstruction_id, str)
                    self._reconstructions.update({entry.reconstruction_id: entry})
            else:
                raise TypeError(
                    "Field `Reconstruction` must be a "
                    "list of AnatReconstruction objects"
                )
        elif isinstance(value, dict):
            self._reconstructions = value
        else:
            raise TypeError(
                "Field `Reconstruction` must be a list of AnatReconstruction objects"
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
        Write ContrastEnhancingAgent-level structural MRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.reconstructions.values())


class AnatAcquisition(Entity):
    """
    Represent a structural MRI acquisition.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing acquisition-level structural MRI files.
    acquisition_id : str
        Acquisition identifier used to resolve ``acq-<label>`` entities.
    task : AnatTask
        Top level task object.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`AnatTask`
        Parent tsak object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        acquisition_id: str,
        task: "AnatTask",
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
            dict[str, AnatContrastEnhancingAgent] | None
        ) = None

        self.root = pathlib.Path(base_path)

        self.task: AnatTask | None = task

        set_attr_from_dict(self, kwargs)

    @property
    def contrast_enhancing_agents(self) -> dict[str, AnatContrastEnhancingAgent]:
        # numpydoc ignore=RT01
        """Return contrast enhancing agents discovered for the anat MRI acquisition."""
        if not self._contrast_enhancing_agents:
            self._contrast_enhancing_agents = {}

            ce_entities = get_next_entity_ids(
                self.root, "ce", self.get_top_level_entities()
            )
            for key, value in ce_entities.items():
                self._contrast_enhancing_agents[key] = AnatContrastEnhancingAgent(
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
            MutableSequence[AnatContrastEnhancingAgent]
            | dict[str, AnatContrastEnhancingAgent]
        ),
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, AnatContrastEnhancingAgent) for entry in value):
                self._contrast_enhancing_agents = {}
                for entry in value:
                    assert isinstance(entry, AnatContrastEnhancingAgent)
                    assert isinstance(entry.contrast_enhancing_agent_id, str)
                    self._contrast_enhancing_agents.update(
                        {entry.contrast_enhancing_agent_id: entry}
                    )
            else:
                raise TypeError(
                    "Field `ContrastEnhancingAgent` must be a "
                    "list of AnatContrastEnhancingAgent objects"
                )
        elif isinstance(value, dict):
            self._contrast_enhancing_agents = value
        else:
            raise TypeError(
                "Field `ContrastEnhancingAgent` must be a "
                "list of AnatContrastEnhancingAgent objects"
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
        Write Acquisition-level structural MRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.contrast_enhancing_agents.values())


class AnatTask(BaseTask):
    """
    Represent a structural MRI task.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing task-level structural MRI files.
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
        task_name: str = "n/a",
        virtual_entity: bool = False,
        **kwargs: "str | Datatype | MutableSequence | MutableMapping",
    ) -> None:
        super().__init__(
            base_path=base_path,
            task_name=task_name,
            virtual_entity=virtual_entity,
            **kwargs,
        )

        self._acquisitions: dict[str, AnatAcquisition] | None = None

        self.cog_atlas_id: str | None = None
        self.cog_po_id: str | None = None

        set_attr_from_dict(self, kwargs)

    @property
    def acquisitions(self) -> dict[str, AnatAcquisition]:
        # numpydoc ignore=RT01
        """Return acquisitions discovered for the structural MRI task."""
        if not self._acquisitions:
            self._acquisitions = {}

            acquisition_entities = get_next_entity_ids(
                self.root, "acq", self.get_top_level_entities()
            )
            for key, value in acquisition_entities.items():
                self._acquisitions[key] = AnatAcquisition(
                    base_path=self.root,
                    acquisition_id=key,
                    task=self,
                    virtual_entity=value,
                )

        return self._acquisitions

    @acquisitions.setter
    def acquisitions(
        self, value: MutableSequence[str] | MutableSequence[AnatAcquisition]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, str) for entry in value):
                self._acquisitions = {}
                for entry in value:
                    assert isinstance(entry, str)  # for mypy
                    self._acquisitions.update(
                        {
                            entry: AnatAcquisition(
                                acquisition_id=entry,
                                base_path=self.root,
                                task=self,
                            )
                        }
                    )
            elif all(isinstance(entry, AnatAcquisition) for entry in value):
                self._acquisitions = {}
                for entry in value:
                    assert isinstance(entry, AnatAcquisition)
                    assert isinstance(entry.acquisition_id, str)
                    self._acquisitions.update({entry.acquisition_id: entry})
        else:
            raise TypeError(
                "Field `Acquisitions` must be a list of AnatAcquisition objects"
            )

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write task-level structural MRI files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.acquisitions.values())

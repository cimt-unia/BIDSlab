"""
Fmap extension models for BIDS fieldmap MRI datasets.

This module implements Fmap-specific classes.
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


B0_DATATYPES = {
    "magnitude1",
    "magnitude2",
    "phasediff",
    "phase1",
    "phase2",
    "fieldmap",
    "magnitude",
}

B1_DATATYPES = {
    "TB1DAM",
    "TB1map",
    "TB1EPI",
    "TB1AFI",
    "TB1RFM",
    "TB1TFL",
    "TB1SRGE",
    "RB1map",
    "RB1COR",
}


FMAP_SCHEMAS = {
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


class FmapData(MRICommonMetadata):
    """
    Represent a Fmap data object to handle the (meta)data.

    Parameters
    ----------
    chunk : FmapChunk
        Top level chunk entity.
    file_ending : str
        Ending/Type of the data files (eg. `TB1map`).
    **kwargs : Any
        Optional inherited description metadata.

    See Also
    --------
    :py:class:`FmapChunk`
        Parent chunk object.
    """

    def __init__(self, chunk: "FmapChunk", file_ending: str, **kwargs: Any):
        super().__init__()
        self._chunk: FmapChunk | None = chunk
        self._file_ending: str = file_ending
        self._datafile_extension: str = "nii.gz"
        self._description: dict | None = None

        # fmap specific metadata fields
        self.echo_time1: int | float | None = None
        self.echo_time2: int | float | None = None
        self.echo_time: int | float | None = None
        self.units: str | None = None

        self.intended_for: str | Sequence[str] | None = None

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


class FmapChunk(Entity):
    """
    Represent a Fmap chunk.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing chunk-level Fmap files.
    chunk_id : int
        Numeric chunk identifier used to resolve ``chunk-<index>`` entities.
    top_level_entity : FmapRun | FmapPart
        Top level entity object.
    fmap_type : str
        The fmap_type of data that is being handled.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FmapRun`
        Potential parent run object.
    :py:class:`FmapPart`
        Potential parent part object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        chunk_id: int,
        top_level_entity: "FmapRun | FmapPart",
        fmap_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="chunk",
            _entity_id=str(chunk_id),
            _virtual_entity=virtual_entity,
        )

        self.fmap_type: str = fmap_type

        self.chunk_id = f"chunk-{chunk_id}"

        self._data_classes: dict[str, FmapData] | None = None

        self.root = pathlib.Path(base_path)

        self.top_level_entity: FmapRun | FmapPart | None = top_level_entity

        set_attr_from_dict(self, kwargs)

    # TODO do i need to allow files without a json sidecar?
    @property
    def data_classes(self) -> dict[str, FmapData] | None:
        # numpydoc ignore=RT01
        """Return data classes for the Fmap chunks."""
        if not self._data_classes:
            self._data_classes = {}

            entities = self.get_top_level_entities()
            directories = get_higher_directories(self.root)

            if self.fmap_type not in {
                "B0",
                "B0_pepolar",
                "B1_plus_TB1map",
                "B1_plus_TB1DAM",
                "B1_plus",
                "B1_minus_RB1map",
                "B1_minus_RB1COR",
            }:
                warn(f"Unknown fmap_type given: {self.fmap_type}.", UserWarning)
                return None

            file_endings_dict = {
                "B0": B0_DATATYPES,
                "B0_pepolar": "epi",
                "B1_plus_TB1map": "TB1map",
                "B1_plus_TB1DAM": "TB1DAM",
                "B1_plus": {"TB1EPI", "TB1AFI", "TB1RFM", "TB1TFL", "TB1SRGE"},
                "B1_minus_RB1map": "RB1map",
                "B1_minus_RB1COR": "RB1COR",
            }
            for ending in file_endings_dict[self.fmap_type]:
                json_path = get_json_files(directories, ending, entities)
                json_content = {}
                if json_path is not None:
                    json_content = parse_json_sidecar(
                        json_path, FMAP_SCHEMAS, string_manipulation=to_snakecase
                    )
                    self._data_classes[ending] = FmapData(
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
        assert self.top_level_entity is not None
        entities = self.top_level_entity.get_top_level_entities()
        entities.append(self.chunk_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Chunk-level Fmap files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.data_classes:
            for dc in self.data_classes.values():
                dc.write(output_path)


class FmapPart(Entity):
    """
    Represent a Fmap part.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing part-level Fmap files.
    part_id : str
        Part identifier used to resolve ``part-<label>`` entities.
    top_level_entity : FmapInversionTime | FmapRun
        Top level inversion or run object.
    fmap_type : str
        The fmap_type of data that is being handled.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FmapInversionTime`
        Parent inversion object.
    :py:class:`FmapRun`
        Parent run object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        part_id: str,
        top_level_entity: "FmapInversionTime | FmapRun",
        fmap_type: str,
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

        self.fmap_type: str = fmap_type

        self._chunks: dict[str, FmapChunk] | None = None

        self.root = pathlib.Path(base_path)

        self.top_level_entity: FmapInversionTime | FmapRun | None = top_level_entity

        set_attr_from_dict(self, kwargs)

    @property
    def chunks(self) -> dict[str, FmapChunk] | None:
        # numpydoc ignore=RT01
        """Return chunks discovered for the Fmap part."""
        if not self._chunks:
            self._chunks = {}

            file_ending_dict = {
                "B0_pepolar": "epi",
                "B1_minus_RB1COR": "RB1COR",
                "B1_plus": {
                    "TB1EPI",
                    "TB1AFI",
                    "TB1RFM",
                    "TB1TFL",
                    "TB1SRGE",
                    "RB1map",
                    "RB1COR",
                },
                "B1_plus_TB1DAM": "TB1DAM",
            }

            chunk_entities = get_next_entity_ids(
                self.root,
                "chunk",
                self.get_top_level_entities(),
                file_ending=file_ending_dict.get(self.fmap_type, {}),
            )
            for key, value in chunk_entities.items():
                self._chunks[key] = FmapChunk(
                    base_path=self.root,
                    chunk_id=int(key.removeprefix("chunk-")),
                    top_level_entity=self,
                    fmap_type=self.fmap_type,
                    virtual_entity=value,
                )

        return self._chunks

    @chunks.setter
    def chunks(
        self,
        value: MutableSequence[FmapChunk] | dict[str, FmapChunk],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapChunk) for entry in value):
                self._chunks = {}
                for entry in value:
                    assert isinstance(entry, FmapChunk)
                    assert isinstance(entry.chunk_id, str)
                    self._chunks.update({entry.chunk_id: entry})
            else:
                raise TypeError("Field `Chunk` must be a list of FmapChunk objects")
        elif isinstance(value, dict):
            self._chunks = value
        else:
            raise TypeError("Field `Chunk` must be a list of FmapChunk objects")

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
        entities.append(self.part_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write Part-level Fmap files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.chunks is not None:
            write_entities(output_path, self.chunks.values())


class FmapInversionTime(Entity):
    """
    Represent a Fmap inversion time.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing inversion time-level Fmap files.
    inversion_id : int
        Numeric inversion identifier used to resolve ``inv-<index>`` entities.
    flip : FmapFlipAngle
        Top level flip object.
    fmap_type : str
        The fmap_type of data that is being handled.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FmapFlipAngle`
        Potential parent flip object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        inversion_id: int,
        flip: "FmapFlipAngle",
        fmap_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="inv",
            _entity_id=str(inversion_id),
            _virtual_entity=virtual_entity,
        )

        self.fmap_type: str = fmap_type

        self.inversion_id = f"inv-{inversion_id}"

        self._parts: dict[str, FmapPart] | None = None

        self.root = pathlib.Path(base_path)

        self.flip: FmapFlipAngle | None = flip

        set_attr_from_dict(self, kwargs)

    @property
    def parts(self) -> dict[str, FmapPart] | None:
        # numpydoc ignore=RT01
        """Return parts for the Fmap inverstion times."""
        if not self._parts:
            self._parts = {}
            if self.fmap_type == "B1_minus":
                file_ending = {"RB1COR"}
            else:
                if self.fmap_type == "B1_plus_TB1DAM":
                    file_ending = {"TB1DAM"}
                else:
                    file_ending = {
                        "TB1EPI",
                        "TB1AFI",
                        "TB1RFM",
                        "TB1TFL",
                        "TB1SRGE",
                        "RB1map",
                        "RB1COR",
                    }

            inv_entities = get_next_entity_ids(
                self.root,
                "part",
                self.get_top_level_entities(),
                file_ending=file_ending,
            )
            for key, value in inv_entities.items():
                self._parts[key] = FmapPart(
                    base_path=self.root,
                    part_id=key.removeprefix("part-"),
                    top_level_entity=self,
                    fmap_type=self.fmap_type,
                    virtual_entity=value,
                )

        return self._parts

    @parts.setter
    def parts(self, value: MutableSequence[FmapPart] | dict[str, FmapPart]) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapPart) for entry in value):
                self._parts = {}
                for entry in value:
                    assert isinstance(entry, FmapPart)
                    assert isinstance(entry.part_id, str)
                    self._parts.update({entry.part_id: entry})
            else:
                raise TypeError("Field `Part` must be a list of FmapPart objects")
        elif isinstance(value, dict):
            self._parts = value
        else:
            raise TypeError("Field `Part` must be a list of FmapPart objects")

    def get_top_level_entities(self) -> list[str | Any]:
        """
        Method to get all top level entities.

        Returns
        -------
        list
            A list containing the entity_ids of all top level entities.
        """
        assert self.flip is not None
        entities = self.flip.get_top_level_entities()
        entities.append(self.inversion_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write InversionTime-level Fmap files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.parts:
            write_entities(output_path, self.parts.values())


class FmapFlipAngle(Entity):
    """
    Represent a Fmap flip angle.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing flip angle-level Fmap files.
    flip_id : int
        Numeric flips identifier used to resolve ``flip-<index>`` entities.
    top_level_entity : FmapRun | FmapEcho
        Top level entity object.
    fmap_type : str
        The fmap_type of data that is being handled.
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FmapRun`
        Potential parent run object.
    :py:class:`FmapEcho`
        Potential parent echo object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        flip_id: int,
        top_level_entity: "FmapRun | FmapEcho",
        fmap_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="flip",
            _entity_id=str(flip_id),
            _virtual_entity=virtual_entity,
        )

        self.fmap_type: str = fmap_type

        self.flip_id = f"flip-{flip_id}"

        self._inversions: dict[str, FmapInversionTime] | None = None

        self.root = pathlib.Path(base_path)

        self.top_level_entity: FmapRun | FmapEcho | None = top_level_entity

        set_attr_from_dict(self, kwargs)

    @property
    def inversions(self) -> dict[str, FmapInversionTime] | None:
        # numpydoc ignore=RT01
        """Return inversions for the Fmap flip angles."""
        if not self._inversions:
            self._inversions = {}
            if self.fmap_type == "B1_minus_RB1COR":
                file_ending = {"RB1COR"}
            else:
                if self.fmap_type == "B1_plus_TB1DAM":
                    file_ending = {"TB1DAM"}
                else:
                    file_ending = {
                        "TB1EPI",
                        "TB1AFI",
                        "TB1RFM",
                        "TB1TFL",
                        "TB1SRGE",
                        "RB1map",
                        "RB1COR",
                    }

            inv_entities = get_next_entity_ids(
                self.root, "inv", self.get_top_level_entities(), file_ending=file_ending
            )
            for key, value in inv_entities.items():
                self._inversions[key] = FmapInversionTime(
                    base_path=self.root,
                    inversion_id=int(key.removeprefix("inv-")),
                    flip=self,
                    fmap_type=self.fmap_type,
                    virtual_entity=value,
                )

        return self._inversions

    @inversions.setter
    def inversions(
        self, value: MutableSequence[FmapInversionTime] | dict[str, FmapInversionTime]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapInversionTime) for entry in value):
                self._parts = {}
                for entry in value:
                    assert isinstance(entry, FmapInversionTime)
                    assert isinstance(entry.inversion_id, str)
                    self._parts.update({entry.inversion_id: entry})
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
        assert self.top_level_entity is not None
        entities = self.top_level_entity.get_top_level_entities()
        entities.append(self.flip_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write FlipAngle-level Fmap files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.inversions:
            write_entities(output_path, self.inversions.values())


class FmapEcho(Entity):
    """
    Represent a Fmap echo.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing echo-level Fmap files.
    echo_id : str
        Numeric echo identifier used to resolve ``echo-<index>`` entities.
    run : FmapRun
        Top level run object.
    fmap_type : str
        Type of Fieldmap (B0, B0_pepolar, B1_minus, B1_plus).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FmapRun`
        Parent run object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        echo_id: int,
        run: "FmapRun",
        fmap_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="echo",
            _entity_id=str(echo_id),
            _virtual_entity=virtual_entity,
        )

        self.fmap_type: str = fmap_type

        self.echo_id = f"echo-{echo_id}"

        self._flips: dict[str, FmapFlipAngle] | None = None

        self.root = pathlib.Path(base_path)

        self.run: FmapRun | None = run

        set_attr_from_dict(self, kwargs)

    @property
    def flips(self) -> dict[str, FmapFlipAngle] | None:
        # numpydoc ignore=RT01
        """Return flip angles discovered for the Fmap echo."""
        if not self._flips:
            self._flips = {}
            if self.fmap_type == "B1_minus":
                file_ending = {"RB1COR"}
            else:
                file_ending = {
                    "TB1EPI",
                    "TB1AFI",
                    "TB1RFM",
                    "TB1TFL",
                    "TB1SRGE",
                    "RB1map",
                    "RB1COR",
                }
            flip_entities = get_next_entity_ids(
                self.root,
                "flip",
                self.get_top_level_entities(),
                file_ending=file_ending,
            )
            for key, value in flip_entities.items():
                self._flips[key] = FmapFlipAngle(
                    base_path=self.root,
                    flip_id=int(key.removeprefix("flip-")),
                    top_level_entity=self,
                    fmap_type=self.fmap_type,
                    virtual_entity=value,
                )

        return self._flips

    @flips.setter
    def flips(
        self,
        value: MutableSequence[FmapFlipAngle] | dict[str, FmapFlipAngle],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapFlipAngle) for entry in value):
                self._flips = {}
                for entry in value:
                    assert isinstance(entry, FmapFlipAngle)
                    assert isinstance(entry.flip_id, str)
                    self._flips.update({entry.flip_id: entry})
            else:
                raise TypeError("Field `Flip` must be a list of FmapFlipAngle objects")
        elif isinstance(value, dict):
            self._flips = value
        else:
            raise TypeError("Field `Flip` must be a list of FmapFlipAngle objects")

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
        Write Echo-level Fmap files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.flips is not None:
            write_entities(output_path, self.flips.values())


class FmapRun(Run):
    """
    Represent a Fmap run.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing run-level Fmap files.
    run_id : int
        Numeric run identifier used to resolve ``run-<index>`` entities.
    top_level_entity : FmapPhaseEncodingDirection | FmapAcquisition | FmapReconstruction
        Top level direction object.
    fmap_type : str
        Type of Fieldmap (B0, B0_pepolar, B1_minus, B1_plus).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FmapPhaseEncodingDirection`
        Parent direction object.
    :py:class:`FmapAcquisition`
        Parent acquisition object.
    :py:class:`FmapReconstruction`
        Parent reconstruction object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        run_id: int,
        top_level_entity: (
            "FmapPhaseEncodingDirection | FmapAcquisition | FmapReconstruction"
        ),
        fmap_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            base_path=base_path, run_id=run_id, virtual_entity=virtual_entity
        )

        self.fmap_type: str = fmap_type

        self.root = pathlib.Path(base_path)

        self.top_level_entity: (
            FmapPhaseEncodingDirection | FmapAcquisition | FmapReconstruction | None
        ) = top_level_entity

        self._b0_chunks: dict[str, FmapChunk] | None = None
        self._b0_pepolar_parts: dict[str, FmapPart] | None = None

        self._b1_plus_tb1map_chunks: dict[str, FmapChunk] | None = None
        self._b1_plus_tb1dam_flips: dict[str, FmapFlipAngle] | None = None
        self._b1_plus_echos: dict[str, FmapEcho] | None = None

        self._b1_minus_rb1map_chunks: dict[str, FmapChunk] | None = None
        self._b1_minus_rb1cor_echos: dict[str, FmapEcho] | None = None

        set_attr_from_dict(self, kwargs)

    @property
    def b0_chunks(self) -> dict[str, FmapChunk] | None:
        # numpydoc ignore=RT01
        """Return chunks discovered for the b0 fmap run."""
        if not self._b0_chunks:
            self._b0_chunks = {}

            chunk_entities = get_next_entity_ids(
                self.root,
                "chunk",
                self.get_top_level_entities(),
                file_ending=B0_DATATYPES,
            )
            for key, value in chunk_entities.items():
                self._b0_chunks[key] = FmapChunk(
                    base_path=self.root,
                    chunk_id=int(key.removeprefix("chunk-")),
                    top_level_entity=self,
                    fmap_type="B0",
                    virtual_entity=value,
                )

        return self._b0_chunks

    @b0_chunks.setter
    def b0_chunks(
        self, value: MutableSequence[FmapChunk] | dict[str, FmapChunk]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapChunk) for entry in value):
                self._b0_chunks = {}
                for entry in value:
                    assert isinstance(entry, FmapChunk)
                    assert isinstance(entry.chunk_id, str)
                    self._b0_chunks.update({entry.chunk_id: entry})
            else:
                raise TypeError("Field `Chunk` must be a list of FmapChunk objects")
        elif isinstance(value, dict):
            self._b0_chunks = value
        else:
            raise TypeError("Field `Chunk` must be a list of FmapChunk objects")

    @property
    def b0_pepolar_parts(self) -> dict[str, FmapPart] | None:
        # numpydoc ignore=RT01
        """Return parts discovered for the b0 pepolar fmap run."""
        if not self._b0_pepolar_parts:
            self._b0_pepolar_parts = {}

            part_entities = get_next_entity_ids(
                self.root,
                "part",
                self.get_top_level_entities(),
                file_ending="epi",
            )
            for key, value in part_entities.items():
                self._b0_pepolar_parts[key] = FmapPart(
                    base_path=self.root,
                    part_id=key.removeprefix("part-"),
                    top_level_entity=self,
                    fmap_type="B0_pepolar",
                    virtual_entity=value,
                )

        return self._b0_pepolar_parts

    @b0_pepolar_parts.setter
    def b0_pepolar_parts(
        self, value: MutableSequence[FmapPart] | dict[str, FmapPart]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapPart) for entry in value):
                self._b0_pepolar_parts = {}
                for entry in value:
                    assert isinstance(entry, FmapPart)
                    assert isinstance(entry.part_id, str)
                    self._b0_pepolar_parts.update({entry.part_id: entry})
            else:
                raise TypeError("Field `Part` must be a list of FmapPart objects")
        elif isinstance(value, dict):
            self._b0_pepolar_parts = value
        else:
            raise TypeError("Field `Part` must be a list of FmapPart objects")

    @property
    def b1_plus_tb1map_chunks(self) -> dict[str, FmapChunk] | None:
        # numpydoc ignore=RT01
        """Return chunks discovered for the b1+(tb1map) fmap run."""
        if not self._b1_plus_tb1map_chunks:
            self._b1_plus_tb1map_chunks = {}

            chunk_entities = get_next_entity_ids(
                self.root,
                "chunk",
                self.get_top_level_entities(),
                file_ending="TB1map",
            )
            for key, value in chunk_entities.items():
                self._b1_plus_tb1map_chunks[key] = FmapChunk(
                    base_path=self.root,
                    chunk_id=int(key.removeprefix("chunk-")),
                    top_level_entity=self,
                    fmap_type="B1_plus_TB1map",
                    virtual_entity=value,
                )

        return self._b1_plus_tb1map_chunks

    @b1_plus_tb1map_chunks.setter
    def b1_plus_tb1map_chunks(
        self, value: MutableSequence[FmapChunk] | dict[str, FmapChunk]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapChunk) for entry in value):
                self._b1_plus_tb1map_chunks = {}
                for entry in value:
                    assert isinstance(entry, FmapChunk)
                    assert isinstance(entry.chunk_id, str)
                    self._b1_plus_tb1map_chunks.update({entry.chunk_id: entry})
            else:
                raise TypeError("Field `Chunk` must be a list of FmapChunk objects")
        elif isinstance(value, dict):
            self._b1_plus_tb1map_chunks = value
        else:
            raise TypeError("Field `Chunk` must be a list of FmapChunk objects")

    @property
    def b1_plus_tb1dam_flips(self) -> dict[str, FmapFlipAngle] | None:
        # numpydoc ignore=RT01
        """Return flip angles discovered for the b1+(tb1dam) fmap run."""
        if not self._b1_plus_tb1dam_flips:
            self._b1_plus_tb1dam_flips = {}

            flip_entities = get_next_entity_ids(
                self.root,
                "flip",
                self.get_top_level_entities(),
                file_ending="TB1DAM",
            )
            for key, value in flip_entities.items():
                self._b1_plus_tb1dam_flips[key] = FmapFlipAngle(
                    base_path=self.root,
                    flip_id=int(key.removeprefix("flip-")),
                    top_level_entity=self,
                    fmap_type="B1_plus_TB1DAM",
                    virtual_entity=value,
                )

        return self._b1_plus_tb1dam_flips

    @b1_plus_tb1dam_flips.setter
    def b1_plus_tb1dam_flips(
        self, value: MutableSequence[FmapFlipAngle] | dict[str, FmapFlipAngle]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapFlipAngle) for entry in value):
                self._b1_plus_tb1dam_flips = {}
                for entry in value:
                    assert isinstance(entry, FmapFlipAngle)
                    assert isinstance(entry.flip_id, str)
                    self._b1_plus_tb1dam_flips.update({entry.flip_id: entry})
            else:
                raise TypeError("Field `Flip` must be a list of FmapFlipAngle objects")
        elif isinstance(value, dict):
            self._b1_plus_tb1dam_flips = value
        else:
            raise TypeError("Field `Flip` must be a list of FmapFlipAngle objects")

    @property
    def b1_plus_echos(self) -> dict[str, FmapEcho] | None:
        # numpydoc ignore=RT01
        """Return echos discovered for the b1+ fmap run."""
        if not self._b1_plus_echos:
            self._b1_plus_echos = {}

            echo_entities = get_next_entity_ids(
                self.root,
                "echo",
                self.get_top_level_entities(),
                file_ending={
                    "TB1EPI",
                    "TB1AFI",
                    "TB1RFM",
                    "TB1TFL",
                    "TB1SRGE",
                    "RB1map",
                    "RB1COR",
                },
            )
            for key, value in echo_entities.items():
                self._b1_plus_echos[key] = FmapEcho(
                    base_path=self.root,
                    echo_id=int(key.removeprefix("echo-")),
                    run=self,
                    fmap_type="B1_plus",
                    virtual_entity=value,
                )

        return self._b1_plus_echos

    @b1_plus_echos.setter
    def b1_plus_echos(
        self, value: MutableSequence[FmapEcho] | dict[str, FmapEcho]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapEcho) for entry in value):
                self._b1_plus_echos = {}
                for entry in value:
                    assert isinstance(entry, FmapEcho)
                    assert isinstance(entry.echo_id, str)
                    self._b1_plus_echos.update({entry.echo_id: entry})
            else:
                raise TypeError("Field `Echo` must be a list of FmapEcho objects")
        elif isinstance(value, dict):
            self._b1_plus_echos = value
        else:
            raise TypeError("Field `Echo` must be a list of FmapEcho objects")

    @property
    def b1_minus_rb1map_chunks(self) -> dict[str, FmapChunk] | None:
        # numpydoc ignore=RT01
        """Return chunks discovered for the b1- fmap run."""
        if not self._b1_minus_rb1map_chunks:
            self._b1_minus_rb1map_chunks = {}

            chunk_entities = get_next_entity_ids(
                self.root,
                "chunk",
                self.get_top_level_entities(),
                file_ending="TB1map",
            )
            for key, value in chunk_entities.items():
                self._b1_minus_rb1map_chunks[key] = FmapChunk(
                    base_path=self.root,
                    chunk_id=int(key.removeprefix("chunk-")),
                    top_level_entity=self,
                    fmap_type="B1_minus_RB1map",
                    virtual_entity=value,
                )

        return self._b1_minus_rb1map_chunks

    @b1_minus_rb1map_chunks.setter
    def b1_minus_rb1map_chunks(
        self, value: MutableSequence[FmapChunk] | dict[str, FmapChunk]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapChunk) for entry in value):
                self._b1_minus_rb1map_chunks = {}
                for entry in value:
                    assert isinstance(entry, FmapChunk)
                    assert isinstance(entry.chunk_id, str)
                    self._b1_minus_rb1map_chunks.update({entry.chunk_id: entry})
            else:
                raise TypeError("Field `Chunk` must be a list of FmapChunk objects")
        elif isinstance(value, dict):
            self._b1_minus_rb1map_chunks = value
        else:
            raise TypeError("Field `Chunk` must be a list of FmapChunk objects")

    @property
    def b1_minus_rb1cor_echos(self) -> dict[str, FmapEcho] | None:
        # numpydoc ignore=RT01
        """Return echos discovered for the b1- fmap run."""
        if not self._b1_minus_rb1cor_echos:
            self._b1_minus_rb1cor_echos = {}

            echo_entities = get_next_entity_ids(
                self.root, "echo", self.get_top_level_entities(), file_ending="RB1COR"
            )
            for key, value in echo_entities.items():
                self._b1_minus_rb1cor_echos[key] = FmapEcho(
                    base_path=self.root,
                    echo_id=int(key.removeprefix("echo-")),
                    run=self,
                    fmap_type="B1_minus_RB1COR",
                    virtual_entity=value,
                )

        return self._b1_minus_rb1cor_echos

    @b1_minus_rb1cor_echos.setter
    def b1_minus_rb1cor_echos(
        self, value: MutableSequence[FmapEcho] | dict[str, FmapEcho]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapEcho) for entry in value):
                self._b1_minus_rb1cor_echos = {}
                for entry in value:
                    assert isinstance(entry, FmapEcho)
                    assert isinstance(entry.echo_id, str)
                    self._b1_minus_rb1cor_echos.update({entry.echo_id: entry})
            else:
                raise TypeError("Field `Echo` must be a list of FmapEcho objects")
        elif isinstance(value, dict):
            self._b1_minus_rb1cor_echos = value
        else:
            raise TypeError("Field `Echo` must be a list of FmapEcho objects")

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
        entities.append(self.run_id)
        return entities

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write run-level Fmap files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.b0_chunks:
            write_entities(output_path, self.b0_chunks.values())
        if self.b0_pepolar_parts:
            write_entities(output_path, self.b0_pepolar_parts.values())

        if self.b1_plus_tb1map_chunks:
            write_entities(output_path, self.b1_plus_tb1map_chunks.values())
        if self.b1_plus_tb1dam_flips:
            write_entities(output_path, self.b1_plus_tb1dam_flips.values())
        if self.b1_plus_echos:
            write_entities(output_path, self.b1_plus_echos.values())

        if self.b1_minus_rb1map_chunks:
            write_entities(output_path, self.b1_minus_rb1map_chunks.values())
        if self.b1_minus_rb1cor_echos:
            write_entities(output_path, self.b1_minus_rb1cor_echos.values())


class FmapPhaseEncodingDirection(Entity):
    """
    Represent a Fmap phase encoding direction.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing direction-level Fmap files.
    direction_id : str
        Direction identifier used to resolve ``dir-<label>`` entities.
    reconstruction : FmapReconstruction
        Top level direction object.
    fmap_type : str
        Type of Fieldmap (B0, B0_pepolar, B1_minus, B1_plus).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FmapReconstruction`
        Parent reconstruction object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        direction_id: str,
        reconstruction: "FmapReconstruction",
        fmap_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="dir",
            _entity_id=direction_id,
            _virtual_entity=virtual_entity,
        )

        self.fmap_type: str = fmap_type

        self.direction_id = direction_id
        if not direction_id.startswith("dir-"):
            self.direction_id = f"dir-{direction_id}"

        self._runs: dict[str, FmapRun] | None = None

        self.root = pathlib.Path(base_path)

        self.reconstruction: FmapReconstruction | None = reconstruction

        set_attr_from_dict(self, kwargs)

    @property
    def runs(self) -> dict[str, FmapRun]:
        # numpydoc ignore=RT01
        """Return runs discovered for the Fmap direction."""
        if not self._runs:
            self._runs = {}

            run_entities = get_next_entity_ids(
                self.root, "run", self.get_top_level_entities(), file_ending="epi"
            )
            for key, value in run_entities.items():
                self._runs[key] = FmapRun(
                    base_path=self.root,
                    run_id=int(key.removeprefix("run-")),
                    fmap_type=self.fmap_type,
                    top_level_entity=self,
                    virtual_entity=value,
                )

        return self._runs

    @runs.setter
    def runs(
        self,
        value: MutableSequence[FmapRun] | dict[str, FmapRun],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapRun) for entry in value):
                self._runs = {}
                for entry in value:
                    assert isinstance(entry, FmapRun)
                    assert isinstance(entry.run_id, str)
                    self._runs.update({entry.run_id: entry})
            else:
                raise TypeError("Field `Run` must be a list of FmapRun objects")
        elif isinstance(value, dict):
            self._runs = value
        else:
            raise TypeError("Field `Run` must be a list of FmapRun objects")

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
        Write Direction-level Fmap files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.runs.values())


class FmapReconstruction(Entity):
    """
    Represent a Fmap reconstruction.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing reconstruction-level Fmap files.
    reconstruction_id : str
        Reconstruction identifier used to resolve ``rec-<label>`` entities.
    contrast_enhancing_agent : FmapContrastEnhancingAgent
        Top level contrast_enhancing_agent object.
    fmap_type : str
        Type of Fieldmap (B0, B0_pepolar, B1_minus, B1_plus).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FmapContrastEnhancingAgent`
        Parent contrast_enhancing_agent object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        reconstruction_id: str,
        contrast_enhancing_agent: "FmapContrastEnhancingAgent",
        fmap_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="rec",
            _entity_id=reconstruction_id,
            _virtual_entity=virtual_entity,
        )

        self.fmap_type: str = fmap_type

        self.reconstruction_id = reconstruction_id
        if not reconstruction_id.startswith("rec-"):
            self.reconstruction_id = f"rec-{reconstruction_id}"

        self._b1_runs: dict[str, FmapRun] | None = None
        self._b0_pepolar_directions: dict[str, FmapPhaseEncodingDirection] | None = None

        self.root = pathlib.Path(base_path)

        self.contrast_enhancing_agent: FmapContrastEnhancingAgent | None = (
            contrast_enhancing_agent
        )

        set_attr_from_dict(self, kwargs)

    @property
    def b1_runs(self) -> dict[str, FmapRun] | None:
        # numpydoc ignore=RT01
        """Return runs discovered for the B1 Fmap reconstruction."""
        if not self._b1_runs:
            self._b1_runs = {}

            run_entities = get_next_entity_ids(
                self.root,
                "run",
                self.get_top_level_entities(),
                file_ending=B1_DATATYPES,
            )
            for key, value in run_entities.items():
                self._b1_runs[key] = FmapRun(
                    base_path=self.root,
                    run_id=int(key.removeprefix("run-")),
                    fmap_type=self.fmap_type,
                    top_level_entity=self,
                    virtual_entity=value,
                )

        return self._b1_runs

    @b1_runs.setter
    def b1_runs(
        self,
        value: MutableSequence[FmapRun] | dict[str, FmapRun],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapRun) for entry in value):
                self._b1_runs = {}
                for entry in value:
                    assert isinstance(entry, FmapRun)
                    assert isinstance(entry.run_id, str)
                    self._b1_runs.update({entry.run_id: entry})
            else:
                raise TypeError("Field `Run` must be a list of FmapRun objects")
        elif isinstance(value, dict):
            self._b1_runs = value
        else:
            raise TypeError("Field `Run` must be a list of FmapRun objects")

    @property
    def b0_pepolar_directions(self) -> dict[str, FmapPhaseEncodingDirection] | None:
        # numpydoc ignore=RT01
        """Return directions discovered for the B0 pepolar Fmap reconstruction."""
        if not self._b0_pepolar_directions:
            self._b0_pepolar_directions = {}

            dir_entities = get_next_entity_ids(
                self.root,
                "dir",
                self.get_top_level_entities(),
                file_ending="epi",
            )
            for key, value in dir_entities.items():
                self._b0_pepolar_directions[key] = FmapPhaseEncodingDirection(
                    base_path=self.root,
                    direction_id=key,
                    fmap_type=self.fmap_type,
                    reconstruction=self,
                    virtual_entity=value,
                )

        return self._b0_pepolar_directions

    @b0_pepolar_directions.setter
    def b0_pepolar_directions(
        self,
        value: (
            MutableSequence[FmapPhaseEncodingDirection]
            | dict[str, FmapPhaseEncodingDirection]
        ),
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapRun) for entry in value):
                self._b0_pepolar_directions = {}
                for entry in value:
                    assert isinstance(entry, FmapRun)
                    assert isinstance(entry.direction_id, str)
                    self._b0_pepolar_directions.update({entry.direction_id: entry})
            else:
                raise TypeError(
                    "Field `Direction` must be a list of "
                    "FmapPhaseEncodingDirection objects"
                )
        elif isinstance(value, dict):
            self._b0_pepolar_directions = value
        else:
            raise TypeError(
                "Field `Direction` must be a list of FmapPhaseEncodingDirection objects"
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
        Write Reconstruction-level Fmap files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.b1_runs:
            write_entities(output_path, self.b1_runs.values())
        if self.b0_pepolar_directions:
            write_entities(output_path, self.b0_pepolar_directions.values())


class FmapContrastEnhancingAgent(Entity):
    """
    Represent a Fmap contrast enhancing agent.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing ce-level Fmap files.
    contrast_enhancing_agent_id : str
        CEA identifier used to resolve ``ce-<label>`` entities.
    acquisition : FmapAcquisition
        Top level acquisition object.
    fmap_type : str
        Type of Fieldmap (B0_pepolar, B1_minus, B1_plus).
    virtual_entity : bool
        Parameter to distinguish virtual and real entities.
    **kwargs : Any
        Optional acquisition link and inherited description metadata.

    See Also
    --------
    :py:class:`FmapAcquisition`
        Parent acquisition object.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        contrast_enhancing_agent_id: str,
        acquisition: "FmapAcquisition",
        fmap_type: str,
        virtual_entity: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            _entity_name="ce",
            _entity_id=contrast_enhancing_agent_id,
            _virtual_entity=virtual_entity,
        )

        self.fmap_type: str = fmap_type

        self.contrast_enhancing_agent_id = contrast_enhancing_agent_id
        if not contrast_enhancing_agent_id.startswith("ce-"):
            self.contrast_enhancing_agent_id = f"ce-{contrast_enhancing_agent_id}"

        self._reconstructions: dict[str, FmapReconstruction] | None = None

        self.root = pathlib.Path(base_path)

        self.acquisition: FmapAcquisition | None = acquisition

        set_attr_from_dict(self, kwargs)

    @property
    def reconstructions(self) -> dict[str, FmapReconstruction]:
        # numpydoc ignore=RT01
        """Return reconstructions discovered for the Fmap ce."""
        if not self._reconstructions:
            self._reconstructions = {}
            if self.fmap_type == "B0_pepolar":
                file_ending = {"epi"}
            else:
                file_ending = B1_DATATYPES

            rec_entities = get_next_entity_ids(
                self.root, "rec", self.get_top_level_entities(), file_ending=file_ending
            )
            for key, value in rec_entities.items():
                self._reconstructions[key] = FmapReconstruction(
                    base_path=self.root,
                    reconstruction_id=key,
                    fmap_type=self.fmap_type,
                    contrast_enhancing_agent=self,
                    virtual_entity=value,
                )

        return self._reconstructions

    @reconstructions.setter
    def reconstructions(
        self,
        value: MutableSequence[FmapReconstruction] | dict[str, FmapReconstruction],
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapReconstruction) for entry in value):
                self._reconstructions = {}
                for entry in value:
                    assert isinstance(entry, FmapReconstruction)
                    assert isinstance(entry.reconstruction_id, str)
                    self._reconstructions.update({entry.reconstruction_id: entry})
            else:
                raise TypeError(
                    "Field `Reconstruction` must be a "
                    "list of FmapReconstruction objects"
                )
        elif isinstance(value, dict):
            self._reconstructions = value
        else:
            raise TypeError(
                "Field `Reconstruction` must be a list of FmapReconstruction objects"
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
        Write ContrastEnhancingAgent-level Fmap files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        write_entities(output_path, self.reconstructions.values())


class FmapAcquisition(Entity):
    """
    Represent a Fmap acquisition.

    Parameters
    ----------
    base_path : os.PathLike | str
        Directory containing acquisition-level Fmap files.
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

        self._b0_fmap_runs: dict[str, FmapRun] | None = None
        self._b0_pepolar_fmap_contrast_enhancing_agents: (
            dict[str, FmapContrastEnhancingAgent] | None
        ) = None
        self._b1_fmap_contrast_enhancing_agents: (
            dict[str, FmapContrastEnhancingAgent] | None
        ) = None

        self.root = pathlib.Path(base_path)

        self.datatype: Datatype | None = None

        set_attr_from_dict(self, kwargs)

    # TODO
    @property
    def b0_fmap_runs(self) -> dict[str, FmapRun] | None:
        # numpydoc ignore=RT01
        """Return runs discovered for the b0 fmap acquisition."""
        if not self._b0_fmap_runs:
            self._b0_fmap_runs = {}

            run_entities = get_next_entity_ids(
                self.root, "run", self.get_top_level_entities(), B0_DATATYPES
            )
            for key, value in run_entities.items():
                self._b0_fmap_runs[key] = FmapRun(
                    base_path=self.root,
                    run_id=int(key.removeprefix("run-")),
                    top_level_entity=self,
                    fmap_type="B0",
                    virtual_entity=value,
                )

        return self._b0_fmap_runs

    @b0_fmap_runs.setter
    def b0_fmap_runs(
        self, value: MutableSequence[FmapRun] | dict[str, FmapRun]
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapRun) for entry in value):
                self._b0_fmap_runs = {}
                for entry in value:
                    assert isinstance(entry, FmapRun)
                    assert isinstance(entry.run_id, str)
                    self._b0_fmap_runs.update({entry.run_id: entry})
            else:
                raise TypeError("Field `Run` must be a list of FmapRun objects")
        elif isinstance(value, dict):
            self._b0_fmap_runs = value
        else:
            raise TypeError("Field `Run` must be a list of FmapRun objects")

    @property
    def b0_pepolar_fmap_contrast_enhancing_agents(
        self,
    ) -> dict[str, FmapContrastEnhancingAgent] | None:
        # numpydoc ignore=RT01
        """Return ces discovered for the b0 pepolar fmap acquisition."""
        if not self._b0_pepolar_fmap_contrast_enhancing_agents:
            self._b0_pepolar_fmap_contrast_enhancing_agents = {}

            ce_entities = get_next_entity_ids(
                self.root, "ce", self.get_top_level_entities(), "epi"
            )
            for key, value in ce_entities.items():
                self._b0_pepolar_fmap_contrast_enhancing_agents[key] = (
                    FmapContrastEnhancingAgent(
                        base_path=self.root,
                        contrast_enhancing_agent_id=key,
                        acquisition=self,
                        fmap_type="B0_pepolar",
                        virtual_entity=value,
                    )
                )

        return self._b0_pepolar_fmap_contrast_enhancing_agents

    @b0_pepolar_fmap_contrast_enhancing_agents.setter
    def b0_pepolar_fmap_contrast_enhancing_agents(
        self,
        value: (
            MutableSequence[FmapContrastEnhancingAgent]
            | dict[str, FmapContrastEnhancingAgent]
        ),
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapContrastEnhancingAgent) for entry in value):
                self._b0_pepolar_fmap_contrast_enhancing_agents = {}
                for entry in value:
                    assert isinstance(entry, FmapContrastEnhancingAgent)
                    assert isinstance(entry.contrast_enhancing_agent_id, str)
                    self._b0_pepolar_fmap_contrast_enhancing_agents.update(
                        {entry.contrast_enhancing_agent_id: entry}
                    )
            else:
                raise TypeError(
                    "Field `CEA` must be a list of FmapContrastEnhancingAgent objects"
                )
        elif isinstance(value, dict):
            self._b0_pepolar_fmap_contrast_enhancing_agents = value
        else:
            raise TypeError(
                "Field `CEA` must be a list of FmapContrastEnhancingAgent objects"
            )

    @property
    def b1_fmap_contrast_enhancing_agents(
        self,
    ) -> dict[str, FmapContrastEnhancingAgent] | None:
        # numpydoc ignore=RT01
        """Return ces discovered for the b1 fmap acquisition."""
        if not self._b1_fmap_contrast_enhancing_agents:
            self._b1_fmap_contrast_enhancing_agents = {}

            ce_entities = get_next_entity_ids(
                self.root, "ce", self.get_top_level_entities(), B1_DATATYPES
            )
            for key, value in ce_entities.items():
                self._b1_fmap_contrast_enhancing_agents[key] = (
                    FmapContrastEnhancingAgent(
                        base_path=self.root,
                        contrast_enhancing_agent_id=key,
                        acquisition=self,
                        fmap_type="B1",
                        virtual_entity=value,
                    )
                )

        return self._b1_fmap_contrast_enhancing_agents

    @b1_fmap_contrast_enhancing_agents.setter
    def b1_fmap_contrast_enhancing_agents(
        self,
        value: (
            MutableSequence[FmapContrastEnhancingAgent]
            | dict[str, FmapContrastEnhancingAgent]
        ),
    ) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, MutableSequence):
            if all(isinstance(entry, FmapContrastEnhancingAgent) for entry in value):
                self._b1_fmap_contrast_enhancing_agents = {}
                for entry in value:
                    assert isinstance(entry, FmapContrastEnhancingAgent)
                    assert isinstance(entry.contrast_enhancing_agent_id, str)
                    self._b1_fmap_contrast_enhancing_agents.update(
                        {entry.contrast_enhancing_agent_id: entry}
                    )
            else:
                raise TypeError(
                    "Field `CEA` must be a list of FmapContrastEnhancingAgent objects"
                )
        elif isinstance(value, dict):
            self._b1_fmap_contrast_enhancing_agents = value
        else:
            raise TypeError(
                "Field `CEA` must be a list of FmapContrastEnhancingAgent objects"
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
        Write Acquisition-level Fmap files.

        Parameters
        ----------
        output_path : os.PathLike | str
            The path where the output files will be written.
        """
        if self.b0_fmap_runs is not None:
            write_entities(output_path, self.b0_fmap_runs.values())
        if self.b0_pepolar_fmap_contrast_enhancing_agents is not None:
            write_entities(
                output_path, self.b0_pepolar_fmap_contrast_enhancing_agents.values()
            )
        if self.b1_fmap_contrast_enhancing_agents is not None:
            write_entities(output_path, self.b1_fmap_contrast_enhancing_agents.values())

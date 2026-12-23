"""
Datatype entities in BIDSlab.

This module provides the Datatype class for managing BIDS datatype entities,
which represent different types of data acquisitions (e.g., MEG, EEG, motion)
within a session. It handles loading, parsing, and organizing tasks associated
with each datatype.
"""

#  Copyright (c) 2025 by Lukas Behammer
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import os
import pathlib
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any
from warnings import warn

from bidslab.common.base import BaseTask, Entity
from bidslab.extensions.eeg import EEG_SCHEMAS, EEGTask
from bidslab.extensions.emg import EMG_SCHEMAS, EMGTask
from bidslab.extensions.ieeg import IEEG_SCHEMAS, IEEGTask
from bidslab.extensions.motion import MOTION_SCHEMAS, MotionTask
from bidslab.extensions.mri.anat import ANAT_SCHEMAS, AnatTask
from bidslab.extensions.mri.dwi import DWIAcquisition
from bidslab.extensions.mri.fmap import FmapAcquisition
from bidslab.extensions.mri.func import FUNC_SCHEMAS, FuncTask
from bidslab.extensions.mri.perf import PerfAcquisition
from bidslab.settings import get_settings_value
from bidslab.utils.exceptions import (
    FieldEntryNotValidError,
    TopLevelEntityNotLinkedWarning,
)
from bidslab.utils.helpers import (
    get_higher_directories,
    get_json_files,
    get_next_entity_ids,
    parse_json_sidecar,
    set_attr_from_dict,
    write_entities,
)
from bidslab.utils.string_manipulation import to_snakecase

if TYPE_CHECKING:
    from bidslab.common.specs_summary import Session

# Datatypes that can contain task information in BIDS
DATATYPES_WITH_TASKS = {
    "meg",
    "eeg",
    "ieeg",
    "beh",
    "nirs",
    "motion",
    "emg",
    "func",
}

DATATYPES_WITH_OPTIONAL_TASKS = {
    "anat",
    "pet",  # maybe not (physio and stim have enforced task)
    "mrs",
}

DATATYPES_WITHOUT_TASKS = {
    "dwi",
    "perf",
    "fmap",
    "micr",
}

# dict with the ending for sidecar files for the datatypes
DATATYPE_FILEENDINGS = {
    "anat": {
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
        "FLAIR",
        "PDT2",
        "PDw",
        "T1w",
        "T2starw",
        "T2w",
        "UNIT1",
        "angio",
        "implaneT1",
        "inplaneT2",
    },
    "func": {"bold", "sbref", "cbv", "noRF"},
    "dwi": {
        "dwi",
        "sbref",
        "ADC",
        "FA",
        "S0map",
        "colFA",
        "expADC",
        "trace",
    },
    "perf": {"asl", "m0scan", "noRF"},
    "fmap": {
        "epi",
        "fieldmap",
        "magnitude",
        "magnitude1",
        "magnitude2",
        "phase1",
        "phase2",
        "phasediff",
        "TB1AFI",
        "TB1DAM",
        "TB1EPI",
        "TB1RFM",
        "TB1SRGE",
        "TB1TFL",
        "TB1map",
        "RB1COR",
        "RB1map",
    },
    "meg": "meg",
    "eeg": "eeg",
    "ieeg": "ieeg",
    "beh": "beh",
    "pet": "pet",
    "micr": {
        "2PE",
        "BF",
        "CARS",
        "CONF",
        "DIC",
        "DF",
        "FLUO",
        "MPE",
        "NLO",
        "OCT",
        "PC",
        "PLI",
        "SEM",
        "SPIM",
        "SR",
        "TEM",
        "XPCT",
        "uCT",
    },
    "nirs": "nirs",
    "motion": "motion",
    "mrs": {"mrsi", "mrsref", "svs", "unloc"},
    "emg": "emg",
}


class Datatype:
    """
    Represents a datatype entity in a BIDS dataset.

    A Datatype represents a specific type of data acquisition (e.g., MEG, EEG,
    motion capture) within a session. It manages the tasks and runs associated
    with that datatype and provides methods to access and manipulate them.

    Parameters
    ----------
    base_path : os.PathLike | str
        The file system path to the datatype directory.
    datatype_name : str
        The name of the datatype (e.g., "meg", "eeg", "motion").
    **kwargs : Session | Iterable
        Additional keyword arguments to set as attributes, including a Session
        object if linking to a parent session.

    Attributes
    ----------
    datatype_name : str
        The name of the datatype.
    root : pathlib.Path
        The file system path to the datatype directory.

    See Also
    --------
    Session : The parent session entity that contains datatypes.
    Task : Individual task entities within a datatype.

    Notes
    -----
    This class automatically discovers and loads tasks from the datatype
    directory based on the datatype name. Tasks are lazily loaded when accessed
    through the :py:attr:`tasks` property.
    """

    def __init__(
        self,
        base_path: os.PathLike | str,
        datatype_name: str,
        **kwargs: "Session | Iterable",
    ) -> None:
        self.datatype_name: str = datatype_name

        self.root: pathlib.Path = pathlib.Path(base_path)

        self._session: Session | None = None

        self._bottom_level_entities: dict[str, Entity] | dict[str, BaseTask] | None = (
            None
        )

        if kwargs:
            set_attr_from_dict(self, kwargs)

    def __repr__(self) -> str:
        """Return a string representation of the Datatype object."""
        return f"<Datatype datatype_name={self.datatype_name}>"

    @property
    def session(self) -> "Session | None":
        # numpydoc ignore=RT01
        """Get the parent Session object for this Datatype."""
        if self._session:
            return self._session

        warn(
            "Datatype is not linked to a Session object.",
            TopLevelEntityNotLinkedWarning,
        )
        return self._session

    @session.setter
    def session(self, value: "Session") -> None:
        # numpydoc ignore=GL08
        self._session = value

    @property
    def bottom_level_entities(self) -> dict[str, Entity] | dict[str, BaseTask] | None:
        # numpydoc ignore=RT01
        """Get the next lower entities associated with this Datatype."""
        if not self._bottom_level_entities:
            self._bottom_level_entities = {}

            if self.datatype_name in DATATYPES_WITH_TASKS:
                task_entities = get_next_entity_ids(
                    self.root, "task", self.get_top_level_entities()
                )
                self._bottom_level_entities = create_tasks(
                    self, set(task_entities.keys())
                )
            elif self.datatype_name in DATATYPES_WITH_OPTIONAL_TASKS:
                task_entities = get_next_entity_ids(
                    self.root, "task", self.get_top_level_entities()
                )
                self._bottom_level_entities = create_optional_tasks(self, task_entities)
            else:
                self._bottom_level_entities = create_other_entities(self)
        return self._bottom_level_entities

    @bottom_level_entities.setter
    def bottom_level_entities(self, value: Iterable[Entity]) -> None:
        # numpydoc ignore=GL08
        if isinstance(value, Iterable):
            if all(isinstance(entry, Entity) for entry in value):
                self._bottom_level_entities = {}
                for entry in value:
                    assert isinstance(entry, Entity)  # for mypy
                    assert entry._entity_id is not None
                    self._bottom_level_entities.update(
                        {entry._entity_id: entry}  # type: ignore[arg-type]
                    )
            else:
                raise TypeError(
                    "Field `BottomLevelEntities` must be a list of Entity objects"
                )
        else:
            raise TypeError(
                "Field `BottomLevelEntities` must be a list of Entity objects"
            )

    def get_top_level_entities(self) -> list[str | Any]:
        """
        Method to get all top level entities.

        Returns
        -------
        list
            A list containing the entity_ids of all top level entities.
        """
        assert self.session is not None
        return self.session.get_top_level_entities()

    def write(self, output_path: os.PathLike | str) -> None:
        """
        Write the datatype and its tasks to disk.

        Parameters
        ----------
        output_path : os.PathLike | str
            The file system path where the datatype directory should be written.

        Returns
        -------
        None
            Task-level files are written as side effects.

        See Also
        --------
        bidslab.utils.helpers.write_entities : Function for writing entities to disk.

        Notes
        -----
        The method delegates serialization to
        :py:func:`bidslab.utils.helpers.write_entities` so each task can emit
        modality-specific BIDS files beneath ``output_path``.

        Examples
        --------
        >>> datatype.write("out/sub-01_ses-01")
        """
        if self.bottom_level_entities:
            write_entities(output_path, self.bottom_level_entities.values())


def create_tasks(cls: Datatype, task_ids: set[str]) -> dict[str, BaseTask]:
    """
    Create the tasks and return them.

    Parameters
    ----------
    cls : Datatype
        The datatype object where the tasks should be added to.
    task_ids : set[str]
        Set of task ids found for the respective datatype.

    Returns
    -------
    dict[str, BaseTask]
        Tasks for the given datatype object.
    """
    # create the task and update the tasks dict
    tasks: dict[str, BaseTask] = {}
    for task_id in task_ids:
        entities = cls.get_top_level_entities()
        entities.append(task_id)

        json_path = get_json_files(
            get_higher_directories(cls.root),
            DATATYPE_FILEENDINGS[cls.datatype_name],
            entities,
        )
        if not json_path:
            raise FileNotFoundError("No suitable json sidecar found.")

        match cls.datatype_name:
            case "eeg":
                data = parse_json_sidecar(
                    json_path, schemas=EEG_SCHEMAS, string_manipulation=to_snakecase
                )
                tasks.update(
                    {
                        task_id: EEGTask(
                            task_id=task_id,
                            base_path=cls.root,
                            datatype=cls,
                            **data["task"],
                        )
                    }
                )
            case "ieeg":
                data = parse_json_sidecar(
                    json_path, schemas=IEEG_SCHEMAS, string_manipulation=to_snakecase
                )
                tasks.update(
                    {
                        task_id: IEEGTask(
                            task_id=task_id,
                            base_path=cls.root,
                            datatype=cls,
                            **data["task"],
                        )
                    }
                )
            case "emg":
                data = parse_json_sidecar(
                    json_path, schemas=EMG_SCHEMAS, string_manipulation=to_snakecase
                )
                tasks.update(
                    {
                        task_id: EMGTask(
                            task_id=task_id,
                            base_path=cls.root,
                            datatype=cls,
                            **data["task"],
                        )
                    }
                )
            case "motion":
                data = parse_json_sidecar(
                    json_path, schemas=MOTION_SCHEMAS, string_manipulation=to_snakecase
                )
                tasks.update(
                    {
                        task_id: MotionTask(
                            task_id=task_id,
                            base_path=cls.root,
                            datatype=cls,
                            **data["task"],
                        )
                    }
                )
            case "func":
                data = parse_json_sidecar(
                    json_path, schemas=FUNC_SCHEMAS, string_manipulation=to_snakecase
                )
                tasks.update(
                    {
                        task_id: FuncTask(
                            task_id=task_id,
                            base_path=cls.root,
                            datatype=cls,
                            **data["task"],
                        )
                    }
                )
            case _:
                if not get_settings_value("IGNORE_NOT_IMPLEMENTED"):
                    raise NotImplementedError

    return tasks


def create_optional_tasks(
    cls: Datatype, task_entities: dict[str, bool]
) -> dict[str, BaseTask]:
    """
    Create the optional tasks and return them.

    Parameters
    ----------
    cls : Datatype
        The datatype object where the tasks should be added to.
    task_entities : dict[str, bool]
        Dictionary containing the task ids and whether they are real or virtual.

    Returns
    -------
    dict[str, BaseTask]
        Tasks for the given datatype object.
    """
    tasks: dict[str, BaseTask] = {}

    for key, value in task_entities.items():
        if value:  # create virtual tasks (ignore json file)
            json_path = None
        else:  # create real tasks (get json file)
            entities = cls.get_top_level_entities()
            entities.append(key)
            json_path = get_json_files(
                get_higher_directories(cls.root),
                DATATYPE_FILEENDINGS[cls.datatype_name],
                entities,
            )
            if not json_path:
                raise FileNotFoundError(
                    "No suitable json sidecar found, "
                    "despite the optional task existing."
                )
        match cls.datatype_name:
            case "anat":
                data = {}
                if json_path:
                    data = parse_json_sidecar(json_path, ANAT_SCHEMAS, to_snakecase)
                tasks.update(
                    {
                        key: AnatTask(
                            task_id=key,
                            base_path=cls.root,
                            datatype=cls,
                            virtual_entity=value,
                            **data.pop("task", {}),
                        )
                    }
                )
            case _:
                if not get_settings_value("IGNORE_NOT_IMPLEMENTED"):
                    raise NotImplementedError

    return tasks


def create_other_entities(cls: Datatype) -> dict[str, Entity]:
    """
    Create the next lower entities for datatypes without tasks and return them.

    Parameters
    ----------
    cls : Datatype
        The datatype object where the entities should be added to.

    Returns
    -------
    dict[str, Entity]
        Entities for the given datatype object.
    """
    output_entities: dict[str, Entity] = {}

    match cls.datatype_name:
        case "dwi":
            acq_entities = get_next_entity_ids(
                cls.root, "acq", cls.get_top_level_entities()
            )
            for key, value in acq_entities.items():
                output_entities[key] = DWIAcquisition(
                    base_path=cls.root,
                    acquisition_id=key,
                    virtual_entity=value,
                    datatype=cls,
                )
        case "perf":
            acq_entities = get_next_entity_ids(
                cls.root, "acq", cls.get_top_level_entities()
            )
            for key, value in acq_entities.items():
                output_entities[key] = PerfAcquisition(
                    base_path=cls.root,
                    acquisition_id=key,
                    virtual_entity=value,
                    datatype=cls,
                )
        case "fmap":
            acq_entities = get_next_entity_ids(
                cls.root, "acq", cls.get_top_level_entities()
            )
            for key, value in acq_entities.items():
                output_entities[key] = FmapAcquisition(
                    base_path=cls.root,
                    acquisition_id=key,
                    virtual_entity=value,
                    datatype=cls,
                )
        case "micr":
            if not get_settings_value("IGNORE_NOT_IMPLEMENTED"):
                raise NotImplementedError
        case _:
            raise FieldEntryNotValidError("Given datatype name is invalid.")

    return output_entities

#  Copyright (c) 2026 by Lukas Behammer, Tobias Noak
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import pytest
from mimesis.enums import FileType

import bidslab as abk
from tests.conftest import (
    delete_files,
    make_files,
)

SYSTEMS = ["linux", "darwin", "win64"]
PATH_TYPES = ["pathlib", "str"]
FILE_TYPES = list(FileType)


class TestTask:
    def test_attribute_setting(self):
        # Setup
        args = {
            "task_description": "some task description",
            "instructions": " some given instructions",
        }
        task = abk.common.specs_task.Task("some_base/path", "testTask", **args)

        # Test
        assert task.task_description == args["task_description"]
        assert task.instructions == args["instructions"]

    def test_acquisition_from_files(self, tmp_root, monkeypatch):
        # Setup
        files = ["task-testTask_acq-0_test.json", "task-testTask_acq-1_test.json"]
        make_files(tmp_root, files)
        task = abk.common.specs_task.Task(tmp_root, "testTask")

        def mock_get_top_level_entities(self):
            return [self._entity_id]

        monkeypatch.setattr(
            abk.common.specs_task.Task,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        # Test
        acquisitions = task.acquisitions
        assert acquisitions.pop("acq-0", None) is not None
        assert acquisitions.pop("acq-1", None) is not None
        assert acquisitions == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_acquisition_setter_str(self):
        # Setup
        acqs = ["acq-0", "acq-1", "acq-2"]
        task = abk.common.specs_task.Task("some_base/path", "testTask")
        task.acquisitions = acqs

        # Test
        acquisitions = task.acquisitions
        assert acquisitions.pop("acq-0", None) is not None
        assert acquisitions.pop("acq-1", None) is not None
        assert acquisitions.pop("acq-2", None) is not None
        assert acquisitions == {}

    def test_acquisition_setter_acq(self):
        # Setup
        acqs = [
            abk.common.specs_misc.Acquisition("some_base/path", "acq-0"),
            abk.common.specs_misc.Acquisition("some_base/path", "acq-1"),
        ]
        task = abk.common.specs_task.Task("some_base/path", "testTask")
        task.acquisitions = acqs

        # Test
        acquisitions = task.acquisitions
        assert acquisitions.pop("acq-0", None) is not None
        assert acquisitions.pop("acq-1", None) is not None
        assert acquisitions == {}

    def test_acquisition_setter_dict(self):
        # Setup
        acqs = {
            "acq-0": abk.common.specs_misc.Acquisition("some_base/path", "acq-0"),
            "acq-1": abk.common.specs_misc.Acquisition("some_base/path", "acq-1"),
        }
        task = abk.common.specs_task.Task("some_base/path", "testTask")
        task.acquisitions = acqs

        # Test
        acquisitions = task.acquisitions
        assert acquisitions.pop("acq-0", None) is not None
        assert acquisitions.pop("acq-1", None) is not None
        assert acquisitions == {}

    def test_acquisition_setter_wrong_type(self):
        # Setup
        acqs = 0
        task = abk.common.specs_task.Task("some_base/path", "testTask")

        # Test
        with pytest.raises(
            TypeError,
            match=r"Field `Acquisitions` must be a list of Acquisition objects",
        ):
            task.acquisitions = acqs

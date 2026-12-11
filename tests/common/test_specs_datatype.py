#  Copyright (c) 2026 by Lukas Behammer, Tobias Noak
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import json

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


@pytest.fixture
def generate_task_json(tmp_root):
    def _generate(
        filename="task-taskname_datatype.json",
        **overrides,
    ):
        data = {
            "TaskName": "taskname",
            "TaskDescription": "some description",
        }

        data.update(overrides)

        output_path = tmp_root / filename
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(
                data,
                f,
                indent=4,
                ensure_ascii=False,
            )

        return output_path

    return _generate


class TestDatatype:
    # TODO apply commented assertion
    def test_tasks_from_files(self, tmp_root, monkeypatch, generate_task_json):
        # Setup
        files = [
            "sub-0_task-someTask_motion.json",
            "sub-0_task-rest_motion.json",
            "sub-1_task-other_motion.json",
        ]
        make_files(tmp_root, files)
        generate_task_json(
            filename="sub-0_task-someTask_motion.json",
            TaskName="someTask",
        )
        generate_task_json(
            filename="sub-0_task-rest_motion.json",
            TaskName="rest",
        )
        generate_task_json(  # TODO remove
            filename="sub-1_task-other_motion.json",
            TaskName="other",
        )

        def mock_get_top_level_entities(self):
            return ["sub-0"]

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(tmp_root, "motion")

        # Test
        tasks = datatype.tasks
        assert tasks.pop("task-someTask", None) is not None
        assert tasks.pop("task-rest", None) is not None
        # assert tasks == {} # TODO apply this assertion

        # Teardown
        delete_files(tmp_root, files)

    def test_tasks_setter_mapping(self):
        # Setup
        arg = [
            {
                "task_id": "task0",
                "task_name": "task0",
                "task_description": "some description",
            },
            {
                "task_id": "task1",
                "task_name": "task1",
                "task_description": "some description",
            },
        ]
        datatype = abk.common.specs_datatype.Datatype("some_base/path", "motion")
        datatype.tasks = arg

        # Test
        tasks = datatype.tasks
        assert tasks.pop("task0", None) is not None
        assert tasks.pop("task1", None) is not None
        assert tasks == {}

    def test_tasks_setter_tasks(self):
        # Setup
        arg = [
            abk.common.specs_task.Task("some/path", "task0"),
            abk.common.specs_task.Task("some/path", "task1"),
        ]
        datatype = abk.common.specs_datatype.Datatype("some_base/path", "motion")
        datatype.tasks = arg

        # Test
        tasks = datatype.tasks
        assert tasks.pop("task-task0", None) is not None
        assert tasks.pop("task-task1", None) is not None
        assert tasks == {}

    def test_tasks_setter_other_list(self):
        # Setup
        datatype = abk.common.specs_datatype.Datatype("some_base/path", "motion")

        # Test
        with pytest.raises(
            TypeError, match="Field `Tasks` must be a list of Task objects"
        ):
            datatype.tasks = [0, 1]

    def test_tasks_setter_other(self):
        # Setup
        datatype = abk.common.specs_datatype.Datatype("some_base/path", "motion")

        # Test
        with pytest.raises(
            TypeError, match="Field `Tasks` must be a list of Task objects"
        ):
            datatype.tasks = 0


class TestCreateTasks:
    def test_create_tasks_eeg(self, tmp_root, generate_task_json, monkeypatch):
        # Setup
        files = ["sub-0_task-task0_eeg.json", "sub-0_task-task1_eeg.json"]
        generate_task_json(
            filename="sub-0_task-task0_eeg.json",
            TaskName="task0",
        )
        generate_task_json(
            filename="sub-0_task-task1_eeg.json",
            TaskName="task1",
        )

        def mock_get_top_level_entities(self):
            return []

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(tmp_root, "eeg")

        # Test
        abk.common.specs_datatype.create_tasks(datatype, {"task-task0", "task-task1"})
        tasks = datatype.tasks
        assert tasks.pop("task-task0", None) is not None
        assert tasks.pop("task-task1", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_create_tasks_ieeg(self, tmp_root, generate_task_json, monkeypatch):
        # Setup
        files = ["sub-0_task-task0_ieeg.json", "sub-0_task-task1_ieeg.json"]
        generate_task_json(
            filename="sub-0_task-task0_ieeg.json",
            TaskName="task0",
        )
        generate_task_json(
            filename="sub-0_task-task1_ieeg.json",
            TaskName="task1",
        )

        def mock_get_top_level_entities(self):
            return []

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(tmp_root, "ieeg")

        # Test
        abk.common.specs_datatype.create_tasks(datatype, {"task-task0", "task-task1"})
        tasks = datatype.tasks
        assert tasks.pop("task-task0", None) is not None
        assert tasks.pop("task-task1", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_create_tasks_emg(self, tmp_root, generate_task_json, monkeypatch):
        # Setup
        files = ["sub-0_task-task0_emg.json", "sub-0_task-task1_emg.json"]
        generate_task_json(
            filename="sub-0_task-task0_emg.json",
            TaskName="task0",
        )
        generate_task_json(
            filename="sub-0_task-task1_emg.json",
            TaskName="task1",
        )

        def mock_get_top_level_entities(self):
            return []

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(tmp_root, "emg")

        # Test
        abk.common.specs_datatype.create_tasks(datatype, {"task-task0", "task-task1"})
        tasks = datatype.tasks
        assert tasks.pop("task-task0", None) is not None
        assert tasks.pop("task-task1", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_create_tasks_motion(self, tmp_root, generate_task_json, monkeypatch):
        # Setup
        files = ["sub-0_task-task0_motion.json", "sub-0_task-task1_motion.json"]
        generate_task_json(
            filename="sub-0_task-task0_motion.json",
            TaskName="task0",
        )
        generate_task_json(
            filename="sub-0_task-task1_motion.json",
            TaskName="task1",
        )

        def mock_get_top_level_entities(self):
            return []

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(tmp_root, "motion")

        # Test
        abk.common.specs_datatype.create_tasks(datatype, {"task-task0", "task-task1"})
        tasks = datatype.tasks
        assert tasks.pop("task-task0", None) is not None
        assert tasks.pop("task-task1", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)

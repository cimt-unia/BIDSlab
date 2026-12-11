#  Copyright (c) 2026 by Lukas Behammer, Tobias Noak
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import json
import pathlib

import pandas as pd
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


class TestGeneratedBy:
    def test_attr_setting(self):
        pass
        # Setup
        args = {
            "Name": "test",
            "Version": "1.10.1",
            "Description": "some test description",
            "CodeURL": "https://openneuro.org/datasets/ds000114/versions/1.0.1",
            "Container": {"type": "container_test", "tag": "tag_test"},
        }

        # Test
        gen = abk.common.specs_dataset.GeneratedBy(**args)
        assert gen.name == args["Name"]
        assert gen.version == args["Version"]
        assert gen.description == args["Description"]
        assert gen.code_url == args["CodeURL"]
        assert gen.container.tag == args["Container"]["tag"]
        assert gen.container.type == args["Container"]["type"]

    def test_name_missing(self):
        # Test
        with pytest.raises(
            abk.utils.exceptions.FieldMissingError,
            match=r"Field `Name` is required in GeneratedBy",
        ):
            abk.common.specs_dataset.GeneratedBy(version="1.10.1")

    def test_container_setter_mapping(self):
        # Setup
        gen = abk.common.specs_dataset.GeneratedBy(name="test")
        con = {"type": "container_test", "tag": "tag_test"}

        # Test
        gen.container = con
        assert gen.container.tag == con["tag"]
        assert gen.container.type == con["type"]

    def test_container_setter_object(self):
        # Setup
        gen = abk.common.specs_dataset.GeneratedBy(name="test")
        con = abk.common.specs_dataset.Container(type="container_test", tag="tag_test")

        # Test
        gen.container = con
        assert gen.container == con

    def test_container_setter_other(self):
        # Setup
        gen = abk.common.specs_dataset.GeneratedBy(name="test")

        # Test
        with pytest.raises(
            TypeError, match=r"Field `Container` must be a Container object"
        ):
            gen.container = 0


class TestDataset:
    def test_dataset_attr_setting(self):
        # Setup
        args = {
            "name": "test",
            "bids_version": "1.10.1",
            "hed_version": "1",
            "dataset_links": {"test": "none"},
            "dataset_type": "test",
            "license": "none",
            "authors": ["test author"],
            "keywords": ["bids", "test"],
            "acknowledgements": "none",
            "how_to_acknowledge": "do not",
            "funding": ["none"],
            "ethics_approvals": ["none"],
            "references_and_links": ["none"],
            "dataset_doi": "doi:10.18112/openneuro.ds000001.v1.0.0",
        }
        args_path = {
            "root": pathlib.Path("some_base/path"),
            "readme_path": pathlib.Path("some_base/path.readme"),
            "citation_path": pathlib.Path("some_base/path.cite"),
            "changes_path": pathlib.Path("some_base/path.changes"),
            "license_path": pathlib.Path("some_base/path.license"),
            "sourcedata_path": pathlib.Path("some_base/path.source"),
            "derivatives_path": pathlib.Path("some_base/path.derivatives"),
            "code_path": pathlib.Path("some_base/path.code"),
            "stimuli_path": pathlib.Path("some_base/path.stimuli"),
            "phenotype_path": pathlib.Path("some_base/path.phenotype"),
        }

        # Test
        ds = abk.common.specs_dataset.Dataset(**args, **args_path)
        for attr, value in args.items():
            assert getattr(ds, attr) == value
        for attr, value in args_path.items():
            assert pathlib.Path(getattr(ds, attr)).as_posix() == value.as_posix()

    def test_generated_by_setter_mapping(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )
        gen = [
            {"name": "gen1"},
            {"name": "gen2"},
        ]

        # Test
        ds.generated_by = gen
        assert ds.generated_by[0].name == "gen1"
        assert ds.generated_by[1].name == "gen2"

    def test_generated_by_setter_object(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )
        gen = [
            abk.common.specs_dataset.GeneratedBy(name="gen1"),
            abk.common.specs_dataset.GeneratedBy(name="gen2"),
        ]

        # Test
        ds.generated_by = gen
        assert ds.generated_by[0].name == "gen1"
        assert ds.generated_by[1].name == "gen2"

    def test_generated_by_setter_other_list(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )

        # Test
        with pytest.raises(
            TypeError,
            match=r"Field `GeneratedBy` must be a list of GeneratedBy objects",
        ):
            ds.generated_by = [0]

    def test_generated_by_setter_other(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )

        # Test
        with pytest.raises(
            TypeError,
            match=r"Field `GeneratedBy` must be a list of GeneratedBy objects",
        ):
            ds.generated_by = 0

    def test_source_dataset_setter_mapping(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )
        sources = [{"version": "1.10.1"}, {"version": "1.11.1"}]

        # Test
        ds.source_datasets = sources
        assert ds.source_datasets[0].version == "1.10.1"
        assert ds.source_datasets[1].version == "1.11.1"

    def test_source_dataset_setter_object(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )
        sources = [
            abk.common.specs_dataset.SourceDataset(version="1.10.1"),
            abk.common.specs_dataset.SourceDataset(version="1.11.1"),
        ]

        # Test
        ds.source_datasets = sources
        assert ds.source_datasets[0].version == "1.10.1"
        assert ds.source_datasets[1].version == "1.11.1"

    def test_source_dataset_setter_other_list(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )

        # Test
        with pytest.raises(
            TypeError,
            match=r"Field `SourceDatasets` must be a list of SourceDataset objects",
        ):
            ds.source_datasets = [0]

    def test_source_dataset_setter_other(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )

        # Test
        with pytest.raises(
            TypeError,
            match=r"Field `SourceDatasets` must be a list of SourceDataset objects",
        ):
            ds.source_datasets = 0

    def test_participants_from_file_default(self, tmp_root):
        # Setup
        ds = abk.common.specs_dataset.Dataset(tmp_root, "1.10.1")

        # Test
        participants = ds.participants
        assert participants.pop("sub-00", None) is not None
        assert participants == {}

    def test_participants_setter_mapping(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )
        subs = [
            {"participant_id": "sub-0"},
            {"participant_id": "sub-1"},
        ]

        # Test
        ds.participants = subs
        participants = ds.participants
        assert participants.pop("sub-0", None) is not None
        assert participants.pop("sub-1", None) is not None
        assert participants == {}

    def test_participants_setter_object(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )
        subs = [
            abk.common.specs_summary.Participant("some_base/path", "sub-0"),
            abk.common.specs_summary.Participant("some_base/path", "sub-1"),
        ]

        # Test
        ds.participants = subs
        participants = ds.participants
        assert participants.pop("sub-0", None) is not None
        assert participants.pop("sub-1", None) is not None
        assert participants == {}

    def test_participants_setter_other_list(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )

        # Test
        with pytest.raises(
            TypeError,
            match=r"Field `Participants` must be a list of Participant objects",
        ):
            ds.participants = [0]

    def test_participants_setter_other(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )

        # Test
        with pytest.raises(
            TypeError,
            match=r"Field `Participants` must be a list of Participant objects",
        ):
            ds.participants = 0

    def test_load(self, tmp_root):
        # Setup
        args = {
            "Name": "test",
            "ReadmePath": "README.md",
            "BIDSVersion": "1.10.1",
            "DatasetType": "test",
            "Authors": ["test author"],
            "Keywords": ["bids", "test"],
        }
        ds = abk.common.specs_dataset.Dataset(
            tmp_root / "example_dataset",
            "1.10.1",
        )
        files = [
            "example_dataset/dataset_description.json",
            "example_dataset/README.md",
        ]
        make_files(tmp_root, files)
        with (tmp_root / "example_dataset/dataset_description.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(
                args,
                f,
                indent=4,
                ensure_ascii=False,
            )

        # Test
        ds.load()
        assert ds.name == args["Name"]
        assert ds.bids_version == args["BIDSVersion"]
        assert ds.dataset_type == args["DatasetType"]
        assert ds.authors == args["Authors"]
        assert ds.keywords == args["Keywords"]

        # Teardown
        delete_files(tmp_root, files)

    def test_load_version_mismatch(self, tmp_root):
        # Setup
        args = {
            "Name": "test",
            "ReadmePath": "README.md",
            "BIDSVersion": "1.9.1",
            "DatasetType": "test",
            "Authors": ["test author"],
            "Keywords": ["bids", "test"],
        }
        ds = abk.common.specs_dataset.Dataset(
            tmp_root / "example_dataset",
            "1.10.1",
        )
        files = [
            "example_dataset/dataset_description.json",
            "example_dataset/README.md",
        ]
        make_files(tmp_root, files)
        with (tmp_root / "example_dataset/dataset_description.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(
                args,
                f,
                indent=4,
                ensure_ascii=False,
            )

        # Test
        with pytest.raises(abk.utils.exceptions.VersionMismatchError):
            ds.load()

        # Teardown
        delete_files(tmp_root, files)

    def test_load_no_readme(self, tmp_root):
        # Setup
        args = {
            "Name": "test",
            "BIDSVersion": "1.10.1",
            "DatasetType": "test",
            "Authors": ["test author"],
            "Keywords": ["bids", "test"],
        }
        ds = abk.common.specs_dataset.Dataset(
            tmp_root / "example_dataset",
            "1.10.1",
        )
        files = [
            "example_dataset/dataset_description.json",
        ]
        make_files(tmp_root, files)
        with (tmp_root / "example_dataset/dataset_description.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(
                args,
                f,
                indent=4,
                ensure_ascii=False,
            )

        # Test
        with pytest.raises(
            abk.utils.exceptions.FileMissingError, match=r"README file is missing."
        ):
            ds.load()

        # Teardown
        delete_files(tmp_root, files)

    def test_load_no_name(self, tmp_root):
        # Setup
        args = {
            "ReadmePath": "README.md",
            "BIDSVersion": "1.10.1",
            "DatasetType": "test",
            "Authors": ["test author"],
            "Keywords": ["bids", "test"],
        }
        ds = abk.common.specs_dataset.Dataset(
            tmp_root / "example_dataset",
            "1.10.1",
        )
        files = [
            "example_dataset/dataset_description.json",
            "example_dataset/README.md",
        ]
        make_files(tmp_root, files)
        with (tmp_root / "example_dataset/dataset_description.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(
                args,
                f,
                indent=4,
                ensure_ascii=False,
            )

        # Test
        with pytest.raises(
            abk.utils.exceptions.FieldMissingError,
            match=r"Field `Name` is required in Dataset",
        ):
            ds.load()

        # Teardown
        delete_files(tmp_root, files)

    def test_list_participants(self):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            pathlib.Path(
                "some_base/path",
            ),
            "1.10.1",
        )
        subs = [
            abk.common.specs_summary.Participant("some_base/path", "sub-0"),
            abk.common.specs_summary.Participant("some_base/path", "sub-1"),
        ]
        ds.participants = subs

        # Test
        participants = ds.list_participants()
        assert participants["ParticipantID"].tolist() == ["sub-0", "sub-1"]

    # TODO assertions for the file content
    def test_write(self, tmp_root, monkeypatch):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            tmp_root / "example_dataset",
            "1.10.1",
        )

        def mock_write_participants(self, output_path):
            return None

        monkeypatch.setattr(
            abk.common.specs_summary.Participant,
            "write",
            mock_write_participants,
        )

        args = {
            "Name": "test",
            "BIDSVersion": "1.10.1",
            "DatasetType": "test",
            "Authors": ["test author"],
            "Keywords": ["bids", "test"],
        }
        files = [
            "example_dataset/dataset_description.json",
            "example_dataset/README.md",
        ]
        make_files(tmp_root, files)
        with (tmp_root / "example_dataset/dataset_description.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(
                args,
                f,
                indent=4,
                ensure_ascii=False,
            )

        ds.load()
        subs = [
            abk.common.specs_summary.Participant(
                "some_base/path",
                "sub-0",
                columns=[abk.common.specs_misc.Column("test")],
            ),
            abk.common.specs_summary.Participant(
                "some_base/path",
                "sub-1",
                columns=[abk.common.specs_misc.Column("test")],
            ),
        ]
        ds.participants = subs

        # Test
        ds.write(tmp_root / "output_example")
        assert (tmp_root / "output_example/dataset_description.json").exists()
        assert (tmp_root / "output_example/README.md").exists()
        assert (tmp_root / "output_example/participants.tsv").exists()
        assert (tmp_root / "output_example/participants.json").exists()
        assert (tmp_root / "output_example/sub-0").exists()
        assert (tmp_root / "output_example/sub-1").exists()

        # Teardown
        expected_files = [
            "output_example/dataset_description.json",
            "output_example/README.md",
            "output_example/participants.tsv",
            "output_example/participants.json",
            "example_dataset/dataset_description.json",
            "example_dataset/README.md",
        ]
        delete_files(tmp_root, expected_files)

    # TODO assertions for the file content
    def test_write_phenotype(self, tmp_root):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            tmp_root / "example_dataset2",
            "1.10.1",
        )
        subs = [
            abk.common.specs_summary.Participant(
                "some_base/path",
                "sub-0",
                columns=[abk.common.specs_misc.Column("test")],
                phenotype=[
                    abk.common.specs_phenotype.MeasurementTool(
                        "test1",
                        columns=[abk.common.specs_phenotype.PhenotypeColumn("test")],
                    ),
                    abk.common.specs_phenotype.MeasurementTool(
                        "test2",
                        columns=[abk.common.specs_phenotype.PhenotypeColumn("test")],
                    ),
                ],
            ),
            abk.common.specs_summary.Participant(
                "some_base/path",
                "sub-1",
                columns=[abk.common.specs_misc.Column("test")],
                phenotype=[
                    abk.common.specs_phenotype.MeasurementTool("test3"),
                    abk.common.specs_phenotype.MeasurementTool("test4"),
                ],
            ),
        ]
        ds.participants = subs

        # Test
        ds.write_phenotype(tmp_root / "output_example1")
        assert (tmp_root / "output_example1/phenotype/test1.tsv").exists()
        assert (tmp_root / "output_example1/phenotype/test2.tsv").exists()
        assert (tmp_root / "output_example1/phenotype/test1.json").exists()
        assert (tmp_root / "output_example1/phenotype/test2.json").exists()
        assert (tmp_root / "output_example1/phenotype/test3.tsv").exists()
        assert (tmp_root / "output_example1/phenotype/test4.tsv").exists()

        # Teardown
        expected_files = [
            "output_example1/phenotype/test1.tsv",
            "output_example1/phenotype/test1.json",
            "output_example1/phenotype/test2.tsv",
            "output_example1/phenotype/test2.json",
            "output_example1/phenotype/test3.tsv",
            "output_example1/phenotype/test4.tsv",
        ]
        delete_files(tmp_root, expected_files)


class TestParticipantsFromFiles:
    def test_participants_no_json(self, tmp_root):
        # Setup
        ds = abk.common.specs_dataset.Dataset(tmp_root / "dataset", "1.10.1")
        make_files(tmp_root, ["dataset/participants.tsv", "dataset/participants.json"])
        tsv_data = pd.DataFrame(
            [["sub-1", "20", "r"], ["sub-2", "21", "l"]],
            columns=["participant_id", "age", "sex"],
        )
        tsv_data.to_csv(tmp_root / "dataset/participants.tsv", sep="\t", index=False)
        json_data = {
            "age": {"Description": "Age of the participant", "Units": "year"},
            "handedness": {
                "Description": "Handedness of the participant",
                "Levels": {
                    "l": "left-handed",
                    "r": "right-handed",
                    "ambidextrous": "ambidextrous",
                },
            },
        }
        with (tmp_root / "dataset/participants.json").open("w", encoding="utf-8") as f:
            json.dump(
                json_data,
                f,
                indent=4,
                ensure_ascii=False,
            )

        # Test
        participants = abk.common.specs_dataset.get_participants_from_files(
            ds,
            tmp_root / "dataset/participants.tsv",
            tmp_root / "dataset/participants.json",
        )
        assert participants["sub-1"].columns[0].column_name == "age"
        assert participants["sub-1"].columns[1].column_name == "handedness"
        assert participants.pop("sub-1", None) is not None
        assert participants.pop("sub-2", None) is not None
        assert participants == {}

        # Teardown
        delete_files(
            tmp_root, ["dataset/participants.tsv", "dataset/participants.json"]
        )

    def test_participants_dirs_no_tsv(self, tmp_root):
        # Setup
        ds = abk.common.specs_dataset.Dataset(tmp_root / "datasetDir", "1.10.1")
        make_files(tmp_root, ["datasetDir/sub-1/test.tsv", "datasetDir/sub-2/test.tsv"])
        # Test
        participants = abk.common.specs_dataset.get_participants_from_files(
            ds, None, None
        )
        assert participants.pop("sub-1", None) is not None
        assert participants.pop("sub-2", None) is not None
        assert participants == {}

        # Teardown
        delete_files(
            tmp_root, ["datasetDir/sub-1/test.tsv", "datasetDir/sub-2/test.tsv"]
        )

    def test_participants_no_tsv_dirs(self, tmp_root):
        # Setup
        ds = abk.common.specs_dataset.Dataset(tmp_root / "dataset", "1.10.1")
        make_files(tmp_root, ["dataset/test.tsv"])

        # Test
        participants = abk.common.specs_dataset.get_participants_from_files(
            ds, None, None
        )
        assert participants == {}

        # Teardown
        delete_files(tmp_root, ["dataset/test.tsv"])

    def test_participants_no_id(self, tmp_root):
        # Setup
        ds = abk.common.specs_dataset.Dataset(tmp_root / "dataset", "1.10.1")
        make_files(tmp_root, ["dataset/participants.tsv"])
        tsv_data = pd.DataFrame(
            [["sub-1", "20", "r"], ["sub-2", "21", "l"]],
            columns=["participants", "age", "sex"],
        )
        tsv_data.to_csv(tmp_root / "dataset/participants.tsv", sep="\t", index=False)

        # Test
        with pytest.raises(
            abk.utils.exceptions.FieldMissingError,
            match=r"Field `participant_id` is required as column in participants.tsv",
        ):
            abk.common.specs_dataset.get_participants_from_files(
                ds, tmp_root / "dataset/participants.tsv", None
            )

        # Teardown
        delete_files(tmp_root, ["dataset/participants.tsv"])


class TestPhenotypesFromFiles:
    def test_phenotypes_no_tsv(self, tmp_root):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            tmp_root / "dataset",
            "1.10.1",
            phenotype_path=tmp_root / "dataset/phenotypes",
        )
        make_files(tmp_root, ["dataset/phenotypes/test.json"])

        json_data = {
            "participant_id": {
                "Description": "Dataset-wide identifier of participant",
                "HED": "((Experiment-participant, ID/#), {session_id}, {kss_scale})",
            },
            "session_id": {
                "Description": "The number of the session for this participant.",
                "HED": "(Label/Session, ID/#)",
            },
            "kss_scale": {
                "Description": "Karolinska sleepiness",
                "Levels": {
                    "1": "Extremely alert",
                    "2": "Very alert",
                    "3": "Alert",
                },
                "HED": {
                    "1": "(Alert, High)",
                    "2": "(Alert, Medium)",
                    "3": "Alert",
                },
            },
        }
        with (tmp_root / "dataset/phenotypes/test.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(
                json_data,
                f,
                indent=4,
                ensure_ascii=False,
            )

        # Test
        phenotypes = abk.common.specs_dataset.get_phenotypes_from_files(ds)
        assert phenotypes == {}

        # Teardown
        delete_files(tmp_root, ["dataset/phenotypes/test.json"])

    def test_phenotypes(self, tmp_root):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            tmp_root / "dataset",
            "1.10.1",
            phenotype_path=tmp_root / "dataset/phenotype",
        )
        make_files(
            tmp_root,
            [
                "dataset/phenotype/test.tsv",
                "dataset/phenotype/test.json",
                "dataset/phenotype/test2.tsv",
                "dataset/phenotype/test2.json",
            ],
        )
        tsv_data = pd.DataFrame(
            [["sub-1", "n/a", "1"], ["sub-2", "ses-1", "2"]],
            columns=["participant_id", "session_id", "kss_scale"],
        )
        tsv_data.to_csv(tmp_root / "dataset/phenotype/test.tsv", sep="\t", index=False)
        tsv_data.to_csv(tmp_root / "dataset/phenotype/test2.tsv", sep="\t", index=False)
        json_data = {
            "participant_id": {
                "Description": "Dataset-wide identifier of participant",
                "HED": "((Experiment-participant, ID/#), {session_id}, {kss_scale})",
            },
            "session_id": {
                "Description": "The number of the session for this participant.",
                "HED": "(Label/Session, ID/#)",
            },
            "kss_scale": {
                "Description": "Karolinska sleepiness",
                "Levels": {
                    "1": "Extremely alert",
                    "2": "Very alert",
                    "3": "Alert",
                },
                "HED": {
                    "1": "(Alert, High)",
                    "2": "(Alert, Medium)",
                    "3": "Alert",
                },
            },
        }
        with (tmp_root / "dataset/phenotype/test.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(
                json_data,
                f,
                indent=4,
                ensure_ascii=False,
            )
        with (tmp_root / "dataset/phenotype/test2.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(
                json_data,
                f,
                indent=4,
                ensure_ascii=False,
            )

        # Test
        phenotypes = abk.common.specs_dataset.get_phenotypes_from_files(ds)
        assert phenotypes["sub-1"][0].columns[0].column_name == "participant_id"
        assert phenotypes["sub-1"][0].columns[1].column_name == "session_id"
        assert phenotypes["sub-1"][0].name in ("test", "test2")
        assert phenotypes["sub-1"][1].name in ("test2", "test")
        assert phenotypes.pop("sub-1", None) is not None
        assert phenotypes.pop("sub-2", None) is not None
        assert phenotypes == {}

        # Teardown
        delete_files(
            tmp_root,
            [
                "dataset/phenotype/test.tsv",
                "dataset/phenotype/test2.tsv",
                "dataset/phenotype/test.json",
            ],
        )

    def test_participants_no_id(self, tmp_root):
        # Setup
        ds = abk.common.specs_dataset.Dataset(
            tmp_root / "dataset",
            "1.10.1",
            phenotype_path=tmp_root / "dataset/phenotype",
        )
        make_files(
            tmp_root,
            ["dataset/phenotype/test.tsv"],
        )
        tsv_data = pd.DataFrame(
            [["sub-1", "n/a", "1"], ["sub-2", "ses-1", "2"]],
            columns=["participants", "session_id", "kss_scale"],
        )
        tsv_data.to_csv(tmp_root / "dataset/phenotype/test.tsv", sep="\t", index=False)
        toolname = "test"

        # Test
        with pytest.raises(
            abk.utils.exceptions.FieldMissingError,
            match=f"Field `participant_id` is required as column in "
            f"phenotype/{toolname}.tsv",
        ):
            abk.common.specs_dataset.get_phenotypes_from_files(ds)

        # Teardown
        delete_files(
            tmp_root,
            ["dataset/phenotype/test.tsv"],
        )

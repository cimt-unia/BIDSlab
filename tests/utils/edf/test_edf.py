#  Copyright (c) 2026 by Lukas Behammer
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import datetime as dt

import numpy as np
import pytest

from bidslab.utils.edf import read_edf_data, write_edf_data

START = dt.datetime(2025, 1, 2, 3, 4, 5)
FORMATS = ["edf", "edf+", "bdf", "bdf+"]
N_REPEATS = 50


@pytest.mark.repeat(N_REPEATS)
@pytest.mark.filterwarnings("ignore::bidslab.utils.exceptions.DataClippedWarning")
@pytest.mark.parametrize("edf_file", FORMATS, indirect=True)
def test_header_and_data(tmp_path, edf_file):
    path_expected, header_expected, signals_expected, annotations_expected, fmt = (
        edf_file
    )
    startdate = header_expected["startdate"]
    starttime = header_expected["starttime"]
    start = dt.datetime.combine(startdate, starttime)
    path = write_edf_data(
        tmp_path / "x.dat",
        signals_expected,
        patient=header_expected["patient"],
        recording=header_expected["recording"],
        record_duration=header_expected["duration"],
        annotations=annotations_expected,
        file_format=fmt,
        start=start,
    )

    content_expected = path_expected.read_bytes()
    content = path.read_bytes()

    assert content == content_expected


@pytest.mark.repeat(N_REPEATS)
@pytest.mark.filterwarnings("ignore::bidslab.utils.exceptions.DataClippedWarning")
@pytest.mark.parametrize("edf_file", FORMATS, indirect=True)
def test_roundtrip_writer_reader(tmp_path, edf_file):
    _, header_expected, signals_expected, annotations_expected, fmt = edf_file
    startdate = header_expected["startdate"]
    starttime = header_expected["starttime"]
    start = dt.datetime.combine(startdate, starttime)
    path = write_edf_data(
        tmp_path / "x.dat",
        signals_expected,
        patient=header_expected["patient"],
        recording=header_expected["recording"],
        record_duration=header_expected["duration"],
        annotations=annotations_expected,
        file_format=fmt,
        start=start,
    )

    result = read_edf_data(path)
    assert result["patient"] == header_expected["patient"]
    assert result["recording"] == header_expected["recording"]
    assert result["start"] == start
    assert result["duration"] == header_expected["duration"]
    assert result["annotations"] == annotations_expected

    atol = 1e-4 if fmt in ["edf", "edf+"] else 1e-6

    for signal_expected, signal_actual in zip(
        signals_expected, result["signals"], strict=True
    ):
        assert signal_expected.label == signal_actual.label
        assert np.allclose(signal_actual.data, signal_expected.data, atol=atol)


@pytest.mark.repeat(N_REPEATS)
@pytest.mark.filterwarnings("ignore::bidslab.utils.exceptions.DataClippedWarning")
@pytest.mark.parametrize("edf_file", FORMATS, indirect=True)
def test_roundtrip_reader_writer(tmp_path, edf_file):
    path_expected, _, _, _, fmt = edf_file
    result = read_edf_data(path_expected)
    path = write_edf_data(
        tmp_path / "x.dat",
        result["signals"],
        patient=result["patient"],
        recording=result["recording"],
        record_duration=result["duration"],
        annotations=result["annotations"],
        file_format=fmt,
        start=result["start"],
    )

    content = path.read_bytes()
    content_expected = path_expected.read_bytes()
    assert content == content_expected

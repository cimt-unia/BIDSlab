#  Copyright (c) 2025 by Lukas Behammer
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import dataclasses
import datetime as dt
import itertools
import pathlib
import random
from collections.abc import Callable
from decimal import ROUND_DOWN, Decimal
from typing import Any, Literal

import numpy as np
import pytest
from mimesis import Datetime, Development, Person

import bidslab as abk

EDF_LOWER_ASCII = 32
EDF_UPPER_ASCII = 126
EDF_LOWER_UTF_8 = 0x0020
EDF_UPPER_UTF_8 = 0x10FFFF

# ----- EDF Test Configuration -----
# TODO: move this config to parametrization
EDF_N_SIGNALS = 2
EDF_N_RECORDS = 5
EDF_DURATION = 1
# TODO: check if upper limits are sensible
EDF_MAX_ADDITIONAL_SUBFIELDS = 4
EDF_MAX_ANNOTATION_CHARS = 20
EDF_MAX_DIGITS = 10


class FixtureParameterNotSupportedError(Exception):
    pass


def _permutate_dict(data):
    # Source - https://stackoverflow.com/a/61557885
    # Posted by Thierry Lathuille
    # Retrieved 2025-11-25, License - CC BY-SA 4.0

    product_values = itertools.product(*data.values())
    return [dict(zip(data.keys(), values, strict=False)) for values in product_values]


def _generate_random_string(
    min_length: int, max_length: int, charset: Literal["ascii", "utf-8"] = "ascii"
) -> str:
    if not max_length >= min_length >= 1:
        raise ValueError(
            "max_length must be >= min_length and min_length must be >= 1."
        )
    if charset == "ascii":
        global EDF_LOWER_ASCII, EDF_UPPER_ASCII
        return "".join(
            chr(random.randint(EDF_LOWER_ASCII, EDF_UPPER_ASCII))
            for _ in range(random.randint(min_length, max_length))
        )
    if charset == "utf-8":
        # exclude surrogate pairs and non-characters
        while True:
            global EDF_LOWER_UTF_8, EDF_UPPER_UTF_8
            result = "".join(
                chr(random.randint(EDF_LOWER_UTF_8, EDF_UPPER_UTF_8))
                for _ in range(random.randint(min_length, max_length))
            )
            try:
                result.encode("utf-8")
                return result
            except UnicodeEncodeError:
                continue
    raise ValueError("Invalid charset. Choose 'ascii' or 'utf-8'.")


def _check_edf_family(
    request: pytest.FixtureRequest,
) -> tuple[bool | None, Literal["edf", "bdf"] | None]:
    if hasattr(request, "param"):
        plus = request.param.endswith("+")
        family = request.param[:-1] if plus else request.param
        if family not in ["edf", "bdf"]:
            raise FixtureParameterNotSupportedError(
                f"Invalid family '{family}'. Choose 'edf' or 'bdf'."
            )
        return plus, family
    return None, None


@pytest.fixture(scope="module")
def tmp_root(tmp_path_factory):
    return tmp_path_factory.mktemp("bids_dataset")


@pytest.fixture
def good_file_structure(tmp_root, request):
    files = [
        "README" + request.param,
        "CITATION.cff",
        "dataset_description.json",
        "participants.tsv",
        "sub-01/anat/sub-01_T1w.nii.gz",
        "sourcedata/sub-01/anat/sub-01_T1w.nii.gz",
        "code/script.py",
        "stimuli/image.png",
        "CHANGES",
        "LICENSE" + request.param,
    ]

    make_files(tmp_root, files)

    yield tmp_root

    delete_files(tmp_root, files)


@pytest.fixture
def bad_file_structure(tmp_root, request):
    files = request.param

    make_files(tmp_root, files)

    yield tmp_root

    delete_files(tmp_root, files)


@pytest.fixture
def test_dataset(tmp_root):
    return abk.common.specs_dataset.Dataset(
        tmp_root, name="Test Dataset", bids_version=Development().version()
    )


@pytest.fixture
def edf_signals_factory(request: pytest.FixtureRequest) -> Callable:
    def _make(request: pytest.FixtureRequest) -> list[abk.utils.edf.EdfSignal]:
        _, family = _check_edf_family(request)

        if family == "edf":
            dmin, dmax = -32768, 32767
        elif family == "bdf":
            dmin, dmax = -8388608, 8388607
        else:
            raise ValueError("Invalid family. Choose 'edf' or 'bdf'.")

        t = np.arange(1250) / 250
        data_1 = 3 * np.sin(2 * np.pi * 5 * t)
        data_2 = np.cos(t[::5])

        return [
            abk.utils.edf.EdfSignal(
                label="EMG R ID1",
                data=data_1,
                sample_frequency=250.0,
                physical_dimension="mV",
                prefilter="HP:10Hz",
                digital_min=dmin,
                digital_max=dmax,
                physical_min=data_1.min(),
                physical_max=data_1.max(),
            ),
            abk.utils.edf.EdfSignal(
                label="EEG Cz",
                data=data_2,
                sample_frequency=50.0,
                physical_dimension="uV",
                transducer="AgAgCl",
                digital_min=dmin,
                digital_max=dmax,
                physical_min=data_2.min(),
                physical_max=data_2.max(),
            ),
        ]

    return _make


@pytest.fixture
def edf_header_factory(
    request: pytest.FixtureRequest,
) -> Callable:
    def _make(request: pytest.FixtureRequest) -> dict[str, Any]:
        plus, family = _check_edf_family(request)

        if family in ["edf", "edf+"]:
            version = "0"
        elif family in ["bdf", "bdf+"]:
            version = b"\xffBIOSEMI"
        else:
            raise ValueError("Invalid family. Choose 'edf', 'bdf', 'edf+', or 'bdf+'.")

        # 3 bytes reserved for white space
        # 1 byte reserved for sex
        # 11 bytes reserved for birthdate in format dd-MMM-yyyy
        # n_additional_patient_subfields bytes reserved for whitespace of
        # additional patient subfields
        global EDF_MAX_ADDITIONAL_SUBFIELDS
        n_additional_patient_subfields = random.randint(0, EDF_MAX_ADDITIONAL_SUBFIELDS)
        available_patient_bytes = 80 - (3 + 1 + 11 + n_additional_patient_subfields)
        patient_name = _generate_random_string(
            1,
            available_patient_bytes // (2 + n_additional_patient_subfields),
            charset="ascii",
        ).replace(" ", "_")
        available_patient_bytes -= len(patient_name)
        patient_code = _generate_random_string(
            1,
            available_patient_bytes // (1 + n_additional_patient_subfields),
            charset="ascii",
        ).replace(" ", "_")
        available_patient_bytes -= len(patient_code)
        patient_sex = Person().sex()[0].upper()
        while patient_sex not in ["M", "F"]:
            patient_sex = Person().sex()[0].upper()
        patient_additional = []
        for idx in range(n_additional_patient_subfields):
            patient_additional.append(
                _generate_random_string(
                    1,
                    available_patient_bytes // (n_additional_patient_subfields - idx),
                    charset="ascii",
                ).replace(" ", "_")
            )
            available_patient_bytes -= len(patient_additional[-1])
        patient = abk.utils.edf.EdfPatient(
            code=patient_code,
            sex=patient_sex,
            birthdate=Datetime().date(1985, 2084),
            name=patient_name,
            additional=patient_additional,
        )
        assert len(patient.to_field()) <= 80

        # 9 bytes reserved for 'Startdate'
        # 11 bytes reserved for startdate in format dd-MMM-yyyy
        # 4 bytes reserved for white space
        # n_additional_recording_subfields bytes reserved for whitespace of
        # additional recording subfields
        n_additional_recording_subfields = random.randint(
            0, EDF_MAX_ADDITIONAL_SUBFIELDS
        )
        available_recording_bytes = 80 - (9 + 11 + 4 + n_additional_recording_subfields)
        technician_name = _generate_random_string(
            1,
            available_recording_bytes // (3 + n_additional_recording_subfields),
            charset="ascii",
        ).replace(" ", "_")
        available_recording_bytes -= len(technician_name)
        equipment = _generate_random_string(
            1,
            available_recording_bytes // (2 + n_additional_recording_subfields),
            charset="ascii",
        ).replace(" ", "_")
        available_recording_bytes -= len(equipment)
        admin_code = _generate_random_string(
            1,
            available_recording_bytes // (1 + n_additional_recording_subfields),
            charset="ascii",
        ).replace(" ", "_")
        available_recording_bytes -= len(admin_code)
        additional = []
        for idx in range(n_additional_recording_subfields):
            additional.append(
                _generate_random_string(
                    1,
                    available_recording_bytes
                    // (n_additional_recording_subfields - idx),
                    charset="ascii",
                ).replace(" ", "_")
            )
            available_recording_bytes -= len(additional[-1])
        recording = abk.utils.edf.EdfRecording(
            admin_code=admin_code,
            technician=technician_name,
            equipment=equipment,
            additional=additional,
        )
        startdate = Datetime().date()
        starttime = Datetime().time().replace(microsecond=0)
        start = dt.datetime.combine(startdate, starttime)  # ensure valid date and time
        assert len(recording.to_field(date=start)) <= 80

        global EDF_N_SIGNALS, EDF_N_RECORDS, EDF_DURATION
        return {
            "version": version,
            "patient": patient,
            "recording": recording,
            "startdate": startdate,
            "starttime": starttime,
            "header_bytes": 256 + 256 * (EDF_N_SIGNALS + 1)
            if plus
            else 256 + 256 * EDF_N_SIGNALS,
            "reserved": "",
            "n_records": EDF_N_RECORDS,
            "duration": EDF_DURATION,
            "n_signals": (EDF_N_SIGNALS + 1) if plus else EDF_N_SIGNALS,
        }

    return _make


@pytest.fixture
def edf_annotations_factory(request: pytest.FixtureRequest) -> Callable:
    def _make(
        request: pytest.FixtureRequest,
    ) -> list[list[abk.utils.edf.EdfAnnotation] | None]:
        plus, _ = _check_edf_family(request)

        if not plus:
            return []

        global EDF_N_RECORDS, EDF_DURATION, EDF_MAX_ANNOTATION_CHARS
        annotations = []
        # TODO: add TALs with onsets before the beginning of the record
        # TODO: add TALs without duration
        # TODO: add TALs with multiple annotations
        for record_idx in range(EDF_N_RECORDS):
            onset = record_idx * EDF_DURATION + random.uniform(0, EDF_DURATION)
            duration = random.uniform(0, EDF_DURATION)
            description = _generate_random_string(
                1, EDF_MAX_ANNOTATION_CHARS, charset="utf-8"
            )
            onset_exponent = Decimal(
                "." + "0" * random.randint(0, EDF_MAX_DIGITS - 1) + "1"
            )
            duration_exponent = Decimal(
                "." + "0" * random.randint(0, EDF_MAX_DIGITS - 1) + "1"
            )
            annotations.append(
                [
                    abk.utils.edf.EdfAnnotation(
                        onset=max(
                            Decimal(repr(onset))
                            .quantize(onset_exponent, rounding=ROUND_DOWN)
                            .normalize(),
                            onset_exponent,
                        ),
                        duration=max(
                            Decimal(repr(duration))
                            .quantize(duration_exponent, rounding=ROUND_DOWN)
                            .normalize(),
                            duration_exponent,
                        ),
                        descriptions=[description],
                    )
                ]
            )
        return annotations

    return _make


def _merge_annotations(
    annotations: list[list[abk.utils.edf.EdfAnnotation]],
    onsets: list[list[abk.utils.edf.EdfAnnotation]],
) -> list[list[abk.utils.edf.EdfAnnotation]]:
    onsets = sorted(onsets, key=lambda x: x[0].onset)
    annotations = sorted(annotations, key=lambda x: x[0].onset)
    merged = []
    for onset, annotation in zip(onsets, annotations, strict=True):
        annotation.sort(key=lambda x: x.onset)
        merged.append(onset + annotation)
    return merged


def _convert_annotations(
    annotations: list[list[abk.utils.edf.EdfAnnotation]],
) -> list[list[np.ndarray]]:
    annotations_text = []
    for record in annotations:
        text = []
        for ann in record:
            onset = ann.onset
            duration = ann.duration
            descriptions = (
                ann.descriptions
                if isinstance(ann.descriptions, list)
                else [ann.descriptions]
            )
            annotation = f"+{onset}"
            if duration and duration > 0:
                annotation += f"\x15{duration}"
            desc = "\x14".join(descriptions) if descriptions else ""
            annotation += f"\x14{desc}\x14"
            annotation += "\x00"
            text.append(np.frombuffer(annotation.encode("utf-8"), dtype=np.uint8))
        annotations_text.append(text)
    return annotations_text


# ruff: ignore[C901]
def _minimal_edf_write(
    header: dict[str, Any],
    signals: list[abk.utils.edf.EdfSignal],
    annotations: list[list[abk.utils.edf.EdfAnnotation | None]],
    file_path: pathlib.Path,
    family: Literal["edf", "bdf"] | None = "edf",
    plus: bool | None = False,
):
    @dataclasses.dataclass
    class AnnotationSignal:
        label: str = "EDF Annotations" if family == "edf" else "BDF Annotations"
        transducer: str = ""
        physical_dimension: str = ""
        physical_min: float = -1.0
        physical_max: float = 1.0
        digital_min: int = -32768 if family == "edf" else -8388608
        digital_max: int = 32767 if family == "edf" else 8388607
        prefilter: str = ""

    raw_signals = signals.copy()
    signals = raw_signals

    if plus:
        header["reserved"] = "EDF+C" if family == "edf" else "BDF+C"

    with file_path.open("wb+") as f:
        # write fixed header
        version = header["version"]
        if isinstance(version, str):
            version = version.encode("ascii")
        f.write(version.ljust(8, b" "))
        f.write(header["patient"].to_field().encode("ascii").ljust(80, b" "))
        f.write(
            header["recording"]
            .to_field(header["startdate"])
            .encode("ascii")
            .ljust(80, b" ")
        )
        f.write(header["startdate"].strftime("%d.%m.%y").encode("ascii").ljust(8, b" "))
        f.write(header["starttime"].strftime("%H.%M.%S").encode("ascii").ljust(8, b" "))
        f.write(str(header["header_bytes"]).encode("ascii").ljust(8, b" "))
        f.write(header["reserved"].encode("ascii").ljust(44, b" "))
        f.write(str(header["n_records"]).encode("ascii").ljust(8, b" "))
        f.write(str(header["duration"]).encode("ascii").ljust(8, b" "))
        f.write(str(header["n_signals"]).encode("ascii").ljust(4, b" "))
        header_length = f.tell()
        assert header_length == 256

        # write signal headers
        if plus:
            annotation_signal = AnnotationSignal()
            signals.append(annotation_signal)
            onsets = [
                n_records * header["duration"]
                for n_records in range(header["n_records"])
            ]
            onset_annotations = [
                [abk.utils.edf.EdfAnnotation(onset=onset, descriptions=[])]
                for onset in onsets
            ]
            annotations = _merge_annotations(annotations, onset_annotations)
            annotations = _convert_annotations(annotations)
            byte_length = 3 if family == "bdf" else 2
            annotation_bytes = (
                max(sum(len(ann) for ann in record) for record in annotations)
                // byte_length
            )
            if (
                max(sum(len(ann) for ann in record) for record in annotations)
                % byte_length
                != 0
            ):
                annotation_bytes += 1

        text = [
            [
                signal.label.encode("ascii").ljust(16, b" "),
                signal.transducer.encode("ascii").ljust(80, b" "),
                signal.physical_dimension.encode("ascii").ljust(8, b" "),
                abk.utils.edf._fit_number(signal.physical_min)
                .encode("ascii")
                .ljust(8, b" "),
                abk.utils.edf._fit_number(signal.physical_max)
                .encode("ascii")
                .ljust(8, b" "),
                abk.utils.edf._fit_number(signal.digital_min)
                .encode("ascii")
                .ljust(8, b" "),
                abk.utils.edf._fit_number(signal.digital_max)
                .encode("ascii")
                .ljust(8, b" "),
                signal.prefilter.encode("ascii").ljust(80, b" "),
                abk.utils.edf._fit_number(len(signal.data) / header["n_records"])
                .encode("ascii")
                .ljust(8, b" ")
                if not isinstance(signal, AnnotationSignal)
                else f"{annotation_bytes!s}".encode("ascii").ljust(8, b" "),
                b"".ljust(32, b" "),
            ]
            for signal in signals
        ]

        for element in zip(*text, strict=True):
            for item in element:
                f.write(item)

        header_bytes = f.tell()
        assert header_bytes == header["header_bytes"]

        if plus:
            signals = signals[:-1]
            annotations_array = np.zeros(
                (len(annotations), annotation_bytes * byte_length), dtype=np.uint8
            )
            for record_idx, record in enumerate(annotations):
                record = np.concatenate(record)
                annotations_array[record_idx][: len(record)] = record

        records = [
            np.array_split(signal.data, header["n_records"]) for signal in signals
        ]

        if plus:
            annotations = list(annotations_array)
            records.append(annotations)

        for i in range(header["n_records"]):
            for signal_index, signal in enumerate(records):
                if not plus or signal_index < len(records) - 1:
                    signal = signal[i]
                    signal = np.asarray(signal, dtype=np.float64)
                    dmin, dmax = (
                        signals[signal_index].digital_min,
                        signals[signal_index].digital_max,
                    )
                    pmin = float(
                        abk.utils.edf._fit_number(signals[signal_index].physical_min)
                    )
                    pmax = float(
                        abk.utils.edf._fit_number(signals[signal_index].physical_max)
                    )
                    scaled = dmin + (signal - pmin) * ((dmax - dmin) / (pmax - pmin))
                    scaled = np.rint(scaled)
                    scaled = np.clip(scaled, dmin, dmax)
                    if family == "edf":
                        digital = scaled.astype(np.int16)
                        f.write(digital.tobytes())
                    elif family == "bdf":
                        digital = scaled.astype(np.int32)
                        converted = digital.astype("<i4").view(np.uint8)
                        converted = converted.reshape(*digital.shape, 4)[..., :3]
                        f.write(converted.reshape(-1).tobytes())
                    else:
                        raise ValueError("Invalid family. Choose 'edf' or 'bdf'.")
                else:
                    signal = signal[i]
                    f.write(np.asarray(signal, dtype=np.uint8).tobytes())
        file_length = f.tell()

    # Check that the file length matches the expected length
    expected_length = header["header_bytes"] + sum(
        len(signal.data) for signal in signals
    ) * (2 if family == "edf" else 3)
    if plus:
        expected_length += len(annotations_array) * (annotation_bytes * byte_length)
    assert file_length == expected_length


@pytest.fixture
def edf_file(
    tmp_root: pathlib.Path,
    request: pytest.FixtureRequest,
    edf_header_factory: Callable,
    edf_signals_factory: Callable,
    edf_annotations_factory: Callable,
):
    edf_header = edf_header_factory(request)
    edf_signals = edf_signals_factory(request)
    edf_annotations = edf_annotations_factory(request)
    plus, family = _check_edf_family(request)
    file_path = tmp_root / f"test.{family}"
    _minimal_edf_write(
        edf_header, edf_signals, edf_annotations, file_path, family=family, plus=plus
    )
    return file_path, edf_header, edf_signals, edf_annotations, request.param


def make_files(tmp_root, files):
    for file in files:
        file_path = tmp_root / file
        file_path.parent.mkdir(exist_ok=True, parents=True)
        file_path.touch()


def delete_files(tmp_root, files):
    for file in files:
        file_path = tmp_root / file
        if file_path.exists():
            file_path.unlink()


def make_mock_files(tmp_root, files):
    file_paths = [tmp_root / file for file in files]
    random.shuffle(file_paths)
    return file_paths

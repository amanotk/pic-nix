#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import re
from pathlib import Path

import h5py
import numpy as np

from .utils import read_datafile, read_jsonfile


class DiagStorage:
    kind = "base"

    def get_step(self):
        return self.step

    def get_time(self):
        return self.time

    def find_index_at_step(self, step):
        index = np.searchsorted(self.step, step)
        if index < self.step.size and step == self.step[index]:
            return index
        return None

    def get_time_at_step(self, step):
        index = self.find_index_at_step(step)
        if index is None:
            return None
        return self.time[index]

    def read_particle_at(self, step, pattern, start=None, stop=None):
        return {}

    def read_particle_id_at(self, step, pattern, start=None, stop=None):
        return {}


class JsonDiagStorage(DiagStorage):
    kind = "json"

    def __init__(self, name, prefix, basedir, iomode):
        self.name = name
        self.prefix = prefix
        self.basedir = Path(basedir)
        self.iomode = iomode
        self.file_pattern = re.compile(r"\d+\.json$")
        self.node_pattern = re.compile(r"node\d+$")

    def setup(self):
        self.file = self.get_file_array()
        if self.file.ndim != 2 or self.file.shape[1] == 0:
            raise FileNotFoundError(
                f"no JSON diagnostic files found for prefix {self.prefix!r} in {self.basedir}"
            )
        self.step = np.arange(self.file.shape[1], dtype=np.int32)
        self.time = np.arange(self.file.shape[1], dtype=np.float64)
        for i, filename in enumerate(self.file[0, :]):
            self.step[i], self.time[i] = self.read_time_and_step(filename)

    def get_matching_jsons(self, dirname):
        if not dirname.is_dir():
            return []
        return sorted(
            str(path)
            for path in dirname.iterdir()
            if self.file_pattern.match(path.name)
        )

    def get_matching_nodes(self):
        if not self.basedir.is_dir():
            return []
        return sorted(
            path
            for path in self.basedir.iterdir()
            if path.is_dir() and self.node_pattern.match(path.name)
        )

    def get_file_array(self):
        if self.iomode == "mpiio":
            files = self.get_matching_jsons(self.basedir / self.prefix)
            return np.array(files).reshape((1, len(files)))
        if self.iomode == "posix":
            nodes = self.get_matching_nodes()
            files = [self.get_matching_jsons(node / self.prefix) for node in nodes]
            # a step is complete only when every node has written its JSON file
            names = [{Path(name).name for name in node_files} for node_files in files]
            common = set.intersection(*names) if names else set()
            files = [
                [name for name in node_files if Path(name).name in common]
                for node_files in files
            ]
            return np.array(files)
        raise ValueError(f"unsupported iomode: {self.iomode}")

    def find_json_at_step(self, step):
        index = self.find_index_at_step(step)
        if index is None:
            return None
        return self.file[:, index]

    def remove_json_at_step(self, step):
        index = self.find_index_at_step(step)
        if index is None:
            return
        self.file = np.delete(self.file, index, axis=1)
        self.step = np.delete(self.step, index)
        self.time = np.delete(self.time, index)

    @staticmethod
    def read_time_and_step(filename):
        with open(filename, "r") as fp:
            obj = json.load(fp)
        return obj["meta"]["step"], obj["meta"]["time"]

    @staticmethod
    def prepare_read(all_jsonfiles, pattern):
        dims = {}
        dtype = {}
        names = []
        dataset, _ = read_jsonfile(all_jsonfiles[0])
        for key in dataset:
            if not re.match(pattern, key):
                continue
            names.append(key)
            ndim = dataset[key]["ndim"]
            dtype[key] = dataset[key]["datatype"]
            dims[key] = np.zeros((len(all_jsonfiles), ndim), dtype=np.int32)
        return dims, dtype, names

    @staticmethod
    def read_json_files(all_json, names, dims):
        json_contents = [None] * len(all_json)
        for i, jsonfile in enumerate(all_json):
            json_contents[i] = read_jsonfile(jsonfile)
            dataset, _ = json_contents[i]
            for key in names:
                dims[key][i, :] = dataset[key]["shape"]
        return json_contents, dims

    @staticmethod
    def allocate_memory(names, dims, dtype):
        data = {}
        address = {}
        for key in names:
            dshape = (np.sum(dims[key][:, 0]), *dims[key][0, 1:])
            data[key] = np.zeros(dshape, dtype=dtype[key])
            address[key] = np.zeros((dims[key].shape[0] + 1,), dtype=np.int32)
            address[key][1:] = np.cumsum(dims[key][:, 0])
        return data, address

    @staticmethod
    def read_data_files(result, address, json_contents, names, pattern):
        for i, (dataset, meta) in enumerate(json_contents):
            chunk_data = read_datafile(dataset, meta, pattern)
            for key in names:
                chunk_slice = slice(address[key][i], address[key][i + 1])
                result[key][chunk_slice, ...] = chunk_data[key]
        return result

    @staticmethod
    def normalize_range(start, stop, size):
        return slice(start, stop).indices(size)[:2]

    @staticmethod
    def read_particle_rows(dataset, meta, name, start, stop):
        byteorder = meta["byteorder"]
        layout = meta["layout"]
        datafile = Path(meta["dirname"]) / meta["datafile"]
        offset = dataset[name]["offset"]
        dtype = np.dtype(byteorder + dataset[name]["datatype"])
        shape = tuple(dataset[name]["shape"])
        if layout == 0:
            shape = shape[::-1]
        if len(shape) != 2:
            raise ValueError(f"particle dataset {name!r} must be 2-D, got {shape}")
        row_shape = shape[1:]
        row_count = stop - start
        row_size = int(np.prod(row_shape))
        with open(datafile, "rb") as fp:
            fp.seek(offset + start * row_size * dtype.itemsize)
            values = np.fromfile(fp, dtype, row_count * row_size)
        return values.reshape((row_count, *row_shape))

    @staticmethod
    def particle_dataset_shape(dataset, meta, name):
        shape = tuple(dataset[name]["shape"])
        if meta["layout"] == 0:
            shape = shape[::-1]
        return shape

    def read_particle_range_at(self, step, pattern, start, stop, include_id):
        if self.name != "particle":
            return {}
        all_json = self.find_json_at_step(step)
        if all_json is None:
            return {}
        dims, _, names = self.prepare_read(all_json, pattern)
        json_contents, dims = self.read_json_files(all_json, names, dims)
        result = {}
        for name in names:
            shapes = [
                self.particle_dataset_shape(dataset, meta, name)
                for dataset, meta in json_contents
            ]
            total = int(np.sum([shape[0] for shape in shapes]))
            range_start, range_stop = self.normalize_range(start, stop, total)
            if range_start >= range_stop:
                dtype = np.dtype(
                    json_contents[0][1]["byteorder"]
                    + json_contents[0][0][name]["datatype"]
                )
                result[name] = (
                    np.empty((0,), dtype=np.uint64)
                    if include_id
                    else np.empty((0, shapes[0][1] - 1), dtype=dtype)
                )
                continue
            chunks = []
            address = np.zeros((len(shapes) + 1,), dtype=np.int64)
            address[1:] = np.cumsum([shape[0] for shape in shapes])
            for i, (dataset, meta) in enumerate(json_contents):
                local_start = max(range_start, address[i]) - address[i]
                local_stop = min(range_stop, address[i + 1]) - address[i]
                if local_start >= local_stop:
                    continue
                rows = self.read_particle_rows(
                    dataset, meta, name, int(local_start), int(local_stop)
                )
                if include_id:
                    chunks.append(reinterpret_particle_id(rows[:, -1]))
                else:
                    chunks.append(rows[:, :-1])
            result[name] = np.concatenate(chunks, axis=0)
        return result

    def read_raw_at(self, step, pattern):
        all_json = self.find_json_at_step(step)
        if all_json is None:
            return {}
        dims, dtype, names = self.prepare_read(all_json, pattern)
        json_contents, dims = self.read_json_files(all_json, names, dims)
        result, address = self.allocate_memory(names, dims, dtype)
        return self.read_data_files(result, address, json_contents, names, pattern)

    def read_at(self, step, pattern):
        data = self.read_raw_at(step, pattern)
        if self.name != "particle":
            return data
        return {name: values[:, :-1] for name, values in data.items()}

    def read_particle_at(self, step, pattern, start=None, stop=None):
        return self.read_particle_range_at(step, pattern, start, stop, include_id=False)

    def read_particle_id_at(self, step, pattern, start=None, stop=None):
        return self.read_particle_range_at(step, pattern, start, stop, include_id=True)


class Hdf5VdsDiagStorage(DiagStorage):
    kind = "hdf5-vds"

    def __init__(self, name, prefix, vds_path):
        self.name = name
        self.prefix = prefix
        self.vds_path = Path(vds_path)

    def setup(self):
        with h5py.File(self.vds_path, "r") as h5fp:
            layout = h5fp.attrs.get("picnix_hdf5_layout")
            if layout != "prefix-vds-v1":
                raise ValueError(f"invalid PIC-NIX HDF5 VDS layout in {self.vds_path}")
            prefix = h5fp.attrs.get("prefix")
            if prefix != self.prefix:
                raise ValueError(
                    f"HDF5 VDS prefix mismatch in {self.vds_path}: {prefix!r} != {self.prefix!r}"
                )
            if self.prefix not in h5fp:
                raise ValueError(
                    f"missing prefix group {self.prefix!r} in {self.vds_path}"
                )
            group = h5fp[self.prefix]
            if "step" not in group or "time" not in group:
                raise ValueError(f"missing step/time datasets in {self.vds_path}")
            self.step = group["step"][...]
            self.time = group["time"][...]

    def step_group_name(self, step):
        index = self.find_index_at_step(step)
        if index is None:
            return None
        return f"{int(self.step[index]):08d}"

    def read_at(self, step, pattern):
        group_name = self.step_group_name(step)
        if group_name is None:
            return {}
        data = {}
        with h5py.File(self.vds_path, "r") as h5fp:
            group = h5fp[self.prefix][group_name]
            for name, dataset in group.items():
                # the IDs of particles have their own reader
                is_id = name.endswith("_id") and self.name != "tracker"
                if is_id or not re.match(pattern, name):
                    continue
                data[name] = dataset[...]
        return data

    @staticmethod
    def normalize_range(start, stop, size):
        return slice(start, stop).indices(size)[:2]

    def read_particle_at(self, step, pattern, start=None, stop=None):
        if self.name != "particle":
            return {}
        group_name = self.step_group_name(step)
        if group_name is None:
            return {}
        data = {}
        with h5py.File(self.vds_path, "r") as h5fp:
            group = h5fp[self.prefix][group_name]
            for name, dataset in group.items():
                if name.endswith("_id") or not re.match(pattern, name):
                    continue
                range_start, range_stop = self.normalize_range(
                    start, stop, dataset.shape[0]
                )
                data[name] = dataset[range_start:range_stop, ...]
        return data

    def read_particle_id_at(self, step, pattern, start=None, stop=None):
        if self.name != "particle":
            return {}
        group_name = self.step_group_name(step)
        if group_name is None:
            return {}
        data = {}
        with h5py.File(self.vds_path, "r") as h5fp:
            group = h5fp[self.prefix][group_name]
            for name, dataset in group.items():
                if not name.endswith("_id"):
                    continue
                base = name[: -len("_id")]
                if re.match(pattern, base):
                    range_start, range_stop = self.normalize_range(
                        start, stop, dataset.shape[0]
                    )
                    data[base] = dataset[range_start:range_stop]
        return data


class AdiosDiagStorage(DiagStorage):
    kind = "adios"

    def __init__(self, name, prefix, basedir, iomode):
        self.name = name
        self.prefix = prefix
        self.basedir = Path(basedir)
        self.iomode = iomode
        self.path = self.basedir / prefix / "0000.bp"
        self.paths = []
        self.reader = None
        self.readers = []
        self.variables = {}
        self.block_info = {}
        self.step_locations = []

    def setup(self):
        try:
            import adios2
        except ImportError as exc:
            raise ImportError(
                "ADIOS2 Python support is required to read an iomode='adios' dataset"
            ) from exc

        segments = self._segment_paths()
        if not segments:
            raise FileNotFoundError(f"ADIOS2 dataset not found: {self.path}")
        self.paths = [path for _, path in segments]

        step_records = {}
        previous = None
        for segment_index, path in segments:
            reader = adios2.FileReader(str(path))
            variables = reader.available_variables()
            self._validate_schema(reader)
            self._validate_segment(reader, segment_index, path)
            if not self.variables:
                self.variables = variables
            elif variables.keys() != self.variables.keys():
                raise ValueError(f"ADIOS2 variable mismatch in segment: {path}")

            nsteps = self._variable_steps(variables, "step")
            if nsteps <= 0:
                raise ValueError(f"ADIOS2 dataset has no steps: {path}")

            segment_steps = np.asarray(
                reader.read("step", step_selection=[0, nsteps])
            ).reshape(-1)
            segment_times = np.asarray(
                reader.read("time", step_selection=[0, nsteps])
            ).reshape(-1)
            if segment_steps.size != segment_times.size:
                raise ValueError(
                    f"ADIOS2 step/time metadata lengths do not match: {path}"
                )
            if np.any(np.diff(segment_steps) <= 0):
                raise ValueError(f"ADIOS2 steps are not strictly increasing: {path}")

            # a restarted run hides older steps from its restart step on
            run = (
                self._read_integer_attribute(reader, "restart_step", default=-1),
                self._read_integer_attribute(reader, "run_first_segment", default=-1),
                int(segment_steps[0]),
                int(segment_steps[-1]),
            )
            if self._starts_restarted_run(previous, run):
                step_records = {
                    step: record
                    for step, record in step_records.items()
                    if step < run[0]
                }
            previous = run

            reader_index = len(self.readers)
            self.readers.append(reader)
            for local_index, (step, time) in enumerate(
                zip(segment_steps, segment_times)
            ):
                step_records[int(step)] = (float(time), reader_index, local_index)

        self.reader = self.readers[0]
        ordered_steps = sorted(step_records)
        self.step = np.asarray(ordered_steps, dtype=np.int64)
        self.time = np.asarray(
            [step_records[step][0] for step in ordered_steps], dtype=np.float64
        )
        self.step_locations = [
            (step_records[step][1], step_records[step][2]) for step in ordered_steps
        ]

    @staticmethod
    def _starts_restarted_run(previous, current):
        """Return whether a segment is the first one of a restarted run.

        ``previous`` and ``current`` are ``(restart_step, run_first_segment,
        first_step, last_step)`` of consecutive segments; a missing
        ``run_first_segment`` is ``-1``. All segments of one run share
        ``restart_step`` and ``run_first_segment``. Without
        ``run_first_segment``, a new run is detected by a changed
        ``restart_step`` or by steps that do not continue the previous segment.
        """
        if previous is None or current[0] < 0:
            return False
        if previous[1] >= 0 and current[1] >= 0:
            return current[1] != previous[1]
        return current[0] != previous[0] or current[2] <= previous[3]

    def _segment_paths(self):
        paths = []
        if not self.path.parent.exists():
            return paths

        pattern = re.compile(r"(\d{4,})\.bp")
        broad_pattern = re.compile(r"(\d+)\.bp")
        for candidate in self.path.parent.iterdir():
            match = pattern.fullmatch(candidate.name)
            if match:
                index = int(match.group(1))
                expected = f"{index:04d}.bp"
                if candidate.name != expected:
                    raise ValueError(f"noncanonical ADIOS2 segment name: {candidate}")
                paths.append((index, candidate))
            elif broad_pattern.fullmatch(candidate.name):
                raise ValueError(f"noncanonical ADIOS2 segment name: {candidate}")

        paths.sort()
        return paths

    def _validate_segment(self, reader, expected_index, path):
        actual_index = self._read_integer_attribute(
            reader, "segment_index", default=0 if expected_index == 0 else None
        )
        if actual_index != expected_index:
            raise ValueError(
                f"ADIOS2 segment index mismatch in {path}: "
                f"{actual_index} != {expected_index}"
            )

    @staticmethod
    def _read_integer_attribute(reader, name, default=None):
        try:
            values = np.asarray(reader.read_attribute(name)).reshape(-1)
        except KeyError as exc:
            if default is not None:
                return default
            raise ValueError(f"missing ADIOS2 attribute: {name!r}") from exc
        if values.size != 1:
            raise ValueError(f"ADIOS2 attribute {name!r} must be scalar")
        try:
            return int(values[0])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"ADIOS2 attribute {name!r} must be an integer") from exc

    def _validate_schema(self, reader):
        schema = reader.read_attribute_string("picnix_schema")
        diagnostic = reader.read_attribute_string("diagnostic")
        prefix = reader.read_attribute_string("prefix")
        if schema != "diagnostic-bp-v1":
            raise ValueError(f"unsupported PIC-NIX ADIOS2 schema: {schema!r}")
        valid_diagnostics = {self.name}
        if self.name == "tracker":
            valid_diagnostics.add("tracer")
        if diagnostic not in valid_diagnostics:
            raise ValueError(
                f"ADIOS2 diagnostic mismatch: {diagnostic!r} != {self.name!r}"
            )
        if prefix != self.prefix:
            raise ValueError(f"ADIOS2 prefix mismatch: {prefix!r} != {self.prefix!r}")

    @staticmethod
    def _variable_steps(variables, name):
        try:
            return int(variables[name]["AvailableStepsCount"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"missing ADIOS2 step metadata for {name!r}") from exc

    def _step_index(self, step):
        index = self.find_index_at_step(step)
        if index is None:
            return None
        return int(index)

    def _read_step(self, name, index):
        reader, local_index, _ = self._reader_step(index)
        return np.asarray(reader.read(name, step_selection=[local_index, 1]))

    def _reader_step(self, index):
        if self.readers:
            reader_index, local_index = self.step_locations[index]
            return self.readers[reader_index], local_index, reader_index
        return self.reader, index, 0

    def _matching_variables(self, pattern, include_ids=False):
        names = []
        for name in self.variables:
            if name in {"step", "time"}:
                continue
            if not include_ids and name.endswith("_id"):
                continue
            if re.match(pattern, name):
                names.append(name)
        return names

    def read_at(self, step, pattern):
        index = self._step_index(step)
        if index is None:
            return {}
        data = {}
        for name in self._matching_variables(pattern):
            if self.name in {"particle", "tracker"}:
                values = self._read_joined_range(name, index, None, None)
            else:
                values = self._read_step(name, index)
            if self.name == "tracker" and f"{name}_id" in self.variables:
                # the datasets of the raw files of the same precision
                ids = np.ascontiguousarray(
                    self._read_joined_id_range(f"{name}_id", index, None, None)
                )
                if values.dtype == np.float64:
                    ids = ids.view(np.float64)
                    values = np.concatenate((values, ids[:, None]), axis=1)
                else:
                    data[f"{name}_id"] = ids.view(np.int64)
            data[name] = values
        return data

    @staticmethod
    def _normalize_range(start, stop, size):
        return slice(start, stop).indices(size)[:2]

    def _joined_shape(self, name, index):
        blocks = self._blocks_at_step(name, index)
        counts = [self._block_count(block) for block in blocks]
        if not counts or any(len(count) != 2 for count in counts):
            raise ValueError(f"ADIOS2 particle variable {name!r} must be 2-D")
        width = counts[0][1]
        if any(count[1] != width for count in counts):
            raise ValueError(
                f"ADIOS2 particle variable {name!r} has inconsistent widths"
            )
        return sum(count[0] for count in counts), width

    def _joined_size(self, name, index):
        counts = [
            self._block_count(block) for block in self._blocks_at_step(name, index)
        ]
        if not counts or any(len(count) != 1 for count in counts):
            raise ValueError(f"ADIOS2 particle ID variable {name!r} must be 1-D")
        return sum(count[0] for count in counts)

    def _blocks_at_step(self, name, index):
        reader, local_index, reader_index = self._reader_step(index)
        key = (reader_index, name)
        if key not in self.block_info:
            self.block_info[key] = reader.all_blocks_info(name)
        try:
            return self.block_info[key][local_index]
        except IndexError as exc:
            raise ValueError(
                f"missing ADIOS2 blocks for {name!r} at step {index}"
            ) from exc

    @staticmethod
    def _block_count(block):
        return tuple(int(value) for value in block["Count"].split(",") if value)

    def _read_joined_range(self, name, index, start, stop):
        total, width = self._joined_shape(name, index)
        range_start, range_stop = self._normalize_range(start, stop, total)
        if range_start >= range_stop:
            is_single = self.variables[name].get("Type") == "float"
            return np.empty((0, width), dtype=np.float32 if is_single else np.float64)
        reader, local_index, _ = self._reader_step(index)
        return np.asarray(
            reader.read(
                name,
                start=[range_start, 0],
                count=[range_stop - range_start, width],
                step_selection=[local_index, 1],
            )
        ).reshape((-1, width))

    def _read_joined_id_range(self, name, index, start, stop):
        total = self._joined_size(name, index)
        range_start, range_stop = self._normalize_range(start, stop, total)
        if range_start >= range_stop:
            return np.empty((0,), dtype=np.uint64)
        reader, local_index, _ = self._reader_step(index)
        return np.asarray(
            reader.read(
                name,
                start=[range_start],
                count=[range_stop - range_start],
                step_selection=[local_index, 1],
            )
        ).reshape(-1)

    def read_particle_at(self, step, pattern, start=None, stop=None):
        if self.name != "particle":
            return {}
        index = self._step_index(step)
        if index is None:
            return {}
        return {
            name: self._read_joined_range(name, index, start, stop)
            for name in self._matching_variables(pattern)
        }

    def read_particle_id_at(self, step, pattern, start=None, stop=None):
        if self.name != "particle":
            return {}
        index = self._step_index(step)
        if index is None:
            return {}

        data = {}
        for name in self.variables:
            if not name.endswith("_id"):
                continue
            base = name[: -len("_id")]
            if not re.match(pattern, base):
                continue
            data[base] = self._read_joined_id_range(name, index, start, stop)
        return data


def reinterpret_particle_id(raw_id):
    return np.ascontiguousarray(raw_id).view(np.uint64)


def create_diag_storage(name, prefix, basedir, iomode):
    vds_path = Path(basedir) / "hdf5" / f"{prefix}.vds.h5"
    if iomode == "adios":
        storage = AdiosDiagStorage(name, prefix, basedir, iomode)
    elif vds_path.exists():
        storage = Hdf5VdsDiagStorage(name, prefix, vds_path)
    else:
        storage = JsonDiagStorage(name, prefix, basedir, iomode)
    storage.setup()
    return storage

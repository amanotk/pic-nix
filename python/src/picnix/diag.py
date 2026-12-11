#!/usr/bin/env python
# -*- coding: utf-8 -*-

import asyncio
import json
import os
import re

import aiofiles
import nest_asyncio
import numpy as np

from picnix import (
    DEFAULT_FIELD_PREFIX,
    DEFAULT_FLUID_PREFIX,
    DEFAULT_LOAD_PREFIX,
    DEFAULT_PARTICLE_PREFIX,
    DEFAULT_TRACER_PREFIX,
    DEFAULT_TRACKER_PREFIX,
)

from .diag_storage import create_diag_storage


class DiagHandler(object):
    def __init__(self, name, prefix, basedir, iomode):
        self.name = name
        self.prefix = prefix
        self.basedir = basedir
        self.iomode = iomode
        self.file_pattern = re.compile(r"\d+\.json$")
        self.node_pattern = re.compile(r"node\d+$")

    def match(self, name):
        return name == self.name

    def get_name(self):
        return self.name

    def get_prefix(self):
        return self.prefix

    def is_chunked_data_conversion_required(self):
        return False

    def is_chunked_data_shape_uniform(self):
        return False

    def append_auxiliary_data(self, data, config_root):
        return data

    def setup(self, config):
        self.config = config
        self.storage = create_diag_storage(
            self.name, config.get("prefix", self.prefix), self.basedir, self.iomode
        )
        self.step = self.storage.get_step()
        self.time = self.storage.get_time()
        self.file = getattr(self.storage, "file", None)

    def thread_setup(self, config):
        self.setup(config)

    async def async_setup(self, config):
        self.setup(config)

    def get_matching_jsons(self, dirname):
        if not os.path.isdir(dirname):
            return []
        files = []
        for f in os.listdir(dirname):
            if self.file_pattern.match(f):
                files.append(os.path.join(dirname, f))
        return sorted(files)

    def get_matching_nodes(self, dirname):
        if not os.path.isdir(dirname):
            return []
        nodes = []
        for f in os.listdir(dirname):
            if self.node_pattern.match(f):
                nodes.append(os.path.join(dirname, f))
        return sorted(nodes)

    def get_file_array(self, prefix):
        if self.iomode == "mpiio":
            dirname = os.sep.join([self.basedir, prefix])
            file = self.get_matching_jsons(dirname)
            return np.array(file).reshape((1, len(file)))
        elif self.iomode == "posix":
            nodedir = self.get_matching_nodes(self.basedir)
            nodenum = len(nodedir)
            file = [0] * nodenum
            for i in range(nodenum):
                dirname = os.sep.join([nodedir[i], prefix])
                file[i] = self.get_matching_jsons(dirname)
            return np.array(file)

    def find_index_at_step(self, step):
        return self.storage.find_index_at_step(step)

    def get_step(self):
        return self.storage.get_step()

    def get_time(self):
        return self.storage.get_time()

    def get_time_at_step(self, step):
        return self.storage.get_time_at_step(step)

    def find_json_at_step(self, step):
        if not hasattr(self.storage, "find_json_at_step"):
            return None
        return self.storage.find_json_at_step(step)

    def remove_json_at_step(self, step):
        if not hasattr(self.storage, "remove_json_at_step"):
            return
        self.storage.remove_json_at_step(step)
        self.step = self.storage.get_step()
        self.time = self.storage.get_time()
        self.file = getattr(self.storage, "file", None)

    def read_at(self, step, pattern):
        return self.storage.read_at(step, pattern)

    def read_particle_at(self, step, pattern, start=None, stop=None):
        return self.storage.read_particle_at(step, pattern, start, stop)

    def read_particle_id_at(self, step, pattern, start=None, stop=None):
        return self.storage.read_particle_id_at(step, pattern, start, stop)

    @staticmethod
    def read_time_and_step(filename):
        with open(filename, "r") as fp:
            obj = json.load(fp)
            step = obj["meta"]["step"]
            time = obj["meta"]["time"]
        return step, time

    @staticmethod
    async def async_read_time_and_step(filename):
        async with aiofiles.open(filename, mode="r") as fp:
            content = await fp.read()
            obj = json.loads(content)
            step = obj["meta"]["step"]
            time = obj["meta"]["time"]
        return step, time

    @staticmethod
    def create_handler(config, basedir, iomode, method=None):
        if "name" not in config:
            return None

        # create handler
        if config["name"] == "load":
            prefix = config.get("prefix", DEFAULT_LOAD_PREFIX)
            handler = LoadDiagHandler(prefix, basedir, iomode)
        elif config["name"] == "field":
            prefix = config.get("prefix", DEFAULT_FIELD_PREFIX)
            handler = FieldDiagHandler(prefix, basedir, iomode)
        elif config["name"] == "fluid":
            prefix = config.get("prefix", DEFAULT_FLUID_PREFIX)
            handler = FluidDiagHandler(prefix, basedir, iomode)
        elif config["name"] == "particle":
            prefix = config.get("prefix", DEFAULT_PARTICLE_PREFIX)
            handler = ParticleDiagHandler(prefix, basedir, iomode)
        elif config["name"] in {"tracker", "tracer"}:
            default_prefix = (
                DEFAULT_TRACER_PREFIX
                if config["name"] == "tracer"
                else DEFAULT_TRACKER_PREFIX
            )
            prefix = config.get("prefix", default_prefix)
            handler = TrackerDiagHandler(prefix, basedir, iomode)
        else:
            return None

        # setup handler
        if method == "async":
            nest_asyncio.apply()  # for jupyter notebook

            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)

            loop.run_until_complete(handler.async_setup(config))
        elif method == "thread":
            handler.thread_setup(config)
        else:
            handler.setup(config)

        return handler


class LoadDiagHandler(DiagHandler):
    def __init__(self, prefix, basedir, iomode):
        super().__init__("load", prefix, basedir, iomode)

    def is_chunked_data_shape_uniform(self):
        return True


class FieldDiagHandler(DiagHandler):
    def __init__(self, prefix, basedir, iomode, name="field"):
        super().__init__(name, prefix, basedir, iomode)

    def is_chunked_data_conversion_required(self):
        return True

    def is_chunked_data_shape_uniform(self):
        return True

    def append_auxiliary_data(self, data, config_root):
        decimate = self.config.get("decimate", 1)
        parameter = config_root["parameter"]

        nx = self.calc_decimated_grid(parameter["Nx"], parameter["Cx"], decimate)
        ny = self.calc_decimated_grid(parameter["Ny"], parameter["Cy"], decimate)
        nz = self.calc_decimated_grid(parameter["Nz"], parameter["Cz"], decimate)
        dx = (parameter["Nx"] // nx) * parameter["delh"]
        dy = (parameter["Ny"] // ny) * parameter["delh"]
        dz = (parameter["Nz"] // nz) * parameter["delh"]

        data["xc"] = dx * (np.arange(nx) + 0.5)
        data["yc"] = dy * (np.arange(ny) + 0.5)
        data["zc"] = dz * (np.arange(nz) + 0.5)

        return data

    def calc_decimated_grid(self, num_grid, num_chunk, decimate):
        m = num_grid // num_chunk

        if m <= decimate:
            grid_per_chunk = 1
        elif (decimate < 0) or (decimate > 0 and m % decimate == 0):
            grid_per_chunk = m // decimate
        else:
            # something wrong
            raise ValueError("Invalid decimate value: {}".format(decimate))

        return grid_per_chunk * num_chunk


class FluidDiagHandler(FieldDiagHandler):
    """Grid data of the plasma fluids and moments (Hybrid), stored like the field"""

    def __init__(self, prefix, basedir, iomode):
        super().__init__(prefix, basedir, iomode, name="fluid")


class ParticleDiagHandler(DiagHandler):
    def __init__(self, prefix, basedir, iomode):
        super().__init__("particle", prefix, basedir, iomode)


class TrackerDiagHandler(DiagHandler):
    def __init__(self, prefix, basedir, iomode):
        super().__init__("tracker", prefix, basedir, iomode)

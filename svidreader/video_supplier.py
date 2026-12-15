import inspect
import logging
import numpy as np
from enum import Enum

logger = logging.getLogger(__name__)


def _format_effect_option(value):
    """Format an effect option value for use in a pipeline string.

    Strings are wrapped in double quotes with backslash and quote escaped
    (the parser's unescape restores them). Values must not contain ';'.
    """
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'
    if isinstance(value, float):
        return repr(value)
    return str(value)


class ARRAY_MODULE_BEHAVIOR(Enum):
    DEFAULT = 0
    NATIVE = 1


class VideoSupplier:
    def __init__(self, n_frames, inputs=(), fps=None):
        self.inputs = inputs
        self.n_frames = n_frames
        self.shape = None
        self.default_array_module = None
        self.is_alive = True
        self.num_entered = 0
        self.fps = fps

    def __iter__(self):
        return VideoIterator(reader=self)

    def __len__(self):
        return self.n_frames

    def __enter__(self):
        if self.num_entered == 0:
            for inp in self.inputs:
                inp.__enter__()
        self.num_entered += 1
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.num_entered -= 1
        if self.num_entered == 0:
            if self.inputs is not None:
                for inp in self.inputs:
                    inp.__exit__(exc_type, exc_value, traceback)
            self.close()

    def __del__(self):
        self.close()

    def set_default_array_module(self, default_array_module):
        self.default_array_module = default_array_module

    def __getitem__(self, key):
        return self.read(key, force_type=self.default_array_module)

    def close(self, recursive=False):
        if self.is_alive:
            self.is_alive = False
            if recursive:
                for input in self.inputs:
                    input.close(recursive=recursive)
        self.inputs = None

    def get_effect_name(self):
        """The filter name this supplier maps to inside a pipeline string.

        Effects that can be recreated by create_filtergraph_from_string
        override this; the base implementation raises NotImplementedError
        for objects that cannot be represented as a pipeline statement."""
        raise NotImplementedError(f"{type(self).__name__} cannot be represented in a pipeline string")

    def get_effect_options(self):
        """Return the effect options as a mapping of parser-side option key
        to value. Values are formatted for a pipeline string by
        to_pipeline_string and must not contain ';'. The base
        implementation returns an empty mapping."""
        return {}

    def get_fps(self):
        if self.fps is not None:
            return self.fps
        if len(self.inputs) == 0:
            return None
        return self.inputs[0].get_fps()

    def get_key_indices(self):
        return self.inputs[0].get_key_indices()

    def get_shape(self):
        if self.shape is None:
            self.shape = self.read(0).shape
        return self.shape

    def get_offset(self):
        if len(self.inputs[0]) == 0:
            return 0, 0
        return self.inputs[0].get_offset()

    def get_meta_data(self):
        if len(self.inputs) == 0:
            return {}
        return self.inputs[0].get_meta_data()

    def get_frame_metadata(self):
        """ Per-frame metadata of the video file (see svidreader.bbo_metadata.read_frame_metadata), None if it has
        none. Readers of video files read it from the file at the first call; other suppliers pass on the table of
        their first input unchanged, also if they change the order or the number of the frames. """
        video = getattr(self, "video", None)
        if isinstance(video, str):
            if not hasattr(self, "_frame_metadata"):
                from svidreader.bbo_metadata import read_frame_metadata
                self._frame_metadata = read_frame_metadata(video)
            return self._frame_metadata
        if not self.inputs:
            return None
        return self.inputs[0].get_frame_metadata()

    def read(self, index, force_type=None):
        raise NotImplementedError("This method has to be overriden")

    def get_data(self, index):
        return self.read(index)

    def to_pipeline_string(self, omit_caches=False):
        """Serialize this supplier and its upstream dependencies into a
        pipeline string that create_filtergraph_from_string can reconstruct
        as an equivalent filter graph.

        Returns (inputs, pipeline_string), where inputs is the list of root
        readers (objects) to pass to create_filtergraph_from_string. Each
        statement references its inputs by explicit [label] prefixes and
        has one explicit output label; statements are in topological order.

        If omit_caches is True, ImageCache nodes, which only speed up
        reading and don't change the data, are dropped from the string:
        references to a cache are routed straight to its input. The string
        may then be empty, meaning the graph consists only of its roots.
        """
        if self.inputs is None:
            raise RuntimeError("to_pipeline_string cannot be called on a closed supplier")

        order = []
        seen = set()

        def visit(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            for inp in (node.inputs or ()):
                visit(inp)
            order.append(node)

        visit(self)

        if omit_caches:
            # Imported here to avoid a circular import.
            from svidreader.imagecache import ImageCache
            cache_types = (ImageCache,)
        else:
            cache_types = ()

        # The leaves of the traversal (no inputs) are the root readers: they
        # are returned for create_filtergraph_from_string and referenced as
        # input_N, every other node gets an eN label in topological order.
        labels = {}
        root_list = []
        omitted = set()
        n_effects = 0
        for node in order:
            if not node.inputs:
                labels[id(node)] = f"input_{len(root_list)}"
                root_list.append(node)
            elif cache_types and isinstance(node, cache_types):
                # Caches don't change the data: route references straight
                # through to the cache's input.
                labels[id(node)] = labels[id(node.inputs[0])]
                omitted.add(id(node))
            else:
                labels[id(node)] = f"e{n_effects}"
                n_effects += 1

        statements = []
        for node in order:
            if not node.inputs or id(node) in omitted:
                # Root readers are passed as inputs, not emitted as
                # statements; omitted nodes were routed through to their
                # input.
                continue
            name = node.get_effect_name()
            options = node.get_effect_options()
            in_labels = [labels[id(inp)] for inp in node.inputs]
            stmt = " ".join(f"[{l}]" for l in in_labels) + name
            if options:
                # The parser splits the effect name from its options at the
                # first '=' and the options from each other at ':' (so each
                # option must itself be key=value, or a bare key for None).
                stmt += "=" + ":".join(k if v is None else f"{k}={_format_effect_option(v)}" for k, v in options.items())
            stmt += f" [{labels[id(node)]}]"
            statements.append(stmt)

        return root_list, "; ".join(statements)

    def __hash__(self):
        res = hash(self.__class__.__name__)
        for i in self.inputs:
            res = res * 7 + hash(i)
        return res

    @staticmethod
    def convert(img, module):
        if isinstance(img, str):
            return img
        if module == None:
            return img
        t = type(img)
        if inspect.getmodule(t) == module:
            return img
        if logging.DEBUG >= logging.root.level:
            finfo = inspect.getouterframes(inspect.currentframe())[1]
            logger.log(logging.DEBUG,
                       F'convert {t.__module__} to {module.__name__} by {finfo.filename} line {finfo.lineno}')
        if t.__module__ == 'cupy':
            return module.array(img.get(), copy=False)
        return module.asarray(img)


    @staticmethod
    def get_array_module(name:str|np.ndarray):
        if isinstance(name, str):
            match name:
                case "cupy":
                    import cupy as xp
                case "numpy":
                    import numpy as xp
                case _:
                    raise Exception(f"{name} must be one of (cupy, numpy)")
            return xp
        if isinstance(name, np.ndarray):
            return np
        if type(name).__module__.split(".")[0] == "cupy":
            import cupy as xp
            return xp
        raise Exception(f"Could not determine array module from type {type(name)}")

    @staticmethod
    def get_array_module_name(name:str|np.ndarray) -> str:
        if isinstance(name, str):
            match name:
                case "cupy":
                    return "cupy"
                case "numpy":
                    return "numpy"
                case _:
                    raise Exception(f"{name} must be one of (cupy, numpy)")
        if isinstance(name, np.ndarray):
            return "numpy"
        if type(name).__module__.split(".")[0] == "cupy":
            return "cupy"
        raise Exception(f"Could not determine array module from type {type(name)}")


class VideoIterator(VideoSupplier):
    def __init__(self, reader):
        super().__init__(n_frames=reader.n_frames, inputs=(reader,))
        self.frame_idx = 0

    def __next__(self):
        if self.frame_idx < self.n_frames:
            res = self.inputs[0].read(self.frame_idx)
            self.frame_idx += 1
            return res
        else:
            raise StopIteration

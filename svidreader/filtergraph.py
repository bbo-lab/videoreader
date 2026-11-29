import logging
import os

from pathlib import Path

from svidreader.imagecache import ImageCache
from svidreader.effects import BgrToGray, PixelCorrection
from svidreader.effects import GrayToBgr
from svidreader.effects import FrameDifference
from svidreader.effects import Scale
from svidreader.effects import Crop
from svidreader.effects import ConstFrame
from svidreader.effects import Arange
from svidreader.effects import PermutateFrames
from svidreader.effects import Concatenate
from svidreader.effects import Math
from svidreader.effects import MaxIndex
from svidreader.effects import ChangeFramerate
from svidreader.video_supplier import VideoSupplier


logger = logging.getLogger(__name__)


def find_ignore_escaped(str, tofind):
    single_quotes = False
    double_quotes = False
    escaped = False

    for i in range(len(str)):
        char = str[i]
        if single_quotes:
            if char == "'":
                single_quotes = False
            continue
        if double_quotes:
            if char == '"':
                double_quotes = False
            continue
        if escaped:
            escaped = False
            continue
        if char == '\\':
            escaped = True
            continue
        if char == "'":
            single_quotes = True
            continue
        if char == '"':
            double_quotes = True
            continue
        if char == tofind:
            return i
    return -1


def split_ignore_escaped(str, splitChar):
    result = []
    while True:
        index = find_ignore_escaped(str, splitChar)
        if index == -1:
            break
        result.append(str[0:index])
        str = str[index + 1:]
    result.append(str)
    return result


def unescape(str):
    single_quotes = False
    double_quotes = False
    escaped = False
    result = ""
    for i in range(len(str)):
        char = str[i]
        if single_quotes:
            if char == "'":
                single_quotes = False
            else:
                result += char
            continue
        if double_quotes:
            if char == '"':
                double_quotes = False
            else:
                result += char
            continue
        if escaped:
            escaped = False
            result += char
            continue
        if char == '\\':
            escaped = True
            continue
        if char == "'":
            single_quotes = True
            continue
        if char == '"':
            double_quotes = True
            continue
        result += char
    return result


def get_reader(filename, backend="decord", cache=False, options=None) -> VideoSupplier:
    if isinstance(filename, Path):
        filename = filename.as_posix()

    if options is None:
        options = {}
    pipe = filename.find("|")
    pipeline = None
    processes = 1
    if pipe >= 0:
        pipeline = filename[pipe + 1:]
        filename = filename[0:pipe]
    if filename.endswith(".ccv") and backend != 'iio':
        logger.log(logging.WARN, "Using iio backend for ccv files, ignoring backend setting")
        backend = "iio"
    from svidreader.ImageReader import get_image_endings
    if (os.path.isdir(filename) or filename.endswith(get_image_endings()) or
            filename.endswith('.zip') or
            filename.endswith('.raw') or
            filename.endswith('.tif') or
            filename.endswith('.tiff')):
        from svidreader import ImageReader
        res = ImageReader.ImageRange(filename)
        processes = 10
    elif backend == 'iio':
        from svidreader import SVidReader
        res = SVidReader(filename, cache=False)
    elif backend == "pyav":
        from svidreader.videowrapper import pyav_video_wrapper
        res = pyav_video_wrapper.PyAvVideoReader(filename)
    elif backend == 'decord':
        from svidreader.videowrapper import decord_video_wrapper
        res = decord_video_wrapper.DecordVideoReader(filename)
    elif backend == 'pynv':
        from svidreader.videowrapper import py_nv_video_wrapper
        res = py_nv_video_wrapper.PyNvVideoCodecReader(filename)
    else:
        raise Exception('Unknown videoreader')
    if cache:
        res = ImageCache(res, maxcount=200, processes=processes)
    if pipeline is not None:
        res = create_filtergraph_from_string([res], pipeline, options=options)['out']
    return res


def create_filtergraph_from_string(inputs, pipeline, gui_callback=None, options=None):
    if options is None:
        options = {}
    filtergraph = {}
    for i in range(len(inputs)):
        filtergraph["input_" + str(i)] = inputs[i]
    sp = pipeline.split(';')
    last = inputs
    for line in sp:
        if not line.strip():
            continue
        try:
            curinputs = []
            while True:
                line = line.strip()
                if line[0] != '[':
                    break
                br_close = line.find(']')
                curinputs.append(filtergraph[line[1:br_close]])
                line = line[br_close + 1:len(line)]
            noinput = len(curinputs) == 0
            if noinput and last is not None:
                curinputs.extend(last if (isinstance(last, list) or isinstance(last, tuple)) else [last])
            curoutputs = []
            while True:
                line = line.strip()
                if line[len(line) - 1] != ']':
                    break
                br_open = line.rfind('[')
                curoutputs.append(line[br_open + 1:len(line) - 1])
                line = line[0:br_open]
            line = line.strip()
            eqindex = line.find('=')
            effectname = line
            if eqindex != -1:
                effectname = line[0:eqindex]
                line = line[eqindex + 1:len(line)]
            line = split_ignore_escaped(line, ':')
            effect_options = options.copy()
            for opt in line:
                eqindex = find_ignore_escaped(opt, '=')
                if eqindex == -1:
                    effect_options[opt] = None
                else:
                    effect_options[opt[0:eqindex]] = unescape(opt[eqindex + 1:len(opt)])
            if effectname == 'cache':
                assert len(curinputs) == 1
                last = ImageCache(curinputs[0], maxcount=effect_options.get('cmax', 1000),
                                  processes=int(effect_options.get('num_threads', 1)),
                                  preload=effect_options.get('preload', 20))
            elif effectname == 'minicache':
                assert len(curinputs) == 1
                last = ImageCache(curinputs[0], maxcount=effect_options.get('cmax', 5),
                                  processes=effect_options.get('num_threads', 1),
                                  preload=effect_options.get('preload', 2))
            elif effectname == 'diskcache':
                assert len(curinputs) == 1
                from svidreader.cache.diskcache import DiskImageCache
                last = DiskImageCache(reader=curinputs[0],
                                      base_dir=effect_options.get('dir', '/tmp'),
                                      hashcode=effect_options.get('hashcode', None),
                                      extension=effect_options.get('ext', '.png'),
                                      num_workers=int(effect_options.get('num_threads', 1)))
            elif effectname == 'bgr2gray':
                assert len(curinputs) == 1
                last = BgrToGray(curinputs[0])
            elif effectname == 'pixel_correction':
                assert len(curinputs) == 1
                last = PixelCorrection(curinputs[0])
            elif effectname == 'gray2bgr':
                assert len(curinputs) == 1
                last = GrayToBgr(curinputs[0])
            elif effectname == 'tblend':
                assert len(curinputs) == 1
                last = FrameDifference(curinputs[0])
            elif effectname == 'motioncorrection':
                assert len(curinputs) == 1
                from svidreader.filter import motion_correction
                last = motion_correction.TemplateMatchCorrected(curinputs[0])
            elif effectname == 'reader':
                assert noinput
                last = get_reader(effect_options['input'], backend=effect_options.get("backend", "iio"), cache=False)
            elif effectname == 'uint8' or effectname == 'uint16' or effectname == "float":
                assert len(curinputs) == 1
                from svidreader.converter import convert_to_type
                last = convert_to_type.ConvertToType(curinputs[0], target_type=effectname)
            elif effectname == 'cupy' or effectname == 'numpy':
                assert len(curinputs) == 1
                from svidreader.converter import convert_to_type
                last = convert_to_type.ConvertToType(curinputs[0], target_module=effectname)
            elif effectname == 'fix_overexposure':
                assert len(curinputs) == 1
                from svidreader.filter import fix_overexposure
                last = fix_overexposure.FixOverexposure(
                    curinputs[0],
                   overexposure_boost=float(effect_options.get('overexposure_boost', 30.0)),
                   max_value=effect_options.get('max_value', None),
                   rtol=float(effect_options.get('rtol', 1e-6)),
                   maxiter=effect_options.get('maxiter', None))
            elif effectname == 'gaussian':
                assert len(curinputs) == 1
                from svidreader.filter.gaussian_blur import GaussianBlur
                last = GaussianBlur(curinputs[0], sigma=float(effect_options.get('sigma', 1.0)))
            elif effectname == 'flow':
                assert len(curinputs) == 1
                import svidreader.filter.flow as flow
                last = flow.OpticFlow(curinputs[0])
            elif effectname == 'interpolate':
                assert len(curinputs) == 1
                from svidreader.filter import interpolate_film
                #last = interpolate_cv.InterpolateCV(curinputs[0], multiplier=float(effect_options.get('multiplier', 1)))
                last = interpolate_film.FILMInterpolation(curinputs[0])
            elif effectname == 'permutate':
                assert len(curinputs) == 1
                last = PermutateFrames(reader=curinputs[0],
                                       permutation=effect_options.get('input', None),
                                       mapping=effect_options.get('map', None),
                                       source=effect_options.get('source', 'from'),
                                       destination=effect_options.get('destination', 'to'),
                                       sourceoffset=int(effect_options.get('sourceoffset', 0)),
                                       destinationoffset=int(effect_options.get('destinationoffset', 0)))
            elif effectname == "analyze":
                assert len(curinputs) == 1
                from svidreader.analyze_image import AnalyzeImage
                last = AnalyzeImage(curinputs[0], effect_options)
            elif effectname == "majority":
                assert len(curinputs) == 1
                from svidreader.majorityvote import MajorityVote
                last = MajorityVote(curinputs[0], window=int(effect_options.get('window', 10)),
                                    scale=float(effect_options.get('scale', 1)),
                                    foreground='foreground' in effect_options)
            elif effectname == "change_framerate":
                assert len(curinputs) == 1
                last = ChangeFramerate(curinputs[0], factor=float(effect_options.get('factor')))
            elif effectname == "image2text":
                assert len(curinputs) == 1
                from svidreader.effects import Image2Text
                last = Image2Text(curinputs[0])
            elif effectname == "integral_downsample":
                assert len(curinputs) == 1
                from svidreader.filter.downsample_resolution import DownsampleResolution
                last = DownsampleResolution(curinputs[0], factor=int(effect_options.get('factor', 2)))
            elif effectname == "light_detector":
                assert len(curinputs) == 1
                from svidreader.light_detector import LightDetector
                last = LightDetector(curinputs[0], mode=effect_options.get('mode', 'blinking'))
            elif effectname == "normalized_contrast":
                from svidreader.mask_unfocused import NormalizedContrast
                last = NormalizedContrast(curinputs[0])
            elif effectname == "radial_contrast":
                from svidreader.filter.radial_contrast import RadialContrast
                last = RadialContrast(curinputs[0])
            elif effectname == "const":
                assert len(curinputs) == 1
                last = ConstFrame(curinputs[0], frame=int(effect_options.get('frame')))
            elif effectname == "trigger":
                assert len(curinputs) > 1
                from svidreader.effects import TriggerEffect
                last = TriggerEffect(curinputs[0], curinputs[1:]),
            elif effectname == "alphamask":
                assert len(curinputs) == 1
                from svidreader.effects import MaskAlpha
                last = MaskAlpha(curinputs[0], figure=effect_options.get('mask'),)
            elif effectname == "print":
                assert len(curinputs) == 1
                from svidreader.effects import PrintEffect
                last = PrintEffect(curinputs[0])
            elif effectname == "midi":
                assert len(curinputs) == 1
                from svidreader.midi_sync import MidiSync
                last = MidiSync(curinputs[0], effect_options.get('input', 0),
                            effect_options.get('output', 0))
            elif effectname == "convert_colorspace":
                assert len(curinputs) == 1
                from svidreader.effects import ConvertColorspace
                last = ConvertColorspace(curinputs[0], source=effect_options.get('source'),
                                         destination=effect_options.get('destination'))
            elif effectname == "math":
                last = Math(curinputs, expression=effect_options.get('exp'),
                            library=effect_options.get('library', None))
            elif effectname == "crop":
                assert len(curinputs) == 1
                logger.log(logging.WARN, "Signature changed, x and y were swapped")
                w = -1
                h = -1
                x = 0
                y = 0
                if "size" in effect_options:
                    sp = effect_options['size'].split('x')
                    w = int(sp[0])
                    h = int(sp[1])
                if "rect" in effect_options:
                    rect = effect_options['rect']
                    sp = rect.split('x')
                    x = int(sp[0])
                    y = int(sp[1])
                    w = int(sp[2])
                    h = int(sp[3])
                last = Crop(curinputs[0], x=x, y=y, width=w, height=h)
            elif effectname == "perprojection":
                assert len(curinputs) == 1
                from svidreader.cameraprojection import PerspectiveCameraProjection
                last = PerspectiveCameraProjection(curinputs[0], config_file=effect_options.get('calibration', None))
            elif effectname == "border":
                assert len(curinputs) == 1
                from svidreader.effects import MarkBorder
                last = MarkBorder(curinputs[0])
            elif effectname == "scraper":
                assert len(curinputs) == 1
                from svidreader.filter.external.videoscraper import VideoScraper
                last = VideoScraper(curinputs[0], tokens=effect_options['tokens'])
            elif effectname == "argmax":
                assert len(curinputs) == 1
                last = MaxIndex(curinputs[0], count=effect_options.get('count', 1),
                                radius=effect_options.get('radius', 1))
            elif effectname == "viewer":
                assert len(curinputs) == 1
                from svidreader.viewer import MatplotlibViewer
                backend = effect_options.get('backend', 'matplotlib')
                limit_coords = effect_options.get('limit_coords', None)
                if limit_coords is not None:
                    limit_coords = [int(x) for x in limit_coords.split('x')]
                if backend == "nicegui":
                    from svidreader.nicegui_viewer import NiceGUIViewer
                    last = NiceGUIViewer(curinputs[0], framerate=effect_options.get('framerate', None), port=int(effect_options.get('port', 8080)))
                else:
                    last = MatplotlibViewer(curinputs[0],
                                            backend=backend,
                                            framerate=effect_options.get('framerate', None),
                                            limit_coords=limit_coords,
                                            gui_callback=gui_callback)
            elif effectname == "dump":
                assert len(curinputs) == 1
                from svidreader.dump_to_file import DumpToFile
                last = DumpToFile(reader=curinputs[0], outputfile=effect_options['output'],
                                  writer=effect_options.get('writer', None), opts=effect_options,
                                  makedir='mkdir' in effect_options, comment=effect_options.get('comment', None))
            elif effectname == "arange":
                last = Arange(inputs=curinputs, ncols=int(effect_options.get('ncols', '-1')))
            elif effectname == "concatenate":
                last = Concatenate(inputs=curinputs)
            elif effectname == "scale":
                assert len(curinputs) == 1
                last = Scale(reader=curinputs[0], scale=float(effect_options['scale']))
            elif effectname == "overlay":
                assert len(curinputs) == 2
                from svidreader.effects import Overlay
                last = Overlay(reader=curinputs[0], overlay=curinputs[1], x=effect_options.get('x', 0),
                               y=effect_options.get('y', 0))
            elif effectname == "mediapipe_segment":
                assert len(curinputs) == 1
                from svidreader.filter.external.mediapipe import MediaPipeSegmentation
                last = MediaPipeSegmentation(curinputs[0], effect_options,
                                             labels=effect_options.get('labels', None))
            else:
                raise Exception("Effectname " + effectname + " not known")
            for idx, out in enumerate(curoutputs):
                filtergraph[out] = last[idx] if isinstance(last, list) else last
        except Exception as e:
            raise e
    filtergraph['out'] = last[0] if isinstance(last, list) else last
    return filtergraph


def copy_filtergraph(filtergraph, omit_caches=False):
    """Deep copy of a filter graph created by create_filtergraph_from_string.

    The graph is serialized with VideoSupplier.to_pipeline_string and
    re-parsed, so all effects in the copy are new objects with independent
    state. The root readers are shared with the original graph, as they
    are the data source.

    If omit_caches is True, ImageCache nodes, which only speed up reading
    and don't influence the output data, are dropped from the copy.

    Graphs containing effects that cannot be represented as a pipeline
    statement (VideoSupplier.get_effect_name raises NotImplementedError
    for them) cannot be copied.
    """
    inputs, pipeline = filtergraph['out'].to_pipeline_string(omit_caches=omit_caches)
    return create_filtergraph_from_string(inputs, pipeline)

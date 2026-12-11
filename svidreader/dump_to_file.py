from svidreader.video_supplier import VideoSupplier
import multiprocessing
import numpy as np
import numbers
import logging

logger = logging.getLogger(__name__)


class DumpToFile(VideoSupplier):
    def __init__(self,
                 reader,
                 outputfile,
                 writer=None,
                 codec = None,
                 opts=None,
                 makedir=False,
                 comment=None,
                 compute_device=1,
                 fps:numbers.Number|None=None,
                 accept_none="warn",
                 temporary_first=False):
        super().__init__(n_frames=reader.n_frames, inputs=(reader,))
        if opts is None:
            opts = {}
        self.outputfile = outputfile
        self.output = None
        self.temporary_first = temporary_first


        if temporary_first:
            # get a temporary file in the same directory as the output file
            import tempfile
            import os
            temp_dir = os.path.dirname(self.outputfile)
            self.outputfile_tmp = tempfile.NamedTemporaryFile(delete=False, dir=temp_dir, suffix=f"_tmp{os.path.splitext(self.outputfile)[1]}")
        else:
            self.outputfile_tmp = self.outputfile

        self.accept_none = accept_none
        self.l = multiprocessing.Lock()
        self.pipe = None
        self.shape = None
        self.codec = codec
        self.compute_device = compute_device
        self.fps = reader.get_fps() if fps is None else fps
        self.last_index = None
        self.dtype = None
        self.opts = opts
        self.writer = writer
        self.makedir = makedir
        self.comment = comment
        self.module = None
        if makedir:
            from pathlib import Path
            Path(outputfile).parent.mkdir(parents=True, exist_ok=True)
        if writer is not None and writer == "ffmpeg":
            self.type = "ffmpeg_movie"
        elif outputfile.endswith('.mp4') or outputfile.endswith('.mkv'):
            self.type = "movie"
            self.outputfile = outputfile
        elif outputfile.endswith('.zip'):
            self.type = "zip"
            # Set up the environment before cv2 is first imported; cv2 reads
            # OPENCV_IO_ENABLE_OPENEXR at import time.
            import os
            os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
            for k, v in os.environ.items():
                if k.startswith("QT_") and "cv2" in v:
                    del os.environ[k]
        elif outputfile.endswith('.png'):
            self.type = "png"
        elif outputfile.endswith(".svg"):
            self.type = "svg"
        elif outputfile.endswith(".tif") or outputfile.endswith(".tiff"):
            self.type = "tif"
            import imageio.v2 as imageio
            self.output = imageio.get_writer(outputfile, format='tiff', mode='I')
        else:
            self.type = "csv"
            self.mapkeys = None
            self.output = open(outputfile, 'w')
            if comment is not None:
                self.output.write(comment + '\n')

    def get_effect_name(self):
        return "dump"

    def get_effect_options(self):
        # output is always required by the parser.
        options = {"output": self.outputfile}
        if self.writer is not None:
            options["writer"] = self.writer
        if self.makedir:
            options["mkdir"] = None
        if self.comment is not None:
            options["comment"] = self.comment
        return options

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close(recursive=True)
        if exc_type is not None:
            logger.log(logging.ERROR, f"Exception in DumpToFile: {exc_value}")
        return False

    def close(self, recursive=False):
        if self.is_alive:
            logger.log(logging.DEBUG, f"Closing filewrite {self.outputfile}")
            super().close(recursive=recursive)
            if self.output is not None:
                self.output.close()
                self.output = None
            if self.pipe is not None:
                self.pipe.stdin.close()
                self.pipe.wait()
                self.pipe = None
            # Only the zip writer writes to the temporary file; all other
            # writers write directly to self.outputfile, so a rename would
            # clobber the real output with an empty temp file.
            if self.temporary_first and self.type == "zip":
                import os
                os.rename(self.outputfile_tmp.name, self.outputfile)

    @staticmethod
    def encode_image(image: np.ndarray, filetype: str, encode_param=None):
        """
        Encode an image to bytes.
        Tries writers in the specified order:
        OpenCV, OpenEXR, imagecodecs.
        """
        filetype = filetype.lower()
        writers = ("cv2", "imagecodecs", "openexr")

        for writer in writers:
            try:
                if writer == "cv2":
                    import cv2

                    if not cv2.haveImageWriter(f'.{filetype}'):
                        continue

                    cv_image = image
                    if image.ndim == 3 and image.shape[-1] == 3:
                        cv_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    elif image.ndim == 3 and image.shape[-1] == 4:
                        cv_image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)

                    ok, encoded = cv2.imencode(f'.{filetype}', cv_image, encode_param)
                    if ok:
                        return encoded.tobytes()

                elif writer == "openexr" and filetype == "exr":
                    import OpenEXR
                    import io

                    img = np.ascontiguousarray(image)
                    if img.dtype not in (np.float16, np.float32):
                        img = img.astype(np.float32)
                    if img.ndim == 2:
                        channels = {"Y": img}
                    elif img.ndim == 3:
                        names = {1: ["Y"], 3: ["R", "G", "B"], 4: ["R", "G", "B", "A"]}.get(img.shape[-1])
                        if names is None:
                            raise ValueError(f"Unsupported channel count: {img.shape[-1]}")
                        channels = {name: np.ascontiguousarray(img[..., i]) for i, name in enumerate(names)}
                    else:
                        raise ValueError(f"Unsupported image shape: {img.shape}")

                    buffer = io.BytesIO()
                    file = OpenEXR.File(
                        {
                            "compression": OpenEXR.PIZ_COMPRESSION,
                            "type": OpenEXR.scanlineimage,
                        },
                        channels,
                    )
                    file.write(buffer)
                    return buffer.getvalue()

                elif writer == "imagecodecs" and filetype == "exr":
                    import imagecodecs

                    img = np.ascontiguousarray(image)
                    if img.dtype not in (np.uint8, np.uint16, np.float16, np.float32):
                        raise ValueError(f"Unsupported dtype {img.dtype} for EXR encoding")
                    return imagecodecs.exr_encode(img)

            except Exception as e:
                logger.log(logging.WARNING, f"Failed to encode image with {writer}: {e}")
                continue

        raise RuntimeError(f"All available writers failed for image type: {filetype}")

    def write(self, index, data):
        if self.type == "movie":
            import imageio
            if self.output is None:
                if self.outputfile.endswith('.mp4'):
                    quality = int(self.opts.get("quality", 8))
                    logger.log(logging.INFO, f"Creating video writer for {self.outputfile} with fps {self.fps} and quality {quality} using imageio")
                    encoder = self.opts.get('encoder')
                    ffmpeg_params = []
                    if encoder:
                        ffmpeg_params.extend(["-vcodec", encoder])
                    preset = self.opts.get('preset')
                    if preset:
                        ffmpeg_params.extend(["-preset", preset])
                    self.shape = data.shape
                    self.output = imageio.get_writer(
                        self.outputfile,
                        fps=self.fps,
                        quality=quality,
                        macro_block_size=1,
                        ffmpeg_params=ffmpeg_params
                    )
                elif self.outputfile.endswith('.mkv'):
                    #use lossless ffv1 codec for mkv output
                    pix_fmt = None
                    self.shape = data.shape
                    self.dtype = data.dtype
                    if data.shape[-1] == 1 or data.ndim == 2:
                        if data.dtype == np.uint8:
                            pix_fmt = "gray"
                        elif data.dtype == np.uint16:
                            pix_fmt = "gray16le"
                    elif data.shape[-1] == 3:
                        if data.dtype == np.uint8:
                            pix_fmt = "bgr0"
                        elif data.dtype == np.uint16:
                            pix_fmt = "bgr48le"
                        elif data.dtype == np.float32:
                            pix_fmt = "gbrpf32le"
                    elif data.shape[-1] == 4:
                        if data.dtype == np.uint8:
                            pix_fmt = "bgra"
                        elif data.dtype == np.uint16:
                            pix_fmt = "bgra64le"
                    if pix_fmt is None:
                        raise Exception(f"Unsupported data shape {data.shape} and dtype {data.dtype} for mkv output")
                    #imageio doesn't support 16 right now, so then we have to use import imageio_ffmpeg
                    if self.codec == "ffv1_vulkan":
                        import imageio_ffmpeg as ffmpeg
                        output_params = [
                            "-init_hw_device", f"vulkan=vk:{self.compute_device if self.compute_device is not None else 0}",
                            "-filter_hw_device", "vk",
                            "-vf", f"format={pix_fmt},hwupload",
                            "-strict", "experimental",
                            "-level", "3",
                        ]
                        self.output = ffmpeg.write_frames(
                            self.outputfile,
                            size=(self.shape[1], self.shape[0]),
                            pix_fmt_in=pix_fmt,
                            pix_fmt_out="vulkan",
                            fps=self.fps,
                            codec="ffv1_vulkan",
                            output_params=output_params,
                            macro_block_size=1,
                        )
                        self.module = "imageio_ffmpeg"
                        self.output.send(None)
                    else:
                        if data.dtype == np.uint16 or data.dtype == np.float32:
                            import imageio_ffmpeg as ffmpeg
                            self.output = ffmpeg.write_frames(
                                self.outputfile,
                                size=(self.shape[1], self.shape[0]),
                                pix_fmt_in=pix_fmt,
                                pix_fmt_out=pix_fmt,
                                fps=self.fps,
                                codec="ffv1",
                                output_params=[
                                    "-level", "3" if data.dtype == np.uint16 else "4",
                                    "-strict", "experimental",
                                ],)
                            self.module = "imageio_ffmpeg"
                            self.output.send(None)
                        else:
                            self.output = imageio.get_writer(
                                self.outputfile,
                                fps=self.fps,
                                codec='ffv1',
                                ffmpeg_params=[
                                    "-pix_fmt", pix_fmt,

                                ])
                            self.module = "imageio"
                self.dtype = data.dtype
                self.shape = data.shape
                self.last_index = None
            if data is not None:
                if data.shape != self.shape:
                    logger.log(logging.WARNING, f"Got data with shape {data.shape} for frame {index} in DumpToFile, expected {self.shape}")
                with self.l:
                    #check that data has same shape and dtype and that the index is consecutive
                    assert data.shape == self.shape, f"Got data with shape {data.shape} for frame {index} in DumpToFile, expected {self.shape}"
                    assert data.dtype == self.dtype, f"Got data with dtype {data.dtype} for frame {index} in DumpToFile, expected {self.dtype}"
                    if self.last_index is not None:
                        assert index >= self.last_index + 1, f"Got data with index {index} for frame {index} in DumpToFile, expected index >= {self.last_index + 1}"
                    self.last_index = index
                    if self.module == "imageio_ffmpeg":
                        self.output.send(data)
                    else:
                        self.output.append_data(data)
            elif self.accept_none == "warn":
                logger.log(logging.WARNING, f"Got None data for frame {index} in DumpToFile, skipping")
            elif not self.accept_none:
                raise Exception(f"Got None data for frame {index} in DumpToFile")
        elif self.type == "csv":
            if not isinstance(data, dict):
                raise TypeError(f"CSV output requires dict data, got {type(data)} for frame {index}")
            if self.mapkeys is None:
                self.mapkeys = data.keys()
                self.output.write(f"index {' '.join(self.mapkeys)} \n")
            self.output.write(f"{index} {' '.join([str(data[k]) for k in self.mapkeys])} \n")
        elif self.type == "zip":
            import cv2
            import zipfile
            import yaml
            if self.output is None:
                with self.l:  #Double check to make sure file was not created in the meantime
                    if self.output is None:
                        self.output = zipfile.ZipFile(self.outputfile_tmp, mode="w", compression=zipfile.ZIP_STORED)
                        self.keyframes = self.opts.get('keyframes', 1)
                        info = {'keyframes': self.keyframes}
                        self.output.writestr("info.yaml", yaml.dump(info))
            out_data = VideoSupplier.convert(data, module=np)
            if isinstance(out_data, str):
                filetype = "svg"
            elif out_data.dtype == np.uint8 or out_data.dtype == np.uint16:
                filetype = "png"
            elif out_data.dtype == np.float32 or out_data.dtype == np.float64:
                filetype = "exr"
                if out_data.dtype == np.float64:
                    out_data = out_data.astype(np.float32)
            else:
                raise Exception(f"Datatype not understood {type(out_data)}")
            img_name = f"{index:06d}.{filetype}"
            if filetype == "png" or filetype == "exr":
                if filetype == "png":
                    encode_param = [int(cv2.IMWRITE_PNG_COMPRESSION), 9]
                elif filetype == "exr":
                    encode_param = [cv2.IMWRITE_EXR_COMPRESSION,cv2.IMWRITE_EXR_COMPRESSION_PIZ]
                if index % self.keyframes != 0:
                    out_data = np.copy(out_data)
                    out_data -= VideoSupplier.convert(
                        self.inputs[0].read(index=(index // self.keyframes) * self.keyframes),
                        module=np)
                    out_data += 127
                with self.l:
                    image_encoded = DumpToFile.encode_image(out_data, filetype, encode_param)
                    self.output.writestr(img_name, image_encoded)
            elif filetype == "svg":
                self.output.writestr(img_name, out_data)
        elif self.type == "png":
            import imageio
            out_data = VideoSupplier.convert(data, module=np)
            imageio.v3.imwrite(self.output.format(index), out_data)
        elif self.type == "svg":
            with open(self.output.format(index)) as outfile:
                outfile.write(data)
        elif self.type == "tif":
            if np.any(np.isnan(data)):
                logger.log(logging.WARNING, f"NaN values in frame {index} of {self.outputfile}, replacing with 0")
                data = np.nan_to_num(data, nan=0)
            with self.l:
                self.output.append_data(data)
        elif self.type == "ffmpeg_movie":
            import subprocess as sp
            import os
            with self.l:
                if self.pipe is None:
                    encoder = self.opts.get('encoder', 'libx264')
                    if encoder is None:
                        encoder = 'hevc_nvenc'
                    if encoder == 'hevc_nvenc':
                        codec = ['-i', '-', '-an', '-vcodec', 'hevc_nvenc']
                    elif encoder == 'h264_nvenc':
                        codec = ['-i', '-', '-an', '-vcodec', 'h264_nvenc']
                    elif encoder == '264_vaapi':
                        codec = ['-hwaccel', 'vaapi', '-hwaccel_output_format', 'hevc_vaapi', '-vaapi_device',
                                 '/dev/dri/renderD128', '-i',
                                 '-', '-an', '-c:v', 'hevc_vaapi']
                    elif encoder == 'uncompressed':
                        codec = ['-f', 'rawvideo']
                    elif encoder == 'libx264':
                        codec = ['-i', '-', '-vcodec', 'libx264']
                    elif encoder == 'h264_v4l2m2m':
                        codec = ['-i', '-', '-c:v', 'h264_v4l2m2m']
                    elif encoder == 'dummy':
                        codec = ['null']
                    else:
                        raise Exception(f"Encoder {encoder} not known")
                    pix_fmt = 'rgb24'
                    if data.shape[2] == 1:
                        pix_fmt = 'gray8'
                    quality = ['-b:v', self.opts.get('bitrate')] if 'bitrate' in self.opts else ['-crf', str(self.opts.get('crf', 15))]
                    self.shape = data.shape
                    command = ["ffmpeg",
                               '-y',  # (optional) overwrite output file if it exists
                               '-f', 'rawvideo',
                               '-vcodec', 'rawvideo',
                               '-s', f'{self.shape[1]}x{self.shape[0]}',  # size of one frame
                               '-pix_fmt', pix_fmt,
                               '-r', str(self.opts.get('fps','60')),  # frames per second
                               '-rtbufsize', '2G',
                               *codec,
                               '-preset', self.opts.get('preset', 'slow'),
                               '-qmin', '10',
                               '-qmax', '26',
                               *quality,
                               self.outputfile]
                    logger.log(logging.INFO, f"{' '.join(command)}")
                    self.pipe = sp.Popen(command, stdin=sp.PIPE, stderr=sp.STDOUT, bufsize=2*20, preexec_fn=os.setpgrp)
                assert self.shape == data.shape
                if data.dtype != np.uint8:
                    raise ValueError(f"ffmpeg_movie writer expects uint8 data, got {data.dtype}")
                self.pipe.stdin.write(data.tobytes())
                self.pipe.stdin.flush()
        else:
            raise Exception(f"Unknown output type {self.type}")
        self.last_index = index

    def read(self, index, force_type=None):
        data = self.inputs[0].read(index=index, force_type=force_type)
        data = VideoSupplier.convert(data, module=np)
        self.write(index, data)
        return data

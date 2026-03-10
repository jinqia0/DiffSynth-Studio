import torch, torchvision, os
import imageio.v3 as iio
from PIL import Image
import torch.nn.functional as F
import numpy as np


class DataProcessingPipeline:
    def __init__(self, operators=None):
        self.operators: list[DataProcessingOperator] = [] if operators is None else operators

    def __call__(self, data):
        for operator in self.operators:
            data = operator(data)
        return data

    def __rshift__(self, pipe):
        if isinstance(pipe, DataProcessingOperator):
            pipe = DataProcessingPipeline([pipe])
        return DataProcessingPipeline(self.operators + pipe.operators)


class DataProcessingOperator:
    def __call__(self, data):
        raise NotImplementedError("DataProcessingOperator cannot be called directly.")

    def __rshift__(self, pipe):
        if isinstance(pipe, DataProcessingOperator):
            pipe = DataProcessingPipeline([pipe])
        return DataProcessingPipeline([self]).__rshift__(pipe)


class DataProcessingOperatorRaw(DataProcessingOperator):
    def __call__(self, data):
        return data


class ToInt(DataProcessingOperator):
    def __call__(self, data):
        return int(data)


class ToFloat(DataProcessingOperator):
    def __call__(self, data):
        return float(data)


class ToStr(DataProcessingOperator):
    def __init__(self, none_value=""):
        self.none_value = none_value

    def __call__(self, data):
        if data is None: data = self.none_value
        return str(data)


class LoadImage(DataProcessingOperator):
    def __init__(self, convert_RGB=True, convert_RGBA=False):
        self.convert_RGB = convert_RGB
        self.convert_RGBA = convert_RGBA

    def __call__(self, data: str):
        image = Image.open(data)
        if self.convert_RGB: image = image.convert("RGB")
        if self.convert_RGBA: image = image.convert("RGBA")
        return image


class ImageCropAndResize(DataProcessingOperator):
    def __init__(self, height=None, width=None, max_pixels=None, height_division_factor=1, width_division_factor=1):
        self.height = height
        self.width = width
        self.max_pixels = max_pixels
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor

    def crop_and_resize(self, image, target_height, target_width):
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height*scale), round(width*scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR
        )
        image = torchvision.transforms.functional.center_crop(image, (target_height, target_width))
        return image

    def get_height_width(self, image):
        if self.height is None or self.width is None:
            width, height = image.size
            if width * height > self.max_pixels:
                scale = (width * height / self.max_pixels) ** 0.5
                height, width = int(height / scale), int(width / scale)
            height = height // self.height_division_factor * self.height_division_factor
            width = width // self.width_division_factor * self.width_division_factor
        else:
            height, width = self.height, self.width
        return height, width

    def __call__(self, data: Image.Image):
        image = self.crop_and_resize(data, *self.get_height_width(data))
        return image


class ToList(DataProcessingOperator):
    def __call__(self, data):
        return [data]


class LoadVideo(DataProcessingOperator):
    def __init__(self, num_frames=81, time_division_factor=4, time_division_remainder=1, frame_processor=lambda x: x):
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        # frame_processor is build in the video loader for high efficiency.
        self.frame_processor = frame_processor

    def get_num_frames(self, num_video_frames):
        num_frames = self.num_frames
        if num_video_frames < num_frames:
            num_frames = num_video_frames
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        return num_frames

    def __call__(self, data: str):
        import decord
        reader = decord.VideoReader(data, num_threads=1)
        num_video_frames = len(reader)
        num_frames = self.get_num_frames(num_video_frames)
        # Get frames efficiently using batched reading
        frame_indices = list(range(num_frames))
        frames_np = reader.get_batch(frame_indices).asnumpy()
        # decord.VideoReader automatically handles resource cleanup via __del__
        # Convert to PIL Images
        frames = []
        for frame in frames_np:
            img = Image.fromarray(frame)
            img = self.frame_processor(img)
            frames.append(img)
        return frames


class SequencialProcess(DataProcessingOperator):
    def __init__(self, operator=lambda x: x):
        self.operator = operator

    def __call__(self, data):
        return [self.operator(i) for i in data]


class LoadGIF(DataProcessingOperator):
    def __init__(self, num_frames=81, time_division_factor=4, time_division_remainder=1, frame_processor=lambda x: x):
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        # frame_processor is build in the video loader for high efficiency.
        self.frame_processor = frame_processor

    def get_num_frames(self, path):
        num_frames = self.num_frames
        images = iio.imread(path, mode="RGB")
        if len(images) < num_frames:
            num_frames = len(images)
            while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames -= 1
        return num_frames

    def __call__(self, data: str):
        num_frames = self.get_num_frames(data)
        frames = []
        images = iio.imread(data, mode="RGB")
        for img in images:
            frame = Image.fromarray(img)
            frame = self.frame_processor(frame)
            frames.append(frame)
            if len(frames) >= num_frames:
                break
        return frames


class RouteByExtensionName(DataProcessingOperator):
    def __init__(self, operator_map):
        self.operator_map = operator_map

    def __call__(self, data: str):
        file_ext_name = data.split(".")[-1].lower()
        for ext_names, operator in self.operator_map:
            if ext_names is None or file_ext_name in ext_names:
                return operator(data)
        raise ValueError(f"Unsupported file: {data}")


class RouteByType(DataProcessingOperator):
    def __init__(self, operator_map):
        self.operator_map = operator_map

    def __call__(self, data):
        for dtype, operator in self.operator_map:
            if dtype is None or isinstance(data, dtype):
                return operator(data)
        raise ValueError(f"Unsupported data: {data}")


class LoadTorchPickle(DataProcessingOperator):
    def __init__(self, map_location="cpu"):
        self.map_location = map_location

    def __call__(self, data):
        return torch.load(data, map_location=self.map_location, weights_only=False)


class ToAbsolutePath(DataProcessingOperator):
    def __init__(self, base_path=""):
        self.base_path = base_path

    def __call__(self, data):
        return os.path.join(self.base_path, data)


class LoadAudio(DataProcessingOperator):
    def __init__(self, sr=16000):
        self.sr = sr
    def __call__(self, data: str):
        import librosa
        input_audio, sample_rate = librosa.load(data, sr=self.sr)
        return input_audio


class LoadMask(DataProcessingOperator):
    """
    Load mask tensor data from .npz files with frame alignment and size processing.

    References default_video_operator for frame processing:
    - Uses num_frames, time_division_factor, time_division_remainder for temporal alignment
    - Supports frame_processor (e.g., ImageCropAndResize) for spatial alignment with video

    Expected format: .npz file containing frame_000XX keys with binary segmentation masks (0/1).
    Output: (F, H, W) tensor with values in [0, 1] range.
    Note: Further preprocessing (batch/channel dimensions, normalization to [-1,1]) is handled by WanVideoUnit_MaskPreprocessor.
    """
    def __init__(
        self,
        num_frames=81,
        time_division_factor=4,
        time_division_remainder=1,
        frame_processor=lambda x: x,
    ):
        """
        Args:
            num_frames: Target number of frames (default 81)
            time_division_factor: Time division factor (default 4)
            time_division_remainder: Time division remainder (default 1)
            frame_processor: Function to process each mask frame (default: identity)
                           Typically ImageCropAndResize for size alignment with video
                           Accepts PIL Image and returns PIL Image
        """
        self.num_frames = num_frames
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        self.frame_processor = frame_processor

    def _get_num_frames(self, num_loaded_frames):
        """
        Get number of frames to use, aligned with input video.
        Same logic as LoadVideo.get_num_frames().
        """
        num_frames = self.num_frames
        if num_loaded_frames < num_frames:
            num_frames = num_loaded_frames
        while num_frames > 1 and num_frames % self.time_division_factor != self.time_division_remainder:
            num_frames -= 1
        return num_frames

    def __call__(self, data):
        """Load mask from .npz file and return as (F, H, W) tensor with values in [0, 1]."""
        if not isinstance(data, str) or not data.endswith('.npz'):
            raise ValueError(f"Unsupported mask file: {data}, only .npz files are supported")

        mask = self._load_npz_mask(data)

        return mask

    def _load_npz_mask(self, npz_path):
        """
        Load mask from .npz file containing frame_000XX keys.
        Applies frame_processor to each frame for size alignment.
        Aligns number of frames with input video.
        Returns mask with shape (F, H, W) and values in [0, 1].
        """

        data = np.load(npz_path)
        frame_keys = sorted([k for k in data.keys() if k.startswith('frame_')])

        # Determine number of frames to load
        num_loaded_frames = len(frame_keys)
        num_frames = self._get_num_frames(num_loaded_frames)

        # Process only the required number of frames
        frames = []
        for key in frame_keys[:num_frames]:
            # Load mask frame (H, W) with values in [0, 1]
            mask_np = data[key].astype(np.float32)

            # Convert to PIL Image (mode='L' for grayscale)
            # Scale to [0, 255] for PIL compatibility
            mask_pil = Image.fromarray((mask_np * 255).astype(np.uint8), mode='L')

            # Apply frame processor (e.g., ImageCropAndResize)
            mask_pil = self.frame_processor(mask_pil)

            # Convert back to tensor and normalize to [0, 1]
            mask_tensor = torch.from_numpy(np.array(mask_pil)).float() / 255.0
            frames.append(mask_tensor)

        # Stack frames: (F, H, W)
        mask = torch.stack(frames, dim=0)

        return mask

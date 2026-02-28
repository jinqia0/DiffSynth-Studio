"""
Dataset for text-to-video generation with mask guidance.

This module provides a dedicated dataset class for mask-based T2V training,
with clear schema and proper mask/video loading operators.
"""

import os
import pandas as pd
import torch
import numpy as np
from torch.utils.data import Dataset
from typing import Dict, Any, Callable, Optional, List
from PIL import Image


class MaskVideoDataset(Dataset):
    """
    Dataset for text-to-video with mask guidance.

    Schema:
        CSV columns: video, mask, prompt
        - video: Path to video file (relative to dataset_base_path)
        - mask: Path to mask file (relative to dataset_base_path)
        - prompt: Text prompt for the video

    Returns:
        Dict with keys: video, mask, prompt, height, width, num_frames
    """

    def __init__(
        self,
        metadata_path: str,
        dataset_base_path: str,
        video_operator: Callable,
        mask_operator: Callable,
        num_frames: int,
        height: int,
        width: int,
    ):
        """
        Initialize mask video dataset.

        Args:
            metadata_path: Path to CSV metadata file
            dataset_base_path: Base path for resolving relative paths
            video_operator: Operator chain for loading/processing video
                           (e.g., ToAbsolutePath >> LoadVideo >> ImageCropAndResize)
            mask_operator: Operator chain for loading/processing mask
                          (e.g., ToAbsolutePath >> LoadMask >> ImageCropAndResize)
            num_frames: Number of frames to load
            height: Target height
            width: Target width
        """
        self.metadata_path = metadata_path
        self.dataset_base_path = dataset_base_path
        self.video_operator = video_operator
        self.mask_operator = mask_operator
        self.num_frames = num_frames
        self.height = height
        self.width = width

        # Load metadata
        self.data = self._load_metadata(metadata_path)

        print(f"Loaded MaskVideoDataset:")
        print(f"  Metadata: {metadata_path}")
        print(f"  Base path: {dataset_base_path}")
        print(f"  Samples: {len(self.data)}")
        print(f"  Resolution: {height}x{width}, {num_frames} frames")

    def _load_metadata(self, metadata_path: str) -> pd.DataFrame:
        """
        Load and validate metadata CSV.

        Args:
            metadata_path: Path to CSV file

        Returns:
            DataFrame with columns: video, mask, prompt

        Raises:
            FileNotFoundError: If metadata file doesn't exist
            ValueError: If required columns are missing
        """
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        df = pd.read_csv(metadata_path)

        # Validate required columns
        required_columns = ["video", "mask", "prompt"]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(
                f"Missing required columns in metadata CSV: {missing_columns}. "
                f"Found columns: {list(df.columns)}"
            )

        return df

    def __len__(self) -> int:
        """Return number of samples in dataset."""
        return len(self.data)

    def _frames_to_tensor(self, frames: List[Image.Image]) -> torch.Tensor:
        """
        Convert list of PIL Images to torch.Tensor.

        Args:
            frames: List of PIL Image objects

        Returns:
            torch.Tensor with shape (c, f, h, w) in range [-1, 1]
        """
        # Convert each PIL Image to numpy array and normalize to [-1, 1]
        frame_arrays = []
        for frame in frames:
            frame_array = np.array(frame, dtype=np.float32)
            frame_array = frame_array * (2.0 / 255.0) - 1.0  # [0, 255] -> [-1, 1]
            frame_arrays.append(frame_array)

        # Stack frames: (f, h, w, c)
        video_array = np.stack(frame_arrays, axis=0)

        # Convert to tensor and permute to (c, f, h, w)
        video_tensor = torch.from_numpy(video_array)
        video_tensor = video_tensor.permute(3, 0, 1, 2)  # (f, h, w, c) -> (c, f, h, w)

        return video_tensor

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get sample by index.

        Args:
            idx: Sample index

        Returns:
            Dict with keys:
                - video: torch.Tensor (c, f, h, w)
                - mask: torch.Tensor (1, f, h, w)
                - prompt: str
                - height: int
                - width: int
                - num_frames: int

        Raises:
            FileNotFoundError: If video or mask file doesn't exist
            RuntimeError: If operator processing fails
        """
        row = self.data.iloc[idx]

        # Get paths
        video_path = row["video"]
        mask_path = row["mask"]
        prompt = row["prompt"]

        # Resolve absolute paths if needed
        if not os.path.isabs(video_path):
            video_path = os.path.join(self.dataset_base_path, video_path)
        if not os.path.isabs(mask_path):
            mask_path = os.path.join(self.dataset_base_path, mask_path)

        # Load and process video
        try:
            video = self.video_operator(video_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load video at index {idx} (path: {video_path}): {e}"
            )

        # Load and process mask
        try:
            mask = self.mask_operator(mask_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load mask at index {idx} (path: {mask_path}): {e}"
            )

        # Convert list of PIL Images to tensor if needed
        if isinstance(video, list):
            video = self._frames_to_tensor(video)
        if isinstance(mask, list):
            mask = self._frames_to_tensor(mask)

        # Validate shapes
        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Video operator must return torch.Tensor or list of PIL Images, got {type(video)}"
            )
        if not isinstance(mask, torch.Tensor):
            raise TypeError(
                f"Mask operator must return torch.Tensor or list of PIL Images, got {type(mask)}"
            )

        # Handle LoadMask returning (1, 1, F, H, W) instead of (1, F, H, W)
        if mask.ndim == 5 and mask.shape[0] == 1:
            mask = mask.squeeze(0)  # (1, 1, F, H, W) -> (1, F, H, W)

        # Expected shapes: video (c, f, h, w), mask (1, f, h, w)
        if video.ndim != 4:
            raise ValueError(
                f"Video must be 4D (c, f, h, w), got shape {video.shape}"
            )
        if mask.ndim != 4:
            raise ValueError(
                f"Mask must be 4D (1, f, h, w), got shape {mask.shape}"
            )

        return {
            "video": video,
            "mask": mask,
            "prompt": prompt,
            "height": self.height,
            "width": self.width,
            "num_frames": self.num_frames,
        }

    def get_sample_info(self, idx: int) -> Dict[str, Any]:
        """
        Get sample metadata without loading video/mask.

        Args:
            idx: Sample index

        Returns:
            Dict with keys: video_path, mask_path, prompt
        """
        row = self.data.iloc[idx]
        return {
            "video_path": row["video"],
            "mask_path": row["mask"],
            "prompt": row["prompt"],
        }

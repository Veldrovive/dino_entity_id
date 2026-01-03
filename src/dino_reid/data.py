from dataclasses import field
import joblib
from dataclasses import dataclass
from dataclass_wizard import YAMLWizard
from typing import Any
import numpy as np
import torch
from pathlib import Path

### IMMICH ###
@dataclass
class ImmichAsset:
    id: str
    created_at: str
    device_asset_id: str
    owner_id: str
    device_id: str
    library_id: str
    type: str  # "IMAGE", "VIDEO", etc
    original_path: str
    original_file_name: str
    original_mime_type: str
    thumbhash: str
    file_created_at: str
    file_modified_at: str
    local_date_time: str
    updated_at: str
    is_favorite: bool
    is_archived: bool
    is_trashed: bool
    visibility: str
    duration: str
    live_photo_video_id: str
    people: list
    checksum: str
    is_offline: bool
    has_metadata: bool
    duplicate_id: str
    resized: bool

    owner: Any | None = None
    exif_info: Any | None = None
    tags: Any | None = None
    unassigned_faces: Any | None = None
    stack: Any | None = None

### SAM3 ###
@dataclass
class SAM3SegmentationInstance:
    prompt: str
    mask: np.ndarray
    box: np.ndarray
    score: float
    mask_logits: np.ndarray | None = None

    def __post_init__(self):
        # Verify that prompt is non-empty
        if not self.prompt:
            raise ValueError("Prompt must be non-empty")
        
        # Verify that the mask is a 2D boolean array
        if self.mask.ndim != 2:
            raise ValueError(f"Mask must be a 2D array. Mask is of shape {self.mask.shape}")
        if self.mask.dtype != bool:
            raise ValueError(f"Mask must be a boolean array. Mask is of dtype {self.mask.dtype}")

        # Verify that the box is a 1D array of length 4
        if self.box.ndim != 1 or self.box.shape[0] != 4:
            raise ValueError(f"Box must be a 1D array of length 4. Box is of shape {self.box.shape}")
        
        # Verify that the score is a float
        if not isinstance(self.score, float):
            raise ValueError(f"Score must be a float. Score is of type {type(self.score)}")

    def __repr__(self):
        return f"SAM3SegmentationInstance(prompt={self.prompt}, mask={self.mask.shape}, box={self.box}, score={self.score})"
    
    def __str__(self):
        return self.__repr__()
        

@dataclass
class SAM3Segmentation:
    original_height: int
    original_width: int
    instances: list[SAM3SegmentationInstance]

    def __repr__(self):
        return f"SAM3Segmentation(original_height={self.original_height}, original_width={self.original_width}, instances={self.instances})"
    
    def __str__(self):
        return self.__repr__()

    def save(self, path: str | Path, compress: int = 3):
        """
        Saves the entire segmentation object using joblib.
        compress: 0-9 (3 is usually a good balance of speed/size)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=compress)

    @classmethod
    def load(cls, path: str | Path) -> "SAM3Segmentation":
        """Loads the object from disk."""
        return joblib.load(path)


### SAM & DINO ###
@dataclass
class DinoSegmentationInstance:
    prompt: str
    score: float
    box: np.ndarray
    bboxs: list[tuple[int, int, int, int]]
    embeddings: list[torch.Tensor]
    overlaps: list[float]

    def __post_init__(self):
        assert len(self.bboxs) == len(self.embeddings) == len(self.overlaps), "Bboxs, embeddings, and overlaps must have the same length"

@dataclass
class DinoSegmentation:
    original_height: int
    original_width: int
    instances: list[DinoSegmentationInstance]


class InstanceLabelStore:
   generic_labels = ["Unknown Person", "Unknown Animal", "Incorrect"]

   def __init__(self, gets_label: list[str]):
      self.gets_label = set(gets_label)  # The list of prompts that are individually labeled. Some prompts like "head" inherit their label from the
                                    # segment that they most overlap with.

      existing_labels = set()
      self.instance_labels = {}  # {asset_id: {instance_index: label}} index corresponds to SAM3SegmentationInstance index

   def get_instances_needing_labels(self, asset_id: str, segmentation: SAM3Segmentation) -> list[SAM3SegmentationInstance]:
      instances_needing_labels = []
      if asset_id in self.instance_labels:
         already_labeled_indices = set(self.instance_labels[asset_id].keys())
      else:
         already_labeled_indices = set()

      for instance_index, instance in enumerate(segmentation.instances):
         if instance.prompt not in self.gets_label:
            continue
         if instance_index in already_labeled_indices:
            continue
         instances_needing_labels.append(instance)

      return instances_needing_labels

   def save(self, path: str | Path):
      path = Path(path)
      path.parent.mkdir(parents=True, exist_ok=True)
      joblib.dump(self, path)

   @classmethod
   def load(cls, path: str | Path) -> "InstanceLabelStore":
      path = Path(path)
      assert path.suffix == ".joblib", "Path must end in .joblib"
      return joblib.load(path)


class InstanceAverageEmbeddingCache:
    def __init__(self):
        self.cache = {}  # {asset_id: {instance_index: average_embedding}}
    
    def get(self, asset_id: str, instance_index: int) -> np.ndarray | None:
        if asset_id not in self.cache:
            return None
        if instance_index not in self.cache[asset_id]:
            return None
        return self.cache[asset_id][instance_index]
    
    def set(self, asset_id: str, instance_index: int, embedding: np.ndarray):
        if asset_id not in self.cache:
            self.cache[asset_id] = {}
        self.cache[asset_id][instance_index] = embedding
    
    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
    
    @classmethod
    def load(cls, path: str | Path) -> "InstanceAverageEmbeddingCache":
        path = Path(path)
        assert path.suffix == ".joblib", "Path must end in .joblib"
        return joblib.load(path)
    

### Configurations ###
@dataclass
class ReIdTrainingConfig(YAMLWizard):
    experiment_name: str

    # Segmentation
    segmentation_classes: list[str] = field(default_factory=lambda: ["person", "dog", "cat", "head"])
    segmentation_confidence_threshold: float = 0.5
    segmentation_visualize: bool = False
    segmentation_viz_size: int = 512

    # Labelling
    gets_label: list[str] = field(default_factory=lambda: ["person", "dog", "cat"])

    # DINO
    dino_checkpoint: str = ""
    dino_batch_size: int = 16

    def save(self, path: str | Path):
        path = Path(path)
        assert path.suffix == ".yaml", "Path must end in .yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(self.to_yaml())

    @classmethod
    def load(cls, path: str | Path) -> "ReIdTrainingConfig":
        path = Path(path)
        assert path.suffix == ".yaml", "Path must end in .yaml"
        with open(path, "r") as f:
            res = cls.from_yaml(f.read())
            if not isinstance(res, cls):
                raise ValueError("Loaded object is not of type ReIdTrainingConfig")
            return res
            
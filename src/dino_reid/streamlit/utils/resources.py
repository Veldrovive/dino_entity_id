import streamlit as st
from dino_reid.dino_lib import DinoHarness
from dino_reid.data import SAM3Segmentation, InstanceAverageEmbeddingCache
from dino_reid.immich_lib import ImmichHarness
from pathlib import Path

@st.cache_resource()
def immich_harness(api_key: str | None = None, api_url: str | None = None) -> ImmichHarness:
   return ImmichHarness(api_key=api_key, api_url=api_url)

@st.cache_resource()
def dino_harness(checkpoint: str = "facebook/dinov3-vits16-pretrain-lvd1689m", device: str = "cuda", max_side_len: int = 1024) -> DinoHarness:
   return DinoHarness(
      checkpoint=checkpoint,
      device=device,
      max_side_len=max_side_len
   )

@st.cache_data()
def load_segmentation(segmentations_path: Path, asset_id: str) -> SAM3Segmentation | None:
   """
   Finds the file in the segmentations directory that matches the asset id
   Files have the format:
   segmentation_[YYYY-MM-DD_HH-MM-SS]_[asset_id].joblib
   segmentation_2002-07-04_04-34-46_1726c8e4-e9e2-4078-a126-40eebab9f504.joblib
   """
   pattern = f"segmentation_*_{asset_id}.joblib"
   matches = list(segmentations_path.glob(pattern))
   if not matches:
      return None
   if len(matches) > 1:
      raise ValueError(f"Multiple segmentations found for asset {asset_id}")
      
   return SAM3Segmentation.load(matches[0])
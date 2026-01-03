"""
Contains logic for selecting next instance to label.
"""

from pathlib import Path
import streamlit as st
import io
from PIL import Image
from typing import TypedDict
import numpy as np
from tqdm import tqdm
from pillow_heif import register_heif_opener
register_heif_opener()
from dino_reid.data import InstanceAverageEmbeddingCache, ReIdTrainingConfig, SAM3Segmentation
from dino_reid.streamlit.utils.resources import dino_harness, immich_harness, load_segmentation
from dino_reid.streamlit.utils.immich import load_immich_original
from dino_reid.sam3_lib import visualize_segmentation
from dino_reid.dino_sam_match import match_segmentation_to_dino
from dataclasses import dataclass

@st.cache_data
def load_all_asset_info():
    immich = immich_harness()
    assets = list(immich.iterate_assets(imgs_only=True))

    average_embeddings_cache: InstanceAverageEmbeddingCache = st.session_state["instance_average_embedding_cache"]
    segmentations_dir = st.session_state["segmentations_dir"]

    return assets

@dataclass
class AssetData:
    img: Image.Image
    segmentation: SAM3Segmentation
    average_embeddings: dict[int, np.ndarray]

def label_segment_component(asset_data: AssetData, instance_index: int, suggested_labels: list[str], num_quick_suggest: int) -> str | None:
    segment_viz = visualize_segmentation(asset_data.segmentation, asset_data.img, alpha=0.1, indices=[instance_index])
    st.image(segment_viz)

@st.cache_data(max_entries=10)
def load_asset(asset_id: str) -> AssetData | None:
    immich = immich_harness()
    average_embeddings_cache: InstanceAverageEmbeddingCache = st.session_state["instance_average_embedding_cache"]
    segmentation = load_segmentation(st.session_state["segmentations_dir"], asset_id)
    if segmentation is None:
        st.error(f"No segmentation found for asset {asset_id}")
        return
    img = load_immich_original(asset_id)
    average_embeddings = average_embeddings_cache.cache.get(asset_id, {})

    return AssetData(img=img, segmentation=segmentation, average_embeddings=average_embeddings)
    
    

def label_instance_page():
    if st.session_state["current_page"] != "label_instance":
        st.session_state["current_page"] = "label_instance"
        st.session_state["selected_segment_index"] = 0
        print("Switched to label instance page")

    with st.spinner("Loading assets"):
        assets = load_all_asset_info()

    asset_index = st.selectbox("Asset", range(len(assets)), format_func=lambda i: assets[i].id)
    with st.spinner("Loading asset"):
        asset_data = load_asset(assets[asset_index].id)
    if asset_data is None:
        st.error(f"Failed to load asset {assets[asset_index].id}")
        return
    
    instance_index = st.selectbox("Instance", range(len(asset_data.segmentation.instances)))

    label_segment_component(
        asset_data,
        instance_index, ["Aidan", "Rowan"], 5
    )
    
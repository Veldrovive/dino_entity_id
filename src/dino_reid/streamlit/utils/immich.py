import streamlit as st
from dino_reid.immich_lib import ImmichHarness
from PIL import Image
import io
from pillow_heif import register_heif_opener
register_heif_opener()

from dino_reid.streamlit.utils.resources import immich_harness

@st.cache_data(max_entries=100)
def load_immich_original(asset_id: str, immich: ImmichHarness | None = None) -> Image.Image:
   immich = immich or immich_harness()
   img_bytes = immich.get_image_bytes(asset_id)
   return Image.open(io.BytesIO(img_bytes))

@st.cache_data(max_entries=1000)
def load_immich_thumbnail(asset_id: str, immich: ImmichHarness | None = None) -> Image.Image:
   immich = immich or immich_harness()
   img_bytes = immich.get_image_bytes(asset_id, thumbnail=True)
   return Image.open(io.BytesIO(img_bytes))
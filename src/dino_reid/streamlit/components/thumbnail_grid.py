import streamlit as st
from dino_reid.streamlit.utils.immich import load_immich_thumbnail
from dino_reid.immich_lib import ImmichAsset
from typing import Callable, Iterable

def thumbnail_grid(assets: Iterable[ImmichAsset], on_thumbnail_click: Callable[[ImmichAsset], None] | None = None, num_cols: int = 5, page_size: int = 20):
    """
    Component that renders a grid of thumbnails with pagination.
    It caches the iterator and loaded assets in session state to handle the generator input.
    """
    
    # 1. Initialize Session State for this grid
    # We use a specific prefix 'tg_' to avoid collisions
    if 'tg_assets_list' not in st.session_state:
        st.session_state['tg_assets_list'] = []  # Store fully loaded assets
        st.session_state['tg_iterator'] = iter(assets)  # Store the active iterator
        st.session_state['tg_is_exhausted'] = False # Track if generator is empty
        st.session_state['tg_page'] = 0

    # 2. Helpers to manage state
    def next_page():
        st.session_state['tg_page'] += 1

    def prev_page():
        st.session_state['tg_page'] = max(0, st.session_state['tg_page'] - 1)

    # 3. Load data for the current view
    current_page = st.session_state['tg_page']
    loaded_assets = st.session_state['tg_assets_list']
    iterator = st.session_state['tg_iterator']
    
    # Calculate how many items we need to satisfy the current page request
    needed_count = (current_page + 1) * page_size
    
    # Consume from iterator if we don't have enough data yet
    while len(loaded_assets) < needed_count and not st.session_state['tg_is_exhausted']:
        try:
            asset = next(iterator)
            loaded_assets.append(asset)
        except StopIteration:
            st.session_state['tg_is_exhausted'] = True

    # 4. Slice data for display
    start_idx = current_page * page_size
    end_idx = start_idx + page_size
    # Slice safely handles out of bounds
    page_assets = loaded_assets[start_idx:end_idx]

    # 5. Render Grid
    clicked_asset_id = None
    with st.container(width="stretch"):
        # Iterate over rows
        for row_start in range(0, len(page_assets), num_cols):
            cols = st.columns(num_cols)
            row_assets = page_assets[row_start:row_start + num_cols]
            
            for i, asset in enumerate(row_assets):
                with cols[i]:
                    with st.container(border=False, height="stretch", vertical_alignment="center"):
                        # Centering is handled by st.image usually, strictly speaking 
                        # 'horizontal_alignment' param in st.container is new in very recent streamlit versions.
                        # Using standard layout for compatibility.
                        with st.container(height="stretch", vertical_alignment="center"):
                            st.image(load_immich_thumbnail(asset.id), width="stretch")
                        # st.space("stretch")
                        clicked = st.button(
                            "Select", 
                            on_click=lambda a=asset: on_thumbnail_click(a) if on_thumbnail_click else None, 
                            key=f"btn_{asset.id}",
                            width="stretch"
                        )
                        if clicked:
                           clicked_asset_id = asset.id
            st.divider()

    # 6. Render Pagination Controls
    st.divider()
    col_prev, col_info, col_next = st.columns([1, 2, 1])

    with col_prev:
        if current_page > 0:
            st.button("Previous Page", on_click=prev_page, width="stretch")

    with col_info:
        st.markdown(f"<div style='text-align: center'>Page {current_page + 1}</div>", unsafe_allow_html=True)

    with col_next:
        # Check if we can go to next page
        # Logic: If we filled the current page completely, and we aren't known to be exhausted
        # (or if we are exhausted but there are still items in the list beyond current view - unlikely with this logic but good for safety)
        has_more_locally = len(loaded_assets) > end_idx
        is_full_page = len(page_assets) == page_size
        
        # If we have a full page, we *might* have more data in the generator even if not loaded yet.
        # Only disable if we know for a fact the generator is empty AND we are at the end of the list.
        can_proceed = has_more_locally or (is_full_page and not st.session_state['tg_is_exhausted'])
        
        if can_proceed:
            st.button("Next Page", on_click=next_page, width="stretch")

    return clicked_asset_id
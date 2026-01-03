import streamlit as st
from datetime import datetime, timedelta, date
import math

from dino_reid.streamlit.utils.immich import load_immich_thumbnail
from dino_reid.streamlit.utils.resources import immich_harness

def immich_image_selector(num_cols: int = 5, page_size: int = 20, min_allowed_date: datetime | None = None, max_allowed_date: datetime | None = None):
    immich = immich_harness()

    if "image_selector_page" not in st.session_state:
        st.session_state.image_selector_page = 0
    def prev_page():
        st.session_state.image_selector_page -= 1
    def next_page():
        st.session_state.image_selector_page += 1

    earliest_date, latest_date = immich.get_date_range()
    # If min/max_allowed_date are provided, then we use whichever range is more restrictive
    if min_allowed_date is not None:
        earliest_date = max(earliest_date, min_allowed_date)
    if max_allowed_date is not None:
        latest_date = min(latest_date, max_allowed_date)
    
    # We set the default date range to a week from the latest date
    default_date_range = (latest_date - timedelta(days=7), latest_date)
    if "image_selector_min_date" not in st.session_state:
        st.session_state.image_selector_min_date = default_date_range[0]
    if "image_selector_max_date" not in st.session_state:
        st.session_state.image_selector_max_date = default_date_range[1]
    if "image_selector_last_date_range" not in st.session_state:
        st.session_state.image_selector_last_date_range = default_date_range

    picked_date_range = st.date_input("Pick a date", value=(st.session_state.image_selector_min_date, st.session_state.image_selector_max_date), min_value=earliest_date, max_value=latest_date)

    if len(picked_date_range) < 2:
        st.info("Please select a date range")
        return

    if picked_date_range != st.session_state.image_selector_last_date_range:
        st.session_state.image_selector_page = 0
        st.session_state.image_selector_last_date_range = picked_date_range
        st.session_state.image_selector_min_date = picked_date_range[0]
        st.session_state.image_selector_max_date = picked_date_range[1]

    with st.spinner("Finding images..."):
        assets = list(immich.iterate_assets(imgs_only=True, start_date=picked_date_range[0], end_date=picked_date_range[1]))

    clicked_asset_id = None
    n_pages = math.ceil(len(assets) / page_size)

    current_page = st.session_state.image_selector_page
    if current_page < 0 or current_page >= n_pages:
        st.session_state.image_selector_page = 0

    start_idx = current_page * page_size
    end_idx = start_idx + page_size
    
    page_assets = assets[start_idx:end_idx]

    clicked_asset_id = None
    with st.container(width="stretch"):
        for row_start_idx in range(0, len(page_assets), num_cols):
            cols = st.columns(num_cols)
            row_assets = page_assets[row_start_idx:row_start_idx + num_cols]
            for i, asset in enumerate(row_assets):
                with cols[i]:
                    with st.container(border=False, height="stretch", vertical_alignment="center"):
                        with st.container(height="stretch", vertical_alignment="center"):
                            st.image(load_immich_thumbnail(asset.id), width="stretch")
                        clicked = st.button(
                            "Select",
                            key=f"btn_{asset.id}",
                            width="stretch"
                        )
                        if clicked:
                           clicked_asset_id = asset.id
            if row_start_idx + num_cols < len(page_assets):
                st.divider()
    
    if n_pages > 1:
        st.divider()
        
        # Render Pagination Controls
        col_prev, col_info, col_next = st.columns([1, 2, 1])

        with col_prev:
            enabled = current_page > 0
            st.button("Previous Page", on_click=prev_page, width="stretch", disabled=not enabled)

        with col_info:
            st.markdown(f"<div style='text-align: center'>Page {current_page + 1} / {n_pages}</div>", unsafe_allow_html=True)

        with col_next:
            enabled = current_page < n_pages - 1
            st.button("Next Page", on_click=next_page, width="stretch", disabled=not enabled)

    # st.write(picked_date_range)
    # st.write(assets)

    return clicked_asset_id
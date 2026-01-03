import streamlit as st
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN, KMeans
from umap import UMAP
import matplotlib.pyplot as plt
from typing import Literal
import plotly.express as px
from streamlit_image_coordinates import streamlit_image_coordinates

from dino_reid.dino_sam_match import match_segmentation_to_dino
from dino_reid.streamlit.utils.resources import immich_harness, load_segmentation, dino_harness
from dino_reid.streamlit.utils.immich import load_immich_original
from dino_reid.sam3_lib import visualize_segmentation
from dino_reid import segment_colors_np

@st.cache_resource
def get_dino_embeddings(asset_id, _img):
    experiment_config = st.session_state["experiment_config"]
    dino = dino_harness(checkpoint=experiment_config.dino_checkpoint, device=st.session_state["device"], max_side_len=1024 + 512)
    bbox_to_embedding = dino.get_bbox_to_embedding_map([_img])[0]
    return bbox_to_embedding

def graph_embedding_space(
    embeddings: np.ndarray, 
    reduction_type: Literal["pca", "umap"] | None = None, 
    colors: np.ndarray | None = None
):
    """
    If colors is provided, it should be a numpy array of shape (n_embeddings, 3)
    containing RGB values (either 0-255 ints or 0-1 floats).
    """
    if reduction_type is None:
        selected_reduction_type = st.selectbox("Reduction Type", ["pca", "umap"], index=1)
    else:
        selected_reduction_type = reduction_type

    if selected_reduction_type is None:
        st.warning("No reduction type selected")
        return

    with st.spinner("Reducing dimensions"):
        # 1. Dimensionality Reduction
        if selected_reduction_type == "pca":
            reducer = PCA(n_components=2)
        elif selected_reduction_type == "umap":
            reducer = UMAP(n_components=2, metric="cosine", transform_seed=42)
        else:
            raise ValueError(f"Unknown reduction type: {selected_reduction_type}")
    
        reduced_embeddings = reducer.fit_transform(embeddings)

    # 2. Create the base figure
    # Note: We fixed the syntax error in your original code (missing bracket)
    fig = px.scatter(
        x=reduced_embeddings[:, 0], 
        y=reduced_embeddings[:, 1],
        title=f"Embedding Space ({selected_reduction_type.upper()})"
    )

    # 3. Apply custom colors if provided
    if colors is not None:
        # Detect if colors are floats (0-1) and convert to int (0-255)
        if colors.max() <= 1.0:
            colors = (colors * 255).astype(int)
        else:
            colors = colors.astype(int)

        # Convert (N, 3) array to a list of strings: ["rgb(r,g,b)", ...]
        color_strings = [f"rgb({r},{g},{b})" for r, g, b in colors]

        # Update the markers directly. 
        # Crucial: We do NOT use px.scatter(color=...) because that creates a legend item 
        # for every single point, which destroys performance.
        fig.update_traces(marker=dict(color=color_strings))

    st.plotly_chart(fig)
    

def segmentation_view_component(asset_id):
    asset = immich_harness().get_asset(asset_id)
    segmentation = load_segmentation(st.session_state["segmentations_dir"], asset_id)
    if segmentation is None:
        st.error(f"No segmentation found for asset {asset_id}")
        return
    img = load_immich_original(asset_id)
    vis_img = visualize_segmentation(segmentation, img, alpha=0, outline_width=4)
    st.image(vis_img)

def instance_pca_view_component(asset_id):
    experiment_config = st.session_state["experiment_config"]

    segmentation = load_segmentation(st.session_state["segmentations_dir"], asset_id)
    if segmentation is None:
        st.error(f"No segmentation found for asset {asset_id}")
        return
    segment_classes = {}
    for instance in segmentation.instances:
        segment_classes[instance.prompt] = segment_classes.get(instance.prompt, 0) + 1
    st.write(segment_classes)

    # Segment index selector
    valid_segment_indices = [i for i, instance in enumerate(segmentation.instances) if instance.prompt in experiment_config.gets_label]
    def format_func(index):
        assert segmentation is not None
        return f"{index} ({segmentation.instances[index].prompt})"
    selected_segment_index = st.selectbox("Segment", valid_segment_indices, format_func=format_func)
    st.session_state["selected_segment_index"] = selected_segment_index

    alpha = st.slider("Alpha", 0.0, 1.0, 0.25)

    img = load_immich_original(asset_id)
    bbox_to_embedding = get_dino_embeddings(asset_id, img)
    dino_segmentation = match_segmentation_to_dino(bbox_to_embedding, segmentation)
    selected_dino_instance = dino_segmentation.instances[selected_segment_index]

    embeddings = selected_dino_instance.embeddings
    overlaps = selected_dino_instance.overlaps
    bboxes = selected_dino_instance.bboxs

    # Filter by only those that have maximum overlap (~=1)
    filtered_embeddings, filtered_bboxes = [], []
    for i, overlap in enumerate(overlaps):
        # if np.isclose(overlap, 1):
        if overlap > 0.5:
            filtered_embeddings.append(embeddings[i])
            filtered_bboxes.append(bboxes[i])
    embeddings = filtered_embeddings
    bboxes = filtered_bboxes

    embeddings_np = np.array([t.cpu().numpy() for t in embeddings])
    pca = PCA(n_components=3)
    pca_embeddings = pca.fit_transform(embeddings_np)
    embedding_colors = []
    f_min = pca_embeddings.min(axis=0)
    f_max = pca_embeddings.max(axis=0)
    pca_embeddings = (pca_embeddings - f_min) / (f_max - f_min)
    img_np = np.array(img)
    for i, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = bbox
        feature = pca_embeddings[i] * 255  # Get the dimensionality reduced feature vector
        embedding_colors.append(feature)
        img_np[y1:y2, x1:x2] = img_np[y1:y2, x1:x2] * alpha + feature * (1 - alpha)
    img = Image.fromarray(img_np)
    # vis_img = visualize_segmentation(segmentation, img, None, prompt_filter=experiment_config.gets_label, alpha=0, outline_width=4)
    vis_img = visualize_segmentation(segmentation, img, indices=[selected_segment_index], alpha=0, outline_width=4)
    st.image(vis_img)
    graph_embedding_space(embeddings_np, reduction_type=None, colors=np.array(embedding_colors))

def global_pca_view_component(asset_id):
    experiment_config = st.session_state["experiment_config"]
    img = load_immich_original(asset_id)
    bbox_to_embedding = get_dino_embeddings(asset_id, img)

    alpha = st.slider("Alpha", 0.0, 1.0, 0.25)

    all_embeddings = list(bbox_to_embedding.values())
    all_embeddings_np = np.array([t.cpu().numpy() for t in all_embeddings])
    all_embeddings_colors = []
    pca = PCA(n_components=3)
    pca_embeddings = pca.fit_transform(all_embeddings_np)
    f_min = pca_embeddings.min(axis=0)
    f_max = pca_embeddings.max(axis=0)
    pca_embeddings = (pca_embeddings - f_min) / (f_max - f_min)
    img_np = np.array(img)
    for i, bbox in enumerate(bbox_to_embedding.keys()):
        x1, y1, x2, y2 = bbox
        feature = pca_embeddings[i] * 255  # Get the dimensionality reduced feature vector
        all_embeddings_colors.append(feature)
        img_np[y1:y2, x1:x2] = img_np[y1:y2, x1:x2] * alpha + feature * (1 - alpha)
    img = Image.fromarray(img_np)
    st.image(img)
    graph_embedding_space(all_embeddings_np, reduction_type=None, colors=np.array(all_embeddings_colors))

def clustering_view_component(asset_id):
    experiment_config = st.session_state["experiment_config"]
    with st.spinner("Loading image"):
        img = load_immich_original(asset_id)
    with st.spinner("Computing DINO embeddings"):
        bbox_to_embedding = get_dino_embeddings(asset_id, img)

    clustering_type = st.selectbox("Clustering Type", ["pca", "umap"], index=1)

    clustering_dimension = st.slider("Clustering Dimension", min_value=2, max_value=100, value=3, step=1)
    clustering_dimension = int(clustering_dimension)

    min_samples = st.slider("Min Samples", min_value=1, max_value=100, value=6, step=1)
    min_samples = int(min_samples)

    alpha = st.slider("Alpha", 0.0, 1.0, 0.25)

    all_embeddings = list(bbox_to_embedding.values())
    all_embeddings_np = np.array([t.cpu().numpy() for t in all_embeddings])
    embedding_colors = []
    with st.spinner("Computing dimensionality reduction"):
        if clustering_type == "pca":
            pca = PCA(n_components=clustering_dimension)
            dim_red_embeddings = pca.fit_transform(all_embeddings_np)
        elif clustering_type == "umap":
            umap = UMAP(n_components=clustering_dimension)
            dim_red_embeddings = umap.fit_transform(all_embeddings_np)
        else:
            raise ValueError(f"Unknown clustering type: {clustering_type}")
    
    with st.spinner("Computing clusters"):
        dbscan = DBSCAN(eps=0.5, min_samples=min_samples)
        dbscan.fit(dim_red_embeddings)

    labels = dbscan.labels_
    label_colors = segment_colors_np[:labels.max() + 1]
    # label_colors = np.random.randint(0, 255, size=(labels.max() + 1, 3))
    img_np = np.array(img)
    for i, bbox in enumerate(bbox_to_embedding.keys()):
        x1, y1, x2, y2 = bbox
        label = labels[i]
        color = label_colors[label]
        embedding_colors.append(color)
        img_np[y1:y2, x1:x2] = img_np[y1:y2, x1:x2] * alpha + color * (1 - alpha)
    img = Image.fromarray(img_np)
    st.image(img)
    graph_embedding_space(all_embeddings_np, reduction_type=None, colors=np.array(embedding_colors))

def bbox_select_heatmap_view_component(asset_id):
    if "pp_selected_coords" not in st.session_state:
        st.session_state["pp_selected_coords"] = None
    
    img = load_immich_original(asset_id)
    if st.session_state["pp_selected_coords"] is None:
        new_coords = streamlit_image_coordinates(img, use_column_width="always")
        if new_coords is not None:
            st.session_state["pp_selected_coords"] = new_coords
            st.rerun()
            return
    else:
        reset_button_clicked = st.button("Reset")
        if reset_button_clicked:
            st.session_state["pp_selected_coords"] = None
            st.rerun()
            return
        alpha = st.slider("Alpha", 0.0, 1.0, 0.25)

        # Find the bbox cooresponding to the selected coords
        with st.spinner("Computing DINO embeddings"):
            bbox_to_embedding = get_dino_embeddings(asset_id, img)
        selected_x = st.session_state["pp_selected_coords"]["x"]
        selected_y = st.session_state["pp_selected_coords"]["y"]
        selection_img_width = st.session_state["pp_selected_coords"]["width"]
        selection_img_height = st.session_state["pp_selected_coords"]["height"]
        # Scale the selection to the image size
        selected_x = selected_x * img.width / selection_img_width
        selected_y = selected_y * img.height / selection_img_height

        selected_bbox = None
        for bbox, embedding in bbox_to_embedding.items():
            x1, y1, x2, y2 = bbox
            if x1 <= selected_x <= x2 and y1 <= selected_y <= y2:
                selected_bbox = bbox
        if selected_bbox is None:
            st.warning("No bbox selected.")
            return
        selected_embedding = bbox_to_embedding[selected_bbox].cpu().numpy()
        img_np = np.array(img)
        similar_color = np.array([0, 255, 0])
        similarity_map = {}
        for bbox, box_embedding in bbox_to_embedding.items():
            # Compute the cosine similarity between the selected embedding and the box embedding
            box_embedding_np = box_embedding.cpu().numpy()
            similarity = np.dot(selected_embedding, box_embedding_np) / (np.linalg.norm(selected_embedding) * np.linalg.norm(box_embedding_np))
            # Assert that similarity to self is 1
            if bbox == selected_bbox:
                assert np.isclose(similarity, 1), f"Similarity to self should be 1, but is {similarity}"
            # Project into range [0, 1]
            similarity = (similarity + 1) / 2
            similarity_map[bbox] = similarity
        min_similarity = min(similarity_map.values())
        max_similarity = max(similarity_map.values())
        intensities = []
        embedding_colors = []
        for bbox, similarity in similarity_map.items():
            x1, y1, x2, y2 = bbox
            intensity = (similarity - min_similarity) / (max_similarity - min_similarity)
            intensities.append(intensity)
            if bbox == selected_bbox:
                img_np[y1:y2, x1:x2] = [255, 0, 0]
            else:
                img_np[y1:y2, x1:x2] = img_np[y1:y2, x1:x2] * alpha + (similar_color * intensity * (1 - alpha)).astype(np.uint8)
            embedding_colors.append(similar_color * intensity)
        img = Image.fromarray(img_np)
        st.image(img)

        all_embeddings = [t.cpu().numpy() for t in bbox_to_embedding.values()]
        all_embeddings = np.array(all_embeddings)
        graph_embedding_space(all_embeddings, reduction_type=None, colors=np.array(embedding_colors))

        # Plot histogram of intensities
        fig, ax = plt.subplots()
        ax.hist(intensities, bins=50)
        ax.set_title("Intensity Histogram") 
        ax.set_xlabel("Intensity")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

        # st.write(st.session_state["pp_selected_coords"])
        # st.write({ "true_width": img.width, "true_height": img.height })
        
    


def preview_page():
   # Page Guard
    if st.session_state["current_page"] != "preview":
        st.session_state["current_page"] = "preview"
        st.session_state["selected_segment_index"] = 0
        print("Switched to preview page")

    if "pp_preview_type" not in st.session_state:
      st.session_state["pp_preview_type"] = "pca"

    asset_id = st.session_state["selected_asset_id"]
    if not asset_id:
        st.warning("No image selected.")
        st.switch_page(st.session_state["pages"]["overview"])
        return

    # Back button in top left
    back_clicked = st.button("Back")
    if back_clicked:
        st.session_state["selected_asset_id"] = None
        st.switch_page(st.session_state["pages"]["overview"])
        return

    # Selector for preview type
    preview_type = st.selectbox("Preview Type", ["None", "Segmentation", "Instance PCA", "Global PCA", "Clustering", "BBox Select Heatmap"], index=None)
    st.session_state["pp_preview_type"] = preview_type.lower() if preview_type else "none"

    if st.session_state["pp_preview_type"] == "none":
        # Then we just display the image
        img = load_immich_original(asset_id)
        st.image(img)
    elif st.session_state["pp_preview_type"] == "segmentation":
        segmentation_view_component(asset_id)
    elif st.session_state["pp_preview_type"] == "instance pca":
        instance_pca_view_component(asset_id)
    elif st.session_state["pp_preview_type"] == "global pca":
        global_pca_view_component(asset_id)
    elif st.session_state["pp_preview_type"] == "clustering":
        clustering_view_component(asset_id)
    elif st.session_state["pp_preview_type"] == "bbox select heatmap":
        bbox_select_heatmap_view_component(asset_id)
    else:
        st.error(f"Unknown preview type: {st.session_state['pp_preview_type']}")
"""
This GUI is used to label the instances that SAM has detected in our image dataset efficiently. Instead of just iterating through
every image and asking for the label of every segmented instance in every image, we try to auto-label where we can and suggest the best
potential labels for each instance when auto-labelling is not possible.

We progressively load images and their segmentation maps, match the segmentation maps to DINO patches, and use the DINO embeddings to
attempt to auto-label the instances. When this is not possible, we instead rank the potential labels by their cosine similarity to the
average embedding of the instances we have labelled so far. The user can then select the label or add a new label.

We perform labelling using a streamlit app so that we can run the models on a remote computer and label on a local computer.

Q: Do we use averaged embeddings with something like a LR for this so that we can keep embeddings in memory or do we use an attention model and need to keep the patch embeddings?
If we choose the latter, how do we handle loading the embeddings we need to train the models?
I think we just go with the former for now and see how well it works. If it doesn't work well, we can switch to the latter.

Q: How do we choose the negatives for the LR?
Just use the average embeddings for every other labelled instance not part of the class and use the balanced option in sklearn.

Q: What is the actual logic for auto-labelling?
Maybe if we have one model that has high confidence positive and every other model is below medium confidence, we auto-label it?
What about the start when we don't have many labels?

Q: What is our strategy for suggesting the next instance to label?
The problem is that we have multiple models and types of models interracting so there is no "just choose highly uncertain ones".
Like at the beginning when we have very few labels, perhaps the best strategy is to choose new embeddings that have high cosine sim to those
we have labelled so that we can collect large enough datasets to train our identitifaciton models.
Once we have some models then we can also introduce the objective of choosing embeddings that are most uncertain. But here uncertain must mean
something like "no model is highly confident that this is the right class and at least one model is near the decision boundary".
Not sure yet of the full strategy.

Q: What about one-off or background people?
I think we should have some default categories that are not unique to an individual. Like "Unknown Person", "Unknown Animal".
We can also have a "Incorrect" category for SAM segments that are not actually entities.

We have two major phases that we swap between
1. Instance labelling - Here we present an image to the user with the entity in question outlined and ask for the label.
2. Batch labelling - Here we present the user with a large number of instances that we are confident belong to a single entity and ask the user to select the incorrect ones.
   In this step we also crop the image to just the region that contains the entity to make recognizing the entity easier.

**Instance Labelling Phase:**
UI: Image in center of screen with the segmented instance outlined in red. Below is buttons with the top 5 most likely labels as well as a dropdown with all labels.
Additionally there is a text box for entering a new label. If any of the buttons is clicked, a dropdown option is clicked, or the add new label button is clicked,
we assign the label and move to the next instance.
To select the next instance, we pass all the unlabeled averaged embeddings through all of our models as well as taking cosine similarity to the averaged embeddings
of labeled instances. If we have instances that have ~=50% certainty for some label we select that one. Otherwise we select the instance that has highest cosine similarity
to the average embeddings of a labeled instance, biasing toward identities with few instances so we can build up a dataset for them.
Note that we ignore the labels "Unknown Person", "Unknown Animal", and "Incorrect" when selecting the next instance as these are not real clusters.

**Batch Labelling Phase:**
When we run our models over all the unlabeled instances, we also select out samples that have high probability of belonging to a single identity.
If for any identity there are > 10 instances that we are confident belong to that identity, we transition to batch labelling for that identity.
We crop down to the identity in each image and present a grid of images to the user. The user selects the images that do not belong to the identity
and we add the rest to the labelled dataset.
"""

import sys
from pathlib import Path
import streamlit as st
from PIL import Image
import numpy as np
from sklearn.decomposition import PCA

from dino_reid.data import ReIdTrainingConfig, SAM3Segmentation, SAM3SegmentationInstance, InstanceLabelStore, InstanceAverageEmbeddingCache
from dino_reid.streamlit.components.thumbnail_grid import thumbnail_grid
from dino_reid.dino_sam_match import match_segmentation_to_dino
from dino_reid.streamlit.utils.resources import immich_harness, load_segmentation, dino_harness
from dino_reid.streamlit.utils.immich import load_immich_original
from dino_reid.sam3_lib import visualize_segmentation
from dino_reid.streamlit.instance_labeller_pages.preview_page import preview_page
from dino_reid.streamlit.instance_labeller_pages.label_instance_page import label_instance_page
from dino_reid.streamlit.components.immich_image_selector import immich_image_selector
      
      
      

def initialize_session_state():
   if "initialized" in st.session_state:
      return
   args = sys.argv[1:]
   experiment_dir = Path(args[0])
   assert experiment_dir.exists(), f"Experiment directory {experiment_dir} does not exist"
   experiment_config_path = experiment_dir / "experiment_configuration.yaml"
   assert experiment_config_path.exists(), f"Experiment configuration file {experiment_config_path} does not exist"
   device = args[1]
   port_str = args[2]
   print(f"Experiment directory: {experiment_dir}")
   print(f"Device: {device}")
   print(f"Port: {port_str}")
   experiment_config = ReIdTrainingConfig.load(experiment_config_path)

   label_store_path = experiment_dir / "instance_label_store.joblib"
   if label_store_path.exists():
      label_store = InstanceLabelStore.load(label_store_path)
      assert label_store.gets_label == experiment_config.gets_label, "Label store and experiment config do not match"
   else:
      label_store = InstanceLabelStore(experiment_config.gets_label)

   instance_average_embedding_cache_path = experiment_dir / "instance_average_embedding_cache.joblib"
   if instance_average_embedding_cache_path.exists():
      instance_average_embedding_cache = InstanceAverageEmbeddingCache.load(instance_average_embedding_cache_path)
   else:
      instance_average_embedding_cache = InstanceAverageEmbeddingCache()
   

   segmentations_dir = experiment_dir / "segmentations"
   assert segmentations_dir.exists(), f"Segmentations directory {segmentations_dir} does not exist. Please run segment_all_assets before running this script."

   initial_state = {
      "experiment_dir": experiment_dir,
      "device": device,
      "port": int(port_str),

      "experiment_config": experiment_config,
      
      "segmentations_dir": segmentations_dir,

      "label_store": label_store,
      "label_store_path": label_store_path,

      "instance_average_embedding_cache": instance_average_embedding_cache,
      "instance_average_embedding_cache_path": instance_average_embedding_cache_path,

      "current_page": None,
      "selected_asset_id": None,

      "pages": {
         "overview": p_overview_page,
         "preview": p_preview_page
      }
   }
   print(initial_state)
   for key, val in initial_state.items():
      if key not in st.session_state:
         st.session_state[key] = val
   st.session_state["initialized"] = True

def overview_page():
   # Page Guard
   if st.session_state["current_page"] != "overview":
      st.session_state["current_page"] = "overview"
      print("Switched to overview page")
   
   selected_asset_id = immich_image_selector(num_cols=4, page_size=12)

   # assets = immich_harness().iterate_assets(imgs_only=True)
   # selected_asset_id = thumbnail_grid(assets, None, num_cols=4, page_size=12)
   if selected_asset_id:
      st.session_state["selected_asset_id"] = selected_asset_id
      st.switch_page(p_preview_page)

p_overview_page = st.Page(overview_page, title="Overview", url_path="/overview")
p_preview_page = st.Page(preview_page, title="Preview", url_path="/preview")
p_label_instance_page = st.Page(label_instance_page, title="Label Instance", url_path="/label_instance")

if __name__ == "__main__":
   initialize_session_state()
   pages = [p_overview_page, p_preview_page, p_label_instance_page]
   pg = st.navigation(pages)
   pg.run()

   
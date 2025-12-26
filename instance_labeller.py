"""
This script is used to label the instances that SAM has detected in our image dataset efficiently. Instead of just iterating through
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
"""

from dataclasses import dataclass

@dataclass
class LabellerConfig:
    # We load images until the number of unlabelled instances we have is at least this number
    instance_queue_size: int = 1000
    medium_confidence_threshold: float = 0.5
    high_confidence_threshold: float = 0.9

def main():
    config = LabellerConfig()
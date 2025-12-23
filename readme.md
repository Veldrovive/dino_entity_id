# Entity Identification

## Outline
This project is a improvement on the existing person identification features in the immich project.
immich uses a face detection model and clustering to automatically identify people in images.
We want to build a system that is more general and can identify entities like cats or find people even when their face is not visible.

To do this, we will leverage the incredibly powerful DINOv3 model which in initial testing is able to differentiate cats with high accuracy just using the pooled global embedding.

This project will implement a much more powerful version of this system that uses active learning to produce a semantic segmentation head that can identify specific entities that occur in many images.


## General Idea
Pretrained semantic segmentation head to identify types of entities (person, cat, dog).
Manually label selection of entities of interest.

Either fine-tune head to identify the specific entities (initialize with new head same as entity head then fine tune to only recognize specific entity and reject others of the same class)

or

Extract patch embeddings that overlap with entity and train to identify the specific entity and reject everything else.

Use the model to try to find other instances of the entity in the dataset and allow user to manually label. Or actually we should use good active learning principles and find images where the model is most uncertain and ask the user to label those. Hope that the model at the end is able to identify the entity with high confidence even in images where the subject is almost occluded or turned away from the camera.


In the future we want to do some deep metric learning to avoid the need for much manual labeling. We take the DINOv3 features for each segmented instance and use InfoNCE or CircleLoss or ArcFace to learn to identify when two features correspond to the same entity. We can then use this downstream in clustering to group the entities better than just using something like knn with a distance threshold in the DINOv3 feature space directly.


## Fleshed out idea
**Stage 1: Instance Segmentation**
Take the image and segment into instances of entities with rough labels like "Cat", "Person", "Dog", "Other".
Extract the patch embeddings that overlap with each segmented instance.
We can then save segmentation masks and patch embeddings as a dataset.
Best to use SAMv3 for this and specify the classes we are interested in.
For using SAMv3 with MPS: https://github.com/facebookresearch/sam3/issues/164


**Stage 2: Labeling**
This is either the final step if we will directly use the models used during active learning for reID or it is the first step if we will use deep metric learning to learn to identify when two features correspond to the same entity.

In any case, this step involves iterating through the dataset, assigning names to each instance, and training models to recognize the entities. We then iteratively ask the user to label the most uncertain instances and update the models until we are confident about every entity in the dataset. For entities with very small numbers of instances, we don't bother training a model and demand that they are just manually labeled. Each model is one-class retrieval model that outputs the probability of the segmented instance being one of the entities. For instances where this is low for every entity, we further use knn in DINOv3 feature space (or a dimensionality reduced version using UMAP) to rank the most likely entities before asking the user to choose the correct one or enter a new name.

If we are using the models directly for reID, we are now done. After everything is labeled, we retrain a final set of models to be used for reID and exit.

**Stage 3: Deep Metric Learning**
Using the labeled dataset from the previous step, if we have enough unique entities, we can train a deep learning project head to produce embeddings with a more meaningful distance metric. The goal is to make knn clustering with a specific threshold distance for "no class" perform well.


## Notes
After implementing stage 1 I am realizing that SAM3 is incredibly heavy. I can't really run it anywhere consistently. Therefore I think the best option would be the try to use SAM3 as a teacher model and try to rely as much as possible on DINOv3. I can run SAMv3 over my entire dataset once to extract all the entities as I can run it on my large GPU that I don't have consistent access to. Then I can proceed to step 2 like normal as that is not computationally expensive. I will end up with entity labels for each pixel in every image which I can then convert to the patch space DINO uses by checking which patch overlaps with the pixels in each entity. This gives me the entity labels for each patch in every image which I can use for the downstream training. In addition to the prior thoughts on reID using contrastive methods, this means also using DINO for instance segmentation. I am not sure how possible this will be, but the idea is basically another layer of contrastive learning. This time we are trying to group patches into clusters based on whether they belong to the same entity. Here the positives are patch embeddings from within the same image and entity and negatives are any other entity, but hard negatives will come from the same image but another entity. It is a simpler model because there is no pooling. We also need some way to segment out entities from the background, but that should be pretty easy with a simple classifier. Once we have those two components, we segment the entities, pass their patch embeddings through the projection head, and cluster the embeddings it produces. This gives us the instances segmented from each other. Then this gets passed on to the reID projection head which has been trained to take in a pool of embeddings from the instance of the entity and produce an embedding that is useful for clustering between different instances of the same entity. I am thinking about using a simple attention based model where each patch embedding is fed into the same MLP that ends in a softmax over all the patches. We then multiply each patch by the value it receives after the softmax and sum them then pass that through an MLP that projects into the contrastive space. This allows the model to focus on the patches that are most salient for identifying the entity and allows us to inspect what the model is actually doing. I would hope to see it focusing more on the face and not so much on clothes. But perhaps clothes are useful as people have differnet styles and sometimes the face is not visible. Who knows.

Note on note: Now that I'm thinking about it, once I have the ground truth from SAM it makes much more sense to then train a head on top of DINO to do actual instance segmentation instead of trying the contrastive stuff. No reason to reinvent the wheel.
https://discuss.huggingface.co/t/train-instance-segmentation-model-with-dinov3-backbone/170711/2
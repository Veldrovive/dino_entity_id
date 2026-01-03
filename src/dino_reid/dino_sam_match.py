from dino_reid.dino_lib import BboxEmbeddingMap
from dino_reid.data import SAM3Segmentation, DinoSegmentation, DinoSegmentationInstance
import torch
import numpy as np

def match_segmentation_to_dino(
    bbox_to_embedding: BboxEmbeddingMap,
    segmentation: SAM3Segmentation
) -> DinoSegmentation:
    instances: list[DinoSegmentationInstance] = []
    for instance_idx in range(len(segmentation.instances)):
        sam_instance = segmentation.instances[instance_idx]
        
        instance_prompt = sam_instance.prompt
        instance_mask = sam_instance.mask
        instance_score = sam_instance.score
        instance_box = sam_instance.box

        dino_bboxes: list[tuple[int, int, int, int]] = []
        dino_embeddings: list[torch.Tensor] = []
        dino_overlaps: list[float] = []
        for bbox, embedding in bbox_to_embedding.items():
            x1, y1, x2, y2 = bbox
            mask_within_bbox = instance_mask[y1:y2, x1:x2]
            prop_covered: float = np.sum(mask_within_bbox) / mask_within_bbox.size
            if prop_covered > 0:
                # Then this bbox overlaps with the instance mask
                dino_bboxes.append(bbox)
                dino_embeddings.append(embedding)
                dino_overlaps.append(prop_covered)
        
        assert len(dino_bboxes) > 0, "No DINO embeddings found for instance"
        instances.append(DinoSegmentationInstance(
            prompt=instance_prompt,
            score=instance_score,
            box=instance_box,
            bboxs=dino_bboxes,
            embeddings=dino_embeddings,
            overlaps=dino_overlaps
        ))
    
    return DinoSegmentation(
        original_height=segmentation.original_height,
        original_width=segmentation.original_width,
        instances=instances
    )
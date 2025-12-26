"""
Loads the detected SAM masks and finds the corresponding DINO patches.
Saves a new dataset that maps from the SAM mask id (image_path, mask_index) to the DINO embeddings.
We will see how large the dataset is and if it takes up too much space we will move to computing the DINO embeddings on the fly.

Each file is about 20mb on average. That's probably too much. This computer has a shit ton of ram so just processing on the fly is probably fine.
As long as we start batching. Things are really inefficient right now because I refuse to batch anything.

Something is wrong with /x/home/adempst/projects/dino_entity_id/immich_dataset/2015-06-30_12-23-23_ee2161ab-1335-4a8f-9932-f91270aa6d9d.npz
"""

from immich_lib import get_image_bytes
from dino_lib import DinoV3FeatureExtractor
from pathlib import Path
import pickle
import numpy as np
import io
from PIL import Image
import pickle

feature_extractor = DinoV3FeatureExtractor()

def match_sam_to_dino(sam_npz_path: Path):
    assert sam_npz_path.exists(), f"SAM npz path {sam_npz_path} does not exist"

    # The format of the SAM PKL path is "YYYY-MM-DD_HH-MM-SS_image_id.npz"
    # We need to extract the image id to find the image bytes
    image_id = sam_npz_path.stem[len("YYYY-MM-DD_HH-MM-SS_"):]
    image_bytes = get_image_bytes(image_id)
    if image_bytes is None:
        print(f"Image {image_id} not found")
        return
    image = Image.open(io.BytesIO(image_bytes))
    image = image.convert("RGB")

    _, bbox_to_embedding = feature_extractor.get_pixel_to_embedding_map(image)

    # Load the SAM PKL file
    sam_npz = np.load(sam_npz_path, allow_pickle=True)
    print(f" File has {sum([len(mask_data.item()["masks"]) for mask_data in sam_npz.values()])} masks")

    instances = []  # List of instances each containing {mask prompt, mask, score, list[tuple[dino_embedding, prop coverage]]}
    for mask_prompt, mask_data in sam_npz.items():
        mask_data = mask_data.item()
        assert image.height == mask_data["original_height"]
        assert image.width == mask_data["original_width"]

        for mask, score in zip(mask_data["masks"], mask_data["scores"]):
            mask = mask[0]
            dino_embeddings = []
            for dino_bbox, embedding in bbox_to_embedding.items():
                x1, y1, x2, y2 = dino_bbox
                mask_within_bbox = mask[y1:y2, x1:x2]
                prop_covered = np.sum(mask_within_bbox) / mask_within_bbox.size
                if prop_covered > 0:
                    dino_embeddings.append((embedding.cpu().float().numpy(), prop_covered))
            assert len(dino_embeddings) > 0, "No DINO embeddings found for mask"
            print(f"  Found {len(dino_embeddings)} DINO embeddings for mask {mask_prompt}")
            instances.append({
                "image_id": image_id,
                "img_height": image.height,
                "img_width": image.width,
                "mask_prompt": mask_prompt,
                "mask": mask,
                "score": score,
                "dino_embeddings": dino_embeddings
            })

    return instances
    

def main():
    sam_pkl_dir = Path(__file__).parent / "immich_dataset"
    assert sam_pkl_dir.exists(), "SAM PKL directory does not exist"
    out_dir = Path(__file__).parent / "dino_sam_dataset"
    out_dir.mkdir(exist_ok=True)

    for sam_pkl_path in sam_pkl_dir.iterdir():
        if not sam_pkl_path.is_file():
            continue
        out_path = out_dir / f"{sam_pkl_path.stem}_dino_sam.pkl"
        if out_path.exists():
            print(f"Skipping {sam_pkl_path} because {out_path} already exists")
            continue
        print(f"Processing {sam_pkl_path}")
        instances = match_sam_to_dino(sam_pkl_path)
        with open(out_path, "wb") as f:
            pickle.dump(instances, f)


        

if __name__ == "__main__":
    main()
    
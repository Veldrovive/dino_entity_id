

from immich_lib import iterate_assets, get_image_bytes
from sam3_lib import segment_image
import pickle

if __name__ == "__main__":
    import json
    from pathlib import Path

    prompts = ["person", "cat", "dog"]

    dataset_path = Path(__file__).parent / "immich_dataset"
    dataset_path.mkdir(exist_ok=True)

    for i, asset in enumerate(iterate_assets(imgs_only=True)):
        img_id = asset.id
        output_file = dataset_path / f"{img_id}.pkl"
        if output_file.exists():
            print(f"Skipping {img_id} because it already exists")
            continue
        viz_dir = dataset_path / f"{img_id}_viz"
        print(f"Processing {img_id}")
        img_bytes = get_image_bytes(asset.id)
        outputs = segment_image(img_bytes, prompts=prompts, viz_dir=viz_dir)
        with open(output_file, "wb") as f:
            pickle.dump(outputs, f)
        
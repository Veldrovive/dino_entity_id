from dino_reid.data import SAM3Segmentation
from datetime import datetime
import typer
from typing import Annotated, TypedDict
import dotenv
dotenv.load_dotenv()
from pathlib import Path
import re
from tqdm import tqdm
import json
import io
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
app = typer.Typer()
import subprocess

from dino_reid.data import ReIdTrainingConfig, InstanceAverageEmbeddingCache
from dino_reid.immich_lib import ImmichHarness
from dino_reid.sam3_lib import SAM3Harness, visualize_segmentation
from dino_reid.dino_lib import DinoHarness
from dino_reid.dino_sam_match import match_segmentation_to_dino

DEFAULT_SEGMENTATION_CLASSES = ["person", "dog", "cat", "head"]#, "face"]

@app.command()
def count_assets() -> dict[str, int]:
    """
    Test command to count assets that appear in the immich database
    """
    immich = ImmichHarness()
    print(f"Counting the assets in the immich database at url {immich.api_url}")
    type_counts = {}
    for asset in immich.iterate_assets():
        type_counts[asset.type] = type_counts.get(asset.type, 0) + 1
    for asset_type, count in type_counts.items():
        print(f"  {asset_type}: {count}")

    return type_counts

@app.command()
def segment_asset(
    asset_id: str,  # Can be the id itself or the url of the asset. For example https://photos.aidandevelops.com/search/photos/7abdde36-bb77-48c6-9123-9f31525f1200?query=%7B%22query%22:%22cat%22%7D
    out_path: Path,
    device: Annotated[str, typer.Argument()] = "cuda:0",
    classes: Annotated[list[str], typer.Option()] = DEFAULT_SEGMENTATION_CLASSES,
    viz_prompt: Annotated[str | None, typer.Option()] = None,
    font_size: Annotated[int | None, typer.Option()] = None,
    confidence_threshold: Annotated[float, typer.Option()] = 0.5
) -> tuple[Image.Image, SAM3Segmentation]:
    if asset_id.startswith("http"):
        regex_pattern = r"/photos/([a-fA-F0-9-]{36})"
        match = re.search(regex_pattern, asset_id)
        if match:
            asset_id = match.group(1)
    print(f"Segmenting {asset_id} with classes {classes} on device {device}")

    print(f"Downloading image {asset_id}")
    immich = ImmichHarness()
    img_bytes = immich.get_image_bytes(asset_id)
    
    print(f"Segmenting image {asset_id}")
    sam3 = SAM3Harness(device=device, confidence_threshold=confidence_threshold)
    segmentation = sam3.segment_image(img_bytes, classes)
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving segmentation to {out_path}")
    segmentation_vis = visualize_segmentation(segmentation, img_bytes, out_path, prompt_filter=viz_prompt, font_size=font_size)

    return segmentation_vis, segmentation

@app.command()
def viz_dino_pca(
    asset_id: str,  # Can be the id itself or the url of the asset. For example https://photos.aidandevelops.com/search/photos/7abdde36-bb77-48c6-9123-9f31525f1200?query=%7B%22query%22:%22cat%22%7D
    out_path: Path,
    alpha: Annotated[float, typer.Option()] = 0.5,
    device: Annotated[str, typer.Option()] = "cuda:0",
    checkpoint: Annotated[str, typer.Option()] = "facebook/dinov3-vits16-pretrain-lvd1689m",
    side_len: Annotated[int, typer.Option()] = 1024,
) -> Image.Image:
    from sklearn.decomposition import PCA

    if asset_id.startswith("http"):
        regex_pattern = r"/photos/([a-fA-F0-9-]{36})"
        match = re.search(regex_pattern, asset_id)
        if match:
            asset_id = match.group(1)
    
    immich = ImmichHarness()
    img_bytes = immich.get_image_bytes(asset_id)
    img = Image.open(io.BytesIO(img_bytes))

    dino = DinoHarness(device=device, checkpoint=checkpoint, max_side_len=side_len)
    bbox_to_embedding = dino.get_bbox_to_embedding_map([img])[0]
    
    all_embeddings = np.array([t.cpu().numpy() for t in bbox_to_embedding.values()])
    reducer = PCA(n_components=3)
    features = reducer.fit_transform(all_embeddings)

    m_min = features.min(axis=0)
    m_max = features.max(axis=0)
    features = (features - m_min) / (m_max - m_min)

    canvas = np.zeros((img.height, img.width, 3), dtype=np.float32)
    for i, (bbox, _) in enumerate(bbox_to_embedding.items()):
        x1, y1, x2, y2 = bbox
        feature = features[i]  # Get the dimensionality reduced feature vector
        color = tuple(feature)
        canvas[y1:y2, x1:x2] = color

    original_np = np.array(img) / 255.0
    blended = (1 - alpha) * original_np + alpha * canvas

    original_np_int = (original_np * 255).astype(np.uint8)
    features_int = (canvas * 255).astype(np.uint8)
    blended_int = (blended * 255).astype(np.uint8)

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(original_np_int)
    plt.axis("off")
    
    plt.subplot(1, 3, 2)
    plt.title("Features")
    plt.imshow(features_int)
    plt.axis("off")
    
    plt.subplot(1, 3, 3)
    plt.title("Blended")
    plt.imshow(blended_int)
    plt.axis("off")
    
    plt.savefig(out_path)
    plt.close()

    features_img = Image.fromarray(features_int)
    return features_img

@app.command()
def viz_segmented_dino_pca(
    asset_id: str,
    out_path: Path,
    alpha: Annotated[float, typer.Option()] = 0.5,
    device: Annotated[str, typer.Option()] = "cuda:0",
    checkpoint: Annotated[str, typer.Option()] = "facebook/dinov3-vits16-pretrain-lvd1689m",
    classes: Annotated[list[str], typer.Option()] = DEFAULT_SEGMENTATION_CLASSES,
    require_total_overlap: Annotated[bool, typer.Option()] = False,
    side_len: Annotated[int, typer.Option()] = 1024,
):
    """
    Similar to previous except that we first use SAM to segment the image and then apply PCA to each instance's DINO embeddings instead of doing it globally.
    """
    from sklearn.decomposition import PCA

    if asset_id.startswith("http"):
        regex_pattern = r"/photos/([a-fA-F0-9-]{36})"
        match = re.search(regex_pattern, asset_id)
        if match:
            asset_id = match.group(1)
    
    immich = ImmichHarness()
    img_bytes = immich.get_image_bytes(asset_id)
    img = Image.open(io.BytesIO(img_bytes))

    # Get the segmentation using SAM
    sam3 = SAM3Harness(device=device)
    segmentation = sam3.segment_image(img_bytes, classes)

    # Get the DINO embeddings for each instance
    dino = DinoHarness(device=device, checkpoint=checkpoint, max_side_len=side_len)
    bbox_to_embedding = dino.get_bbox_to_embedding_map([img])[0]

    dino_segmentation = match_segmentation_to_dino(bbox_to_embedding, segmentation)

    # Now it's about the same as before except that we iterate over the instances before computing the PCA
    canvas = np.zeros((img.height, img.width, 3), dtype=np.float32)
    for instance in dino_segmentation.instances:
        bboxes = instance.bboxs
        embeddings = instance.embeddings
        overlaps = instance.overlaps

        if require_total_overlap:
            # Then we filter the embeddings to only include those with overlap ~= 1
            embeddings = [e for e, o in zip(embeddings, overlaps) if np.isclose(o, 1)]
            bboxes = [b for b, o in zip(bboxes, overlaps) if np.isclose(o, 1)]
            if len(embeddings) < 3:
                continue

        all_embeddings = np.array([t.cpu().numpy() for t in embeddings])
        reducer = PCA(n_components=3)
        features = reducer.fit_transform(all_embeddings)

        m_min = features.min(axis=0)
        m_max = features.max(axis=0)
        features = (features - m_min) / (m_max - m_min)

        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            feature = features[i]  # Get the dimensionality reduced feature vector
            color = tuple(feature)
            canvas[y1:y2, x1:x2] = color

    original_np = np.array(img) / 255.0
    blended = (1 - alpha) * original_np + alpha * canvas

    original_np_int = (original_np * 255).astype(np.uint8)
    features_int = (canvas * 255).astype(np.uint8)
    blended_int = (blended * 255).astype(np.uint8)

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(original_np_int)
    plt.axis("off")
    
    plt.subplot(1, 3, 2)
    plt.title("Features")
    plt.imshow(features_int)
    plt.axis("off")
    
    plt.subplot(1, 3, 3)
    plt.title("Blended")
    plt.imshow(blended_int)
    plt.axis("off")
    
    plt.savefig(out_path)
    plt.close()

    features_img = Image.fromarray(features_int)
    return features_img


    
    

@app.command()
def init_experiment(
    experiment_name: str,
    experiment_path: Annotated[Path, typer.Argument()] = Path("./experiments"),
):
    experiment_path = experiment_path / experiment_name
    experiment_path.mkdir(parents=True, exist_ok=True)

    experiment_configuration = ReIdTrainingConfig(
        experiment_name=experiment_name
    )
    experiment_configuration.save(experiment_path / "experiment_configuration.yaml")
    
@app.command()
def segment_all_assets(
    experiment_dir: Annotated[Path, typer.Argument()] = Path("./"),
    device: Annotated[str, typer.Argument()] = "cuda:0",
):
    experiment_configuration_path = experiment_dir / "experiment_configuration.yaml"
    if not experiment_configuration_path.exists():
        raise ValueError(f"Experiment configuration not found at {experiment_configuration_path}. Please run `initialize_experiment` first.")
    exp_conf = ReIdTrainingConfig.load(experiment_configuration_path)
    print(f"Segmenting {exp_conf.experiment_name} with classes {exp_conf.segmentation_classes} on device {device}")

    segmentations_dir = experiment_dir / "segmentations"
    segmentations_dir.mkdir(parents=True, exist_ok=True)
    segmentation_visualizations_dir = experiment_dir / "segmentation_visualizations"
    segmentation_visualizations_dir.mkdir(parents=True, exist_ok=True)

    segmentation_run_log_path = experiment_dir / "segmentation_run_log.json"
    if segmentation_run_log_path.exists():
        with segmentation_run_log_path.open("r") as f:
            segmentation_run_log = json.load(f)
    else:
        segmentation_run_log = {
            "asset_data": { }  # empty: bool, instance_counts: dict[prompt, int]
        }

    immich = ImmichHarness()
    print("Loading SAM3")
    sam3 = SAM3Harness(device=device, confidence_threshold=exp_conf.segmentation_confidence_threshold)
    print("SAM3 loaded")

    # Count the total assets so that we can make a progress bar
    total_assets = len(list(immich.iterate_assets(imgs_only=True)))
    print(f"Found {total_assets} assets")
    
    progress_bar = tqdm(total=total_assets)
    total_processed = 0
    total_skipped = 0
    total_existed = 0
    for asset in immich.iterate_assets(imgs_only=True):
        # Update the progress bar description to show the number of processed assets
        progress_bar.set_description(f"Processed {total_processed} assets, skipped {total_skipped}, existed {total_existed}")

        asset_id = asset.id
        timestamp = datetime.fromisoformat(asset.file_created_at).astimezone().strftime("%Y-%m-%d_%H-%M-%S")
        segmentation_file_path = segmentations_dir / f"segmentation_{timestamp}_{asset_id}.joblib"
        if asset_id in segmentation_run_log["asset_data"]:
            total_existed += 1
            progress_bar.update(1)
            continue
        assert not segmentation_file_path.exists(), f"Segmentation file {segmentation_file_path} already exists"

        img_bytes = immich.get_image_bytes(asset_id)
        segmentation = sam3.segment_image(img_bytes, exp_conf.segmentation_classes)
        if len(segmentation.instances) == 0:
            segmentation_run_log["asset_data"][asset_id] = { "empty": True }
            total_skipped += 1
        else:
            segmentation_run_log["asset_data"][asset_id] = { "empty": False, "instance_counts": { } }
            for instance in segmentation.instances:
                segmentation_run_log["asset_data"][asset_id]["instance_counts"][instance.prompt] = segmentation_run_log["asset_data"][asset_id]["instance_counts"].get(instance.prompt, 0) + 1
            segmentation.save(segmentation_file_path)
            if exp_conf.segmentation_visualize:
                visualize_segmentation(segmentation, img_bytes, segmentation_visualizations_dir / f"segmentation_{timestamp}_{asset_id}.png", max_dimension=exp_conf.segmentation_viz_size)
            total_processed += 1
        progress_bar.update(1)

        with segmentation_run_log_path.open("w") as f:
            json.dump(segmentation_run_log, f, indent=2)
    progress_bar.close()
    print(f"Processed {total_processed} assets, skipped {total_skipped}, existed {total_existed}")

@app.command()
def produce_instance_average_embeddings(
    experiment_dir: Annotated[Path, typer.Argument()] = Path("./"),
    device: Annotated[str, typer.Argument()] = "cuda:0",
):
    print(f"Producing average embeddings for each instance in assets that have segmentations")
    config_path = experiment_dir / "experiment_configuration.yaml"
    assert config_path.exists(), f"Experiment config file {config_path} does not exist"
    experiment_config = ReIdTrainingConfig.load(config_path)

    segmentations_dir = experiment_dir / "segmentations"
    assert segmentations_dir.exists(), f"Segmentations directory {segmentations_dir} does not exist. Please run `segment_all_assets` first."

    instance_average_embedding_cache_path = experiment_dir / "instance_average_embeddings.joblib"
    if instance_average_embedding_cache_path.exists():
        print(f"Loading existing instance average embeddings from {instance_average_embedding_cache_path}")
        instance_average_embedding_cache = InstanceAverageEmbeddingCache.load(instance_average_embedding_cache_path)
    else:
        print(f"Instance average embeddings file {instance_average_embedding_cache_path} does not exist, creating new cache")
        instance_average_embedding_cache = InstanceAverageEmbeddingCache()

    dino = DinoHarness(checkpoint=experiment_config.dino_checkpoint, device=device)
    immich = ImmichHarness()
    
    class AssetToProcess(TypedDict):
        asset_id: str
        segmentation_path: Path

    asset_ids_to_process: list[AssetToProcess] = []
    for segmentation_path in segmentations_dir.iterdir():
        # Example path: segmentation_2002-07-04_04-34-46_1726c8e4-e9e2-4078-a126-40eebab9f504.joblib
        if segmentation_path.is_file() and segmentation_path.name.endswith(".joblib"):
            asset_id = segmentation_path.stem.split("_")[-1]
            # Check if this is already in the instance_average_embedding_cache
            if asset_id in instance_average_embedding_cache.cache:
                continue
            asset_ids_to_process.append(AssetToProcess(asset_id=asset_id, segmentation_path=segmentation_path))

    # Process the assets in batches of experiment_config.dino_batch_size
    print(f"Found {len(asset_ids_to_process)} assets to process into average embeddings")
    for i in tqdm(range(0, len(asset_ids_to_process), experiment_config.dino_batch_size)):
        batch = asset_ids_to_process[i:i + experiment_config.dino_batch_size]
        batch_imgs = []
        for asset_to_process in batch:
            asset_id = asset_to_process["asset_id"]
            img_bytes = immich.get_image_bytes(asset_id)
            batch_imgs.append(Image.open(io.BytesIO(img_bytes)))

        bbox_to_embedding_maps = dino.get_bbox_to_embedding_map(batch_imgs)
        for asset_to_process, bbox_to_embedding_map in zip(batch, bbox_to_embedding_maps):
            asset_id = asset_to_process["asset_id"]
            asset_segmentation_path = asset_to_process["segmentation_path"]
            segmentation = SAM3Segmentation.load(asset_segmentation_path)

            dino_segmentation = match_segmentation_to_dino(bbox_to_embedding_map, segmentation)
            for segment_index, dino_instance in enumerate(dino_segmentation.instances):
                instance_embeddings = dino_instance.embeddings
                instance_embeddings_np = np.array([embedding.cpu().numpy() for embedding in instance_embeddings])
                instance_average_embedding = np.mean(instance_embeddings_np, axis=0)
                instance_average_embedding_cache.set(asset_id, segment_index, instance_average_embedding)

        instance_average_embedding_cache.save(instance_average_embedding_cache_path)

@app.command()
def dashboard(
    experiment_dir: Annotated[Path, typer.Argument()] = Path("./"),
    device: Annotated[str, typer.Argument()] = "cuda:0",
    port: Annotated[int, typer.Argument()] = 8501,
):
    from importlib.resources import files
    streamlit_app_file = files("dino_reid.streamlit").joinpath("dashboard.py")
    streamlit_app_path = Path(str(streamlit_app_file))
    assert streamlit_app_path.exists(), f"Streamlit app file {streamlit_app_path} does not exist"
    
    typer.echo(f"Running streamlit app {streamlit_app_path}")
    typer.echo(f"Experiment directory: {experiment_dir}")
    typer.echo(f"Device: {device}")
    
    cmd = [
        "streamlit", 
        "run", 
        streamlit_app_path.absolute().as_posix(), 
        "--server.port", 
        str(port),
        "--",
        "--experiment_dir", 
        str(experiment_dir),
        "--device", 
        device,
        "--port", 
        str(port),
    ]
    typer.echo(f"Running command: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        typer.echo("\nReceived keyboard interrupt, stopping streamlit.")
    finally:
        typer.echo("\nDashboard stopped.")

@app.command()
def label(
    experiment_dir: Annotated[Path, typer.Argument()] = Path("./"),
    device: Annotated[str, typer.Argument()] = "cuda:0",
    port: Annotated[int, typer.Argument()] = 8501,
):
    from importlib.resources import files
    streamlit_app_file = files("dino_reid.streamlit").joinpath("instance_labeller.py")
    streamlit_app_path = Path(str(streamlit_app_file))
    assert streamlit_app_path.exists(), f"Streamlit app file {streamlit_app_path} does not exist"

    typer.echo(f"Running streamlit app {streamlit_app_path}")
    typer.echo(f"Experiment directory: {experiment_dir}")
    typer.echo(f"Device: {device}")
    
    cmd = [
        "streamlit", 
        "run", 
        streamlit_app_path.absolute().as_posix(), 
        "--server.port", 
        str(port),
        "--",
        experiment_dir.absolute().as_posix(),
        device,
        str(port),
    ]
    typer.echo(f"Running command: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        typer.echo("\nReceived keyboard interrupt, stopping streamlit.")
    finally:
        typer.echo("\nDashboard stopped.")

@app.command()
def train_instance_segmentation(
    experiment_dir: Annotated[Path, typer.Argument()] = Path("./"),
    device: Annotated[str, typer.Argument()] = "cuda:0",
):
    print("Training instance segmentation")

def main():
    app()

if __name__ == "__main__":
    main()

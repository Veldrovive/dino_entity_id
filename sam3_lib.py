import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import draw_box_on_image, normalize_bbox, plot_results
import dotenv
import io
dotenv.load_dotenv()
from pillow_heif import register_heif_opener
register_heif_opener()
import matplotlib.pyplot as plt
from pathlib import Path

if torch.backends.mps.is_built():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda:0"
else:
    device = "cpu"
print(f"Using device: {device}")
torch.autocast(device, dtype=torch.bfloat16).__enter__()

print("Loading model...")
model = build_sam3_image_model()
model.to(device)
processor = Sam3Processor(model, confidence_threshold=0.5)
print("Model loaded.")

def segment_image(img_bytes: bytes, prompts: list[str], viz_dir: Path | None = None):
    img = Image.open(io.BytesIO(img_bytes))
    img = img.convert("RGB")
    inference_state = processor.set_image(img)
    outputs = {}
    for prompt in prompts:
        processor.reset_all_prompts(inference_state)
        out = processor.set_text_prompt(state=inference_state, prompt=prompt)
        if viz_dir is not None and out["masks"].shape[0] > 0:
            viz_dir.mkdir(exist_ok=True, parents=True)
            viz_file = viz_dir / f"{prompt}.png"
            plot_results(img, out)
            plt.savefig(viz_file)
            plt.close()
        outputs[prompt] = {
            "original_height": out["original_height"],
            "original_width": out["original_width"],
            # "masks_logits": out["masks_logits"].cpu().float().numpy(),  # Makes file sizes huge
            "masks": out["masks"].cpu().numpy(),
            "boxes": out["boxes"].cpu().float().numpy(),
            "scores": out["scores"].cpu().float().numpy(),
        }
    return outputs

if __name__ == "__main__":
    from pathlib import Path

    test_dir = Path(__file__).parent / "test"
    test_imgs_dir = test_dir / "imgs"
    assert test_imgs_dir.exists(), "Test imgs directory does not exist. Please run immich_lib.py to download test images."

    for img_path in test_imgs_dir.iterdir():
        print(f"Processing {img_path.name}")
        img_bytes = img_path.read_bytes()
        outputs = segment_image(img_bytes, ["person", "cat", "dog"], test_dir / "viz" / img_path.stem)
        for prompt, output in outputs.items():
            masks = output["masks"]
            print(f"  Number of masks for prompt {prompt}: {masks.shape[0]}")
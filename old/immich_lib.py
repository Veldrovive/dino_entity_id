import requests
from dataclasses import dataclass
import os
import dotenv
import casefy
from typing import Any
dotenv.load_dotenv()
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
IMMICH_API_KEY: str | None = os.getenv("IMMICH_API_KEY")
IMMICH_API_URL: str | None = os.getenv("IMMICH_API_URL")

retry_strategy = Retry(
    total=5,  # Total number of retries
    backoff_factor=1,  # Factor for exponential backoff (e.g., 0.5s, 1s, 2s)
    status_forcelist=[429, 500, 502, 503, 504, 530],  # HTTP status codes to retry on
    allowed_methods=["HEAD", "GET", "PUT", "DELETE", "OPTIONS", "TRACE"] # Methods to retry
)
adapter = HTTPAdapter(max_retries=retry_strategy)
session = requests.Session()
session.mount("http://", adapter)
session.mount("https://", adapter)

assert IMMICH_API_KEY is not None, "IMMICH_API_KEY is not set"
assert IMMICH_API_URL is not None, "IMMICH_API_URL is not set"

@dataclass
class Asset:
    id: str
    created_at: str
    device_asset_id: str
    owner_id: str
    device_id: str
    library_id: str
    type: str  # "IMAGE", "VIDEO", etc
    original_path: str
    original_file_name: str
    original_mime_type: str
    thumbhash: str
    file_created_at: str
    file_modified_at: str
    local_date_time: str
    updated_at: str
    is_favorite: bool
    is_archived: bool
    is_trashed: bool
    visibility: str
    duration: str
    live_photo_video_id: str
    people: list
    checksum: str
    is_offline: bool
    has_metadata: bool
    duplicate_id: str
    resized: bool

    owner: Any | None = None
    exif_info: Any | None = None
    tags: Any | None = None
    unassigned_faces: Any | None = None
    stack: Any | None = None
    


def make_immich_headers():
    return {
        "x-api-key": IMMICH_API_KEY
    }

def make_immich_url(endpoint: str):
    base_url = IMMICH_API_URL
    assert base_url is not None, "IMMICH_API_URL is not set"

    endpoint = endpoint.strip("/")
    if not base_url.endswith("/"):
        base_url += "/"
    return f"{base_url}{endpoint}"

def get_download_url(image_id: str):
    return make_immich_url(f"assets/{image_id}/original")

def iterate_assets(imgs_only: bool = False):
    """
    Yields each asset in the immich database starting from the most recent.
    Assets are at /search/metadata with the x-www-form-urlencoded body containing the page index (starting at 1)
    res.assets.items contains the assets for that page. Each member of a dict with the keys necessary to populate an Asset object.
    res.assets.nextPage contains the next page index to use as a string. When nextPage is "null", there are no more pages.
    """
    page = 1
    while True:
        res = session.post(make_immich_url("search/metadata"), data={"page": page}, headers=make_immich_headers())
        res.raise_for_status()
        assets = res.json()["assets"]
        for asset in assets["items"]:
            # Convert the keys to snake_case to align with the Asset dataclass
            asset = {casefy.snakecase(k): v for k, v in asset.items()}
            asset_obj = Asset(**asset)
            if imgs_only and asset_obj.type != "IMAGE":
                continue
            yield asset_obj
        if assets["nextPage"] == "null" or assets["nextPage"] is None:
            break
        page = int(assets["nextPage"])

def get_asset(image_id: str):
    res = session.get(make_immich_url(f"assets/{image_id}"), headers=make_immich_headers())
    res.raise_for_status()
    asset = res.json()
    # Convert the keys to snake_case to align with the Asset dataclass
    asset = {casefy.snakecase(k): v for k, v in asset.items()}
    return Asset(**asset)

def get_image_bytes(image_id: str):
    res = session.get(get_download_url(image_id), headers=make_immich_headers())
    res.raise_for_status()
    return res.content
    

if __name__ == "__main__":
    import json
    from pathlib import Path

    load_type = "specific"

    test_dir = Path(__file__).parent / "test"
    test_dir.mkdir(exist_ok=True)
    test_imgs_dir = test_dir / "imgs"
    test_imgs_dir.mkdir(exist_ok=True)

    if load_type == "all":
        num_test_imgs = 20
        for i, asset in enumerate(iterate_assets(imgs_only=True)):
            print(i, json.dumps(asset.__dict__, indent=2))

            with open(test_imgs_dir / asset.original_file_name, "wb") as f:
                f.write(get_image_bytes(asset.id))

            if i >= num_test_imgs:
                break
    elif load_type == "specific":
        asset_ids = [
            "c891a7cf-a3d1-4c09-9594-e5f3e809eaf8",
            "108559ae-3bde-45e0-a37e-3a8ffbf783db",
            "c68c602c-2157-49c3-8c95-039e9a4d185e",
            "88b0f1e2-27d8-42e3-8c9b-0c1f8c0a8432",
            "518f0639-1991-4467-92d4-ebf89fb9cf9d",
            "b9eea700-8cd3-4552-a933-cfaa73e2a8d3",
            "3119ab7e-1bbe-4b08-acb2-0be141603820",
            "e79d517a-15be-4879-87ae-81b6a2742563",
            "6ab66d07-b7f1-47aa-a305-7a93a612ce7b",
            "4387412e-2284-43ac-84cf-4459f3333f9f",
            "a2860c72-377c-4c8a-b385-019c5babb841",
            "2b13b197-27e5-4aea-a67a-b258dbb2b291",
            "65fee74c-979e-41a3-a6f6-b8333caefa9a",
            "fb1f26ab-925f-4ca1-b778-fdad7b094e6b",
            "8b4320e8-a4ee-4960-85b7-9f713cb59443",
            "0b160ca0-892d-4324-9ced-66c3c798913a",
            "66e93599-f86e-485f-8cea-e34c7af78b75",
            "b8750473-7a8e-4bab-844e-78784722c2ce",
            "aac80fa7-69bc-4741-b8de-a38fbedfb5fa",
            "28e994da-c44f-41bf-8bc5-f7666547773b",
            "2f65a84c-4c4c-42fa-89d0-4882c6b1e682",
            "3baf820d-87d9-412d-a25a-76adc865a32f",
            "7cbd7341-654d-4bd6-b7c8-9f715c4e7e8a",
            "a1de96b3-d3c0-4174-be05-00e3701dfb12",
            "0d6afac1-eaba-489b-9514-3a2fa099f327",
            "637a399c-232d-4118-86b6-a3ba6ab38a1b",
        ]
        for asset_id in tqdm(asset_ids):
            asset = get_asset(asset_id)
            with open(test_imgs_dir / asset.original_file_name, "wb") as f:
                f.write(get_image_bytes(asset.id))

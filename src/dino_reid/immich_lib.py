from dino_reid.data import ImmichAsset
import os
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import requests
import casefy
from typing import Iterable
from datetime import datetime, date, timezone
from typing import Any

from dataclasses import dataclass

@dataclass
class ImmichStats:
    total: int
    images: int
    videos: int
    

class ImmichHarness:
    def __init__(
        self,
        api_key: str | None = None,
        api_url: str | None = None,
    ):
        self.api_key = api_key or os.getenv("IMMICH_API_KEY")
        assert self.api_key is not None, "IMMICH_API_KEY is not set"
        self.api_url = api_url or os.getenv("IMMICH_API_URL")
        assert self.api_url is not None, "IMMICH_API_URL is not set"

        retry_strategy = Retry(
            total=5,  # Total number of retries
            backoff_factor=1,  # Factor for exponential backoff (e.g., 0.5s, 1s, 2s)
            status_forcelist=[429, 500, 502, 503, 504, 530],  # HTTP status codes to retry on
            allowed_methods=["HEAD", "GET", "PUT", "DELETE", "OPTIONS", "TRACE"] # Methods to retry
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session = requests.Session()
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def _make_headers(self) -> dict[str, str]:
        assert self.api_key is not None, "IMMICH_API_KEY is not set"

        return {
            "x-api-key": self.api_key
        }

    def _make_url(self, endpoint: str) -> str:
        base_url = self.api_url
        assert base_url is not None, "IMMICH_API_URL is not set"

        endpoint = endpoint.strip("/")
        if not base_url.endswith("/"):
            base_url += "/"
        return f"{base_url}{endpoint}"

    def _get_download_url(self, asset_id: str, thumbnail: bool = False) -> str:
        if thumbnail:
            return self._make_url(f"/assets/{asset_id}/thumbnail")
        else:
            return self._make_url(f"/assets/{asset_id}/original")

    def iterate_assets(self, imgs_only: bool = False, start_date: datetime | date | None = None, end_date: datetime | date | None = None) -> Iterable[ImmichAsset]:
        """
        Yields each asset in the immich database starting from the most recent.
        Assets are at /search/metadata with the x-www-form-urlencoded body containing the page index (starting at 1)
        res.assets.items contains the assets for that page. Each member of a dict with the keys necessary to populate an Asset object.
        res.assets.nextPage contains the next page index to use as a string. When nextPage is "null", there are no more pages.
        """

        if start_date is not None and not isinstance(start_date, datetime):
            start_date = datetime.combine(start_date, datetime.min.time())
        if end_date is not None and not isinstance(end_date, datetime):
            end_date = datetime.combine(end_date, datetime.max.time())

        def make_data(page: int) -> dict[str, Any]:

            data = { "page": page }
            if start_date is not None:
                date_str = start_date.astimezone(timezone.utc).isoformat()
                data["takenAfter"] = date_str
            if end_date is not None:
                date_str = end_date.astimezone(timezone.utc).isoformat()
                data["takenBefore"] = date_str
            return data

        page = 1
        while True:
            url = self._make_url(f"/search/metadata")
            data = make_data(page)
            print(data)
            res = self.session.post(url, headers=self._make_headers(), data=data)
            res.raise_for_status()
            assets = res.json()["assets"]
            for asset in assets["items"]:
                # Convert the keys to snake_case to align with the Asset dataclass
                asset = {casefy.snakecase(k): v for k, v in asset.items()}
                assets_obj = ImmichAsset(**asset)
                if imgs_only and assets_obj.type != "IMAGE":
                    continue
                yield assets_obj
            if assets["nextPage"] == "null" or assets["nextPage"] is None:
                break
            page = int(assets["nextPage"])
                
    def get_asset(self, asset_id: str) -> ImmichAsset:
        url = self._make_url(f"/assets/{asset_id}")
        res = self.session.get(url, headers=self._make_headers())
        res.raise_for_status()
        asset = res.json()
        # Convert the keys to snake_case to align with the Asset dataclass
        asset = {casefy.snakecase(k): v for k, v in asset.items()}
        return ImmichAsset(**asset)
        
    def get_image_bytes(self, asset_id: str, thumbnail: bool = False) -> bytes:
        url = self._get_download_url(asset_id, thumbnail=thumbnail)
        res = self.session.get(url, headers=self._make_headers())
        res.raise_for_status()
        return res.content

    def get_stats(self) -> ImmichStats:
        url = self._make_url("/assets/statistics")
        res = self.session.get(url, headers=self._make_headers())
        res.raise_for_status()
        stats = res.json()
        return ImmichStats(
            total=stats["total"],
            images=stats["images"],
            videos=stats["videos"]
        )

    def get_date_range(self) -> tuple[datetime, datetime]:
        stats = self.get_stats()
        page_size = 250
        num_pages = stats.total // page_size + (1 if stats.total % page_size > 0 else 0)
        # print(f"Total assets: {stats.total}. Number of pages: {num_pages}")
        
        # To get the total date range we need to get the first and last asset
        # Getting the first one is easy, just get the first page
        search_url = self._make_url(f"/search/metadata")
        res = self.session.post(search_url, headers=self._make_headers(), data={"page": 1})
        res.raise_for_status()
        assets = res.json()["assets"]["items"]
        latest_asset_snake = {casefy.snakecase(k): v for k, v in assets[0].items()}
        latest_asset = ImmichAsset(**latest_asset_snake)
        latest_date = datetime.fromisoformat(latest_asset.file_created_at)

        # To get the last page, we need to get the last asset on the last page
        search_url = self._make_url(f"/search/metadata")
        res = self.session.post(search_url, headers=self._make_headers(), data={"page": num_pages})
        res.raise_for_status()
        assets = res.json()["assets"]["items"]
        earliest_asset_snake = {casefy.snakecase(k): v for k, v in assets[-1].items()}
        earliest_asset = ImmichAsset(**earliest_asset_snake)
        earliest_date = datetime.fromisoformat(earliest_asset.file_created_at)
        return (earliest_date, latest_date)
        

        
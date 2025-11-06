from ultralytics import solutions
from typing import Any, Dict
from collections import defaultdict
import logging

def build_region_labels(regions: list[Dict[str, Any]]) -> Dict[str, str]:
  labels: Dict[str, str] = {}
  for region in regions or []:
    region_id = region.get("id")
    if region_id is None:
      continue
    key = str(region_id)
    labels[key] = str(region.get("label", key))
  return labels

def apply_region_config(counter: solutions.MultiRegionObjectCounterROI, regions_config: list[Dict[str, Any]]) -> None:
  counter.regions_config = regions_config or []
  counter._regions_ready = False
  counter._compiled_regions = []
  counter._roi_mask_cache = None
  counter.counted_ids_by_region = defaultdict(set)
  counter.per_region_classwise = defaultdict(lambda: defaultdict(lambda: {"IN": 0, "OUT": 0}))
  counter.per_region_totals = defaultdict(lambda: {"IN": 0, "OUT": 0})
  counter.in_count = 0
  counter.out_count = 0

def utc_now() -> str:
  import datetime as _dt
  return _dt.datetime.now(_dt.timezone.utc).isoformat()

def configure_logging(level: str) -> None:
  logging.basicConfig(
      level=getattr(logging, level.upper(), logging.INFO),
      format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
  )
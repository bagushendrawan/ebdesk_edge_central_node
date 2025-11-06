from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

@dataclass
class EdgeState:
  edge_id: str
  name: Optional[str] = None
  metadata: Dict[str, Any] = field(default_factory=dict)
  current_config_version: Optional[int] = None
  config_payload: Optional[Dict[str, Any]] = None


@dataclass
class EdgeOptions:
  base_url: str
  edge_id: str
  edge_name: Optional[str]
  lat: Optional[float]
  lng: Optional[float]
  device: str
  model_path: str
  tracker: Optional[str]
  use_tracker: bool
  conf: float
  iou: float
  poll_interval: float
  heartbeat_interval: float
  telemetry_interval: float
  telemetry_interval_user_override: bool
  video_path: Optional[str]
  resize_scale: float
  frame_interval: float
  video_quality: int
  analytics_interval: float
  region_config_path: Optional[str]
  config_cache_path: Optional[str]
  log_level: str
  save_detections: bool = False
  save_frames: bool = False
  frame_save_path: Optional[str] = None
  save_detections_remote: bool = False
  save_regions_count_remote: bool = False


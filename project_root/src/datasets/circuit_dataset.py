from pathlib import Path
from typing import List, Optional

import torch
from torch_geometric.data import Dataset

from src.utils.registry import DATASETS


class PretrainGraphDataset(Dataset):
	"""
	Dataset for DeepLayout pretraining.
	Loads processed HeteroData `.pt` files that already contain:
	- cell/net features
	- pos_labels, mask, rpa_map, grid_mask, layout_size
	"""

	def __init__(
		self,
		root_dir: str,
		file_list: Optional[List[str]] = None,
		transform=None,
		pre_transform=None,
		pre_filter=None,
	):
		self.root_dir = Path(root_dir)
		if not self.root_dir.exists():
			raise FileNotFoundError(f"Dataset root not found: {self.root_dir}")

		if file_list is None:
			self.files = sorted(self.root_dir.glob("*.pt"))
		else:
			self.files = [self.root_dir / f for f in file_list]

		if not self.files:
			raise FileNotFoundError(f"No .pt files found in {self.root_dir}")

		super().__init__(str(self.root_dir), transform, pre_transform, pre_filter)

	def len(self) -> int:
		return len(self.files)

	def get(self, idx: int):
		data = torch.load(self.files[idx], weights_only=False)
		return data


@DATASETS.register
class CircuitDataset(PretrainGraphDataset):
	pass


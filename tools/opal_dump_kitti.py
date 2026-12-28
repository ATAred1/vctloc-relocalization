"""Run OPAL (CoRL'25) KITTI evaluation and dump per-frame top-1 results.

Place next to OPAL's test_kitti.py (same directory), then:

    python opal_dump_kitti.py --seq 00 --out results_00.csv

Original OPAL script only prints aggregate recall. We need per-frame
(frame_index, top1_index, top1_distance) so the baseline can be associated
with our own anchor events (see TASK_HANDOFF.md section 6, step 4-5).
"""

import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from network.network import Pcmapvprtest_boaq
from test_kitti_loader import PcDataset_Val, OSMDataset_Val


def build_loaders(config, seq):
    # OSM first: it builds 100_tiles_test_{seq}.pkl from the candidate CSV bbox.
    # PcDataset_Val would build the same file from the GPS track bbox, which can
    # be smaller than the candidate extent and make tile queries go out of range.
    osm_ds = OSMDataset_Val(config, seq, mode="val")
    pc_ds = PcDataset_Val(config, seq, mode="val", rot=-1)
    # shuffle=False + drop_last=False keeps batches in frame order, so the
    # batch offset maps directly onto dataset.data_list order.
    pc_loader = DataLoader(
        pc_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        drop_last=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
        collate_fn=__import__("test_kitti_loader").collate_fn_BEV,
    )
    osm_loader = DataLoader(
        osm_ds,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        drop_last=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
    )
    return pc_ds, osm_ds, pc_loader, osm_loader


@torch.no_grad()
def run(model, pc_loader, osm_loader, device, pc_ds):
    osm_features, osm_xy = [], []
    for data in tqdm(osm_loader, desc="OSM descriptors"):
        osm_desc = model(data["osm_map"].to(device), None)
        osm_features.append(osm_desc)
        osm_xy.append(data["raster_xy"].to(device))
    osm_features = torch.cat(osm_features, dim=0)
    osm_xy = torch.cat(osm_xy, dim=0)

    rows = []
    offset = 0
    for data in tqdm(pc_loader, desc="LiDAR descriptors"):
        grid, labels, features, xy, vis = data
        pt_fea = [torch.from_numpy(i).float().to(device) for i in features]
        grid_ten = [torch.from_numpy(i[:, :2]).to(device) for i in grid]
        pt_label = [torch.from_numpy(i).to(device) for i in labels]
        pc_data = (pt_fea, grid_ten, pt_label, vis.to(device))

        pc_desc = model(None, pc_data)
        sim = F.cosine_similarity(pc_desc.unsqueeze(1), osm_features.unsqueeze(0), dim=2)
        top5 = torch.topk(sim, k=min(5, sim.shape[1]), dim=1).indices
        gt_xy = xy.numpy()

        for b in range(sim.shape[0]):
            frame_index = pc_ds.data_list[offset + b]["index"]
            cand = osm_xy[top5[b]].cpu().numpy()
            dists = np.linalg.norm(cand - gt_xy[b], axis=1)
            rows.append(
                {
                    "seq": pc_ds.seq,
                    "frame_index": int(frame_index),
                    "gt_x": float(gt_xy[b, 0]),
                    "gt_y": float(gt_xy[b, 1]),
                    "top1_osm_index": int(top5[b, 0].item()),
                    "top1_x": float(cand[0, 0]),
                    "top1_y": float(cand[0, 1]),
                    "top1_dist": float(dists[0]),
                    "top5_min_dist": float(dists.min()),
                    "sim_top1": float(sim[b, top5[b, 0]].item()),
                }
            )
        offset += sim.shape[0]
    return rows, osm_features.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default="conf/data/kitti.yaml")
    ap.add_argument("--ckpt", default="checkpoints/checkpoint.pth.tar")
    args = ap.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device(config["training"]["device"])
    model = Pcmapvprtest_boaq(config)
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.to(device).eval()

    pc_ds, osm_ds, pc_loader, osm_loader = build_loaders(config, args.seq)
    print(f"seq {args.seq}: {len(pc_ds)} frames, {len(osm_ds)} OSM candidates")

    rows, n_osm = run(model, pc_loader, osm_loader, device, pc_ds)

    out = args.out or f"results_{args.seq}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    d = np.array([r["top1_dist"] for r in rows])
    print(
        f"seq {args.seq}: n={len(rows)} R@1m={np.mean(d <= 1):.4f} "
        f"R@5m={np.mean(d <= 5):.4f} R@10m={np.mean(d <= 10):.4f} "
        f"median={np.median(d):.2f} m -> {out}"
    )


if __name__ == "__main__":
    main()

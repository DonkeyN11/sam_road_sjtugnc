#!/usr/bin/env python3
"""Custom inference wrapper for SAM-Road on arbitrary satellite images."""

import sys, os, pickle, time, json
import cv2, torch, numpy as np

# Add repo to path
sys.path.insert(0, os.path.dirname(__file__))

from utils import load_config
from model import SAMRoad
import graph_extraction
import triage


def infer_single_image(image_path, config_path, checkpoint_path, output_dir, device="cpu"):
    """Run SAM-Road on a single satellite image and output road graph."""

    os.makedirs(output_dir, exist_ok=True)

    # Load config
    config = load_config(config_path)

    # Load image - expects 2048x2048
    # CRITICAL: model normalizes with BGR means [123.675, 116.28, 103.53]
    # Keep image as BGR (as read by cv2) for correct channel order
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    img_h, img_w = img.shape[:2]
    print(f"Image size: {img_w}x{img_h}")

    # Initialize model
    print(f"Loading model from {checkpoint_path}...")
    net = SAMRoad(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    # Handle both Lightning checkpoint and raw state dict
    if "state_dict" in checkpoint:
        net.load_state_dict(checkpoint["state_dict"], strict=True)
    else:
        net.load_state_dict(checkpoint, strict=True)
    net.to(device)
    net.eval()

    # Get patch info
    from dataset import get_patch_info_one_img
    all_patch_info = get_patch_info_one_img(
        0, img_h, config.SAMPLE_MARGIN, config.PATCH_SIZE, config.INFER_PATCHES_PER_EDGE
    )
    print(f"Processing {len(all_patch_info)} patches...")

    batch_size = config.INFER_BATCH_SIZE

    # Process in batches
    fused_keypoint_mask = torch.zeros(img_h, img_w, dtype=torch.float32).to(device)
    fused_road_mask = torch.zeros(img_h, img_w, dtype=torch.float32).to(device)
    pixel_counter = torch.zeros(img_h, img_w, dtype=torch.float32).to(device)

    t0 = time.time()
    for batch_idx in range(0, len(all_patch_info), batch_size):
        batch_patches = all_patch_info[batch_idx:batch_idx + batch_size]

        # Extract patches
        patches = []
        for _, (x0, y0), (x1, y1) in batch_patches:
            patch = img[y0:y1, x0:x1, :]
            patches.append(torch.tensor(patch, dtype=torch.float32))
        batch = torch.stack(patches, 0).to(device)

        with torch.no_grad():
            mask_scores, _ = net.infer_masks_and_img_features(batch)

        # Aggregate
        for pi, (_, (x0, y0), (x1, y1)) in enumerate(batch_patches):
            fused_keypoint_mask[y0:y1, x0:x1] += mask_scores[pi, :, :, 1]
            fused_road_mask[y0:y1, x0:x1] += mask_scores[pi, :, :, 0]
            pixel_counter[y0:y1, x0:x1] += 1.0

    print(f"Inference time: {time.time() - t0:.1f}s")

    # Average the overlapping predictions
    pixel_counter[pixel_counter == 0] = 1.0
    fused_keypoint_mask /= pixel_counter
    fused_road_mask /= pixel_counter

    # Move to CPU for graph extraction
    keypoint_mask = fused_keypoint_mask.cpu().numpy()
    road_mask = fused_road_mask.cpu().numpy()

    # Save raw masks before graph extraction
    np.save(os.path.join(output_dir, "keypoint_mask_raw.npy"), keypoint_mask)
    np.save(os.path.join(output_dir, "road_mask_raw.npy"), road_mask)

    # Save road mask visualization (raw, no thresholding)
    road_mask_viz = np.clip(road_mask * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, "road_mask_raw.png"), road_mask_viz)
    keypoint_mask_viz = np.clip(keypoint_mask * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, "keypoint_mask_raw.png"), keypoint_mask_viz)

    # Print diagnostics
    print(f"Road mask stats: max={road_mask.max():.4f}, mean={road_mask.mean():.6f}")
    print(f"  >0.1: {(road_mask > 0.1).sum()}, >0.05: {(road_mask > 0.05).sum()}, >0.02: {(road_mask > 0.02).sum()}")
    print(f"Keypoint mask stats: max={keypoint_mask.max():.4f}, mean={keypoint_mask.mean():.6f}")
    print(f"  >0.1: {(keypoint_mask > 0.1).sum()}, >0.05: {(keypoint_mask > 0.05).sum()}, >0.02: {(keypoint_mask > 0.02).sum()}")

    # Use relaxed thresholds for Haikou (domain-shifted imagery)
    # Lower road threshold from 0.364 to 0.02 for initial graph extraction
    relaxed_config = type('obj', (object,), {
        'ITSC_THRESHOLD': 0.02,  # was 0.248
        'ROAD_THRESHOLD': 0.02,   # was 0.364
        'ITSC_NMS_RADIUS': config.ITSC_NMS_RADIUS,
        'ROAD_NMS_RADIUS': config.ROAD_NMS_RADIUS,
        'NEIGHBOR_RADIUS': config.NEIGHBOR_RADIUS,
        'MAX_NEIGHBOR_QUERIES': config.MAX_NEIGHBOR_QUERIES,
    })

    # Graph extraction
    print("Extracting road graph...")
    t0 = time.time()
    graph = graph_extraction.extract_graph_astar(
        keypoint_mask, road_mask, relaxed_config
    )
    print(f"Graph extraction time: {time.time() - t0:.1f}s")

    # extract_graph_astar returns a networkx Graph
    # Nodes are (y, x) tuples; edges are ((y1,x1), (y2,x2)) tuples
    raw_nodes = list(graph.nodes())  # list of (y, x) tuples
    raw_edges = list(graph.edges())  # list of ((y1,x1), (y2,x2)) tuples
    print(f"Extracted {len(raw_nodes)} nodes, {len(raw_edges)} edges")

    # Build lookup: (y,x) coordinate -> index
    coord_to_idx = {coord: i for i, coord in enumerate(raw_nodes)}

    # For triage visualizer: nodes in [0,1] normalized (r,c) format
    pred_nodes_norm = np.array(raw_nodes, dtype=np.float32) / img_h  # normalize to [0,1]
    # Edges as index pairs
    pred_edges_idx = np.array([[coord_to_idx[e[0]], coord_to_idx[e[1]]] for e in raw_edges], dtype=int) if raw_edges else np.zeros((0, 2), dtype=int)

    # For OSM comparison: nodes in pixel coordinates
    pred_nodes_px = np.array(raw_nodes, dtype=np.float32)

    # Save outputs
    np.save(os.path.join(output_dir, "keypoint_mask.npy"), keypoint_mask)
    np.save(os.path.join(output_dir, "road_mask.npy"), road_mask)
    np.save(os.path.join(output_dir, "pred_nodes.npy"), pred_nodes_px)
    np.save(os.path.join(output_dir, "pred_edges.npy"), pred_edges_idx)

    # Save JSON for easy parsing (pixel coords)
    result = {
        "pred_nodes": pred_nodes_px.tolist(),
        "pred_edges": pred_edges_idx.tolist(),
        "n_nodes": int(len(raw_nodes)),
        "n_edges": int(len(raw_edges)),
        "image_size": img_h,
    }
    with open(os.path.join(output_dir, "graph.json"), "w") as f:
        json.dump(result, f, indent=2)

    # Visualize using triage
    print("Generating visualization...")
    viz_img = img.copy()
    if len(raw_nodes) > 0:
        viz_graph = triage.visualize_image_and_graph(viz_img, pred_nodes_norm, pred_edges_idx, viz_img_size=2048)
    else:
        viz_graph = cv2.cvtColor(viz_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(output_dir, "viz_graph.png"), viz_graph)

    # Save road mask visualization
    road_mask_viz = (road_mask * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, "road_mask.png"), road_mask_viz)

    print(f"Results saved to {output_dir}/")
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to 2048x2048 satellite image")
    ap.add_argument("--config", default="config/toponet_vitb_512_cityscale.yaml")
    ap.add_argument("--checkpoint", default="cityscale_vitb_512_e10.ckpt")
    ap.add_argument("--output", default="output_haikou")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    result = infer_single_image(
        args.image, args.config, args.checkpoint, args.output, args.device
    )

    print(f"\nDone! {result['n_nodes']} nodes, {result['n_edges']} edges")

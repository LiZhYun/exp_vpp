"""
Compute real CLIP embeddings for human hand and robot gripper images.
Replaces the random placeholder embeddings.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import h5py
import numpy as np
from pathlib import Path


def main():
    # Use CLIP ViT-B/32
    import clip
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)

    # Extract robot gripper image from LIBERO
    hdf5_path = "data/libero/libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5"
    with h5py.File(hdf5_path) as f:
        robot_img = f['data']['demo_0']['obs']['eye_in_hand_rgb'][0]  # [H, W, C]

    # Extract human hand image from PH2D
    ph2d_dir = Path("data/PH2D")
    human_img = None
    for subdir in sorted(ph2d_dir.iterdir()):
        if not subdir.is_dir() or "picking" not in subdir.name.lower():
            continue
        hdf5_files = sorted(subdir.glob("processed_episode_*.hdf5"))
        if hdf5_files:
            import cv2
            with h5py.File(str(hdf5_files[0])) as f:
                raw = f['observation.image.left'][0]
                human_img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                human_img = cv2.cvtColor(human_img, cv2.COLOR_BGR2RGB)
            break

    if human_img is None:
        print("No PH2D data found, using text-based CLIP instead")
        with torch.no_grad():
            robot_text = clip.tokenize(["a robot gripper"]).to(device)
            human_text = clip.tokenize(["a human hand"]).to(device)
            robot_emb = model.encode_text(robot_text).float().cpu().squeeze()
            human_emb = model.encode_text(human_text).float().cpu().squeeze()
    else:
        from PIL import Image
        robot_pil = Image.fromarray(robot_img)
        human_pil = Image.fromarray(human_img)

        with torch.no_grad():
            robot_input = preprocess(robot_pil).unsqueeze(0).to(device)
            human_input = preprocess(human_pil).unsqueeze(0).to(device)
            robot_emb = model.encode_image(robot_input).float().cpu().squeeze()
            human_emb = model.encode_image(human_input).float().cpu().squeeze()

    # Normalize
    robot_emb = robot_emb / robot_emb.norm()
    human_emb = human_emb / human_emb.norm()

    cosine_sim = (robot_emb @ human_emb).item()
    print(f"Robot CLIP emb: {robot_emb.shape}, norm={robot_emb.norm():.4f}")
    print(f"Human CLIP emb: {human_emb.shape}, norm={human_emb.norm():.4f}")
    print(f"Cosine similarity: {cosine_sim:.4f}")

    # Save
    for out_dir in ["data/wan_features", "data/wan_features_human"]:
        out_path = Path(out_dir) / "emb_clips.pt"
        if Path(out_dir).exists():
            torch.save({'robot': robot_emb, 'human': human_emb}, out_path)
            print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

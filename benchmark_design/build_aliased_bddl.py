"""
LIBERO-Aliased BDDL Generator

Creates BDDL task files with N identical black bowls at different positions,
ambiguous language, and variable target z.

Input:  N (number of bowls), z (target bowl index, 1-indexed)
Output: BDDL file content (string) matching LIBERO format

Usage:
    python build_aliased_bddl.py --N 4 --z 2 --output bddl/spatial_N4_z2.bddl

The generated BDDL is compatible with LIBERO's OffScreenRenderEnv — you can
load it directly and roll out policies, same as original LIBERO tasks.
"""

import argparse
import os
from pathlib import Path


# ─── Grid layout for N bowls ────────────────────────────────────

# Table extent: roughly x ∈ [-0.3, 0.3], y ∈ [-0.3, 0.3]
# We use a 20cm × 20cm region near the center for bowl placements
# to keep them within robot reach and camera view.
#
# Camera-view conventions (verified empirically via
# `benchmark_design/verify_projection.py`):
#   - World +x = FORWARD (away from camera) → smaller x means "behind"
#   - World +y = LEFT in robot frame, which projects to RIGHT in the rendered
#     agentview image (camera is in front of robot, looking back along -x)
#   - Smaller x → HIGHER in image (upper/back row)
#   - Larger x  → LOWER in image (front row, near plate)
#
# Canonical z-index (reading order = visual top-left → bottom-right in image):
#   z=1 is the TOP-LEFT bowl as seen in the rendered agentview image.
#   Indices increase left-to-right within a row, then top-to-bottom.
#
# Visual layout (from camera's perspective, after np.flipud standard raster):
#
#     N=4:          N=8:
#     [z1][z2]      [z1][z2]      ← back row (smallest x)
#     [z3][z4]      [z3][z4]
#                   [z5][z6]
#                   [z7][z8]      ← front row (largest x)
#     [plate]       [plate]       ← at x=+0.20, always front-centre


def grid_positions(N):
    """
    Return N (x, y) positions on the table for aliased bowls.

    Ordering: row-major in the rendered image (top→bottom, left→right),
    so that z=1 is the visual top-left bowl and z=N is the visual bottom-right.

    Because the agentview camera projects world +y → image right, the LEFT
    bowl in the rendered image corresponds to y = -0.10 (negative y). This is
    the opposite of the naive "+y = left" assumption and was verified by
    `verify_projection.py`.
    """
    if N == 1:
        return [(-0.08, 0.0)]
    elif N == 2:
        # Single row, 2 bowls side by side. z=1 on the visual LEFT.
        return [(-0.08, -0.10), (-0.08, 0.10)]
    elif N == 3:
        # Single row, z=1 visual-left → z=3 visual-right.
        return [(-0.10, -0.14), (-0.10, 0.0), (-0.10, 0.14)]
    elif N == 4:
        # 2 rows × 2 cols.
        # Row 1 (back, x=-0.16): z=1 visual-left, z=2 visual-right
        # Row 2 (front, x=-0.02): z=3 visual-left, z=4 visual-right
        return [
            (-0.16, -0.10), (-0.16, 0.10),
            (-0.02, -0.10), (-0.02, 0.10),
        ]
    elif N == 6:
        # 3 rows × 2 cols.
        return [
            (-0.20, -0.10), (-0.20, 0.10),
            (-0.10, -0.10), (-0.10, 0.10),
            ( 0.00, -0.10), ( 0.00, 0.10),
        ]
    elif N == 8:
        # 4 rows × 2 cols, tighter spacing to stay behind the plate (x < +0.10)
        # All bowls in x ∈ [-0.24, 0.00] to avoid plate at x=+0.20
        return [
            (-0.24, -0.10), (-0.24, 0.10),  # z=1, z=2: back row
            (-0.16, -0.10), (-0.16, 0.10),  # z=3, z=4
            (-0.08, -0.10), (-0.08, 0.10),  # z=5, z=6
            ( 0.00, -0.10), ( 0.00, 0.10),  # z=7, z=8: front row (just behind plate)
        ]
    else:
        raise ValueError(f"Unsupported N={N}. Supported: 1, 2, 3, 4, 6, 8")


def region_def(name, x, y, half_size=0.015):
    """Generate a BDDL region block for a single position."""
    x_min = x - half_size
    x_max = x + half_size
    y_min = y - half_size
    y_max = y + half_size
    return f"""      ({name}
          (:target main_table)
          (:ranges (
              ({x_min:.4f} {y_min:.4f} {x_max:.4f} {y_max:.4f})
            )
          )
      )"""


# ─── BDDL template ──────────────────────────────────────────────

def build_bddl(N, z, plate_position=(0.20, 0.0), ambiguous_text=None):
    """
    Generate a LIBERO-compatible BDDL file for an aliased scene.

    Args:
        N: Number of identical bowls (1, 2, 3, 4, 6, 8)
        z: Target bowl index (1..N). This is the hidden task variable.
        plate_position: (x, y) of the plate (placement target)
        ambiguous_text: Language instruction. If None, uses default.

    Returns:
        str: full BDDL file content
    """
    assert 1 <= z <= N, f"z={z} out of range [1, {N}]"

    if ambiguous_text is None:
        ambiguous_text = "Pick up the black bowl and place it on the plate"

    bowl_positions = grid_positions(N)

    # Generate region definitions
    region_lines = []

    # Plate region
    region_lines.append(region_def("plate_region", plate_position[0], plate_position[1]))

    # Bowl regions (one per bowl)
    for i, (x, y) in enumerate(bowl_positions, start=1):
        region_lines.append(region_def(f"bowl_{i}_region", x, y))

    regions_block = "\n".join(region_lines)

    # Object declarations
    bowl_names = [f"akita_black_bowl_{i}" for i in range(1, N + 1)]
    bowls_str = " ".join(bowl_names)

    # Init (On) statements
    init_lines = [f"    (On akita_black_bowl_{i} main_table_bowl_{i}_region)" for i in range(1, N + 1)]
    init_lines.append("    (On plate_1 main_table_plate_region)")
    init_block = "\n".join(init_lines)

    # Goal: target is the z-th bowl
    goal_line = f"    (And (On akita_black_bowl_{z} plate_1))"

    # NOTE: LIBERO dispatches on problem name via register_problem. We must use
    # a REGISTERED class name (LIBERO_Tabletop_Manipulation). The aliasing info
    # (N, z) is carried in the filename, not the problem name.
    bddl = f"""(define (problem LIBERO_Tabletop_Manipulation)
  (:domain robosuite)
  (:language {ambiguous_text})
    (:regions
{regions_block}
    )

  (:fixtures
    main_table - table
  )

  (:objects
    {bowls_str} - akita_black_bowl
    plate_1 - plate
  )

  (:obj_of_interest
    akita_black_bowl_{z}
    plate_1
  )

  (:init
{init_block}
  )

  (:goal
{goal_line}
  )

)
"""
    return bddl


# ─── Batch generation ───────────────────────────────────────────

def generate_suite(output_dir, N_values=None, z_per_N="all"):
    """
    Generate the full suite of BDDL files.

    Args:
        output_dir: Directory to save BDDL files
        N_values: List of N values (default [1, 2, 4, 8])
        z_per_N: "all" to generate z ∈ {1..N} for each N, or int to pick one
    """
    if N_values is None:
        N_values = [1, 2, 4, 8]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for N in N_values:
        if z_per_N == "all":
            zs = list(range(1, N + 1))
        else:
            zs = [int(z_per_N)] if isinstance(z_per_N, int) else z_per_N

        for z in zs:
            bddl = build_bddl(N, z)
            filename = output_dir / f"spatial_aliased_N{N}_z{z}.bddl"
            filename.write_text(bddl)
            count += 1
            print(f"  Wrote: {filename}")

    print(f"\nGenerated {count} BDDL files in {output_dir}")


# ─── Main ───────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=None, help="Number of bowls (single task)")
    parser.add_argument("--z", type=int, default=None, help="Target bowl index (single task)")
    parser.add_argument("--output", type=str, default=None, help="Output BDDL file path (single task)")
    parser.add_argument("--suite", action="store_true", help="Generate full suite")
    parser.add_argument("--output_dir", type=str,
                        default="./benchmark_design/bddl_aliased",
                        help="Suite output directory")
    args = parser.parse_args()

    if args.suite:
        generate_suite(args.output_dir)
    elif args.N is not None and args.z is not None:
        bddl = build_bddl(args.N, args.z)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(bddl)
            print(f"Wrote: {args.output}")
        else:
            print(bddl)
    else:
        # Default: generate the full suite
        generate_suite(args.output_dir)

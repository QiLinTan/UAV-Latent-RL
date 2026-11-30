"""Local sensor-only vertical rows ahead of the unchanged LAT QP."""

import numpy as np

from decoupled_execution import DecoupledExecution


MAX_ROWS = 36
COS_SURFACE = np.cos(np.deg2rad(35))


def vertical_surface_mask(points, body, selected):
    """Require adjacent, same-body returns to support a locally horizontal face."""
    row, col = np.where(selected)
    supports = np.zeros(len(row), dtype=bool)
    p = points[row, col]
    identity = body[row, col]
    rows, cols = body.shape
    for dy in (-1, 1):
        neighbor_row = np.clip(row+dy, 0, rows-1)
        b = points[neighbor_row, col]-p
        for dx in (-1, 1):
            neighbor_col = (col+dx)%cols
            a = points[row, neighbor_col]-p
            normal = np.cross(a, b)
            norm = np.linalg.norm(normal, axis=1)
            supports |= ((neighbor_row != row) & (body[row, neighbor_col] == identity)
                         & (body[neighbor_row, col] == identity) & (norm > 1e-10)
                         & (np.abs(normal[:, 2]) >= COS_SURFACE*norm)
                         & (np.linalg.norm(a, axis=1) <= .20) & (np.linalg.norm(b, axis=1) <= .20))
    return row[supports], col[supports]


def candidates(scan, position, target, actual, reference, body_radius, body_half_height, limiter):
    ranges, points = scan.range_m, scan.raw_hit_world
    valid = (scan.scanned_mask & scan.hit_mask & np.isfinite(ranges) & np.isfinite(points).all(axis=2)
             & (ranges >= scan.config.origin_offset_m-1e-6) & (ranges <= scan.config.max_range_m+1e-6)
             & ~np.isin(scan.hit_type, (1, 2)) & (points[..., 2] > .05))
    xy = points[..., :2]-position[:2]
    z = points[..., 2]-position[2]
    band = body_radius + limiter.models["horizontal"][1]
    # Union of one native delay interval's horizontal footprints, with the frozen horizontal margin.
    in_band = np.linalg.norm(xy, axis=2) <= band
    for velocity in (target, actual, reference):
        shift = np.asarray(velocity[:2])*limiter.lookahead
        length2 = float(shift @ shift)
        if length2 > 0:
            fraction = np.clip((xy[..., 0]*shift[0]+xy[..., 1]*shift[1])/length2, 0, 1)
            in_band |= np.linalg.norm(xy-fraction[..., None]*shift, axis=2) <= band
    max_clearance = max(c[0]+margin+(c[1]+limiter.lookahead)*.3+
                        (c[2]+limiter.lookahead*(limiter.lookahead/2+c[1]))*2.2
                        for c, margin in (limiter.models["up"], limiter.models["down"]))
    selected = valid & in_band & (np.abs(z) > 1e-9) & (np.abs(z) <= body_half_height+max_clearance)
    rows, cols = vertical_surface_mask(points, scan.hit_body, selected)
    return points[rows, cols], int(selected.sum())


def vertical_rows(scan, position, target, actual, reference, acceleration, radius, half_height, limiter):
    points, selected = candidates(scan, position, target, actual, reference, radius, half_height, limiter)
    result = []
    for sign, axis in ((1, "up"), (-1, "down")):
        offsets = sign*(points[:, 2]-position[2])
        if not np.any(offsets > 0):
            continue
        clearance = float(np.min(offsets[offsets > 0])-half_height)
        c, margin = limiter.models[axis]
        delay = limiter.lookahead
        outward_speed = max(0., sign*actual[2], sign*reference[2])
        outward_accel = max(0., sign*acceleration[2])
        predicted = c[0]+(c[1]+delay)*outward_speed+(c[2]+delay*(.5*delay+c[1]))*outward_accel+margin
        cap = 0. if predicted > clearance else float(np.clip((clearance-margin-c[0])/(c[1]+delay), 0., .3))
        if predicted > clearance or cap < .3-1e-10:
            result.append(dict(direction=[0., 0., float(sign)], axis=axis, source="surface_z", available=clearance,
                               predicted=float(predicted), margin=float(clearance-predicted), cap=cap, unknown=False,
                               braking_margin_exhausted=bool(predicted > clearance)))
    return result, dict(footprint_hits=selected, supported_surface_hits=len(points))


class PatchedLat(DecoupledExecution):
    """Preserve all inherited configuration, branching and native solves."""

    def decoupled_halfspaces(self, target, position, actual, reference, acceleration, scan, now, radius, half_height):
        result, diagnostic = super().decoupled_halfspaces(target, position, actual, reference, acceleration,
                                                         scan, now, radius, half_height)
        old = diagnostic["constraints"]
        rows = []
        evidence = dict(footprint_hits=0, supported_surface_hits=0)
        if diagnostic["reason"] in ("unchanged", "directional_limit"):
            effective = np.asarray(self.last_p_inputs["a_ref_for_p_world"])
            rows, evidence = vertical_rows(scan, position, target, actual, reference, effective,
                                           radius, half_height, self.legacy_halfspaces.__self__)
        combined = old+rows
        if len(combined) > MAX_ROWS:
            chosen = sorted(sorted(range(len(combined)), key=lambda i: (combined[i]["margin"] if combined[i]["margin"] is not None
                                                                        else -np.inf, combined[i]["cap"], i))[:MAX_ROWS])
            combined = [combined[i] for i in chosen]
        self.z_probe = dict(**evidence, candidates=len(rows), legacy_M=len(old),
                            kept_z=sum(row.get("source") == "surface_z" for row in combined),
                            dropped_rows=len(old)+len(rows)-len(combined))
        return result, {**diagnostic, "constraints":combined}

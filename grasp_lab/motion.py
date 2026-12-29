def command(t, goal):
    def ramp(start, duration):
        u = min(1, max(0, (t - start) / duration))
        return u * u * (3 - 2 * u)

    if goal is None:
        return (0.0,) * 5
    x, y = goal[:2]
    p = ramp(0.1, 0.5)
    depth = 0.114 * (ramp(0.7, 0.55) - ramp(1.8, 0.65))
    jaw = 0.042 * ramp(1.32, 0.35)
    return x * p, y * p, -depth, jaw, jaw

"""Chan moment merge shared by NumPy checks and Torch float64 accumulation."""


def merge_moments(previous, block):
    count = len(block)
    if count == 0:
        raise ValueError('empty moment block')
    mean = block.mean(0)
    centered = block - mean
    moment = centered.T @ centered
    if previous is None:
        return count, mean, moment
    old_count, old_mean, old_moment = previous
    total = old_count + count
    delta = mean - old_mean
    return total, old_mean + delta * (count / total), old_moment + moment + (delta[:, None] @ delta[None, :]) * (old_count * count / total)

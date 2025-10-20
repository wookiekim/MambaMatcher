def interleave_bits(x, y, z, w):
    """Interleave bits of 4 coordinates to get the Morton order."""
    def split_by_4bits(n):
        return ((n & 0x1) | ((n & 0x2) << 1) | ((n & 0x4) << 2) | ((n & 0x8) << 3) |
                ((n & 0x10) << 4) | ((n & 0x20) << 5) | ((n & 0x40) << 6) | ((n & 0x80) << 7))

    return (split_by_4bits(x) << 3) | (split_by_4bits(y) << 2) | (split_by_4bits(z) << 1) | split_by_4bits(w)

def generate_morton_curve_indices(A, B, C, D):
    """Generate the Morton curve indices for a 4D tensor."""
    indices = [(x, y, z, w) for x in range(A) for y in range(B) for z in range(C) for w in range(D)]
    indices.sort(key=lambda idx: interleave_bits(*idx))
    return indices

def convert_to_flat_index(A, B, C, D, indices):
    """Convert 4D indices to flat 1D indices for a flattened tensor."""
    flat_indices = [x * (B * C * D) + y * (C * D) + z * D + w for (x, y, z, w) in indices]
    return flat_indices

def interleave_bits_2d(x, y):
    """Interleave bits of 2 coordinates to get the Morton order for 2D."""
    def split_by_2bits(n):
        return ((n & 0x1) | ((n & 0x2) << 1) | ((n & 0x4) << 2) | ((n & 0x8) << 3) |
                ((n & 0x10) << 4) | ((n & 0x20) << 5) | ((n & 0x40) << 6) | ((n & 0x80) << 7))
    
    return (split_by_2bits(x) << 1) | split_by_2bits(y)

def generate_morton_curve_indices_2d(A, B):
    """Generate the Morton curve indices for a 2D tensor."""
    indices = [(x, y) for x in range(A) for y in range(B)]
    indices.sort(key=lambda idx: interleave_bits_2d(*idx))
    return indices

def convert_to_flat_index_2d(A, B, indices):
    """Convert 2D indices to flat 1D indices for a flattened tensor."""
    flat_indices = [x * B + y for (x, y) in indices]
    return flat_indices

if __name__ == '__main__':
    # Example usage for a tensor of shape 2x2x2x2
    A, B, C, D = 30, 30, 30, 30
    morton_curve_indices = generate_morton_curve_indices(A, B, C, D)
    flat_indices = convert_to_flat_index(A, B, C, D, morton_curve_indices)

    print("4D Morton Curve Indices:")
    # print(morton_curve_indices)
    print("Flattened Tensor Indices:")
    print(flat_indices)

    import numpy as np
    values, counts = np.unique(flat_indices, return_counts=True)
    print(sum(counts))

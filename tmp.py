import numpy as np

# Dataset 1: 4 rows, 2 columns (e.g., User ID, Age)
dataset_1 = np.array([
    [101, 25],
    [102, 34],
    [103, 29],
    [104, 42]
], dtype=int)

# Dataset 2: 4 rows, 3 columns (e.g., Login Count, Purchases, Account Score)
# Columns are already aligned by row order with dataset_1
dataset_2 = np.array([
    [15, 2, 85],
    [40, 5, 92],
    [8,  0, 70],
    [22, 3, 88]
], dtype=int)


def merge_datasets(arr1: np.ndarray, arr2: np.ndarray) -> np.ndarray:
    """
    TODO: Merge arr1 and arr2 horizontally (column-wise) so that the columns 
    of arr2 are appended to the right of arr1.
    
    Expected output shape: (4, 5)
    """
    # --- YOUR CODE HERE --- 
    merged = np.concatenate(
        (dataset_1,
        dataset_2),
        axis = 1
    )
    # ----------------------
    return merged


# ==========================================
# AUTOMATED TESTER (Do not modify below)
# ==========================================
def run_tests():
    expected = np.array([
        [101, 25, 15, 2, 85],
        [102, 34, 40, 5, 92],
        [103, 29,  8, 0, 70],
        [104, 42, 22, 3, 88]
    ], dtype=int)

    result = merge_datasets(dataset_1, dataset_2)

    assert result is not None, "❌ Function returned None. Did you implement it?"
    assert isinstance(result, np.ndarray), f"❌ Expected a numpy.ndarray, got {type(result)}"
    assert result.dtype == expected.dtype, f"❌ Expected integer dtype ({expected.dtype}), got {result.dtype}"
    assert result.shape == expected.shape, f"❌ Shape mismatch: expected {expected.shape}, got {result.shape}"
    assert np.array_equal(result, expected), f"❌ Values do not match!\nGot:\n{result}\n\nExpected:\n{expected}"

    print("✅ Success! Your datasets merged cleanly:")
    print(result)

if __name__ == "__main__":
    run_tests()
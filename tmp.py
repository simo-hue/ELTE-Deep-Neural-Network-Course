import numpy as np

# ==========================================
# 1. THE DATASETS (Integer NumPy Arrays)
# ==========================================
# Dataset A: [User_ID, Age, Score] -> Shape (5, 3)
dataset_a = np.array([
    [101, 25, 88],
    [102, 30, 92],
    [103, 22, 79],
    [104, 35, 95],
    [105, 28, 84]
], dtype=int)

# Dataset B: [User_ID, Purchases, Country_Code, Tier] -> Shape (4, 4)
# Note: User_IDs are shuffled, and User 103 is missing!
dataset_b = np.array([
    [104, 12, 1, 3],
    [101, 5,  2, 1],
    [105, 8,  1, 2],
    [102, 20, 3, 3]
], dtype=int)


# ==========================================
# 2. YOUR EXERCISE
# ==========================================
def merge_datasets(arr_a: np.ndarray, arr_b: np.ndarray) -> np.ndarray:
    """
    Perform a LEFT JOIN on arr_a and arr_b using column 0 (User_ID).
    
    Requirements:
    1. Keep all rows from arr_a in their original order.
    2. Shift the non-ID columns of arr_b (columns 1, 2, 3) to the right 
       of arr_a's columns.
    3. If a User_ID from arr_a does not exist in arr_b, fill the shifted 
       columns with -1.
    4. The output must be a 2D integer NumPy array of shape (5, 6):
       [User_ID, Age, Score, Purchases, Country_Code, Tier]
    """
    # TODO: Write your merging logic here
    
    merged_array = np.zeros((arr_a.shape[0], 6), dtype=int)
    
    return merged_array


# ==========================================
# 3. AUTOMATED TESTER (Do not modify)
# ==========================================
def run_tests():
    expected = np.array([
        [101, 25, 88,  5, 2, 1],
        [102, 30, 92, 20, 3, 3],
        [103, 22, 79, -1, -1, -1],
        [104, 35, 95, 12, 1, 3],
        [105, 28, 84,  8, 1, 2]
    ], dtype=int)

    result = merge_datasets(dataset_a, dataset_b)

    print("Your output:\n", result)
    print("-" * 40)

    try:
        assert isinstance(result, np.ndarray), "Output must be a NumPy array."
        assert np.issubdtype(result.dtype, np.integer), f"Expected integer dtype, got {result.dtype}."
        assert result.shape == expected.shape, f"Wrong shape! Expected {expected.shape}, got {result.shape}."
        assert np.array_equal(result, expected), f"Values do not match!\nExpected:\n{expected}"
        
        print("✅ SUCCESS! You correctly shifted and merged the datasets.")
    except AssertionError as e:
        print(f"❌ TEST FAILED: {e}")

if __name__ == "__main__":
    run_tests()
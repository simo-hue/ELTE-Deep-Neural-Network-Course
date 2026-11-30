
import numpy as np

# Input array
X = np.array([
    [10,     np.nan, 30],
    [np.nan, 25,     35],
    [15,     20,     np.nan],
    [np.nan, np.nan, 40]
])


def add_missing_columns(X):
    r = np.zeros(X.shape)
    r[np.isnan(X)] = 1

    s = np.hstack([X, r])

    return s


# ================= TESTER =================

test_cases = [
    (
        X,
        np.array([
            [10,     np.nan, 30,     0, 1, 0],
            [np.nan, 25,     35,     1, 0, 0],
            [15,     20,     np.nan, 0, 0, 1],
            [np.nan, np.nan, 40,     1, 1, 0]
        ])
    ),
    (
        np.array([
            [1, 2],
            [3, 4]
        ]),
        np.array([
            [1, 2, 0, 0],
            [3, 4, 0, 0]
        ])
    ),
    (
        np.array([
            [np.nan, np.nan],
            [np.nan, np.nan]
        ]),
        np.array([
            [np.nan, np.nan, 1, 1],
            [np.nan, np.nan, 1, 1]
        ])
    ),
    (
        np.array([
            [0, np.nan],
            [np.nan, 0]
        ]),
        np.array([
            [0,      np.nan, 0, 1],
            [np.nan, 0,      1, 0]
        ])
    )
]


for i, (data, expected) in enumerate(test_cases, 1):
    try:
        result = add_missing_columns(data.copy())

        np.testing.assert_array_equal(result, expected)

        print(f"Test {i}: PASSED")

    except Exception as e:
        print(f"Test {i}: FAILED")
        print("Expected:")
        print(expected)
        print("Error:", e)

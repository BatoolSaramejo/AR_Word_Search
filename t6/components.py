
import numpy as np


def connected_components(image, connectivity=8):

    binary = np.asarray(image) > 0

    height, width = binary.shape

    labels = np.zeros(
        (height, width), dtype=np.int32
    )

    if connectivity == 4:

        neighbors = [
            (-1, 0), (1, 0),
            (0, -1), (0, 1)
        ]

    elif connectivity == 8:

        neighbors = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]

    else:
        raise ValueError("Connectivity must be 4 or 8")

    current_label = 0

    for y in range(height):
        for x in range(width):

            if not binary[y, x]:
                continue

            if labels[y, x] != 0:
                continue

            current_label += 1

            labels[y, x] = current_label

            stack = [(y, x)]

            while stack:

                cy, cx = stack.pop()

                for dy, dx in neighbors:

                    ny = cy + dy
                    nx = cx + dx

                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and binary[ny, nx]
                        and labels[ny, nx] == 0
                    ):

                        labels[ny, nx] = current_label

                        stack.append((ny, nx))

    return current_label + 1, labels

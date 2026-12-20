
from collections import Counter


def analyze_frequency(face_results):

    valid_faces = [
        face for face in face_results
        if isinstance(face, int) and 1 <= face <= 6
    ]

    if not valid_faces:
        print("No valid dice faces available.")
        return None

    frequency = Counter(valid_faces)

    print("\nDICE FREQUENCY ANALYSIS")
    print("=======================")

    for number in range(1, 7):
        count = frequency[number]
        print(f"Number {number}: {count} occurrence(s)")

    maximum = max(frequency.values())

    common_numbers = [
        number
        for number, count in frequency.items()
        if count == maximum
    ]

    print("\nMOST COMMON NUMBER(S)")
    print("=====================")
    print("Number(s):", common_numbers)
    print("Occurrences:", maximum)
    print("Total detected dice:", len(valid_faces))

    return {
        "frequency": dict(frequency),
        "common_numbers": common_numbers,
        "maximum_frequency": maximum,
        "total_dice": len(valid_faces)
    }


if __name__ == "__main__":

    print("DICE FREQUENCY ANALYZER")
    print("======================")

    results = input(
        "Enter detected dice faces separated by commas: "
    )

    try:
        faces = [
            int(value.strip())
            for value in results.split(",")
        ]

        analyze_frequency(faces)

    except ValueError:
        print("Error: Enter only numbers from 1 to 6.")
